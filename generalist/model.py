"""Single-forward-pass 9-action decision wrapper around Qwen3.5 + PEFT LoRA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from generalist.common import ACTION_LETTERS, build_decision_messages, frames_to_pil_rgb

DEFAULT_LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def resolve_action_token_ids(tokenizer: Any, letters: list[str] = ACTION_LETTERS) -> list[int]:
    """Resolve exact single-token vocabulary IDs for action letters A..I."""
    token_ids: list[int] = []
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for letter in letters:
        encoded = tokenizer.encode(letter, add_special_tokens=False)
        if len(encoded) == 1:
            token_ids.append(int(encoded[0]))
            continue
        tok_id = tokenizer.convert_tokens_to_ids(letter)
        if tok_id is not None and tok_id != unk_id:
            token_ids.append(int(tok_id))
            continue
        raise ValueError(f"Action token {letter!r} did not map to a single vocabulary token (got {encoded})")
    if len(set(token_ids)) != len(letters):
        raise ValueError(f"Action token IDs are not distinct: {token_ids}")
    return token_ids


def load_base_vlm(model_id: str, dtype: torch.dtype | None = None, device_map: str | None = None):
    """Load AutoProcessor and Qwen3.5 multimodal model cleanly."""
    from transformers import AutoProcessor

    kwargs: dict[str, Any] = {}
    if dtype is not None:
        kwargs["torch_dtype"] = dtype
    if device_map is not None:
        kwargs["device_map"] = device_map

    processor = AutoProcessor.from_pretrained(model_id)
    if hasattr(processor, "tokenizer") and processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = None
    last_error: Exception | None = None
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM", "AutoModelForCausalLM"):
        try:
            import transformers

            cls = getattr(transformers, cls_name, None)
            if cls is None:
                continue
            model = cls.from_pretrained(model_id, **kwargs)
            break
        except Exception as exc:  # pragma: no cover - runtime fallback across transformers versions
            last_error = exc
    if model is None:
        raise RuntimeError(f"Could not load VLM {model_id!r}: {last_error}")
    return model, processor


def apply_lora_to_backbone(
    backbone: nn.Module,
    *,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: list[str] | None = None,
):
    """Wrap backbone with PEFT LoRA, freezing all base weights and enabling LoRA adapters."""
    from peft import LoraConfig, TaskType, get_peft_model

    targets = target_modules or list(DEFAULT_LORA_TARGETS)
    present_names = {name.split(".")[-1] for name, mod in backbone.named_modules() if isinstance(mod, nn.Linear)}
    matched = [name for name in targets if name in present_names]
    if not matched:
        matched = sorted(
            name for name in present_names if name not in {"lm_head", "embed_tokens"}
        )

    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=matched,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    peft_model = get_peft_model(backbone, config)
    return peft_model


class SinglePassQwenDecisionModel(nn.Module):
    """Evaluate 9 discrete Dodge actions in a single forward pass with zero text generation."""

    def __init__(
        self,
        backbone: nn.Module,
        tokenizer: Any,
        *,
        model_id: str = "Qwen/Qwen3.5-0.8B",
        letters: list[str] = ACTION_LETTERS,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.model_id = model_id
        self.letters = list(letters)
        self.action_token_ids = resolve_action_token_ids(tokenizer, self.letters)
        self.register_buffer(
            "action_token_tensor",
            torch.tensor(self.action_token_ids, dtype=torch.long),
            persistent=False,
        )

    def parameter_counts(self) -> tuple[int, int]:
        """Return `(trainable_params, total_params)`."""
        total = sum(p.numel() for p in self.backbone.parameters())
        trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        return int(trainable), int(total)

    def forward(self, **model_inputs) -> torch.Tensor:
        """Return `[B, 9]` logits for A..I from the final non-padding token slot."""
        outputs = self.backbone(
            **model_inputs,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )

        hidden_states = getattr(outputs, "hidden_states", None)
        head = self.backbone.get_output_embeddings() if hasattr(self.backbone, "get_output_embeddings") else None

        if hidden_states is not None:
            last_layer = hidden_states[-1]
            batch_size, seq_len, _ = last_layer.shape
            device = last_layer.device
        else:
            logits = outputs.logits
            batch_size, seq_len, _ = logits.shape
            device = logits.device

        mask = model_inputs.get("attention_mask")
        if mask is not None:
            mask_long = mask.to(device=device, dtype=torch.long)
            positions = torch.arange(seq_len, device=device).unsqueeze(0)
            last_idx = (mask_long * positions).argmax(dim=1)
        else:
            last_idx = torch.full((batch_size,), seq_len - 1, dtype=torch.long, device=device)

        batch_rows = torch.arange(batch_size, device=device)
        token_ids = self.action_token_tensor.to(device=device)

        if hidden_states is not None and head is not None and hasattr(head, "weight"):
            final_hidden = last_layer[batch_rows, last_idx]
            proj_weight = head.weight[token_ids]
            proj_bias = head.bias[token_ids] if getattr(head, "bias", None) is not None else None
            return F.linear(final_hidden, proj_weight, proj_bias)

        return outputs.logits[batch_rows, last_idx][:, token_ids]

    @torch.no_grad()
    def predict_probs(self, **model_inputs) -> torch.Tensor:
        logits = self.forward(**model_inputs)
        return torch.softmax(logits.float(), dim=-1)

    def save_adapter(self, out_dir: Path, extra_meta: dict[str, Any] | None = None) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(out_dir)
        trainable, total = self.parameter_counts()
        meta: dict[str, Any] = {
            "model_id": self.model_id,
            "action_letters": self.letters,
            "action_token_ids": self.action_token_ids,
            "trainable_params": trainable,
            "total_params": total,
        }
        if extra_meta:
            meta.update(extra_meta)
        (out_dir / "decision_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        adapter_dir: Path | None = None,
        *,
        dtype: torch.dtype | None = None,
        device_map: str | None = None,
        apply_lora: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
    ) -> tuple["SinglePassQwenDecisionModel", Any]:
        base, processor = load_base_vlm(model_id, dtype=dtype, device_map=device_map)
        if adapter_dir is not None:
            from peft import PeftModel

            backbone = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
        elif apply_lora:
            backbone = apply_lora_to_backbone(
                base, r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout
            )
        else:
            backbone = base
        tokenizer = getattr(processor, "tokenizer", processor)
        decision_model = cls(backbone, tokenizer, model_id=model_id)
        return decision_model, processor


def collate_decision_batch(
    batch: list[dict],
    processor: Any,
    *,
    upscale: int = 2,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Convert raw `[3, 128, 128]` frame stacks into processor tensors and label tensor."""
    texts: list[str] = []
    all_images: list[list[Any]] = []
    labels: list[int] = []

    for item in batch:
        imgs = frames_to_pil_rgb(item["frames"], upscale=upscale)
        msgs = build_decision_messages(imgs)
        prompt_text = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        texts.append(prompt_text)
        all_images.append(imgs)
        labels.append(int(item["label"]))

    inputs = processor(
        text=texts,
        images=all_images,
        padding=True,
        return_tensors="pt",
    )
    return dict(inputs), torch.tensor(labels, dtype=torch.long)
