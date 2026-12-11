"""Single-forward-pass 9-action decision wrapper around Qwen3.5 + PEFT LoRA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from generalist.common import (
    ACTION_LETTERS,
    INPUT_MODES,
    build_decision_messages,
    frames_to_pil_rgb,
    mode_uses_pixels,
)

DEFAULT_LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

LORA_TARGET_PRESETS: dict[str, list[str]] = {
    "legacy": list(DEFAULT_LORA_TARGETS),
    "full_llm": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    "full_multimodal": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "qkv",
        "proj",
        "linear_fc1",
        "linear_fc2",
    ],
}


def resolve_device() -> torch.device:
    """Return the best available accelerator (`cuda`, `mps`, or `cpu`)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    """Synchronize asynchronous accelerators for accurate latency timing."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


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
    lora_preset: str = "legacy",
):
    """Wrap backbone with PEFT LoRA, freezing all base weights and enabling LoRA adapters."""
    from peft import LoraConfig, TaskType, get_peft_model

    if target_modules is not None:
        targets = list(target_modules)
    else:
        if lora_preset not in LORA_TARGET_PRESETS:
            raise ValueError(
                f"lora_preset must be one of {tuple(LORA_TARGET_PRESETS)}, got {lora_preset!r}"
            )
        targets = list(LORA_TARGET_PRESETS[lora_preset])

    present_names = {
        name.split(".")[-1]
        for name, mod in backbone.named_modules()
        if isinstance(mod, nn.Linear)
    }
    matched = [name for name in targets if name in present_names]
    if not matched:
        matched = sorted(
            name for name in present_names if name not in {"lm_head", "embed_tokens"}
        )

    # Exclude non-Linear layers (for example ViT Conv3d `patch_embed.proj`) that share a target leaf name.
    matched_set = set(matched)
    non_linear_exclude = [
        name
        for name, mod in backbone.named_modules()
        if name.split(".")[-1] in matched_set and not isinstance(mod, nn.Linear)
    ]

    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=matched,
        exclude_modules=non_linear_exclude or None,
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

    def _inner_multimodal_model(self) -> nn.Module | None:
        """Return inner Qwen3_5Model to bypass full-vocab lm_head GEMM while preserving LoRA layers."""
        root = self.backbone
        if hasattr(root, "base_model") and hasattr(root.base_model, "model"):
            root = root.base_model.model
        inner = getattr(root, "model", None)
        if inner is not None and hasattr(inner, "language_model") and hasattr(inner, "get_image_features"):
            return inner
        return None

    def vision_is_frozen(self) -> bool:
        inner = self._inner_multimodal_model()
        if inner is None or not hasattr(inner, "visual"):
            return False
        return not any(p.requires_grad for p in inner.visual.parameters())

    @torch.no_grad()
    def encode_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Run frozen visual encoder once and return per-image pooled embeddings."""
        inner = self._inner_multimodal_model()
        if inner is None:
            raise RuntimeError("Backbone does not expose inner multimodal get_image_features")
        out = inner.get_image_features(pixel_values=pixel_values, image_grid_thw=image_grid_thw)
        return tuple(out.pooler_output)

    def forward_features(self, **model_inputs) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return `([B, 9] action logits, [B, D] final hidden state or None)`."""
        inner = self._inner_multimodal_model()
        head = self.backbone.get_output_embeddings() if hasattr(self.backbone, "get_output_embeddings") else None

        if inner is not None and head is not None and hasattr(head, "weight"):
            outputs = inner(
                **model_inputs,
                output_hidden_states=False,
                use_cache=False,
                return_dict=True,
            )
            last_layer = outputs.last_hidden_state
            batch_size, seq_len, _ = last_layer.shape
            device = last_layer.device
            mask = model_inputs.get("attention_mask")
            if mask is not None:
                mask_long = mask.to(device=device, dtype=torch.long)
                positions = torch.arange(seq_len, device=device).unsqueeze(0)
                last_idx = (mask_long * positions).argmax(dim=1)
            else:
                last_idx = torch.full((batch_size,), seq_len - 1, dtype=torch.long, device=device)
            batch_rows = torch.arange(batch_size, device=device)
            token_ids = self.action_token_tensor.to(device=device)
            final_hidden = last_layer[batch_rows, last_idx]
            proj_weight = head.weight[token_ids]
            proj_bias = head.bias[token_ids] if getattr(head, "bias", None) is not None else None
            return F.linear(final_hidden, proj_weight, proj_bias), final_hidden

        outputs = self.backbone(
            **model_inputs,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )

        hidden_states = getattr(outputs, "hidden_states", None)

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
            return F.linear(final_hidden, proj_weight, proj_bias), final_hidden

        return outputs.logits[batch_rows, last_idx][:, token_ids], None

    def forward(self, **model_inputs) -> torch.Tensor:
        """Return `[B, 9]` logits for A..I from the final non-padding token slot."""
        logits, _ = self.forward_features(**model_inputs)
        return logits

    @torch.no_grad()
    def predict_probs(self, **model_inputs) -> torch.Tensor:
        logits = self.forward(**model_inputs)
        return torch.softmax(logits.float(), dim=-1)

    def enable_gradient_checkpointing(self) -> None:
        """Enable memory-saving gradient checkpointing cleanly for large LoRA backbones."""
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            try:
                self.backbone.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                self.backbone.gradient_checkpointing_enable()
        if hasattr(self.backbone, "enable_input_require_grads"):
            self.backbone.enable_input_require_grads()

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
        adapter_trainable: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_preset: str = "legacy",
    ) -> tuple["SinglePassQwenDecisionModel", Any]:
        base, processor = load_base_vlm(model_id, dtype=dtype, device_map=device_map)
        if adapter_dir is not None:
            from peft import PeftModel

            backbone = PeftModel.from_pretrained(
                base, str(adapter_dir), is_trainable=adapter_trainable
            )
        elif apply_lora:
            backbone = apply_lora_to_backbone(
                base,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                lora_preset=lora_preset,
            )
        else:
            backbone = base
        tokenizer = getattr(processor, "tokenizer", processor)
        decision_model = cls(backbone, tokenizer, model_id=model_id)
        if device_map is None:
            dev = resolve_device()
            if dev.type != "cpu":
                decision_model.to(dev)
        return decision_model, processor


def compute_decision_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    criterion: nn.Module,
    teacher_costs: torch.Tensor | None = None,
    cost_kl_weight: float = 0.0,
    cost_temp: float = 5.0,
) -> torch.Tensor:
    """Hard cross-entropy plus optional cost-aware soft-target KL divergence."""
    ce = criterion(logits, labels)
    if teacher_costs is None or cost_kl_weight <= 0.0:
        return ce
    costs = teacher_costs.to(device=logits.device, dtype=torch.float32)
    rel = costs - costs.min(dim=-1, keepdim=True).values
    target_logits = (-rel / max(float(cost_temp), 1e-4)).clamp(min=-80.0, max=0.0)
    target_probs = torch.softmax(target_logits, dim=-1)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    kl = F.kl_div(log_probs, target_probs, reduction="batchmean")
    return ce + float(cost_kl_weight) * kl


def collate_decision_batch(
    batch: list[dict],
    processor: Any,
    *,
    upscale: int = 2,
    input_mode: str = "pixels",
    return_costs: bool = False,
):
    """Convert raw samples into processor tensors, labels, and optional exact teacher costs."""
    if input_mode not in INPUT_MODES:
        raise ValueError(f"input_mode must be one of {INPUT_MODES}, got {input_mode!r}")

    texts: list[str] = []
    all_images: list[list[Any]] = []
    labels: list[int] = []
    costs_rows: list[Any] = []
    all_have_costs = True

    uses_pixels = mode_uses_pixels(input_mode)
    for item in batch:
        state_text = item.get("state_text")
        if not uses_pixels:
            msgs = build_decision_messages(None, state_text=state_text, input_mode=input_mode)
        else:
            imgs = frames_to_pil_rgb(item["frames"], upscale=upscale)
            msgs = build_decision_messages(imgs, state_text=state_text, input_mode=input_mode)
            all_images.append(imgs)
        prompt_text = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        texts.append(prompt_text)
        labels.append(int(item["label"]))
        tc = item.get("teacher_costs")
        if tc is not None:
            costs_rows.append(tc)
        else:
            all_have_costs = False

    if not uses_pixels:
        inputs = processor(
            text=texts,
            padding=True,
            return_tensors="pt",
        )
    else:
        inputs = processor(
            text=texts,
            images=all_images,
            padding=True,
            return_tensors="pt",
        )
    labels_t = torch.tensor(labels, dtype=torch.long)
    if return_costs:
        costs_t = (
            torch.from_numpy(np.asarray(costs_rows, dtype=np.float32))
            if (all_have_costs and len(costs_rows) == len(batch) and len(batch) > 0)
            else None
        )
        return dict(inputs), labels_t, costs_t
    return dict(inputs), labels_t
