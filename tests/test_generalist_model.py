"""Unit and integration tests for SinglePassQwenDecisionModel, LoRA training loop, and vlm_bridge."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from generalist.common import ACTION_LETTERS, ACTIONS, FrameStackDataset, compute_classification_metrics
from generalist.model import SinglePassQwenDecisionModel
from generalist.train_lora import train_lora_loop


class _DummyTokenizer:
    def __init__(self) -> None:
        self.vocab = {letter: 100 + i for i, letter in enumerate(ACTION_LETTERS)}
        self.unk_token_id = 0
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.vocab:
            return [self.vocab[text]]
        return [1, 2]

    def convert_tokens_to_ids(self, text: str) -> int:
        return self.vocab.get(text, self.unk_token_id)


class _DummyProcessor:
    def __init__(self) -> None:
        self.tokenizer = _DummyTokenizer()

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True) -> str:
        return "prompt"

    def __call__(self, text, images, padding: bool = True, return_tensors: str = "pt"):
        batch = len(text)
        # Left-padded mask on item 0 vs full mask on others to test final-token indexing!
        seq_len = 6
        mask = torch.ones((batch, seq_len), dtype=torch.long)
        if batch > 0:
            mask[0, :2] = 0
        # Encode pixel mean of the latest frame as deterministic signal in input embeddings
        signals = torch.tensor(
            [[float(np.asarray(imgs[-1]).mean()) / 255.0] for imgs in images], dtype=torch.float32
        )
        return {
            "input_ids": torch.ones((batch, seq_len), dtype=torch.long),
            "attention_mask": mask,
            "pixel_values": signals,
        }


class _LoRALinear(nn.Module):
    """Minimal frozen-base + trainable-LoRA adapter linear layer matching PEFT gradient behavior."""

    def __init__(self, in_f: int, out_f: int, rank: int = 4) -> None:
        super().__init__()
        self.base = nn.Linear(in_f, out_f)
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.randn(rank, in_f) * 0.05)
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_A.T) @ self.lora_B.T


class _DummyBackbone(nn.Module):
    def __init__(self, hidden: int = 16, vocab_size: int = 128) -> None:
        super().__init__()
        self.proj = _LoRALinear(1, hidden, rank=4)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        self.lm_head.weight.requires_grad_(False)
        self.saved = False

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def generate(self, *args, **kwargs):  # pragma: no cover
        raise AssertionError("SinglePassQwenDecisionModel must never call .generate()")

    def save_pretrained(self, out_dir: Path) -> None:
        self.saved = True
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(out_dir) / "adapter_stub.pt")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        output_hidden_states: bool = True,
        use_cache: bool = False,
        return_dict: bool = True,
    ):
        batch, seq_len = input_ids.shape
        hidden_vec = torch.tanh(self.proj(pixel_values))  # [B, H]
        # Place hidden signal only at the final non-padding token index (seq_len - 1 here, even with left pad)
        seq_hidden = torch.zeros((batch, seq_len, hidden_vec.shape[-1]), dtype=hidden_vec.dtype)
        seq_hidden[:, -1, :] = hidden_vec
        return SimpleNamespace(hidden_states=(seq_hidden,))


def _make_dummy_dataset(directory: Path, count: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    frames = np.zeros((count, 3, 128, 128), dtype=np.uint8)
    with (directory / "samples.jsonl").open("w") as handle:
        for i in range(count):
            cls = i % 9
            # Class-dependent visual brightness in frame 2 so tiny model can learn it cleanly
            frames[i, 2, : 10 + cls * 10, :] = 12
            handle.write(
                json.dumps(
                    {
                        "index": i,
                        "seed": 31001,
                        "difficulty": 1,
                        "frame": i * 4,
                        "action": cls,
                        "action_name": ACTIONS[cls],
                    }
                )
                + "\n"
            )
    (directory / "frames.bin").write_bytes(frames.tobytes())


def test_single_pass_decision_model_and_train_loop(tmp_path: Path) -> None:
    processor = _DummyProcessor()
    backbone = _DummyBackbone()
    model = SinglePassQwenDecisionModel(backbone, processor.tokenizer, model_id="stub/qwen3.5")

    trainable, total = model.parameter_counts()
    assert trainable > 0
    assert trainable < total

    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    out_dir = tmp_path / "out"
    _make_dummy_dataset(train_dir, 18)
    _make_dummy_dataset(val_dir, 9)

    train_ds = FrameStackDataset(train_dir, augment="d4", seed=1907)
    val_ds = FrameStackDataset(val_dir, augment="none", seed=1907)

    summary = train_lora_loop(
        model,
        processor,
        train_ds,
        val_ds,
        out_dir=out_dir,
        epochs=3,
        batch_size=3,
        grad_accum=2,
        lr=5e-2,
        patience=2,
        upscale=1,
        seed=1907,
        zero_shot_eval=True,
    )
    assert backbone.saved
    assert (out_dir / "decision_meta.json").exists()
    assert (out_dir / "history.json").exists()
    assert (out_dir / "training_curves.png").exists()
    assert summary["zero_shot"] is not None
    assert len(summary["history"]) == 3


def test_classification_metrics() -> None:
    y_true = np.array([0, 1, 2, 2])
    y_pred = np.array([0, 2, 2, 2])
    metrics = compute_classification_metrics(y_true, y_pred)
    assert metrics["samples"] == 4
    assert np.isclose(metrics["top1_acc"], 0.75)
    assert metrics["confusion_matrix"][1][2] == 1


def test_vlm_bridge_live_roundtrip() -> None:
    bridge = ROOT / "target" / "release" / "examples" / "vlm_bridge"
    if not bridge.exists():
        raise FileNotFoundError(f"Missing {bridge}; build release examples first.")

    proc = subprocess.Popen(
        [str(bridge)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps({"cmd": "reset", "seed": 31001, "difficulty": 2, "patterns": True, "powerups": False}) + "\n")
        proc.stdin.flush()
        r0 = json.loads(proc.stdout.readline())
        assert r0["ok"] is True
        assert r0["frame"] == 0
        assert r0["dead"] is False
        assert len(r0["frame_hex"]) == 128 * 128 * 2

        proc.stdin.write(json.dumps({"cmd": "step", "action": 2, "repeat": 4}) + "\n")
        proc.stdin.flush()
        r1 = json.loads(proc.stdout.readline())
        assert r1["ok"] is True
        assert r1["frame"] == 4
        assert r1["alive_frames"] == 4
        assert len(r1["frame_hex"]) == 128 * 128 * 2

        proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
        proc.stdin.flush()
        r_quit = json.loads(proc.stdout.readline())
        assert r_quit["ok"] is True
    finally:
        proc.wait(timeout=5)
