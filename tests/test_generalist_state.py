"""Unit and integration tests for Tier 3 engine-state D4 equivariance, parity, and VLM modes."""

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

from generalist.common import (
    ACTION_LETTERS,
    ACTION_VECTORS,
    ACTIONS,
    FrameStackDataset,
    _box_gap,
    apply_d4_action,
    apply_d4_frames,
    apply_d4_state,
    format_tier3_state,
)
from generalist.eval_gameplay import BridgeClient, _decode_hex_frame, _run_bridge_gameplay
from generalist.eval_offline import evaluate_model_predictions
from generalist.model import SinglePassQwenDecisionModel
from generalist.train_lora import train_lora_loop


def _compose(f_second: int, f_first: int) -> int:
    probe = np.arange(16, dtype=np.uint8).reshape(1, 4, 4)
    transformed = apply_d4_frames(apply_d4_frames(probe, f_first), f_second)
    for cand in range(8):
        if np.array_equal(apply_d4_frames(probe, cand), transformed):
            return cand
    raise AssertionError("D4 failed closure")


def test_d4_state_matches_frame_markers_all_8_symmetries() -> None:
    px, py = 30, 50
    ex, ey = 90, 20
    rx, ry, rw, rh = 45, 80, 24, 10

    frame = np.zeros((3, 128, 128), dtype=np.uint8)
    frame[:, py, px] = 7
    frame[:, ey, ex] = 8
    frame[:, ry, rx] = 11

    state = {
        "d": 2,
        "spd": 1.35,
        "p": [float(px), float(py), 1.0, -2.0, 3.0],
        "e": [[float(ex), float(ey), -0.5, 1.25, 4.0, 1, 1.2]],
        "r": [[float(rx), float(ry), float(rw), float(rh), 0.0, 1.5, 2.0, 1, 1]],
    }
    p_half = 2.0
    base_e_gap = _box_gap(ex - px, ey - py, p_half, 2.0, 2.0)
    base_r_gap = _box_gap(rx - px, ry - py, p_half, rw * 0.5, rh * 0.5)

    for sym_id in range(8):
        f_t = apply_d4_frames(frame, sym_id)
        s_t = apply_d4_state(state, sym_id)

        # Marker pixels must land at exact transformed state coordinates.
        npx, npy = int(round(s_t["p"][0])), int(round(s_t["p"][1]))
        nex, ney = int(round(s_t["e"][0][0])), int(round(s_t["e"][0][1]))
        nrx, nry = int(round(s_t["r"][0][0])), int(round(s_t["r"][0][1]))
        assert f_t[0, npy, npx] == 7, f"player marker mismatch at sym={sym_id}"
        assert f_t[0, ney, nex] == 8, f"enemy marker mismatch at sym={sym_id}"
        assert f_t[0, nry, nrx] == 11, f"rect marker mismatch at sym={sym_id}"

        # Rectangle width/height swaps on odd rotations (90 deg, 270 deg).
        nrw, nrh = s_t["r"][0][2], s_t["r"][0][3]
        if (sym_id // 2) % 2 == 1:
            assert (nrw, nrh) == (float(rh), float(rw))
        else:
            assert (nrw, nrh) == (float(rw), float(rh))

        # Clearance gaps are exact D4 invariants.
        e_gap = _box_gap(s_t["e"][0][0] - s_t["p"][0], s_t["e"][0][1] - s_t["p"][1], p_half, 2.0, 2.0)
        r_gap = _box_gap(
            s_t["r"][0][0] - s_t["p"][0], s_t["r"][0][1] - s_t["p"][1], p_half, nrw * 0.5, nrh * 0.5
        )
        assert abs(e_gap - base_e_gap) < 1e-9
        assert abs(r_gap - base_r_gap) < 1e-9

        # Velocity transforms identically to action vectors.
        for a_idx, (vx, vy) in enumerate(ACTION_VECTORS):
            probe_s = {"d": 1, "spd": 1.0, "p": [64.0, 64.0, float(vx), float(vy), 3.0], "e": [], "r": []}
            t_probe = apply_d4_state(probe_s, sym_id)
            a_t = apply_d4_action(a_idx, sym_id)
            assert (int(round(t_probe["p"][2])), int(round(t_probe["p"][3]))) == ACTION_VECTORS[a_t]

        # Formatting stays clean and never emits '-0.0'.
        txt = format_tier3_state(s_t)
        assert "-0.0" not in txt
        assert "P d=2" in txt

        # Group closure on state for all pairs.
        for g2 in range(8):
            comp = _compose(g2, sym_id)
            lhs = apply_d4_state(s_t, g2)
            rhs = apply_d4_state(state, comp)
            assert np.allclose(lhs["p"], rhs["p"])
            assert np.allclose(lhs["e"], rhs["e"])
            assert np.allclose(lhs["r"], rhs["r"])


def test_vlm_dataset_and_bridge_tier3_state_bit_identical(tmp_path: Path) -> None:
    ds_bin = ROOT / "target" / "release" / "examples" / "vlm_dataset"
    br_bin = ROOT / "target" / "release" / "examples" / "vlm_bridge"
    assert ds_bin.exists() and br_bin.exists(), "build release vlm_dataset and vlm_bridge first"

    out_dir = tmp_path / "ds_state"
    subprocess.run(
        [
            str(ds_bin),
            str(out_dir),
            "--seeds",
            "31001",
            "--difficulties",
            "2",
            "--frames-per-game",
            "550",
            "--sample-stride",
            "1",
            "--frame-gap",
            "2",
            "--teacher",
            "exact",
            "--patterns",
            "--include-state",
        ],
        cwd=ROOT,
        check=True,
    )

    rows = [json.loads(line) for line in (out_dir / "samples.jsonl").read_text().splitlines() if line.strip()]
    frames = np.frombuffer((out_dir / "frames.bin").read_bytes(), dtype=np.uint8).reshape(len(rows), 3, 128, 128)
    assert len(rows) >= 200

    client = BridgeClient(br_bin)
    try:
        resp = client.send({"cmd": "reset", "seed": 31001, "difficulty": 2, "patterns": True, "powerups": False})
        saw_enemy = False
        saw_rect = False
        for i, row in enumerate(rows):
            assert resp["frame"] == row["frame"]
            assert resp["state"] == row["state"], f"Tier 3 state mismatch at frame {i}"
            br_frame = _decode_hex_frame(resp["frame_hex"])
            assert np.array_equal(br_frame, frames[i, 2]), f"Pixel mismatch at frame {i}"
            if row["state"]["e"]:
                saw_enemy = True
            if row["state"]["r"]:
                saw_rect = True
            resp = client.send({"cmd": "step", "action": int(row["action"]), "repeat": 1})
        assert saw_enemy
        assert saw_rect
    finally:
        client.close()


class _ModeAwareTokenizer:
    def __init__(self) -> None:
        self.vocab = {letter: 100 + i for i, letter in enumerate(ACTION_LETTERS)}
        self.unk_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.vocab:
            return [self.vocab[text]]
        return [1, 2]

    def convert_tokens_to_ids(self, text: str) -> int:
        return self.vocab.get(text, self.unk_token_id)


class _ModeAwareProcessor:
    def __init__(self) -> None:
        self.tokenizer = _ModeAwareTokenizer()

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True) -> str:
        content = messages[0]["content"]
        text_parts = [c["text"] for c in content if c["type"] == "text"]
        return "\n".join(text_parts)

    def __call__(self, text, images=None, padding: bool = True, return_tensors: str = "pt"):
        batch = len(text)
        seq_len = 8
        mask = torch.ones((batch, seq_len), dtype=torch.long)
        # Encode a deterministic numeric feature from text length + optional pixel mean.
        feats = []
        for idx, t in enumerate(text):
            t_sig = float(sum(ord(ch) for ch in t) % 97) / 97.0
            p_sig = float(np.asarray(images[idx][-1]).mean()) / 255.0 if images is not None else 0.0
            feats.append([t_sig, p_sig])
        out = {
            "input_ids": torch.ones((batch, seq_len), dtype=torch.long),
            "attention_mask": mask,
            "state_sig": torch.tensor(feats, dtype=torch.float32),
        }
        return out


class _StubModeBackbone(nn.Module):
    def __init__(self, hidden: int = 16, vocab_size: int = 128) -> None:
        super().__init__()
        self.base = nn.Linear(2, hidden)
        self.base.weight.requires_grad_(False)
        self.base.bias.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.randn(4, 2) * 0.05)
        self.lora_B = nn.Parameter(torch.zeros(hidden, 4))
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        self.lm_head.weight.requires_grad_(False)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def save_pretrained(self, out_dir: Path) -> None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(out_dir) / "stub.pt")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        state_sig: torch.Tensor,
        output_hidden_states: bool = True,
        use_cache: bool = False,
        return_dict: bool = True,
    ):
        batch, seq_len = input_ids.shape
        h = torch.tanh(self.base(state_sig) + (state_sig @ self.lora_A.T) @ self.lora_B.T)
        seq_hidden = torch.zeros((batch, seq_len, h.shape[-1]), dtype=h.dtype)
        seq_hidden[:, -1, :] = h
        return SimpleNamespace(hidden_states=(seq_hidden,))


def _make_state_dataset(directory: Path, count: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    frames = np.zeros((count, 3, 128, 128), dtype=np.uint8)
    with (directory / "samples.jsonl").open("w") as handle:
        for i in range(count):
            cls = i % 9
            frames[i, 2, : 8 + cls * 8, :] = 10
            state = {
                "d": 1 + (i % 3),
                "spd": 1.0 + 0.1 * (i % 4),
                "p": [64.0, 64.0, 0.0, 0.0, 3.0],
                "e": [[20.0 + cls * 10.0, 40.0 + cls * 5.0, -0.5, 0.4, 4.0, 0, 1.0]],
                "r": [],
            }
            handle.write(
                json.dumps(
                    {
                        "index": i,
                        "seed": 31001,
                        "difficulty": 1 + (i % 3),
                        "frame": i * 4,
                        "action": cls,
                        "action_name": ACTIONS[cls],
                        "state": state,
                    }
                )
                + "\n"
            )
    (directory / "frames.bin").write_bytes(frames.tobytes())


def test_train_and_eval_loop_state_and_pixels_state_modes(tmp_path: Path) -> None:
    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    _make_state_dataset(train_dir, 18)
    _make_state_dataset(val_dir, 9)

    for mode in ("state", "pixels_state"):
        processor = _ModeAwareProcessor()
        backbone = _StubModeBackbone()
        model = SinglePassQwenDecisionModel(backbone, processor.tokenizer, model_id=f"stub/{mode}")

        train_ds = FrameStackDataset(train_dir, augment="d4", seed=1907, input_mode=mode)
        val_ds = FrameStackDataset(val_dir, augment="none", seed=1907, input_mode=mode)
        if mode == "state":
            assert train_ds[0]["frames"] is None
        else:
            assert train_ds[0]["frames"].shape == (3, 128, 128)
        assert "P d=" in train_ds[0]["state_text"]

        out_dir = tmp_path / f"out_{mode}"
        summary = train_lora_loop(
            model,
            processor,
            train_ds,
            val_ds,
            out_dir=out_dir,
            epochs=2,
            batch_size=3,
            grad_accum=2,
            lr=5e-2,
            upscale=1,
            input_mode=mode,
            seed=1907,
        )
        assert summary["input_mode"] == mode
        meta = json.loads((out_dir / "decision_meta.json").read_text())
        assert meta["input_mode"] == mode

        metrics, _ms = evaluate_model_predictions(
            model, processor, val_ds, batch_size=3, upscale=1, input_mode=mode
        )
        assert metrics["samples"] == 9


def test_batched_bridge_gameplay_matches_single_stream() -> None:
    br_bin = ROOT / "target" / "release" / "examples" / "vlm_bridge"
    assert br_bin.exists()

    processor = _ModeAwareProcessor()
    backbone = _StubModeBackbone()
    torch.manual_seed(1907)
    model = SinglePassQwenDecisionModel(backbone, processor.tokenizer, model_id="stub/batch")

    for mode in ("state", "pixels_state"):
        rows_b1 = _run_bridge_gameplay(
            br_bin,
            policy="qwen_zeroshot",
            seeds=[31001, 31002],
            difficulties=[1, 2],
            max_frames=120,
            patterns=True,
            powerups=False,
            frame_stack=3,
            frame_gap=2,
            upscale=1,
            master_seed=1907,
            input_mode=mode,
            eval_batch_size=1,
            model=model,
            processor=processor,
        )
        rows_b3 = _run_bridge_gameplay(
            br_bin,
            policy="qwen_zeroshot",
            seeds=[31001, 31002],
            difficulties=[1, 2],
            max_frames=120,
            patterns=True,
            powerups=False,
            frame_stack=3,
            frame_gap=2,
            upscale=1,
            master_seed=1907,
            input_mode=mode,
            eval_batch_size=3,
            model=model,
            processor=processor,
        )
        assert len(rows_b1) == len(rows_b3) == 4
        for r1, r3 in zip(rows_b1, rows_b3):
            assert r1["difficulty"] == r3["difficulty"]
            assert r1["seed"] == r3["seed"]
            assert r1["alive_frames"] == r3["alive_frames"]
            assert r1["dead"] == r3["dead"]
            assert r1["death_cause"] == r3["death_cause"]


def test_uncapped_native_and_bridge_gameplay() -> None:
    from generalist.eval_gameplay import _run_native_survival, summarize_group

    dd_bin = ROOT / "target" / "release" / "dodge-danger"
    br_bin = ROOT / "target" / "release" / "examples" / "vlm_bridge"
    assert dd_bin.exists() and br_bin.exists()

    native_rows = _run_native_survival(
        dd_bin,
        policy="exact",
        physics_model=None,
        seeds=[31001],
        difficulties=[1, 3],
        max_frames=300,
        patterns=True,
        threads=2,
    )
    assert len(native_rows) == 2
    assert [r["difficulty"] for r in native_rows] == [1, 3]
    for r in native_rows:
        assert r["alive_frames"] == 300
        assert r["capped"] is True
        assert r["score"] is not None
        assert r["max_difficulty_frame"] is None
        assert r["end_speed"] > 0.0

    bridge_rows = _run_bridge_gameplay(
        br_bin,
        policy="random",
        seeds=[31001, 31002],
        difficulties=[1, 3],
        max_frames=None,
        patterns=True,
        powerups=False,
        frame_stack=3,
        frame_gap=2,
        upscale=1,
        master_seed=1907,
        input_mode="pixels",
        eval_batch_size=1,
    )
    assert len(bridge_rows) == 4
    summary = summarize_group(bridge_rows, max_frames=None)
    assert summary["capped"] == 0
    assert summary["deaths"] == 4
    for r in bridge_rows:
        assert r["dead"] is True
        assert r["capped"] is False
        assert r["death_cause"] is not None


def test_velocity_masked_state_modes_and_checkpoint_resume(tmp_path: Path) -> None:
    sample_state = {
        "d": 2,
        "spd": 1.45,
        "p": [64.0, 64.0, 1.2, -0.8, 3.0],
        "e": [[70.0, 64.0, -0.5, 0.2, 4.0, 0, 1.45]],
        "r": [],
    }
    full_txt = format_tier3_state(sample_state, include_player_velocity=True)
    masked_txt = format_tier3_state(sample_state, include_player_velocity=False)
    assert "v=1.2,-0.8" in full_txt
    assert "v=" not in masked_txt.splitlines()[0]
    assert "N,6,0,-0.5,0.2,4,2.0" in masked_txt

    _make_state_dataset(tmp_path / "train", count=12)
    _make_state_dataset(tmp_path / "val", count=6)
    processor = _ModeAwareProcessor()

    for mode in ("state_no_vel", "pixels_state_no_vel"):
        train_ds = FrameStackDataset(tmp_path / "train", augment="d4", input_mode=mode)
        val_ds = FrameStackDataset(tmp_path / "val", augment="none", input_mode=mode)
        assert "v=" not in train_ds[0]["state_text"].splitlines()[0]

        backbone = _StubModeBackbone()
        model = SinglePassQwenDecisionModel(backbone, processor.tokenizer, model_id=f"stub/{mode}")
        out_dir = tmp_path / f"ckpt_{mode}"
        s1 = train_lora_loop(
            model,
            processor,
            train_ds,
            val_ds,
            out_dir=out_dir,
            epochs=1,
            batch_size=3,
            grad_accum=1,
            patience=0,
            upscale=1,
            input_mode=mode,
        )
        assert s1["input_mode"] == mode
        assert (out_dir / "last_train_state.pt").exists()
        assert (out_dir / "last_adapter" / "decision_meta.json").exists()

        s2 = train_lora_loop(
            model,
            processor,
            train_ds,
            val_ds,
            out_dir=out_dir,
            epochs=2,
            batch_size=3,
            grad_accum=1,
            patience=0,
            upscale=1,
            input_mode=mode,
            resume_checkpoint=out_dir / "last_train_state.pt",
        )
        assert len(s2["history"]) == 2
        assert [row["epoch"] for row in s2["history"]] == [1, 2]
