"""Shared frame palette, D4 image+action equivariance, prompt formatting, and datasets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

FRAME_SIDE = 128
FRAME_BYTES = FRAME_SIDE * FRAME_SIDE

PALETTE_RGB = np.array(
    [
        [0, 0, 0],
        [29, 43, 83],
        [126, 37, 83],
        [0, 135, 81],
        [171, 82, 54],
        [95, 87, 79],
        [194, 195, 199],
        [255, 241, 232],
        [255, 0, 77],
        [255, 163, 0],
        [255, 236, 39],
        [0, 228, 54],
        [41, 173, 255],
        [131, 118, 156],
        [255, 119, 168],
        [255, 204, 170],
    ],
    dtype=np.uint8,
)

ACTIONS = [
    "neutral",
    "left",
    "right",
    "up",
    "down",
    "up_left",
    "up_right",
    "down_left",
    "down_right",
]
ACTION_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]

# Screen coordinate deltas (dx right, dy down) matching crates/dodge-core/src/action.rs.
ACTION_VECTORS: list[tuple[int, int]] = [
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
]
VECTOR_TO_ACTION = {vec: idx for idx, vec in enumerate(ACTION_VECTORS)}


def _build_d4_action_maps() -> list[list[int]]:
    """Precompute the 8 D4 symmetry permutations on the 9 Dodge actions."""
    maps: list[list[int]] = []
    for sym_id in range(8):
        rot = sym_id // 2
        flip = sym_id % 2
        perm = []
        for dx, dy in ACTION_VECTORS:
            rx, ry = dx, dy
            for _ in range(rot):
                rx, ry = -ry, rx
            if flip:
                rx = -rx
            perm.append(VECTOR_TO_ACTION[(rx, ry)])
        maps.append(perm)
    return maps


D4_ACTION_MAPS: list[list[int]] = _build_d4_action_maps()


def apply_d4_frames(frames: np.ndarray, sym_id: int) -> np.ndarray:
    """Apply D4 symmetry `sym_id` (0..7) to an [S, H, W] frame stack."""
    if not (0 <= sym_id < 8):
        raise ValueError(f"sym_id must be in 0..7, got {sym_id}")
    rot = sym_id // 2
    flip = sym_id % 2
    out = frames
    if rot:
        # k=-rot rotates clockwise in (row=y, col=x) screen coordinates.
        out = np.rot90(out, k=-rot, axes=(1, 2))
    if flip:
        out = out[..., ::-1]
    return np.ascontiguousarray(out)


def apply_d4_action(action_idx: int, sym_id: int) -> int:
    """Transform action index `0..8` equivariantly under D4 symmetry `sym_id`."""
    if not (0 <= action_idx < len(ACTIONS)):
        raise ValueError(f"action_idx out of range: {action_idx}")
    if not (0 <= sym_id < 8):
        raise ValueError(f"sym_id must be in 0..7, got {sym_id}")
    return D4_ACTION_MAPS[sym_id][action_idx]


def frames_to_pil_rgb(frames: np.ndarray, upscale: int = 1) -> list[Image.Image]:
    """Convert `[S, 128, 128]` palette-indexed frames into nearest-neighbor RGB PIL images."""
    clipped = np.clip(frames, 0, len(PALETTE_RGB) - 1)
    rgb = PALETTE_RGB[clipped]
    images: list[Image.Image] = []
    for frame in rgb:
        img = Image.fromarray(frame, mode="RGB")
        if upscale > 1:
            img = img.resize(
                (img.width * upscale, img.height * upscale),
                resample=Image.Resampling.NEAREST,
            )
        images.append(img)
    return images


DECISION_PROMPT_TEXT = (
    "These 3 sequential frames (oldest to newest) show the arcade survival game Dodge. "
    "You control the square player avoiding homing enemies, explosions, and pattern hazards.\n"
    "Choose the single best next movement action:\n"
    "A: neutral\n"
    "B: left\n"
    "C: right\n"
    "D: up\n"
    "E: down\n"
    "F: up_left\n"
    "G: up_right\n"
    "H: down_left\n"
    "I: down_right\n"
    "Answer with one letter (A-I):"
)


def build_decision_messages(images: list[Image.Image]) -> list[dict]:
    """Build multi-image chat messages for Qwen3.5 single-pass choice scoring."""
    content: list[dict] = [{"type": "image", "image": img} for img in images]
    content.append({"type": "text", "text": DECISION_PROMPT_TEXT})
    return [{"role": "user", "content": content}]


class FrameStackDataset(Dataset):
    """Dataset backed by `frames.bin` (`uint8 [N, S, 128, 128]`) and `samples.jsonl`."""

    def __init__(
        self,
        data_dir: Path,
        *,
        frame_stack: int = 3,
        data_frac: float = 1.0,
        max_samples: int | None = None,
        seed: int = 1907,
        augment: str = "none",
    ) -> None:
        if augment not in ("none", "d4"):
            raise ValueError(f"augment must be 'none' or 'd4', got {augment!r}")
        if not (0.0 < data_frac <= 1.0):
            raise ValueError("data_frac must be in (0, 1]")

        self.data_dir = Path(data_dir)
        self.frame_stack = frame_stack
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        samples_path = self.data_dir / "samples.jsonl"
        frames_path = self.data_dir / "frames.bin"
        if not samples_path.exists() or not frames_path.exists():
            raise FileNotFoundError(f"missing samples.jsonl or frames.bin in {self.data_dir}")

        actions: list[int] = []
        hnn_actions: list[int] = []
        seeds: list[int] = []
        difficulties: list[int] = []
        frames_idx: list[int] = []
        has_hnn = True

        with samples_path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                actions.append(int(row["action"]))
                seeds.append(int(row["seed"]))
                difficulties.append(int(row["difficulty"]))
                frames_idx.append(int(row["frame"]))
                if "hnn_action" in row and row["hnn_action"] is not None:
                    hnn_actions.append(int(row["hnn_action"]))
                else:
                    has_hnn = False

        total = len(actions)
        expected_bytes = total * frame_stack * FRAME_BYTES
        actual_bytes = frames_path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"frames.bin byte size {actual_bytes} != expected {expected_bytes} ({total} samples)"
            )

        self.total_samples = total
        self._frames = np.memmap(
            frames_path, dtype=np.uint8, mode="r", shape=(total, frame_stack, FRAME_SIDE, FRAME_SIDE)
        )
        self.actions = np.array(actions, dtype=np.int64)
        self.hnn_actions = np.array(hnn_actions, dtype=np.int64) if has_hnn and total > 0 else None
        self.seeds = np.array(seeds, dtype=np.int64)
        self.difficulties = np.array(difficulties, dtype=np.int64)
        self.frame_numbers = np.array(frames_idx, dtype=np.int64)

        indices = np.arange(total, dtype=np.int64)
        if data_frac < 1.0:
            keep = max(1, int(round(total * data_frac)))
            perm = self.rng.permutation(total)[:keep]
            indices = np.sort(perm)
        if max_samples is not None and len(indices) > max_samples:
            perm = self.rng.permutation(len(indices))[:max_samples]
            indices = np.sort(indices[perm])
        self.indices = indices

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, item: int) -> dict:
        raw_idx = int(self.indices[item])
        frames = np.array(self._frames[raw_idx], copy=True)
        label = int(self.actions[raw_idx])
        hnn_label = int(self.hnn_actions[raw_idx]) if self.hnn_actions is not None else -1

        if self.augment == "d4":
            sym_id = int(self.rng.integers(0, 8))
            frames = apply_d4_frames(frames, sym_id)
            label = apply_d4_action(label, sym_id)
            if hnn_label >= 0:
                hnn_label = apply_d4_action(hnn_label, sym_id)

        return {
            "frames": frames,
            "label": label,
            "hnn_action": hnn_label,
            "seed": int(self.seeds[raw_idx]),
            "difficulty": int(self.difficulties[raw_idx]),
            "frame": int(self.frame_numbers[raw_idx]),
        }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 9,
) -> dict:
    """Compute top-1 accuracy, macro F1, per-class metrics, and confusion matrix."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            conf[t, p] += 1

    total = int(len(y_true))
    acc = float((y_true == y_pred).mean()) if total > 0 else 0.0

    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    present_f1s: list[float] = []
    for c in range(num_classes):
        tp = int(conf[c, c])
        fp = int(conf[:, c].sum() - tp)
        fn = int(conf[c, :].sum() - tp)
        support = int(conf[c, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        if support > 0:
            present_f1s.append(f1)
        per_class[ACTIONS[c]] = {
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "support": support,
        }

    macro_f1 = float(np.mean(present_f1s)) if present_f1s else 0.0
    macro_f1_all9 = float(np.mean(f1s))
    return {
        "samples": total,
        "top1_acc": acc,
        "macro_f1": macro_f1,
        "macro_f1_all9": macro_f1_all9,
        "per_class": per_class,
        "confusion_matrix": conf.tolist(),
    }
