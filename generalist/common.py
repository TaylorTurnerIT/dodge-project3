"""Shared frame palette, D4 image+action equivariance, prompt formatting, and datasets."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

FRAME_SIDE = 128
FRAME_BYTES = FRAME_SIDE * FRAME_SIDE
INPUT_MODES = ("pixels", "state", "pixels_state", "state_no_vel", "pixels_state_no_vel")


def mode_uses_pixels(input_mode: str) -> bool:
    return input_mode in ("pixels", "pixels_state", "pixels_state_no_vel")


def mode_uses_state(input_mode: str) -> bool:
    return input_mode != "pixels"


def mode_includes_player_velocity(input_mode: str) -> bool:
    return input_mode not in ("state_no_vel", "pixels_state_no_vel")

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


def apply_d4_costs(costs: np.ndarray, sym_id: int) -> np.ndarray:
    """Transform a 9-action cost vector equivariantly under D4 symmetry `sym_id`."""
    if not (0 <= sym_id < 8):
        raise ValueError(f"sym_id must be in 0..7, got {sym_id}")
    arr = np.asarray(costs, dtype=np.float32)
    if arr.shape != (len(ACTIONS),):
        raise ValueError(f"costs must have shape ({len(ACTIONS)},), got {arr.shape}")
    if sym_id == 0:
        return arr.copy()
    perm = D4_ACTION_MAPS[sym_id]
    out = np.empty_like(arr)
    for orig_a, new_a in enumerate(perm):
        out[new_a] = arr[orig_a]
    return out


def _d4_point(x: float, y: float, sym_id: int, side: int = FRAME_SIDE) -> tuple[float, float]:
    """Transform a 2D pixel-space coordinate `(x, y)` in `[0, side-1]` under D4 `sym_id`."""
    rot = sym_id // 2
    flip = sym_id % 2
    hi = float(side - 1)
    nx, ny = float(x), float(y)
    for _ in range(rot):
        nx, ny = hi - ny, nx
    if flip:
        nx = hi - nx
    return nx, ny


def _d4_vec(vx: float, vy: float, sym_id: int) -> tuple[float, float]:
    """Transform a 2D screen-space velocity `(vx, vy)` under D4 `sym_id`."""
    rot = sym_id // 2
    flip = sym_id % 2
    nvx, nvy = float(vx), float(vy)
    for _ in range(rot):
        nvx, nvy = -nvy, nvx
    if flip:
        nvx = -nvx
    return nvx, nvy


def apply_d4_state(state: dict[str, Any], sym_id: int, side: int = FRAME_SIDE) -> dict[str, Any]:
    """Transform a Tier 3 engine-state dict equivariantly under D4 symmetry `sym_id` (0..7)."""
    if not (0 <= sym_id < 8):
        raise ValueError(f"sym_id must be in 0..7, got {sym_id}")
    if sym_id == 0:
        return {
            "d": int(state["d"]),
            "spd": float(state["spd"]),
            "p": list(state["p"]),
            "e": [list(row) for row in state.get("e", [])],
            "r": [list(row) for row in state.get("r", [])],
        }

    swap_wh = (sym_id // 2) % 2 == 1
    px, py, pvx, pvy, psize = state["p"]
    npx, npy = _d4_point(px, py, sym_id, side=side)
    npvx, npvy = _d4_vec(pvx, pvy, sym_id)

    enemies_out = []
    for row in state.get("e", []):
        cx, cy, vx, vy, size, kind, rate = row
        ncx, ncy = _d4_point(cx, cy, sym_id, side=side)
        nvx, nvy = _d4_vec(vx, vy, sym_id)
        enemies_out.append([ncx, ncy, nvx, nvy, float(size), int(kind), float(rate)])

    rects_out = []
    for row in state.get("r", []):
        cx, cy, w, h, vx, vy, prog, moving, lethal = row
        ncx, ncy = _d4_point(cx, cy, sym_id, side=side)
        nvx, nvy = _d4_vec(vx, vy, sym_id)
        nw, nh = (float(h), float(w)) if swap_wh else (float(w), float(h))
        rects_out.append(
            [ncx, ncy, nw, nh, nvx, nvy, float(prog), int(moving), int(lethal)]
        )

    return {
        "d": int(state["d"]),
        "spd": float(state["spd"]),
        "p": [npx, npy, npvx, npvy, float(psize)],
        "e": enemies_out,
        "r": rects_out,
    }


def _box_gap(dx: float, dy: float, p_half: float, half_w: float, half_h: float) -> float:
    gx = max(0.0, abs(dx) - p_half - half_w)
    gy = max(0.0, abs(dy) - p_half - half_h)
    return math.hypot(gx, gy)


def _fmt1(x: float) -> str:
    v = round(float(x), 1)
    if v == 0.0:
        return "0"
    return f"{v:.1f}"


def _fmt_gap(g: float) -> str:
    g = max(0.0, float(g))
    if g < 10.0:
        v = round(g, 1)
        return "0" if v == 0.0 else f"{v:.1f}"
    return f"{int(round(g))}"


def format_tier3_state(
    state: dict[str, Any],
    *,
    max_enemies: int = 8,
    max_rects: int = 4,
    include_player_velocity: bool = True,
) -> str:
    """Serialize exact Tier 3 engine state into a compact, D4-consistent tabular text block."""
    diff = int(state["d"])
    spd = float(state["spd"])
    px, py, pvx, pvy, psize = [float(v) for v in state["p"]]
    p_half = max(0.0, psize - 1.0)
    wl = int(round(max(0.0, px - p_half)))
    wr = int(round(max(0.0, 127.0 - (px + p_half))))
    wu = int(round(max(0.0, py - p_half)))
    wd = int(round(max(0.0, 127.0 - (py + p_half))))

    if include_player_velocity:
        p_line = (
            f"P d={diff} s={spd:.2f} p={int(round(px))},{int(round(py))} "
            f"v={_fmt1(pvx)},{_fmt1(pvy)} w={wl},{wr},{wu},{wd}"
        )
    else:
        p_line = (
            f"P d={diff} s={spd:.2f} p={int(round(px))},{int(round(py))} "
            f"w={wl},{wr},{wu},{wd}"
        )
    lines = [p_line]

    kind_map = {0: "N", 1: "K", -1: "B"}
    raw_enemies = state.get("e", [])
    scored_enemies = []
    for row in raw_enemies:
        cx, cy, vx, vy, size, kind, _rate = row
        dx = float(cx) - px
        dy = float(cy) - py
        half = 0.5 * float(size)
        gap = _box_gap(dx, dy, p_half, half, half)
        dist = math.hypot(dx, dy)
        scored_enemies.append(
            (round(gap, 3), round(dist, 3), int(kind), dx, dy, float(vx), float(vy), float(size))
        )
    scored_enemies.sort(key=lambda item: (item[0], item[1]))
    kept_e = scored_enemies[:max_enemies]
    if not kept_e:
        lines.append("E:none")
    else:
        lines.append(f"E({len(kept_e)}/{len(raw_enemies)} k,dx,dy,vx,vy,sz,g):")
        for gap, _dist, kind, dx, dy, vx, vy, size in kept_e:
            kch = kind_map.get(kind, "N")
            lines.append(
                f"{kch},{int(round(dx))},{int(round(dy))},{_fmt1(vx)},{_fmt1(vy)},"
                f"{int(round(size))},{_fmt_gap(gap)}"
            )

    raw_rects = state.get("r", [])
    scored_rects = []
    for row in raw_rects:
        cx, cy, w, h, vx, vy, prog, moving, lethal = row
        dx = float(cx) - px
        dy = float(cy) - py
        gap = _box_gap(dx, dy, p_half, 0.5 * float(w), 0.5 * float(h))
        dist = math.hypot(dx, dy)
        scored_rects.append(
            (
                0 if int(lethal) else 1,
                round(gap, 3),
                round(dist, 3),
                int(lethal),
                dx,
                dy,
                float(w),
                float(h),
                float(vx),
                float(vy),
                float(prog),
            )
        )
    scored_rects.sort(key=lambda item: (item[0], item[1], item[2]))
    kept_r = scored_rects[:max_rects]
    if not kept_r:
        lines.append("R:none")
    else:
        lines.append(f"R({len(kept_r)}/{len(raw_rects)} t,dx,dy,w,h,vx,vy,g):")
        for _prio, gap, _dist, lethal, dx, dy, w, h, vx, vy, prog in kept_r:
            tag = "L" if lethal else f"W{prog:.1f}"
            lines.append(
                f"{tag},{int(round(dx))},{int(round(dy))},{int(round(w))},{int(round(h))},"
                f"{_fmt1(vx)},{_fmt1(vy)},{_fmt_gap(gap)}"
            )

    return "\n".join(lines)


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


ACTION_CHOICE_SUFFIX = (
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

DECISION_PROMPT_TEXT = (
    "These 3 sequential frames (oldest to newest) show the arcade survival game Dodge. "
    "You control the square player avoiding homing enemies, explosions, and pattern hazards.\n"
    + ACTION_CHOICE_SUFFIX
)

STATE_ACTION_SUFFIX = (
    "Pick one action letter (A:neutral B:left C:right D:up E:down "
    "F:up_left G:up_right H:down_left I:down_right):"
)

STATE_PROMPT_PREFIX = (
    "Dodge survival (128x128, +x=R,+y=D; N=normal K=kamikaze B=blast L=lethal W=warn; g=0 hit).\n"
)

PIXELS_STATE_PROMPT_PREFIX = (
    "Dodge survival: 3 sequential frames + exact engine state "
    "(128x128, +x=R,+y=D; N=normal K=kamikaze B=blast L=lethal W=warn; g=0 hit).\n"
)


def build_decision_messages(
    images: list[Image.Image] | None,
    *,
    state_text: str | None = None,
    input_mode: str = "pixels",
) -> list[dict]:
    """Build chat messages for Qwen3.5 single-pass choice scoring in pixels, state, or pixels_state mode."""
    if input_mode not in INPUT_MODES:
        raise ValueError(f"input_mode must be one of {INPUT_MODES}, got {input_mode!r}")
    if input_mode == "pixels":
        assert images is not None
        content: list[dict] = [{"type": "image", "image": img} for img in images]
        content.append({"type": "text", "text": DECISION_PROMPT_TEXT})
        return [{"role": "user", "content": content}]
    if state_text is None:
        raise ValueError(f"state_text is required for input_mode={input_mode!r}")
    if not mode_uses_pixels(input_mode):
        text = f"{STATE_PROMPT_PREFIX}{state_text}\n{STATE_ACTION_SUFFIX}"
        return [{"role": "user", "content": [{"type": "text", "text": text}]}]
    # pixels_state / pixels_state_no_vel
    assert images is not None
    content = [{"type": "image", "image": img} for img in images]
    text = f"{PIXELS_STATE_PROMPT_PREFIX}{state_text}\n{STATE_ACTION_SUFFIX}"
    content.append({"type": "text", "text": text})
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
        input_mode: str = "pixels",
    ) -> None:
        if augment not in ("none", "d4"):
            raise ValueError(f"augment must be 'none' or 'd4', got {augment!r}")
        if input_mode not in INPUT_MODES:
            raise ValueError(f"input_mode must be one of {INPUT_MODES}, got {input_mode!r}")
        if not (0.0 < data_frac <= 1.0):
            raise ValueError("data_frac must be in (0, 1]")

        self.data_dir = Path(data_dir)
        self.frame_stack = frame_stack
        self.augment = augment
        self.input_mode = input_mode
        self.rng = np.random.default_rng(seed)

        samples_path = self.data_dir / "samples.jsonl"
        frames_path = self.data_dir / "frames.bin"
        if not samples_path.exists():
            raise FileNotFoundError(f"missing samples.jsonl in {self.data_dir}")
        need_frames = mode_uses_pixels(input_mode)
        if need_frames and not frames_path.exists():
            raise FileNotFoundError(f"missing frames.bin in {self.data_dir}")

        actions: list[int] = []
        hnn_actions: list[int] = []
        seeds: list[int] = []
        difficulties: list[int] = []
        frames_idx: list[int] = []
        states: list[dict[str, Any] | None] = []
        costs_list: list[list[float]] = []
        has_hnn = True
        has_costs = True
        need_state = mode_uses_state(input_mode)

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
                tc = row.get("teacher_costs")
                if tc is not None and len(tc) == len(ACTIONS):
                    costs_list.append([float(v) for v in tc])
                else:
                    has_costs = False
                st = row.get("state")
                if need_state and st is None:
                    raise ValueError(
                        f"input_mode={input_mode!r} requires 'state' in {samples_path} "
                        "(re-export with `vlm_dataset --include-state`)"
                    )
                states.append(st)

        total = len(actions)
        self.total_samples = total
        if frames_path.exists():
            expected_bytes = total * frame_stack * FRAME_BYTES
            actual_bytes = frames_path.stat().st_size
            if actual_bytes != expected_bytes:
                raise ValueError(
                    f"frames.bin byte size {actual_bytes} != expected {expected_bytes} ({total} samples)"
                )
            self._frames = np.memmap(
                frames_path, dtype=np.uint8, mode="r", shape=(total, frame_stack, FRAME_SIDE, FRAME_SIDE)
            )
        else:
            self._frames = None

        self.actions = np.array(actions, dtype=np.int64)
        self.hnn_actions = np.array(hnn_actions, dtype=np.int64) if has_hnn and total > 0 else None
        self.teacher_costs = (
            np.array(costs_list, dtype=np.float32) if has_costs and total > 0 else None
        )
        self.seeds = np.array(seeds, dtype=np.int64)
        self.difficulties = np.array(difficulties, dtype=np.int64)
        self.frame_numbers = np.array(frames_idx, dtype=np.int64)
        self.states = states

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
        frames = (
            np.array(self._frames[raw_idx], copy=True)
            if self._frames is not None and mode_uses_pixels(self.input_mode)
            else None
        )
        raw_state = self.states[raw_idx]
        state = raw_state if mode_uses_state(self.input_mode) else None
        label = int(self.actions[raw_idx])
        hnn_label = int(self.hnn_actions[raw_idx]) if self.hnn_actions is not None else -1
        costs = (
            self.teacher_costs[raw_idx].copy() if self.teacher_costs is not None else None
        )

        if self.augment == "d4":
            sym_id = int(self.rng.integers(0, 8))
            if frames is not None:
                frames = apply_d4_frames(frames, sym_id)
            if state is not None:
                state = apply_d4_state(state, sym_id)
            label = apply_d4_action(label, sym_id)
            if hnn_label >= 0:
                hnn_label = apply_d4_action(hnn_label, sym_id)
            if costs is not None:
                costs = apply_d4_costs(costs, sym_id)

        out: dict[str, Any] = {
            "frames": frames,
            "label": label,
            "hnn_action": hnn_label,
            "seed": int(self.seeds[raw_idx]),
            "difficulty": int(self.difficulties[raw_idx]),
            "frame": int(self.frame_numbers[raw_idx]),
        }
        if costs is not None:
            out["teacher_costs"] = costs
        if state is not None:
            out["state"] = state
            out["state_text"] = format_tier3_state(
                state,
                include_player_velocity=mode_includes_player_velocity(self.input_mode),
            )
        return out


class InMemoryDecisionDataset(Dataset):
    """In-memory frame-stack + optional cost/state dataset for DAgger replay buffers."""

    def __init__(
        self,
        frames: list[np.ndarray | None],
        actions: list[int],
        *,
        teacher_costs: list[np.ndarray | None] | None = None,
        states: list[dict[str, Any] | None] | None = None,
        input_mode: str = "pixels",
        augment: str = "d4",
        seed: int = 1907,
    ) -> None:
        if augment not in ("none", "d4"):
            raise ValueError(f"augment must be 'none' or 'd4', got {augment!r}")
        if input_mode not in INPUT_MODES:
            raise ValueError(f"input_mode must be one of {INPUT_MODES}, got {input_mode!r}")
        self.frames = frames
        self.actions = np.asarray(actions, dtype=np.int64)
        self.teacher_costs = teacher_costs
        self.states = states
        self.input_mode = input_mode
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(len(self.actions))

    def __getitem__(self, item: int) -> dict[str, Any]:
        raw_frames = self.frames[item]
        frames = (
            np.array(raw_frames, copy=True)
            if raw_frames is not None and mode_uses_pixels(self.input_mode)
            else None
        )
        raw_state = self.states[item] if self.states is not None else None
        state = raw_state if mode_uses_state(self.input_mode) else None
        label = int(self.actions[item])
        raw_costs = self.teacher_costs[item] if self.teacher_costs is not None else None
        costs = np.array(raw_costs, dtype=np.float32, copy=True) if raw_costs is not None else None

        if self.augment == "d4":
            sym_id = int(self.rng.integers(0, 8))
            if frames is not None:
                frames = apply_d4_frames(frames, sym_id)
            if state is not None:
                state = apply_d4_state(state, sym_id)
            label = apply_d4_action(label, sym_id)
            if costs is not None:
                costs = apply_d4_costs(costs, sym_id)

        out: dict[str, Any] = {
            "frames": frames,
            "label": label,
            "hnn_action": -1,
        }
        if costs is not None:
            out["teacher_costs"] = costs
        if state is not None:
            out["state"] = state
            out["state_text"] = format_tier3_state(
                state,
                include_player_velocity=mode_includes_player_velocity(self.input_mode),
            )
        return out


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
