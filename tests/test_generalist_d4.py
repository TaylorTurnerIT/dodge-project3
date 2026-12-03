"""Unit tests for 2D D4 frame+action symmetries and FrameStackDataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from generalist.common import (
    ACTIONS,
    FrameStackDataset,
    apply_d4_action,
    apply_d4_frames,
    frames_to_pil_rgb,
)


def _compose(f_second: int, f_first: int) -> int:
    """Identify the D4 index matching apply_d4(apply_d4(x, f_first), f_second)."""
    probe = np.arange(16, dtype=np.uint8).reshape(1, 4, 4)
    transformed = apply_d4_frames(apply_d4_frames(probe, f_first), f_second)
    for cand in range(8):
        if np.array_equal(apply_d4_frames(probe, cand), transformed):
            return cand
    raise AssertionError("D4 failed closure on frame grid")


def test_d4_group_closure_inverses_and_action_homomorphism() -> None:
    # Verify identity at sym_id = 0 and group closure for all 64 pairs.
    probe = np.arange(3 * 8 * 8, dtype=np.uint8).reshape(3, 8, 8)
    assert np.array_equal(apply_d4_frames(probe, 0), probe)
    for a in range(len(ACTIONS)):
        assert apply_d4_action(a, 0) == a

    for g1 in range(8):
        inverses = [g2 for g2 in range(8) if _compose(g2, g1) == 0]
        assert len(inverses) == 1, f"sym {g1} lacks unique inverse"
        inv = inverses[0]
        assert np.array_equal(apply_d4_frames(apply_d4_frames(probe, g1), inv), probe)
        for act in range(len(ACTIONS)):
            assert apply_d4_action(apply_d4_action(act, g1), inv) == act

        for g2 in range(8):
            comp = _compose(g2, g1)
            for act in range(len(ACTIONS)):
                assert apply_d4_action(apply_d4_action(act, g1), g2) == apply_d4_action(act, comp)


def test_d4_explicit_screen_markers_match_actions() -> None:
    # Put a bright enemy marker at top-center (row=2, col=6) on a 12x12 frame.
    # Optimal dodge/heading test: moving 'up' (index 3) toward top-center should track the marker.
    frame = np.zeros((3, 12, 12), dtype=np.uint8)
    frame[:, 2, 6] = 8
    up = ACTIONS.index("up")
    right = ACTIONS.index("right")
    down = ACTIONS.index("down")
    left = ACTIONS.index("left")
    up_right = ACTIONS.index("up_right")
    up_left = ACTIONS.index("up_left")
    down_right = ACTIONS.index("down_right")

    # sym 1 = flip horizontal: x -> 11 - x; marker stays at top, col=5; up_right -> up_left.
    f_flip = apply_d4_frames(frame, 1)
    assert f_flip[0, 2, 5] == 8
    assert apply_d4_action(up, 1) == up
    assert apply_d4_action(up_right, 1) == up_left

    # sym 2 = 90 deg CW: top-center (row=2, col=6) -> right-center (row=6, col=9); up -> right.
    f_cw = apply_d4_frames(frame, 2)
    assert f_cw[0, 6, 9] == 8
    assert apply_d4_action(up, 2) == right
    assert apply_d4_action(up_right, 2) == down_right

    # sym 4 = 180 deg: top-center (row=2, col=6) -> bottom-center (row=9, col=5); up -> down.
    f_180 = apply_d4_frames(frame, 4)
    assert f_180[0, 9, 5] == 8
    assert apply_d4_action(up, 4) == down
    assert apply_d4_action(right, 4) == left


def test_frame_stack_dataset_and_pil_upscale(tmp_path: Path) -> None:
    samples = 6
    frames = np.zeros((samples, 3, 128, 128), dtype=np.uint8)
    for i in range(samples):
        frames[i, :, 10 + i, 20 + i] = i + 1
    (tmp_path / "frames.bin").write_bytes(frames.tobytes())
    with (tmp_path / "samples.jsonl").open("w") as handle:
        for i in range(samples):
            handle.write(
                json.dumps(
                    {
                        "index": i,
                        "seed": 31001,
                        "difficulty": 2,
                        "frame": i * 4,
                        "action": i % 9,
                        "action_name": ACTIONS[i % 9],
                        "hnn_action": i % 9,
                    }
                )
                + "\n"
            )

    ds = FrameStackDataset(tmp_path, data_frac=0.5, seed=1907, augment="d4")
    assert len(ds) == 3
    item = ds[0]
    assert item["frames"].shape == (3, 128, 128)
    assert 0 <= item["label"] < 9
    assert 0 <= item["hnn_action"] < 9

    imgs = frames_to_pil_rgb(item["frames"], upscale=2)
    assert len(imgs) == 3
    assert imgs[0].size == (256, 256)
