"""Unit tests for HNN D4 equivariance, intentional-training loop, and export."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "hnn"))

import export_physics
import physics


def _synthetic_transitions(n: int = 256, seed: int = 123) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    q = torch.rand((n, 2), generator=gen) * 100.0 + 14.0
    player = torch.rand((n, 2), generator=gen) * 100.0 + 14.0
    p = (torch.rand((n, 2), generator=gen) - 0.5) * 1.2
    rate = torch.ones((n,))
    size = torch.full((n,), 3.0)
    kind = torch.zeros((n,))
    offset = q - player
    force = -physics.TRUE_ACCEL * torch.sign(offset)
    p_next = physics.TRUE_FRICTION * p + force
    q_next = q + rate[:, None] * p_next
    return torch.cat(
        [q, p, player, rate[:, None], size[:, None], kind[:, None], q_next, p_next, player],
        dim=1,
    )


def test_d4_matrices_orthogonal_and_force_equivariant() -> None:
    eye = torch.eye(2)
    for idx, mat in enumerate(physics.D4_MATRICES):
        assert torch.allclose(mat.T @ mat, eye, atol=1e-6), f"D4[{idx}] not orthogonal"
        assert torch.isclose(torch.det(mat).abs(), torch.tensor(1.0)), f"D4[{idx}] |det| != 1"

    offset = torch.tensor([[12.0, -7.5], [-4.0, 9.0], [1.5, 3.5]])
    true_force = -physics.TRUE_ACCEL * torch.sign(offset)
    for idx, mat in enumerate(physics.D4_MATRICES):
        rotated_offset = offset @ mat.T
        force_rotated = -physics.TRUE_ACCEL * torch.sign(rotated_offset)
        expected_force = true_force @ mat.T
        assert torch.allclose(force_rotated, expected_force, atol=1e-7), f"D4[{idx}] force mismatch"


def test_apply_d4_batch_preserves_step_equivariance() -> None:
    q = torch.tensor([[40.0, 50.0], [20.0, 80.0]])
    player = torch.tensor([[64.0, 64.0], [10.0, 30.0]])
    p = torch.tensor([[0.4, -0.3], [-0.2, 0.5]])
    p_next = physics.TRUE_FRICTION * p - physics.TRUE_ACCEL * torch.sign(q - player)

    for sym_id in range(len(physics.D4_MATRICES)):
        ids = torch.tensor([sym_id, sym_id])
        q_aug, p_aug, p_next_aug = physics.apply_d4_batch(q, p, player, p_next, ids)
        expected_p_next = physics.TRUE_FRICTION * p_aug - physics.TRUE_ACCEL * torch.sign(q_aug - player)
        assert torch.allclose(p_next_aug, expected_p_next, atol=1e-6)


def test_train_physics_deterministic_and_export(tmp_path: Path) -> None:
    train_data = _synthetic_transitions(256, seed=11)
    val_data = _synthetic_transitions(64, seed=22)

    m1, s1 = physics.train_physics(
        train_data,
        val_data,
        epochs=6,
        batch_size=64,
        lr=3e-3,
        seed=1907,
        augment="d4",
        weight_decay=1e-4,
        warmup_epochs=2,
        patience=3,
    )
    m2, s2 = physics.train_physics(
        train_data,
        val_data,
        epochs=6,
        batch_size=64,
        lr=3e-3,
        seed=1907,
        augment="d4",
        weight_decay=1e-4,
        warmup_epochs=2,
        patience=3,
    )
    assert s1["best_val_p_rmse"] == s2["best_val_p_rmse"]
    assert s1["history"][0]["lr"] < s1["history"][2]["lr"]  # warmup rises LR
    assert s1["best_epoch"] >= 1
    assert s1["trainable_params"] > 0

    pt_path = tmp_path / "model.pt"
    json_path = tmp_path / "model.json"
    torch.save(m1.state_dict(), pt_path)
    spec = export_physics.export_checkpoint(pt_path, json_path)
    loaded = json.loads(json_path.read_text())
    assert len(loaded["layers"]) == 3
    assert isinstance(spec["gamma"], float)
    assert loaded["gamma"] > 0.0
