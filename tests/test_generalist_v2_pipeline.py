"""Unit and integration tests for v2 Qwen3.5 full LoRA, cost KL, DAgger mining, and PPO GAE."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn

from generalist.common import (
    D4_ACTION_MAPS,
    FrameStackDataset,
    InMemoryDecisionDataset,
    apply_d4_action,
    apply_d4_costs,
)
from generalist.eval_gameplay import BridgeClient
from generalist.model import (
    LORA_TARGET_PRESETS,
    apply_lora_to_backbone,
    compute_decision_loss,
)
from generalist.train_dagger import (
    _parse_float_schedule,
    _parse_round_difficulties,
    mine_episode_indices,
)
from generalist.train_ppo import compute_gae

ROOT = Path(__file__).resolve().parent.parent


def test_apply_d4_costs_equivariance():
    rng = np.random.default_rng(1907)
    costs = rng.uniform(0.0, 5000.0, size=(9,)).astype(np.float32)
    orig_best = int(np.argmin(costs))
    for sym_id in range(8):
        transformed = apply_d4_costs(costs, sym_id)
        assert transformed.shape == (9,)
        assert np.allclose(sorted(costs.tolist()), sorted(transformed.tolist()))
        assert int(np.argmin(transformed)) == apply_d4_action(orig_best, sym_id)
        for a, new_a in enumerate(D4_ACTION_MAPS[sym_id]):
            assert np.isclose(transformed[new_a], costs[a])


def test_compute_decision_loss_penalizes_lethal_actions():
    criterion = nn.CrossEntropyLoss()
    labels = torch.tensor([1], dtype=torch.long)
    costs = torch.tensor([[50.0, 2.0, 4.0, 4800.0, 4800.0, 4800.0, 4800.0, 4800.0, 4800.0]])

    # Equal CE loss on true class 1, but secondary mass goes either to safe class 2 or lethal class 3.
    logits_safe_tie = torch.tensor([[0.0, 2.0, 1.8, -4.0, -4.0, -4.0, -4.0, -4.0, -4.0]], requires_grad=True)
    logits_lethal_err = torch.tensor([[0.0, 2.0, -4.0, 1.8, -4.0, -4.0, -4.0, -4.0, -4.0]], requires_grad=True)

    ce_only_a = compute_decision_loss(logits_safe_tie, labels, criterion=criterion, teacher_costs=costs, cost_kl_weight=0.0)
    ce_only_b = compute_decision_loss(logits_lethal_err, labels, criterion=criterion, teacher_costs=costs, cost_kl_weight=0.0)
    assert torch.isclose(ce_only_a, ce_only_b)

    loss_safe = compute_decision_loss(
        logits_safe_tie, labels, criterion=criterion, teacher_costs=costs, cost_kl_weight=0.5, cost_temp=5.0
    )
    loss_lethal = compute_decision_loss(
        logits_lethal_err, labels, criterion=criterion, teacher_costs=costs, cost_kl_weight=0.5, cost_temp=5.0
    )
    assert float(loss_lethal.item()) > float(loss_safe.item()) + 0.2
    loss_lethal.backward()
    assert logits_lethal_err.grad is not None and torch.isfinite(logits_lethal_err.grad).all()


def test_full_multimodal_lora_excludes_conv3d_patch_embed():
    class MockHybridVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = nn.Module()
            self.visual.patch_embed = nn.Module()
            self.visual.patch_embed.proj = nn.Conv3d(3, 8, kernel_size=(2, 2, 2))
            self.visual.block = nn.Module()
            self.visual.block.qkv = nn.Linear(8, 24)
            self.visual.block.proj = nn.Linear(8, 8)
            self.visual.block.linear_fc1 = nn.Linear(8, 16)
            self.visual.block.linear_fc2 = nn.Linear(16, 8)
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = nn.Linear(8, 24)
            self.linear_attn.in_proj_z = nn.Linear(8, 8)
            self.linear_attn.out_proj = nn.Linear(8, 8)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(8, 8)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(8, 16)
            self.config = type("Cfg", (), {"tie_word_embeddings": False})()

        def prepare_inputs_for_generation(self, *args, **kwargs):
            return {}

    backbone = MockHybridVLM()
    peft_model = apply_lora_to_backbone(backbone, r=4, lora_alpha=8, lora_preset="full_multimodal")
    adapted = sorted(n for n, _ in peft_model.named_modules() if n.endswith(".lora_A.default"))
    assert len(adapted) == 9
    assert not any("patch_embed" in n for n in adapted)
    assert any("linear_attn.in_proj_qkv" in n for n in adapted)
    assert any("visual.block.proj" in n for n in adapted)
    assert "full_multimodal" in LORA_TARGET_PRESETS


def test_mine_episode_indices_death_window_and_lethal_errors():
    costs = [np.array([1.0] * 9, dtype=np.float32) for _ in range(100)]
    # Mark frame 23 as a lethal mistake (action 2 dies, action 0 survives)
    costs[23][2] = 4500.0
    qwen_actions = [0] * 100
    qwen_actions[23] = 2

    chosen = mine_episode_indices(
        dead=True,
        qwen_actions=qwen_actions,
        teacher_costs=costs,
        sample_stride=10,
        death_window=15,
    )
    assert 0 in chosen and 10 in chosen and 20 in chosen
    assert 23 in chosen
    for i in range(85, 100):
        assert i in chosen
    assert chosen == sorted(set(chosen))


def test_dagger_schedule_parsers():
    assert _parse_float_schedule("0.2,0.1,0.0", 5) == [0.2, 0.1, 0.0, 0.0, 0.0]
    assert _parse_round_difficulties("3,3:2:1", 3) == [[3], [3, 2, 1], [3, 2, 1]]


def test_compute_gae_respects_episode_boundaries():
    rewards = np.array([[1.0], [1.0], [-5.0], [1.0]], dtype=np.float32)
    values = np.array([[0.5], [0.5], [0.5], [0.5]], dtype=np.float32)
    dones = np.array([[0.0], [0.0], [1.0], [0.0]], dtype=np.float32)
    last_values = np.array([0.5], dtype=np.float32)
    adv, ret = compute_gae(rewards, values, dones, last_values, gamma=0.9, gae_lambda=0.0)
    # With lambda=0, adv[t] = r[t] + gamma * next_v * (1 - done[t]) - v[t]
    assert np.isclose(adv[2, 0], -5.0 - 0.5)
    assert np.isclose(ret[2, 0], -5.0)
    assert np.isclose(adv[3, 0], 1.0 + 0.9 * 0.5 - 0.5)


def test_in_memory_dataset_d4_costs():
    frame = np.zeros((3, 128, 128), dtype=np.uint8)
    costs = np.array([10.0, 1.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0], dtype=np.float32)
    ds = InMemoryDecisionDataset([frame], [1], teacher_costs=[costs], input_mode="pixels", augment="d4", seed=42)
    item = ds[0]
    assert item["teacher_costs"].shape == (9,)
    assert int(np.argmin(item["teacher_costs"])) == int(item["label"])


def test_vlm_bridge_and_dataset_costs_integration(tmp_path: Path):
    bridge_bin = ROOT / "target" / "release" / "examples" / "vlm_bridge"
    dataset_bin = ROOT / "target" / "release" / "examples" / "vlm_dataset"
    if not (bridge_bin.exists() and dataset_bin.exists()):
        return

    client = BridgeClient(bridge_bin)
    try:
        r0 = client.send(
            {"cmd": "reset", "seed": 30001, "difficulty": 3, "patterns": True, "powerups": False, "query_exact": True}
        )
        assert r0["ok"] is True
        assert isinstance(r0["teacher_action"], int) and 0 <= r0["teacher_action"] < 9
        assert len(r0["teacher_costs"]) == 9
        assert int(np.argmin(r0["teacher_costs"])) == r0["teacher_action"]
        q = client.send({"cmd": "query_exact"})
        assert q["teacher_action"] == r0["teacher_action"]
    finally:
        client.close()

    out_dir = tmp_path / "d3_mini"
    subprocess.run(
        [
            str(dataset_bin),
            str(out_dir),
            "--seeds",
            "30001",
            "--difficulties",
            "3",
            "--frames-per-game",
            "40",
            "--dense-opening-frames",
            "20",
            "--dense-opening-stride",
            "2",
            "--sample-stride",
            "10",
            "--patterns",
            "--include-costs",
        ],
        check=True,
        capture_output=True,
    )
    ds = FrameStackDataset(out_dir, augment="d4", input_mode="pixels", seed=1907)
    # frames < 20 stride 2 -> 0,2,4,6,8,10,12,14,16,18 (10); frames >= 20 stride 10 -> 20,30 (2) => 12 samples
    assert len(ds) == 12
    assert ds.teacher_costs is not None and ds.teacher_costs.shape == (12, 9)
    item = ds[0]
    assert int(np.argmin(item["teacher_costs"])) == int(item["label"])
