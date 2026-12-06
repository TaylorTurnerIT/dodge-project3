"""Tests for Tier 2 Arm A (GA Utility) and Arm B (DeepSets + SpawnDensityNet) models."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARM_A_JSON = ROOT / "models" / "specialist_tier2_ga_utility.json"
ARM_B_JSON = ROOT / "models" / "specialist_tier2_deepsets.json"
ARM_A_V2_JSON = ROOT / "models" / "specialist_tier2_ga_v2.json"
ARM_B_V2_JSON = ROOT / "models" / "specialist_tier2_deepsets_v2.json"
DODGE_DANGER = ROOT / "target" / "release" / "dodge-danger"

LEGACY_KEYS = (
    "kamikaze_acceleration",
    "kamikaze_rate",
    "blast",
    "rect",
    "bounce_curve",
    "crush",
)

UTILITY_GENE_KEYS = (
    "hit_base",
    "hit_frame_slope",
    "gap_w",
    "gap_eps",
    "gap_power",
    "enemy_gap_scale",
    "rect_gap_scale",
    "blast_gap_scale",
    "wall_w",
    "wall_margin",
    "goal_w",
    "goal_power",
    "min_clear_w",
    "min_clear_scale",
    "spawn_w",
    "kami_w",
    "kami_radius",
    "crowd_w",
    "crowd_radius",
    "neutral_bias",
    "switch_penalty",
)

UTILITY_V2_EXTRA_KEYS = (
    "closing_w",
    "corner_w",
    "corner_margin",
    "centroid_w",
)

DEEPSETS_SCALAR_KEYS = (
    "hit_base",
    "hit_frame_slope",
    "value_w",
    "min_clear_w",
    "min_clear_scale",
    "spawn_w",
    "neutral_bias",
    "switch_penalty",
)


def _layer_params(layers: list[dict]) -> int:
    return sum(len(row) for layer in layers for row in layer["weights"]) + sum(
        len(layer["bias"]) for layer in layers
    )


def _tier1_base_params(spec: dict) -> int:
    return (
        _layer_params(spec["layers"])
        + 1
        + _layer_params(spec["collision"]["layers"])
        + _layer_params(spec["player_net"])
        + _layer_params(spec["kamikaze_rate_net"])
        + _layer_params(spec["rebound_net"])
        + _layer_params(spec["lifecycle_net"])
        + _layer_params(spec["rect_net"])
    )


def _run_smoke(model_path: Path, out_trace: Path) -> None:
    res = subprocess.run(
        [
            str(DODGE_DANGER),
            "--physics-model",
            str(model_path),
            "--policy",
            "hnn",
            "--patterns",
            "--seed",
            "1907",
            "--frames",
            "600",
            "--out",
            str(out_trace),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_trace.exists(), res.stdout
    data = json.loads(out_trace.read_text())
    assert data["result"]["survival_frames"] == 600
    assert data["result"]["dead"] is False


def test_tier2_arm_a_schema_and_param_budget() -> None:
    if not ARM_A_JSON.exists():
        return
    spec = json.loads(ARM_A_JSON.read_text())
    for key in LEGACY_KEYS:
        assert key not in spec, f"unexpected legacy rule key {key!r} in Arm A"
    assert "value_net" not in spec
    assert _tier1_base_params(spec) == 12_498
    util = spec["utility_cost"]
    assert len(UTILITY_GENE_KEYS) == 21
    for key in UTILITY_GENE_KEYS:
        assert key in util and isinstance(util[key], (int, float))


def test_tier2_arm_b_schema_and_param_budget() -> None:
    if not ARM_B_JSON.exists():
        return
    spec = json.loads(ARM_B_JSON.read_text())
    for key in LEGACY_KEYS:
        assert key not in spec, f"unexpected legacy rule key {key!r} in Arm B"
    assert "spawn" not in spec, "legacy spawn table must be removed from Arm B"
    assert "utility_cost" not in spec
    vnet = spec["value_net"]
    total = (
        _tier1_base_params(spec)
        + _layer_params(spec["spawn_net"])
        + _layer_params(vnet["enemy_enc"])
        + _layer_params(vnet["rect_enc"])
        + _layer_params(vnet["head"])
    )
    assert total == 17_196
    assert len(DEEPSETS_SCALAR_KEYS) == 8
    for key in DEEPSETS_SCALAR_KEYS:
        assert key in vnet and isinstance(vnet[key], (int, float))


def test_tier2_arm_a_v2_schema_and_param_budget() -> None:
    if not ARM_A_V2_JSON.exists():
        return
    spec = json.loads(ARM_A_V2_JSON.read_text())
    for key in LEGACY_KEYS:
        assert key not in spec, f"unexpected legacy rule key {key!r} in Arm A v2"
    assert "value_net" not in spec
    assert _tier1_base_params(spec) == 12_498
    util = spec["utility_cost"]
    all_keys = UTILITY_GENE_KEYS + UTILITY_V2_EXTRA_KEYS
    assert len(all_keys) == 25
    for key in all_keys:
        assert key in util and isinstance(util[key], (int, float))


def test_tier2_arm_b_v2_schema_and_param_budget() -> None:
    if not ARM_B_V2_JSON.exists():
        return
    spec = json.loads(ARM_B_V2_JSON.read_text())
    for key in LEGACY_KEYS:
        assert key not in spec, f"unexpected legacy rule key {key!r} in Arm B v2"
    assert "spawn" not in spec, "legacy spawn table must be removed from Arm B v2"
    assert "utility_cost" not in spec
    vnet = spec["value_net"]
    total = (
        _tier1_base_params(spec)
        + _layer_params(spec["spawn_net"])
        + _layer_params(vnet["enemy_enc"])
        + _layer_params(vnet["rect_enc"])
        + _layer_params(vnet["head"])
    )
    assert total == 14_352
    assert vnet["tap_frames"] == [12, 24, 36]
    assert len(vnet["tap_weights"]) == 3
    assert abs(float(vnet["entity_radius"]) - 64.0) < 1e-9
    assert len(DEEPSETS_SCALAR_KEYS) == 8
    for key in DEEPSETS_SCALAR_KEYS:
        assert key in vnet and isinstance(vnet[key], (int, float))


def test_tier2_headless_smoke(tmp_path: Path) -> None:
    if not DODGE_DANGER.exists():
        return
    if ARM_A_JSON.exists():
        _run_smoke(ARM_A_JSON, tmp_path / "arm_a_smoke.json")
    if ARM_B_JSON.exists():
        _run_smoke(ARM_B_JSON, tmp_path / "arm_b_smoke.json")
    if ARM_A_V2_JSON.exists():
        _run_smoke(ARM_A_V2_JSON, tmp_path / "arm_a_v2_smoke.json")
    if ARM_B_V2_JSON.exists():
        _run_smoke(ARM_B_V2_JSON, tmp_path / "arm_b_v2_smoke.json")
