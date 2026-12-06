"""Tests for Tier 1 learned neural modules and schema purity."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIER1_JSON = ROOT / "models" / "specialist_tier1_events.json"
DODGE_DANGER = ROOT / "target" / "release" / "dodge-danger"

LEGACY_KEYS = (
    "kamikaze_acceleration",
    "kamikaze_rate",
    "blast",
    "rect",
    "bounce_curve",
    "crush",
)


def _layer_params(layers: list[dict]) -> int:
    return sum(len(row) for layer in layers for row in layer["weights"]) + sum(
        len(layer["bias"]) for layer in layers
    )


def test_tier1_schema_and_param_budget() -> None:
    if not TIER1_JSON.exists():
        return
    spec = json.loads(TIER1_JSON.read_text())
    for key in LEGACY_KEYS:
        assert key not in spec, f"unexpected legacy rule key {key!r} in Tier 1 spec"

    for key in (
        "layers",
        "gamma",
        "collision",
        "spawn",
        "player_net",
        "kamikaze_rate_net",
        "rebound_net",
        "lifecycle_net",
        "rect_net",
    ):
        assert key in spec, f"missing Tier 1 key {key!r}"

    total = (
        _layer_params(spec["layers"])
        + 1
        + _layer_params(spec["collision"]["layers"])
        + _layer_params(spec["player_net"])
        + _layer_params(spec["kamikaze_rate_net"])
        + _layer_params(spec["rebound_net"])
        + _layer_params(spec["lifecycle_net"])
        + _layer_params(spec["rect_net"])
    )
    assert total == 12_498
    assert len(spec["player_net"][0]["weights"][0]) == 3
    assert len(spec["player_net"][-1]["bias"]) == 2
    assert len(spec["rebound_net"][-1]["bias"]) == 3
    assert len(spec["rect_net"][0]["weights"][0]) == 14
    assert len(spec["rect_net"][-1]["bias"]) == 7
    for key in ("player_net", "rebound_net", "rect_net"):
        layers = spec[key]
        assert len(layers) >= 2
        for hidden in layers[:-1]:
            assert hidden.get("activation") == "relu", f"expected relu in {key} hidden layer"
        assert "activation" not in layers[-1], f"expected linear output in {key}"


def test_tier1_headless_smoke(tmp_path: Path) -> None:
    if not TIER1_JSON.exists() or not DODGE_DANGER.exists():
        return
    out_trace = tmp_path / "tier1_smoke.json"
    res = subprocess.run(
        [
            str(DODGE_DANGER),
            "--physics-model",
            str(TIER1_JSON),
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
