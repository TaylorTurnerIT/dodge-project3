#!/usr/bin/env python3
"""Generate the Torch Canvas style architecture diagram for Specialist HNN v2.

Output: docs/figures/arch_specialist_hnn_v2.{svg,png}

The diagram shows the Tier 1.1 learned 36-frame world model and the two Tier 2 v2
heads (Arm B v2, fully neural, and the Arm A v2 swap-in utility head). Layer
shapes, parameter counts, scalar constants and benchmark numbers are read from the
model and evidence JSON files and asserted before anything is drawn. The palette,
SVG builder and rasterizer come from `render_torch_canvas_arch.py` (v1), whose
outputs this script does not touch.
"""

from __future__ import annotations

import json
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path

from render_torch_canvas_arch import (
    BORDER_LINE,
    HEADER_BG,
    INK,
    MUTED,
    PALETTE,
    STREAM,
    SvgBuilder,
    approx_text_width,
    mid,
    render_png_with_librsvg,
)

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
EVIDENCE = ROOT / "docs" / "evidence"
FIG_DIR = ROOT / "docs" / "figures"
RUST_PLANNER = ROOT / "crates" / "dodge-danger" / "src" / "hnnplan.rs"

W = 1360
H = 3724
PNG_WIDTH = 2040

# Page bands (top y of each section).
HEADER_H = 110.0
TIER3_Y, TIER3_H = 126.0, 206.0
PRE_Y, PRE_H = 372.0, 214.0
LOOP_Y, LOOP_END = 628.0, 2310.0
GATE_Y, GATE_H = 674.0, 114.0
PLAYER_Y, PLAYER_H = 818.0, 158.0
HAM_Y, HAM_H = 1010.0, 404.0
INTEG_Y, INTEG_H = 1446.0, 272.0
EVENT_Y, EVENT_H = 1750.0, 402.0
STREAM_Y, STREAM_H = 2184.0, 114.0
TIER2_Y, TIER2_H = 2358.0, 884.0
ACT_Y, ACT_H = 3290.0, 92.0
BENCH_Y, BENCH_H = 3400.0, 238.0
LEGEND_Y, LEGEND_H = 3654.0, 54.0

# Column geometry inside the rollout loop.
INNER_X, INNER_R = 64.0, 1284.0
MAIN_R = 972.0
MAIN_W = MAIN_R - INNER_X
SIDE_X = 1004.0
SIDE_W = INNER_R - SIDE_X

# Tier 2 branch geometry.
ARM_B_X, ARM_B_W = 24.0, 860.0
ARM_A_X, ARM_A_W = 900.0, 436.0

TIER1_CORE_KEYS = (
    "layers",
    "gamma",
    "collision",
    "player_net",
    "kamikaze_rate_net",
    "rebound_net",
    "lifecycle_net",
    "rect_net",
)
LEGACY_LAW_KEYS = ("kamikaze_acceleration", "kamikaze_rate", "blast", "rect", "crush", "bounce_curve")
BASE_GENES = (
    "hit_base", "hit_frame_slope", "gap_w", "gap_eps", "gap_power", "enemy_gap_scale",
    "rect_gap_scale", "blast_gap_scale", "wall_w", "wall_margin", "goal_w", "goal_power",
    "min_clear_w", "min_clear_scale", "spawn_w", "kami_w", "kami_radius", "crowd_w",
    "crowd_radius", "neutral_bias", "switch_penalty",
)
V2_GENES = ("closing_w", "corner_w", "corner_margin", "centroid_w")
VALUE_SCALARS = (
    "hit_base", "hit_frame_slope", "value_w", "min_clear_w", "min_clear_scale",
    "spawn_w", "neutral_bias", "switch_penalty",
)
# Planner constants that are drawn but live in Rust, not in the model JSON.
RUST_SNIPPETS = (
    "const TABLE_RANGE: f64 = 132.0;",
    "const TABLE_STEP: f64 = 0.5;",
    "const TABLE_KINDS: usize = 2;",
    "const ADULT_SIZE: f64 = 3.0;",
    'std::env::var("HNN_COLLISION_THRESHOLD")',
    ".unwrap_or(0.3)",
    "body.x <= 4.0 || body.x + body.size >= 124.0",
    "mlp_forward_vec::<1>(spawn_net, &input)[0].clamp(0.0, 0.25)",
    "e_sum[i] += enc[i] / 8.0;",
    "r_sum[i] += enc[i] / 8.0;",
    "(3..=6).contains(&size_int)",
    "let mut cache = [[0.0_f64; 6]; 16];",
    "(rect_count as f64 / 16.0).min(1.5)",
    "if dist < 36.0 {",
    "(-dx.hypot(dy) / 28.0).exp()",
)


@dataclass(frozen=True)
class Net:
    widths: tuple[int, ...]
    layer_params: tuple[int, ...]
    hidden: str

    @property
    def params(self) -> int:
        return sum(self.layer_params)

    def linear(self, index: int) -> str:
        return f"Linear({self.widths[index]} → {self.widths[index + 1]}) · {self.layer_params[index]:,}"


@dataclass(frozen=True)
class Bench:
    val40: dict
    test6: dict
    test100: dict
    by_difficulty: tuple[float, float, float]


@dataclass(frozen=True)
class Summary:
    nets: dict[str, Net]
    gamma: float
    collision_near: float
    spawn_zones: int
    spawn_radius: float
    genes: dict[str, float]
    value: dict
    tier1_params: int
    arm_b_params: int
    value_params: int
    spawn_auroc: float
    bench: dict[str, Bench]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_net(layers: list[dict], widths: tuple[int, ...], hidden: str, params: int) -> Net:
    """Verify layer shapes, hidden activations and parameter count of one MLP."""
    seen = [len(layers[0]["weights"][0])]
    counts = []
    for layer in layers:
        out_dim, in_dim = len(layer["weights"]), len(layer["weights"][0])
        assert in_dim == seen[-1] and out_dim == len(layer["bias"]), "inconsistent layer shapes"
        assert all(len(row) == in_dim for row in layer["weights"]), "ragged weight matrix"
        seen.append(out_dim)
        counts.append(out_dim * in_dim + out_dim)
    assert tuple(seen) == widths, f"expected widths {widths}, got {tuple(seen)}"
    # The last layer is linear in the planner, so only hidden activations matter.
    acts = {layer.get("activation", "tanh") for layer in layers[:-1]}
    assert acts == {hidden}, f"expected {hidden} hidden activations for {widths}, got {acts}"
    assert sum(counts) == params, f"expected {params} params for {widths}, got {sum(counts)}"
    return Net(widths, tuple(counts), hidden)


def read_bench(stem: str, model_file: str) -> Bench:
    runs = []
    for suffix, split, frames in (("val_40k", "val", 40_000), ("test_gameplay", "test", 6_000), ("test_100k", "test", 100_000)):
        raw = read_json(EVIDENCE / f"specialist_{stem}_{suffix}.json")
        assert raw["physics_model"] == f"models/{model_file}", f"{stem}_{suffix}: wrong model {raw['physics_model']}"
        assert raw["split"] == split and raw["max_frames"] == frames, f"{stem}_{suffix}: wrong split or cap"
        assert raw["patterns"] and not raw["powerups"], f"{stem}_{suffix}: wrong game options"
        assert raw["overall"]["games"] == 48, f"{stem}_{suffix}: expected 48 games"
        runs.append(raw)
    per = runs[2]["per_difficulty"]
    return Bench(
        runs[0]["overall"],
        runs[1]["overall"],
        runs[2]["overall"],
        (per["1"]["mean_frames"], per["2"]["mean_frames"], per["3"]["mean_frames"]),
    )


def load_verified_summary() -> Summary:
    """Load the three v2-era model files and fail if the diagram would be wrong."""
    tier1 = read_json(MODELS / "specialist_tier1_events.json")
    arm_a = read_json(MODELS / "specialist_tier2_ga_v2.json")
    arm_b = read_json(MODELS / "specialist_tier2_deepsets_v2.json")

    for name, raw in (("Tier 1.1", tier1), ("Arm A v2", arm_a), ("Arm B v2", arm_b)):
        present = [key for key in LEGACY_LAW_KEYS if key in raw]
        assert not present, f"{name} still carries legacy laws: {present}"
        for key in TIER1_CORE_KEYS:
            assert raw[key] == tier1[key], f"{name}: core module {key!r} differs from Tier 1.1"

    nets = {
        "player": read_net(tier1["player_net"], (3, 6, 2), "relu", 38),
        "potential": read_net(tier1["layers"], (7, 64, 64, 1), "tanh", 4737),
        "kamikaze": read_net(tier1["kamikaze_rate_net"], (5, 16, 16, 1), "tanh", 385),
        "pair": read_net(tier1["collision"]["layers"], (10, 32, 32, 1), "tanh", 1441),
        "rebound": read_net(tier1["rebound_net"], (18, 48, 48, 3), "relu", 3411),
        "lifecycle": read_net(tier1["lifecycle_net"], (8, 24, 16, 6), "tanh", 718),
        "rect": read_net(tier1["rect_net"], (14, 32, 32, 7), "relu", 1767),
    }
    gamma = float(tier1["gamma"])
    assert f"{1.0 - gamma:.5f}" == "0.98983", f"unexpected 1 - gamma: {1.0 - gamma}"
    tier1_params = sum(net.params for net in nets.values()) + 1  # +1 scalar gamma
    assert tier1_params == 12_498, f"expected 12,498 Tier 1.1 params, got {tier1_params}"

    near = float(tier1["collision"]["near"])
    assert near == 14.0, f"unexpected pair-collision gate: {near}"
    assert "spawn_net" not in tier1 and "value_net" not in tier1 and "utility_cost" not in tier1

    # Arm A v2: same core, empirical spawn table, 25 utility genes.
    assert arm_a["spawn"] == tier1["spawn"], "Arm A v2 spawn table differs from Tier 1.1"
    assert "spawn_net" not in arm_a and "value_net" not in arm_a
    genes = arm_a["utility_cost"]
    assert len(BASE_GENES) == 21 and len(V2_GENES) == 4
    assert set(genes) == set(BASE_GENES) | set(V2_GENES), "unexpected Arm A v2 gene set"
    assert len(genes) == 25, f"expected 25 genes, got {len(genes)}"
    assert genes["crowd_w"] == 0.0 and genes["corner_w"] == 0.0, "a gene drawn as inactive became active"

    # Arm B v2: same core, neural spawn head and value head, no spawn table.
    assert "spawn" not in arm_b, 'Arm B v2 must not carry the legacy "spawn" table'
    assert "utility_cost" not in arm_b
    value = arm_b["value_net"]
    nets["spawn"] = read_net(arm_b["spawn_net"], (4, 16, 1), "relu", 97)
    nets["enemy_enc"] = read_net(value["enemy_enc"], (10, 16, 12), "relu", 380)
    nets["rect_enc"] = read_net(value["rect_enc"], (9, 12, 8), "relu", 224)
    nets["head"] = read_net(value["head"], (46, 24, 1), "relu", 1153)
    assert nets["head"].widths[0] == 6 + 2 * 12 + 2 * 8, "head input does not match pooled set features"
    value_params = nets["enemy_enc"].params + nets["rect_enc"].params + nets["head"].params
    assert value_params == 1757, f"expected 1,757 DeepSets params, got {value_params}"
    arm_b_params = tier1_params + nets["spawn"].params + value_params
    assert arm_b_params == 14_352, f"expected 14,352 Arm B v2 params, got {arm_b_params}"
    assert value["tap_frames"] == [12, 24, 36], f"unexpected taps: {value['tap_frames']}"
    assert value["entity_radius"] == 64.0, f"unexpected entity radius: {value['entity_radius']}"
    assert [f"{w:.3f}" for w in value["tap_weights"]] == ["0.275", "0.378", "0.933"]
    scalar_keys = set(value) - {"enemy_enc", "rect_enc", "head", "tap_frames", "tap_weights", "entity_radius"}
    assert scalar_keys == set(VALUE_SCALARS), f"unexpected Arm B v2 scalars: {scalar_keys}"

    training = read_json(EVIDENCE / "tier2_deepsets_v2_training_summary.json")
    auroc = float(training["spawn_net_provenance"]["val_auroc"])
    assert f"{auroc:.4f}" == "0.9933", f"unexpected spawn AUROC: {auroc}"
    assert training["architecture"]["total_neural_params"] == arm_b_params

    rust = RUST_PLANNER.read_text(encoding="utf-8")
    missing = [snippet for snippet in RUST_SNIPPETS if snippet not in rust]
    assert not missing, f"planner constants changed; update the diagram: {missing}"

    return Summary(
        nets=nets,
        gamma=gamma,
        collision_near=near,
        spawn_zones=len(tier1["spawn"]["points"]),
        spawn_radius=float(tier1["spawn"]["radius"]),
        genes=genes,
        value=value,
        tier1_params=tier1_params,
        arm_b_params=arm_b_params,
        value_params=value_params,
        spawn_auroc=auroc,
        bench={
            "tier1": read_bench("tier1", "specialist_tier1_events.json"),
            "arm_a": read_bench("tier2_ga_v2", "specialist_tier2_ga_v2.json"),
            "arm_b": read_bench("tier2_deepsets_v2", "specialist_tier2_deepsets_v2.json"),
        },
    )


# ---------------------------------------------------------------------------
# Local drawing helpers
# ---------------------------------------------------------------------------


def frame_box(
    svg: SvgBuilder, x: float, y: float, w: float, h: float, stroke: str, fill: str, dashed: bool, width: float = 1.6
) -> None:
    dash = ' stroke-dasharray="9 6"' if dashed else ""
    svg.add(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="12" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"{dash} />'
    )


def text_lines(
    svg: SvgBuilder, x: float, y: float, w: float, lines: list[str], kind: str, size: float = 11.3, gap: float = 17.0
) -> None:
    for index, line in enumerate(lines):
        if line:
            svg.label(x, y + index * gap, line, w, size=size, fill=PALETTE[kind][2])


def layer_row(
    svg: SvgBuilder, x: float, y: float, items: list[tuple[str, str, float]], h: float = 32.0, gap: float = 18.0
) -> float:
    """Left-to-right chain of boxes `(text, kind, width)`; an activation hugs its layer."""
    cursor = x
    for index, (text, kind, width) in enumerate(items):
        if index:
            if kind == "act":
                cursor += 5.0
            else:
                svg.arrow([(cursor, y + h / 2), (cursor + gap, y + h / 2)])
                cursor += gap
        svg.layer(cursor, y, width, h, kind, text, size=11.2)
        cursor += width
    return cursor


def layer_stack(
    svg: SvgBuilder,
    x: float,
    y: float,
    w: float,
    net: Net,
    shapes: list[str],
    act_w: float = 70.0,
    last_act: str | None = None,
    h: float = 26.0,
    gap: float = 17.0,
) -> float:
    """Top-to-bottom MLP: linear box, activation box, tensor shape on each arrow."""
    lin_w = w - act_w - 5.0
    count = len(net.layer_params)
    for index in range(count):
        last = index == count - 1
        act = last_act if last else ("Tanh" if net.hidden == "tanh" else "ReLU")
        svg.layer(x, y, lin_w, h, "lin", net.linear(index), size=11.0)
        if act:
            svg.layer(x + lin_w + 5.0, y, act_w, h, "act", act, size=11.0)
        y += h
        if not last:
            svg.down(x + lin_w / 2, y, y + gap, shapes[index], note_w=lin_w / 2 - 12)
            y += gap
    return y


def thousands(value: float, digits: int = 0) -> str:
    return f"{value:,.{digits}f}"


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def draw_header(svg: SvgBuilder, s: Summary) -> None:
    svg.add(f'<rect x="0" y="0" width="{W}" height="{HEADER_H}" fill="{HEADER_BG}" />')
    svg.add(f'<line x1="0" y1="{HEADER_H}" x2="{W}" y2="{HEADER_H}" stroke="{BORDER_LINE}" stroke-width="1.4" />')
    svg.label(32, 48, "SpecialistHNNPlanner v2", 520, size=28, mono=False, weight=700)
    svg.label(
        32, 86,
        "Tier 1.1 learned 36-frame world model  +  Tier 2 v2 learned cost and spawn heads  "
        "(no engine cloning, no legacy physics or event laws)",
        W - 64, size=14.5, mono=False, fill=MUTED, weight=400,
    )
    chips = [
        (f"{s.tier1_params:,}p world model", "lin"),
        (f"{s.arm_b_params:,}p Arm B v2", "proj"),
        ("Horizon T = 36", "blk"),
        ("No PicoRng access", "conv"),
    ]
    widths = [approx_text_width(label, 12) + 24.0 for label, _ in chips]
    cursor = W - 32.0 - sum(widths) - 10.0 * (len(chips) - 1)
    for (label, kind), width in zip(chips, widths):
        svg.chip(cursor, 23, label, kind=kind, height=30, pad_x=12, font_size=12)
        cursor += width + 10.0


INPUT_CARDS = (
    (36.0, 214.0, "norm", "Player (t = 0)", [
        "p_{0} = (px, py)     [2]",
        "v_{0} = (pvx, pvy)   [2]",
        "size               [1]",
    ], "p_{0}, v_{0}, size"),
    (262.0, 206.0, "panel_blk", "Candidate Actions", [
        "Action::ALL     [9, 2]",
        "Neutral + 8 dirs",
        "a ∈ {−1, 0, 1}²",
        "prev_action     [1]",
    ], "a [9, 2], prev"),
    (480.0, 336.0, "norm", "Enemies (t = 0)", [
        "read_exact_bodies              [N]",
        "q, v, size, rate, moves",
        "kind ∈ {0 normal, 1 kamikaze}",
        "blast, growing, dying, inside",
        "pickups filtered out",
    ], "enemies_{0} [N]"),
    (828.0, 206.0, "norm", "Clock + Difficulty", [
        "speed · freeze_rate",
        "  → global_rate  [1]",
        "speed            [1]",
        "difficulty ∈ {1,2,3}",
    ], "speed, difficulty"),
    (1046.0, 278.0, "norm", "Active Rects (t = 0)", [
        "rect_snapshot        [R, 6]",
        "x, y, w, h, progress, moving",
        "+ 1-frame history →",
        "vx, vy, vw, vh, trend,",
        "lethal_age, oscillation",
    ], "rects_{0} [R]"),
)


def draw_inputs(svg: SvgBuilder) -> None:
    stroke = PALETTE["norm"][1]
    frame_box(svg, 24, TIER3_Y, W - 48, TIER3_H, stroke, "#f6f8fe", dashed=True)
    svg.label(40, TIER3_Y + 24, "INPUTS  ·  Tier 3 boundary: privileged exact state", 480, size=13, mono=False, fill=PALETTE["norm"][2], weight=700)
    svg.label(
        W - 40, TIER3_Y + 24,
        "not learned  ·  perception stays outside Tier 1 / Tier 2  ·  zero PicoRng access",
        700, size=12, mono=False, fill=PALETTE["norm"][2], anchor="end", weight=500,
    )
    top = TIER3_Y + 38
    height = TIER3_H - 50
    for x, w, kind, title, outs, edge in INPUT_CARDS:
        svg.card(x, top, w, height, kind=kind)
        svg.title_row(x, top, w, kind, title, size=13.5)
        svg.io_band(x + 8, top + 31, w - 16, "OUT:", outs, kind, stacked=True, size=11.0)
        cx = x + w / 2
        svg.arrow([(cx, top + height), (cx, PRE_Y)], stream=True)
        svg.shape_pill(cx, mid(TIER3_Y + TIER3_H, PRE_Y), edge, accent=STREAM)


def draw_pre_rollout(svg: SvgBuilder, s: Summary) -> None:
    svg.card(24, PRE_Y, W - 48, PRE_H, kind="panel_blk", stroke_width=1.6)
    svg.label(40, PRE_Y + 23, "Pre-Rollout Shared Stage  ·  once per decision, before the 9 action rollouts", 700, size=14.5, mono=False, fill="#3b3275", weight=700)

    top = PRE_Y + 36
    box_h = PRE_H - 46
    svg.card(36, top, 500, box_h, kind="conv")
    svg.title_row(36, top, 500, "conv", "Inference Reuse", ("no extra params", "conv"), size=13.5)
    text_lines(svg, 50, top + 49, 476, [
        "flattened weights, zero-allocation MLP forward",
        "LifecycleNet cache: 16 adult-enemy idle rows",
        "  growing {0,1} × kind {0,1} × size {3,4,5,6}",
        "PotentialNet force table: 529 × 529 × 2 kinds",
        "  0.5 px grid, bilinear lookup in the rollout",
        "bodies read once, then copied for each action",
        "p, v, actions, speed, difficulty pass through",
    ], "conv", gap=16.5)

    rect = s.nets["rect"]
    x, w = 552.0, 772.0
    svg.card(x, top, w, box_h, kind="panel_lin")
    svg.title_row(x, top, w, "panel_lin", "RectDynamicsNet  ·  preroll t = 1..36", (f"{rect.params:,} params · part of Tier 1.1", "lin"), size=13.5)
    svg.io_band(x + 8, top + 31, w - 16, "IN:", [
        "x, y, w, h /128 · vx, vy, vw, vh /4 · progress/2 · trend · moving",
        "lethal_age/512 · oscillating x, y                           [R, 14]",
    ], "panel_lin")
    layer_row(svg, x + 62, top + 82, [
        (rect.linear(0), "lin", 178), ("ReLU", "act", 46),
        (rect.linear(1), "lin", 188), ("ReLU", "act", 46),
        (rect.linear(2), "lin", 178),
    ], h=28, gap=18)
    svg.io_band(x + 8, top + box_h - 52, w - 16, "OUT:", [
        "Δvx, Δvy, Δvw, Δvh, Δprogress, lethal logit, accel gate    [R, 7]",
        "→ rects_{0..36} [37, R]: one table, shared read-only by all 9 actions",
    ], "panel_lin")


def draw_loop_shell(svg: SvgBuilder) -> None:
    h = LOOP_END - LOOP_Y
    svg.card(30, LOOP_Y + 6, W - 48, h, kind="blk", rx=12, stroke_width=1.0, shadow=False)
    svg.card(24, LOOP_Y, W - 48, h, kind="blk", rx=12, stroke_width=1.6)
    svg.add(f'<line x1="24" y1="{LOOP_Y + 39}" x2="{W - 24}" y2="{LOOP_Y + 39}" stroke="#d5cef2" stroke-width="1.2" />')
    svg.chip(40, LOOP_Y + 8, "×36", kind="blk", mono=True, height=24, pad_x=10, font_size=12, solid=True)
    svg.label(100, LOOP_Y + 26, "Tier 1.1 World Model Rollout  (t = 1..36)  ·  9 independent actions", 600, size=15, mono=False, fill="#3b3275", weight=700)
    svg.label(W - 40, LOOP_Y + 25, "learned dynamics and events  ·  fixed integrator, gates and AABB tests", 520, size=12, mono=False, fill="#564ba3", anchor="end", weight=500)
    for cx, label in (
        (143.0, "p_{0}, v_{0}, size"),
        (365.0, "a [9, 2]"),
        (648.0, "enemies_{0} [N]"),
        (931.0, "global_rate, speed, d"),
        (1144.0, "rects_{0..36} [37, R]"),
    ):
        svg.arrow([(cx, PRE_Y + PRE_H), (cx, LOOP_Y)], stream=True)
        svg.shape_pill(cx, mid(PRE_Y + PRE_H, LOOP_Y) - 1, label, accent=STREAM)


def draw_gate_and_player(svg: SvgBuilder, s: Summary) -> None:
    svg.io_box(
        INNER_X, GATE_Y, INNER_R - INNER_X, GATE_H, "proj",
        "Gate · Pre-Move Hit Check  (fixed AABB test)",
        ins=["p_{t} [2],  size [1],  enemies_{t} incl. blasts [N],  lethal rects_{t} [R] from the preroll table"],
        body=["on hit:  min_clear ← 0,  record t_{hit},  stop this rollout  → the Tier 2 head charges the hit penalty"],
        outs=["hit ∈ {bool}"],
        badge=("checked before any motion", "proj"),
    )
    svg.arrow([(518, GATE_Y + GATE_H), (518, PLAYER_Y)], label="hit = false")

    player = s.nets["player"]
    svg.card(INNER_X, PLAYER_Y, MAIN_W, PLAYER_H, kind="panel_lin")
    svg.title_row(INNER_X, PLAYER_Y, MAIN_W, "panel_lin", "PlayerDynamicsNet  ·  axis-shared", (f"{player.params} params · ReLU", "lin"))
    svg.io_band(INNER_X + 8, PLAYER_Y + 31, MAIN_W - 16, "IN:", [
        "per axis, shared weights:  (p_{t} − 64)/64,  v_{t}/3,  a_{axis}        [3] × 2 axes",
    ], "panel_lin")
    end = layer_row(svg, INNER_X + 14, PLAYER_Y + 68, [
        (player.linear(0), "lin", 160), ("ReLU", "act", 46), (player.linear(1), "lin", 160),
    ], h=36, gap=18)
    text_lines(svg, end + 26, PLAYER_Y + 82, MAIN_R - end - 38, [
        "learns drag, thrust and the [2, 125] wall clamp",
        "the rollout applies no hand-written clamp",
    ], "lin")
    svg.io_band(INNER_X + 8, PLAYER_Y + PLAYER_H - 34, MAIN_W - 16, "OUT:", [
        "(Δp, Δv) per axis  →  p_{t+1} [2],  v_{t+1} [2]",
    ], "panel_lin")


def draw_hamiltonian(svg: SvgBuilder, s: Summary) -> None:
    pot, kami = s.nets["potential"], s.nets["kamikaze"]
    total = pot.params + 1 + kami.params
    svg.arrow([(518, PLAYER_Y + PLAYER_H), (518, HAM_Y)], label="p_{t+1} [2]   (+ carried enemies_{t} [N])")
    svg.card(INNER_X, HAM_Y, MAIN_W, HAM_H, kind="panel_lin")
    svg.title_row(INNER_X, HAM_Y, MAIN_W, "panel_lin", "Port-Hamiltonian Enemy Dynamics", (f"{total:,} trainable params", "lin"))

    top = HAM_Y + 32
    box_h = HAM_H - 40
    # Potential network.
    x, w = INNER_X + 10, 360.0
    svg.card(x, top, w, box_h, kind="panel_lin")
    svg.title_row(x, top, w, "panel_lin", "PotentialNet  U(q)", (f"{pot.params:,} params", "lin"), size=13)
    ix, iw = x + 12, w - 24
    svg.io_band(x + 8, top + 31, w - 16, "IN:", [
        "Δq = (q_{e} − p_{t+1}) / 64   [N, 2]",
        "one_hot(kind)             [N, 5]",
    ], "panel_lin")
    y = top + 73
    svg.down(x + w / 2, y, y + 13)
    svg.layer(ix, y + 13, iw, 24, "func", "concat → [N, 7]", size=11.0)
    y += 37
    svg.down(x + w / 2 - 40, y, y + 13)
    y = layer_stack(svg, ix, y + 13, iw, pot, ["[N, 64]", "[N, 64]"], act_w=72)
    svg.down(ix + (iw - 77) / 2, y, y + 18, "energy U [N, 1]", note_w=150)
    y += 18
    svg.card(ix, y, iw, 56, kind="act", rx=7, stroke_width=1.3, shadow=False)
    svg.label(x + w / 2, y + 17, "f = −∇_{q} U(q)", iw - 10, size=12, fill=PALETTE["act"][2], anchor="middle", weight=700)
    svg.label(x + w / 2, y + 33, "training: autograd force", iw - 10, size=10.8, fill=PALETTE["act"][2], anchor="middle")
    svg.label(x + w / 2, y + 48, "rollout: precomputed ∇U table", iw - 10, size=10.8, fill=PALETTE["act"][2], anchor="middle")
    svg.io_band(x + 8, top + box_h - 34, w - 16, "OUT:", ["force f = (fx, fy)       [N, 2]"], "panel_lin")

    # Learned dissipation.
    dx, dw = x + w + 10, 192.0
    svg.io_box(
        dx, top, dw, box_h, "panel_act", "Dissipation",
        ins=["γ  (learned)  [1]"],
        body=[
            "one scalar",
            "",
            f"γ = {s.gamma:.5f}",
            f"1 − γ = {1 - s.gamma:.5f}",
            "",
            "velocity kept",
            "per frame, for",
            "enemies and",
            "blasts",
        ],
        outs=["γ  [1]"],
        badge=("1 param", "act"),
    )

    # Kamikaze rate network.
    kx = dx + dw + 10
    kw = MAIN_R - 10 - kx
    svg.card(kx, top, kw, box_h, kind="panel_lin")
    svg.title_row(kx, top, kw, "panel_lin", "KamikazeRateNet", (f"{kami.params} params", "lin"), size=13)
    svg.io_band(kx + 8, top + 31, kw - 16, "IN:", [
        "kind = 1 only          [K, 5]",
        "|dx|/64, |dy|/64, dist/64,",
        "rate/global_rate, 1",
    ], "panel_lin", stacked=False)
    y = top + 31 + 58
    svg.down(kx + 12 + (kw - 24 - 77) / 2, y, y + 14)
    y = layer_stack(svg, kx + 12, y + 14, kw - 24, kami, ["[K, 16]", "[K, 16]"], act_w=72)
    svg.down(kx + 12 + (kw - 24 - 77) / 2, y, y + 18, "Δ_{rel} [K, 1]", note_w=130)
    y += 18
    svg.card(kx + 12, y, kw - 24, 62, kind="func", rx=7, stroke_width=1.3, shadow=False)
    for index, line in enumerate((
        "rate += global_rate · Δ_{rel}",
        "slowdown and recovery",
        "force still comes from U",
    )):
        svg.label(kx + kw / 2, y + 18 + 17 * index, line, kw - 34, size=10.9, fill=PALETTE["func"][2], anchor="middle")
    svg.io_band(kx + 8, top + box_h - 34, kw - 16, "OUT:", ["rate            [N]"], "panel_lin")


def draw_integrator(svg: SvgBuilder, s: Summary) -> None:
    rebound = s.nets["rebound"]
    for cx, label in ((254.0, "f [N, 2]"), (540.0, "γ [1]"), (812.0, "rate [N]")):
        svg.arrow([(cx, HAM_Y + HAM_H), (cx, INTEG_Y)], label=label)
    svg.card(INNER_X, INTEG_Y, MAIN_W, INTEG_H, kind="panel_lin")
    svg.title_row(INNER_X, INTEG_Y, MAIN_W, "panel_lin", "Semi-Implicit Update  +  ReboundNet", (f"{rebound.params:,} params · ReLU · gated", "lin"))
    svg.io_band(INNER_X + 8, INTEG_Y + 31, MAIN_W - 16, "IN:", [
        "q_{t}, v_{t} [N, 4],  f [N, 2],  γ,  rate [N],  lethal rects_{t} [R],  speed,  difficulty",
    ], "panel_lin")

    top = INTEG_Y + 66
    box_h = INTEG_H - 110
    svg.card(INNER_X + 10, top, 400, box_h, kind="func", rx=8, stroke_width=1.2, shadow=False)
    text_lines(svg, INNER_X + 22, top + 21, 380, [
        "v′ = v_{t} + f − γ·v_{t}        (blasts: no f)",
        "",
        "call ReboundNet only when gated:",
        " · each lethal rect the next step overlaps",
        " · arena wall: inside body within 4 px",
        "if gate logit > 0:  v′ += (Δvx, Δvy)",
        "",
        "q_{t+1} = q_{t} + rate·v′",
    ], "func", gap=18.5)

    rx = INNER_X + 424
    rw = MAIN_R - 10 - rx
    svg.card(rx, top, rw, box_h, kind="panel_lin", rx=8, stroke_width=1.2, shadow=False)
    text_lines(svg, rx + 12, top + 18, rw - 20, [
        "v, inside, 4 wall distances, rect flag,",
        "4 side offsets, moving, progress,",
        "speed, difficulty one-hot   [18] → Δvx, Δvy, gate",
    ], "lin", size=11.0, gap=15)
    y = top + 56
    layer_stack(svg, rx + 12, y, rw - 24, rebound, ["[48]", "[48]"], act_w=68, last_act="gate>0", h=24, gap=11)

    svg.io_band(INNER_X + 8, INTEG_Y + INTEG_H - 34, MAIN_W - 16, "OUT:", [
        "enemies q_{t+1}, v_{t+1}  [N, 4]     (post-move, pre-event)",
    ], "panel_lin")


def draw_event_layer(svg: SvgBuilder, s: Summary) -> None:
    pair, life = s.nets["pair"], s.nets["lifecycle"]
    svg.arrow([(518, INTEG_Y + INTEG_H), (518, EVENT_Y)], label="moved enemies [N, 4]")
    svg.card(INNER_X, EVENT_Y, MAIN_W, EVENT_H, kind="panel_lin")
    svg.title_row(INNER_X, EVENT_Y, MAIN_W, "panel_lin", "Learned Event Layer", ("PairCollisionNet → LifecycleNet", "lin"))
    top = EVENT_Y + 32
    box_h = EVENT_H - 40

    x, w = INNER_X + 10, 408.0
    svg.card(x, top, w, box_h, kind="panel_lin")
    svg.title_row(x, top, w, "panel_lin", "PairCollisionNet", (f"{pair.params:,} params", "lin"), size=13)
    svg.io_band(x + 8, top + 31, w - 16, "IN:", [
        f"pairs with corner distance ≤ {s.collision_near:.0f} px",
        "both moving, live, x ∈ [1, 128]",
        "box overlap now and +1 frame (6),",
        "sizes/4 (2), kinds (2)       [P, 10]",
    ], "panel_lin")
    y = top + 31 + 74
    svg.down(x + 12 + (w - 24 - 89) / 2, y, y + 18)
    y = layer_stack(svg, x + 12, y + 18, w - 24, pair, ["[P, 32]", "[P, 32]"], act_w=84, last_act="σ > 0.3", h=28, gap=22)
    svg.down(x + 12 + (w - 24 - 89) / 2, y, y + 24, "p_{coll} [P, 1]", note_w=140)
    svg.io_band(x + 8, top + box_h - 34, w - 16, "OUT:", ["pair_c collided flags        [N]"], "panel_lin")

    lx = x + w + 36
    lw = MAIN_R - 10 - lx
    svg.arrow([(x + w, top + box_h - 21), (x + w + 18, top + box_h - 21), (x + w + 18, top + 50), (lx, top + 50)])
    svg.card(lx, top, lw, box_h, kind="panel_lin")
    svg.title_row(lx, top, lw, "panel_lin", "LifecycleNet", (f"{life.params} params", "lin"), size=13)
    svg.io_band(lx + 8, top + 31, lw - 16, "IN:", [
        "size/30, growing, dying, delay,",
        "kind, blast, pair_c, rect_ov     [N, 8]",
    ], "panel_lin")
    y = top + 31 + 42
    svg.down(lx + 12 + (lw - 24 - 77) / 2, y, y + 14)
    y = layer_stack(svg, lx + 12, y + 14, lw - 24, life, ["[N, 24]", "[N, 16]"], act_w=72, h=24, gap=14)
    svg.down(lx + 12 + (lw - 24 - 77) / 2, y, y + 14, "[N, 6]", note_w=100)
    y += 14
    svg.card(lx + 12, y, lw - 24, 92, kind="func", rx=7, stroke_width=1.2, shadow=False)
    text_lines(svg, lx + 22, y + 17, lw - 40, [
        "Δsize / birth size + 5 logits:",
        "growing, alive, dying, delay, birth",
        "learns blast growth and shrink,",
        "kamikaze → blast, pair-collision",
        "delay, rect-crush dying",
    ], "func", size=11.0, gap=16)
    svg.label(lx + 14, y + 110, "idle adult rows: 16-entry cache", lw - 24, size=10.8, fill=PALETTE["conv"][2], weight=600)
    svg.io_band(lx + 8, top + box_h - 34, lw - 16, "OUT:", ["enemies_{t+1} [N′] incl. births"], "panel_lin")


def draw_rect_column(svg: SvgBuilder) -> None:
    cx = SIDE_X + SIDE_W / 2
    svg.arrow([(cx, GATE_Y + GATE_H), (cx, PLAYER_Y)], label="rects_{t}, rects_{t+1}", stream=True)
    height = EVENT_Y + EVENT_H - PLAYER_Y
    svg.card(SIDE_X, PLAYER_Y, SIDE_W, height, kind="panel_conv")
    svg.title_row(SIDE_X, PLAYER_Y, SIDE_W, "panel_conv", "Prerolled Rect Frames")
    svg.label(SIDE_X + 12, PLAYER_Y + 39, "table lookup · no net call in loop", SIDE_W - 20, size=11, mono=False, fill=PALETTE["conv"][2])
    svg.io_band(SIDE_X + 8, PLAYER_Y + 52, SIDE_W - 16, "IN:", [
        "rects_{0..36}     [37, R]",
        "x, y, w, h, vx, vy,",
        "progress, moving, lethal",
    ], "panel_conv")

    def step(y: float, h: float, title: str, lines: list[str]) -> None:
        svg.card(SIDE_X + 10, y, SIDE_W - 20, h, kind="conv", rx=8, stroke_width=1.2, shadow=False)
        svg.label(SIDE_X + 22, y + 21, title, SIDE_W - 40, size=12, mono=False, fill=PALETTE["conv"][2], weight=700)
        text_lines(svg, SIDE_X + 22, y + 44, SIDE_W - 38, lines, "conv", size=11.0)

    # Each step sits level with the left-column module that consumes it.
    step(HAM_Y + 40, 100, "Frame t (before motion)", [
        "lethal rects_{t} feed",
        "the pre-move hit check",
        "and the rebound gate",
    ])
    step(INTEG_Y + 64, 118, "Rebound features (t)", [
        "rect geometry, moving",
        "flag and progress are",
        "ReboundNet inputs",
    ])
    step(EVENT_Y + 52, 132, "Frame t+1 (lethality)", [
        "rect_gap = min gap to",
        "lethal rects_{t+1}",
        "static rect newly lethal:",
        "overlapped non-blast",
        "enemies get rect_ov",
    ])
    for y0, y1 in (
        (PLAYER_Y + 52 + 58, HAM_Y + 40),
        (HAM_Y + 140, INTEG_Y + 64),
        (INTEG_Y + 182, EVENT_Y + 52),
        (EVENT_Y + 184, PLAYER_Y + height - 66),
    ):
        svg.arrow([(cx, y0), (cx, y1)])
    # Lookups into the main column.
    gate_y = INTEG_Y + 123
    svg.arrow([(SIDE_X + 10, gate_y), (MAIN_R - 10, gate_y)], stream=True)
    ov_y = EVENT_Y + 126
    svg.arrow([(SIDE_X + 10, ov_y), (MAIN_R - 10, ov_y)], stream=True)
    svg.io_band(SIDE_X + 8, PLAYER_Y + height - 66, SIDE_W - 16, "OUT:", [
        "rect_ov [N] → LifecycleNet",
        "rect_gap [1], rects_{t+1}",
    ], "panel_conv", stacked=False, size=10.8)


def draw_rollout_stream(svg: SvgBuilder) -> None:
    svg.arrow([(518, EVENT_Y + EVENT_H), (518, STREAM_Y)], label="enemies_{t+1} [N′]")
    cx = SIDE_X + SIDE_W / 2
    svg.arrow([(cx, EVENT_Y + EVENT_H), (cx, STREAM_Y)], label="rect_gap, rects_{t+1}", stream=True)
    svg.io_box(
        INNER_X, STREAM_Y, INNER_R - INNER_X, STREAM_H, "blk",
        "Per-Frame Rollout Stream  (handed to the selected Tier 2 head)",
        ins=["p_{t+1}, v_{t+1},  moved enemies [N],  enemies_{t+1} [N′],  rects_{t+1} [R],  rect_gap"],
        body=["gap_{t} = min AABB clearance(player,  moved pre-event enemies and blasts,  lethal rects_{t+1})"],
        outs=["t, p, v, gap_{t}, enemies, rects      +      carry (p, v, enemies, clearance) → t+1"],
        badge=("identical for both heads", "blk"),
        body_gap=14,
    )
    gx = W - 48.0
    ya, yb = STREAM_Y + STREAM_H / 2, GATE_Y + GATE_H / 2
    svg.arrow([(INNER_R, ya), (gx, ya), (gx, yb), (INNER_R, yb)], dashed=True)
    svg.side_pill(gx, mid(ya, yb), "carry state  t → t+1")


def draw_arm_b(svg: SvgBuilder, s: Summary) -> None:
    v = s.value
    spawn, enemy, rect, head = (s.nets[k] for k in ("spawn", "enemy_enc", "rect_enc", "head"))
    x, w = ARM_B_X, ARM_B_W
    frame_box(svg, x, TIER2_Y, w, TIER2_H, PALETTE["blk"][1], "#fbfaff", dashed=False, width=2.4)
    svg.label(x + 14, TIER2_Y + 25, "Arm B v2  ·  primary head, fully neural", 360, size=15, mono=False, fill="#3b3275", weight=700)
    right = x + w - 10
    used = svg.chip_right(right, TIER2_Y + 8, f"{s.arm_b_params:,} neural params", kind="proj", mono=True, height=24, font_size=11)
    svg.chip_right(right - used - 8, TIER2_Y + 8, '"spawn" table removed', kind="conv", mono=True, height=24, font_size=11)

    ix, iw = x + 12, w - 24
    # Spawn density network.
    y = TIER2_Y + 42
    h = 146.0
    svg.card(ix, y, iw, h, kind="panel_lin")
    svg.title_row(ix, y, iw, "panel_lin", "SpawnDensityNet  ·  every frame, along the trajectory", (f"{spawn.params} params · ReLU", "lin"), size=13.5)
    svg.io_band(ix + 8, y + 31, iw - 16, "IN:", [
        "(px − 64)/64,  (py − 64)/64,  min(rect_count/16, 1.5),  difficulty/3     at p_{t+1}  [4]",
    ], "panel_lin")
    end = layer_row(svg, ix + 14, y + 70, [
        (spawn.linear(0), "lin", 168), ("ReLU", "act", 46), (spawn.linear(1), "lin", 168),
        ("clamp [0, 0.25]", "func", 130),
    ], h=30, gap=18)
    svg.chip(end + 24, y + 73, f"val AUROC {s.spawn_auroc:.4f}", kind="lin", mono=True, height=24, font_size=11)
    svg.io_band(ix + 8, y + h - 34, iw - 16, "OUT:", [
        f"r_{{t}} [1]   →   spawn_sum += r_{{t}} · ({v['hit_base']:,.1f} − {v['hit_frame_slope']:.2f}·t)",
    ], "panel_lin")

    # Multi-tap DeepSets value network.
    y += h + 12
    h = 494.0
    svg.card(ix, y, iw, h, kind="panel_lin")
    taps = ", ".join(str(t) for t in v["tap_frames"])
    svg.title_row(ix, y, iw, "panel_lin", f"Multi-Tap Lean DeepSetsValueNet  ·  at t ∈ {{{taps}}}", (f"{s.value_params:,} params", "lin"), size=13.5)
    svg.io_band(ix + 8, y + 31, iw - 16, "IN:", [
        f"rollout state s_{{k}} at tap k;  keep only entities with box gap ≤ entity_radius = {v['entity_radius']:.0f} px",
    ], "panel_lin")

    col_w = (iw - 36) / 2
    col_y = y + 66
    columns = (
        (ix + 12, "enemy_enc", enemy, "[E, 16]", "E", [
            "dx, dy, vx, vy, gap, size,",
            "kamikaze, blast, dying, closing   [E, 10]",
        ]),
        (ix + 24 + col_w, "rect_enc", rect, "[R′, 12]", "R′", [
            "dx, dy, w, h, gap, progress,",
            "lethal, moving, speed             [R′, 9]",
        ]),
    )
    for cx0, name, net, shape, count, feats in columns:
        svg.card(cx0, col_y, col_w, 202, kind="panel_lin", rx=8, stroke_width=1.2, shadow=False)
        svg.title_row(cx0, col_y, col_w, "panel_lin", f"{name}  (shared per entity)", (f"{net.params}p", "lin"), size=12.5)
        text_lines(svg, cx0 + 12, col_y + 42, col_w - 20, feats, "lin", size=11.0, gap=15)
        yy = col_y + 66
        yy = layer_stack(svg, cx0 + 12, yy, col_w - 24, net, [shape], act_w=64, h=25, gap=16)
        svg.down(cx0 + 12 + (col_w - 93) / 2, yy, yy + 18, f"[{count}, {net.widths[-1]}]", note_w=110)
        yy += 18
        svg.layer(cx0 + 12, yy, col_w - 24, 38, "conv", f"max  ‖  sum / 8      → [{2 * net.widths[-1]}]", size=11.3)

    # Concatenate pooled sets with the global features.
    cy = col_y + 228
    for cx0, *_ in columns:
        svg.arrow([(cx0 + col_w / 2, col_y + 202), (cx0 + col_w / 2, cy)])
    svg.layer(ix + 12, cy, iw - 24, 34, "func",
              f"concat:  global [6]  (p, v, wall distance, clearance so far)  +  24  +  16   →   [{head.widths[0]}]", size=11.3)
    hy = cy + 52
    svg.arrow([(ix + 150, cy + 34), (ix + 150, hy)])
    end = layer_row(svg, ix + 62, hy, [
        (head.linear(0), "lin", 184), ("ReLU", "act", 46), (head.linear(1), "lin", 172),
    ], h=32, gap=18)
    svg.arrow([(end, hy + 16), (end + 34, hy + 16)])
    svg.layer(end + 34, hy, 190, 32, "proj", "V(s_{k})   [1]", size=12)
    svg.label(ix + iw - 14, hy + 21, f"head {head.params:,}p", 100, size=11, fill=PALETTE["lin"][2], anchor="end", weight=700)

    ty = hy + 62
    bus = hy + 46
    tap_w = (iw - 48) / 3
    centres = [ix + 12 + index * (tap_w + 12) + tap_w / 2 for index in range(3)]
    value_x = end + 129
    svg.add(
        f'<path d="M {value_x:.1f} {hy + 32:.1f} L {value_x:.1f} {bus:.1f} M {centres[0]:.1f} {bus:.1f} '
        f'L {max(centres[-1], value_x):.1f} {bus:.1f}" class="edge-line" />'
    )
    for centre in centres:
        svg.arrow([(centre, bus), (centre, ty)])
    for index, (frame, weight) in enumerate(zip(v["tap_frames"], v["tap_weights"])):
        svg.layer(ix + 12 + index * (tap_w + 12), ty, tap_w, 40, "blk", f"tap t = {frame}   ×   w = {weight:.3f}", size=12)
    svg.io_band(ix + 8, y + h - 34, iw - 16, "OUT:", [
        "value_sum = Σ_{k} w_{k} · V(s_{k})     (learned tap weights, one shared network)",
    ], "panel_lin")

    # Cost assembly.
    y += h + 12
    h = TIER2_Y + TIER2_H - 12 - y
    svg.card(ix, y, iw, h, kind="proj")
    svg.title_row(ix, y, iw, "proj", "Arm B v2 Rollout Cost", ("8 calibrated scalars + 3 tap weights", "proj"), size=13.5)
    rows = [
        (f"cost_{{B}}(a) = 𝟙[hit] · ({v['hit_base']:,.1f} − {v['hit_frame_slope']:.2f}·t_{{hit}})", "hit_base, hit_frame_slope"),
        (f"          + {v['spawn_w']:.3f} · spawn_sum", "spawn_w"),
        (f"          + {v['min_clear_w']:.3f} · exp(−min_clear / {v['min_clear_scale']:.3f})", "min_clear_w, min_clear_scale"),
        (f"          + {v['value_w']:.3f} · value_sum", "value_w"),
        (f"          + {v['neutral_bias']:.3f} · 𝟙[a = Neutral] + {v['switch_penalty']:.4f} · 𝟙[a ≠ prev]", "neutral_bias, switch_penalty"),
    ]
    for index, (term, names) in enumerate(rows):
        yy = y + 48 + 19 * index
        svg.label(ix + 14, yy, term, 560, size=11.5, fill=PALETTE["proj"][2], weight=600)
        svg.label(ix + iw - 14, yy, names, 230, size=10.5, fill=MUTED, anchor="end")
    svg.label(ix + 14, y + 48 + 19 * 5 + 5,
              "a hit ends the rollout and skips later taps; if no tap ran, V(final state) · w_{12} is used",
              iw - 28, size=10.8, fill=MUTED)


def draw_arm_a(svg: SvgBuilder, s: Summary) -> None:
    g = s.genes
    x, w = ARM_A_X, ARM_A_W
    frame_box(svg, x, TIER2_Y, w, TIER2_H, PALETTE["act"][1], "#fffaf6", dashed=True, width=2.0)
    ink = PALETTE["act"][2]
    svg.label(x + 14, TIER2_Y + 25, "Arm A v2  ·  swap-in head", 230, size=15, mono=False, fill=ink, weight=700)
    svg.chip_right(x + w - 10, TIER2_Y + 8, f"{s.tier1_params:,}p + 25 genes", kind="act", mono=True, height=24, font_size=11)

    ix, iw = x + 12, w - 24
    y = TIER2_Y + 42
    svg.card(ix, y, iw, 76, kind="func", rx=8, stroke_width=1.2, shadow=False)
    text_lines(svg, ix + 14, y + 22, iw - 22, [
        "an alternative to Arm B; the two never stack",
        f"reuses the same {s.tier1_params:,}p rollout core",
        "adds no neural parameters; CMA-ES genes only",
    ], "func", size=11.3, gap=19)

    y += 88
    h = 146.0
    svg.io_box(
        ix, y, iw, h, "panel_conv", 'Empirical "spawn" table',
        ins=["p_{t+1} [2], rect_count (t = 0)  [1]"],
        body=[
            f"{s.spawn_zones} zones, radius {s.spawn_radius:.0f} px, rate by rect count",
            f"cost += {g['spawn_w']:.3f} · rate · ({g['hit_base']:,.1f} − {g['hit_frame_slope']:.2f}·t)",
        ],
        outs=["per-frame spawn cost  [1]"],
        badge=("every frame", "conv"),
        size=11.0,
    )

    y += h + 12
    h = 306.0
    svg.io_box(
        ix, y, iw, h, "panel_proj", "Per-frame utility",
        ins=["enemies, blasts, lethal rects, p, v"],
        body=[
            "g = min(enemy_gap / " + f"{g['enemy_gap_scale']:.3f},",
            f"        blast_gap / {g['blast_gap_scale']:.3f},",
            f"        rect_gap  / {g['rect_gap_scale']:.3f})",
            f"+ {g['gap_w']:.2f} / (g + {g['gap_eps']:.3f})^{{{g['gap_power']:.3f}}}",
            f"+ {g['wall_w']:.4f} · wall depth (margin {g['wall_margin']:.2f})",
            f"+ {g['kami_w']:.3f} · (1 − d/{g['kami_radius']:.1f})   per kamikaze",
            f"+ {g['closing_w']:.3f} · closing speed · (1 − d/36)",
            "      per enemy closing within 36 px",
            "",
            "crowd_w = 0 and corner_w = 0: inactive",
        ],
        outs=["running cost, min_clear = min g"],
        badge=("every frame", "proj"),
        size=11.3,
        body_gap=19,
    )

    y += h + 12
    h = TIER2_Y + TIER2_H - 12 - y
    svg.io_box(
        ix, y, iw, h, "panel_proj", "End of rollout + selection",
        ins=["p_{T}, min_clear, live bodies, a, prev"],
        body=[
            f"on hit: + ({g['hit_base']:,.1f} − {g['hit_frame_slope']:.2f}·t_{{hit}})",
            f"+ {g['goal_w']:.3f} · ‖p_{{T}} − (64, 64)‖^{{{g['goal_power']:.3f}}}",
            f"+ {g['min_clear_w']:.3f} · exp(−min_clear / {g['min_clear_scale']:.3f})",
            f"+ {g['centroid_w']:.3f} · Σ exp(−d / 28)   non-dying",
            f"+ {g['neutral_bias']:.3f} · 𝟙[a = Neutral]",
            f"+ {g['switch_penalty']:.4f} · 𝟙[a ≠ prev]",
            "25 genes = 21 base genes + 4 new:",
            "  closing_w, corner_w,",
            "  corner_margin, centroid_w",
        ],
        outs=["cost_{A}(a)  [1], one per action"],
        badge=("once", "proj"),
        size=11.3,
        body_gap=19,
    )


def draw_tier2(svg: SvgBuilder, s: Summary) -> None:
    label_y = mid(LOOP_END + 6, TIER2_Y)
    for cx, label, stream in ((454.0, "rollout stream (primary)", True), (1118.0, "same stream (swap-in)", False)):
        svg.arrow([(cx, LOOP_END), (cx, TIER2_Y)], stream=stream)
        svg.shape_pill(cx, label_y + 1, label, accent=STREAM if stream else PALETTE["act"][2])
    svg.label(786, label_y + 5, "TIER 2 v2  ·  learned cost + spawn layer", 330, size=13, mono=False, fill=MUTED, anchor="middle", weight=700)
    draw_arm_b(svg, s)
    draw_arm_a(svg, s)


def draw_argmin(svg: SvgBuilder) -> None:
    bottom = TIER2_Y + TIER2_H
    for cx, label, stream in ((454.0, "cost_{B} [9]", True), (1118.0, "or  cost_{A} [9]", False)):
        svg.arrow([(cx, bottom), (cx, ACT_Y)], stream=stream)
        svg.shape_pill(cx, mid(bottom, ACT_Y), label, accent=STREAM if stream else PALETTE["act"][2])
    svg.card(24, ACT_Y, W - 48, ACT_H, kind="panel_blk", stroke_width=1.8)
    svg.label(40, ACT_Y + 24, "Action Selection  (argmin over 9 independent rollouts)", 600, size=14.5, mono=False, weight=700)
    row = ACT_Y + 42
    svg.io_band(40, row + 4, 420, "IN:", ["cost(a) [9]  from exactly one head"], "panel_blk", size=12.0)
    svg.arrow([(460, row + 17), (488, row + 17)])
    svg.layer(488, row - 1, 420, 36, "proj", "a* = argmin_{a} cost(a)   (a ∈ Action::ALL)", size=12.5)
    svg.arrow([(908, row + 17), (936, row + 17)])
    svg.io_band(936, row + 4, 384, "OUT:", ["a* ∈ {0..8}  [1]  → next frame's prev"], "panel_blk", size=12.0)


def draw_benchmarks(svg: SvgBuilder, s: Summary) -> None:
    svg.card(24, BENCH_Y, W - 48, BENCH_H, kind="panel_lin", stroke_width=1.6)
    svg.label(40, BENCH_Y + 25, "Verified Benchmarks  ·  mean survival frames, higher is better", 520, size=14.5, mono=False, fill="#2d6a43", weight=700)
    svg.label(W - 40, BENCH_Y + 25, "48 games per cell (16 seeds × D1–D3) · patterns on · power-ups off", 560, size=11.8, mono=False, fill=MUTED, anchor="end")

    columns = [
        ("model", 40.0, 196.0),
        ("params", 236.0, 202.0),
        ("val 40k  (cap)", 438.0, 152.0),
        ("test 6k  (cap)", 590.0, 140.0),
        ("test 100k  (cap)", 730.0, 150.0),
        ("test 100k  D1 / D2 / D3", 880.0, 240.0),
        ("100k min", 1120.0, 96.0),
        ("ms / frame", 1216.0, 104.0),
    ]
    head_y = BENCH_Y + 52
    for title, x, w in columns:
        svg.label(x + 6, head_y, title, w - 8, size=11, fill=MUTED, weight=700)
    svg.add(f'<line x1="40" y1="{head_y + 10}" x2="{W - 40}" y2="{head_y + 10}" stroke="#86c29a" stroke-width="1.2" />')

    keys = ("tier1", "arm_a", "arm_b")
    runs = [s.bench[k] for k in keys]
    best = {
        2: max(r.val40["mean_frames"] for r in runs),
        3: max(r.test6["mean_frames"] for r in runs),
        4: max(r.test100["mean_frames"] for r in runs),
        6: max(r.test100["min_frames"] for r in runs),
        7: min(r.test100["mean_ms_per_decision"] for r in runs),
    }
    labels = {
        "tier1": ("Tier 1.1 baseline", f"{s.tier1_params:,}"),
        "arm_a": ("Arm A v2 (swap-in)", f"{s.tier1_params:,} + 25 genes"),
        "arm_b": ("Arm B v2 (primary)", f"{s.arm_b_params:,} + 11 scalars"),
    }
    for index, key in enumerate(keys):
        r = s.bench[key]
        yy = head_y + 35 + index * 30
        if index % 2 == 0:
            svg.add(f'<rect x="40" y="{yy - 19:.1f}" width="{W - 80}" height="28" rx="6" fill="#f3faf5" />')
        cells = [
            (labels[key][0], None),
            (labels[key][1], None),
            (f"{thousands(r.val40['mean_frames'], 1)} ({r.val40['capped']})", r.val40["mean_frames"]),
            (f"{thousands(r.test6['mean_frames'], 1)} ({r.test6['capped']})", r.test6["mean_frames"]),
            (f"{thousands(r.test100['mean_frames'], 1)} ({r.test100['capped']})", r.test100["mean_frames"]),
            (" / ".join(thousands(v, 0) for v in r.by_difficulty), None),
            (thousands(r.test100["min_frames"]), r.test100["min_frames"]),
            (f"{r.test100['mean_ms_per_decision']:.3f}", r.test100["mean_ms_per_decision"]),
        ]
        for col, ((text, raw), (_, x, w)) in enumerate(zip(cells, columns)):
            lead = raw is not None and col in best and raw == best[col]
            if lead:
                pill_w = approx_text_width(text, 11.5, mono=True) + 12
                svg.add(f'<rect x="{x:.1f}" y="{yy - 15:.1f}" width="{pill_w:.1f}" height="21" rx="5" fill="#cdead6" />')
            svg.label(x + 6, yy, text, w - 8, size=11.5, fill="#1f4d30" if lead else INK, weight=700 if lead or col == 0 else 500)
    note_y = head_y + 35 + 3 * 30 + 3
    svg.label(40, note_y,
              "shaded = best in column  ·  (cap) = games of 48 still alive at the frame limit  ·  ms / frame = mean decision time in the 100k run",
              W - 80, size=11, fill=MUTED)
    svg.label(40, note_y + 18,
              "Tier 1.1 baseline = the same world model with the fixed v1 cost and the empirical spawn table",
              W - 80, size=11, fill=MUTED)
    parts = (("player", "player"), ("potential", "potential"), ("kamikaze", "kamikaze"), ("rebound", "rebound"),
             ("pair", "pair"), ("lifecycle", "lifecycle"), ("rect", "rect"))
    core = " + ".join(f"{name} {s.nets[key].params:,}" for key, name in parts)
    svg.label(40, note_y + 36,
              f"{s.tier1_params:,} = {core} + γ 1     ·     {s.arm_b_params:,} = {s.tier1_params:,} + spawn "
              f"{s.nets['spawn'].params} + DeepSets {s.value_params:,}",
              W - 80, size=11, fill=PALETTE["lin"][2], weight=600)


def draw_legend(svg: SvgBuilder) -> None:
    svg.card(24, LEGEND_Y, W - 48, LEGEND_H, kind="panel", stroke_width=1.2, shadow=False)
    items = [
        ("Rollout / taps", "blk"),
        ("Learned layer", "lin"),
        ("Cache / table", "conv"),
        ("Tier 3 exact state", "norm"),
        ("Activation / gradient", "act"),
        ("Cost / argmin", "proj"),
        ("Fixed op / rule", "func"),
    ]
    cx = 44.0
    for text, kind in items:
        fill, stroke, _ = PALETTE[kind]
        svg.add(
            f'<rect x="{cx:.1f}" y="{LEGEND_Y + 18:.1f}" width="18" height="18" rx="5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.4" />'
        )
        svg.label(cx + 24, LEGEND_Y + 32, text, 220, size=12, mono=False, weight=400)
        cx += 24 + approx_text_width(text, 12) + 15
    svg.arrow([(cx, LEGEND_Y + 27), (cx + 36, LEGEND_Y + 27)], dashed=True)
    svg.label(cx + 44, LEGEND_Y + 32, "state carried", 100, size=12, mono=False, weight=400)
    cx += 44 + approx_text_width("state carried", 12) + 15
    svg.add(
        f'<rect x="{cx:.1f}" y="{LEGEND_Y + 18:.1f}" width="24" height="18" rx="4" fill="#fffaf6" '
        f'stroke="{PALETTE["act"][1]}" stroke-width="1.6" stroke-dasharray="5 3" />'
    )
    svg.label(cx + 32, LEGEND_Y + 32, "swap-in branch", 120, size=12, mono=False, weight=400)


def build_svg(s: Summary) -> str:
    svg = SvgBuilder(W, H)
    svg.defs()
    svg.style_block()
    svg.background()
    draw_header(svg, s)
    draw_inputs(svg)
    draw_pre_rollout(svg, s)
    draw_loop_shell(svg)
    draw_gate_and_player(svg, s)
    draw_hamiltonian(svg, s)
    draw_integrator(svg, s)
    draw_event_layer(svg, s)
    draw_rect_column(svg)
    draw_rollout_stream(svg)
    draw_tier2(svg, s)
    draw_argmin(svg)
    draw_benchmarks(svg, s)
    draw_legend(svg)
    return svg.render()


def png_size(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG file"
    return struct.unpack(">II", header[16:24])


def main() -> None:
    assert shutil.which("nix") or shutil.which("rsvg-convert"), "need nix or rsvg-convert to rasterize"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = load_verified_summary()
    svg_path = FIG_DIR / "arch_specialist_hnn_v2.svg"
    png_path = FIG_DIR / "arch_specialist_hnn_v2.png"
    svg_path.write_text(build_svg(summary), encoding="utf-8")
    png_path.unlink(missing_ok=True)  # never accept a stale raster
    render_png_with_librsvg(svg_path, png_path, width=PNG_WIDTH)
    width, height = png_size(png_path)
    assert width == PNG_WIDTH, f"unexpected PNG width {width}; the librsvg path was not used"
    print(f"Wrote {svg_path.relative_to(ROOT)} and {png_path.relative_to(ROOT)} ({width}x{height})")
    print(
        f"Verified params: Tier 1.1 = {summary.tier1_params:,}; Arm B v2 = {summary.arm_b_params:,} "
        f"(DeepSets {summary.value_params:,} + SpawnDensityNet {summary.nets['spawn'].params}); "
        f"Arm A v2 = {summary.tier1_params:,} + {len(summary.genes)} genes"
    )


if __name__ == "__main__":
    main()
