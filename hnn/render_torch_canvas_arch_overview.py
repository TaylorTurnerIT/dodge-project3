#!/usr/bin/env python3
"""Generate the high-level architecture overview of the Dodge specialist planner.

Outputs: docs/figures/arch_specialist_hnn_overview.{svg,png} and a copy of the
PNG plus a vector PDF in paper/figures/ for the manuscript.

The figure is sized for a two-column IEEE `figure*` (7.16 in). It shows one block
per architectural component with a parameter badge, and the Tier 1 / Tier 2 /
Tier 3 boundaries. It deliberately omits layer widths and internal formulas; the
detailed schematic is `arch_specialist_hnn_v2`. Parameter counts are read from the
model JSON files and asserted before anything is drawn. The palette, SVG builder
and PNG rasterizer come from `render_torch_canvas_arch.py`.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from render_torch_canvas_arch import (
    INK,
    MUTED,
    PALETTE,
    STREAM,
    SvgBuilder,
    approx_text_width,
    render_png_with_librsvg,
)

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
FIG_DIR = ROOT / "docs" / "figures"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
NAME = "arch_specialist_hnn_overview"

# 1120 viewBox units map to 7.16 in (515.5 pt), so 1 unit is 0.46 pt in print.
W, H = 1120, 622
PNG_WIDTH = 3360
PRINT_WIDTH_PT = 7.16 * 72.0
MIN_FONT = 15.0  # 6.9 pt in print


@dataclass(frozen=True)
class Counts:
    rect: int
    player: int
    hnn: int
    kamikaze: int
    rebound: int
    collision: int
    lifecycle: int
    spawn: int
    value: int
    genes: int
    scalars: int
    taps: int

    @property
    def events(self) -> int:
        return self.kamikaze + self.rebound + self.collision + self.lifecycle

    @property
    def tier1(self) -> int:
        return self.rect + self.player + self.hnn + self.events

    @property
    def arm_b(self) -> int:
        return self.tier1 + self.spawn + self.value


def _count(layers: list[dict]) -> int:
    return sum(len(row) for layer in layers for row in layer["weights"]) + sum(
        len(layer["bias"]) for layer in layers
    )


def load_counts() -> Counts:
    tier1 = json.loads((MODELS / "specialist_tier1_events.json").read_text(encoding="utf-8"))
    arm_a = json.loads((MODELS / "specialist_tier2_ga_v2.json").read_text(encoding="utf-8"))
    arm_b = json.loads((MODELS / "specialist_tier2_deepsets_v2.json").read_text(encoding="utf-8"))
    value = arm_b["value_net"]
    scalar_keys = (
        "hit_base", "hit_frame_slope", "value_w", "min_clear_w", "min_clear_scale",
        "spawn_w", "neutral_bias", "switch_penalty",
    )
    assert all(key in value for key in scalar_keys), "Arm B scalar set changed"
    counts = Counts(
        rect=_count(tier1["rect_net"]),
        player=_count(tier1["player_net"]),
        hnn=_count(tier1["layers"]) + 1,  # + scalar dissipation
        kamikaze=_count(tier1["kamikaze_rate_net"]),
        rebound=_count(tier1["rebound_net"]),
        collision=_count(tier1["collision"]["layers"]),
        lifecycle=_count(tier1["lifecycle_net"]),
        spawn=_count(arm_b["spawn_net"]),
        value=_count(value["enemy_enc"]) + _count(value["rect_enc"]) + _count(value["head"]),
        genes=len(arm_a["utility_cost"]),
        scalars=len(scalar_keys) + len(value["tap_weights"]),
        taps=len(value["tap_frames"]),
    )
    assert counts.hnn == 4738 and counts.tier1 == 12_498, counts
    assert counts.arm_b == 14_352 and counts.spawn == 97 and counts.value == 1757, counts
    assert counts.genes == 25 and counts.scalars == 11 and counts.taps == 3, counts
    assert "spawn" in tier1 and "spawn" in arm_a and "spawn" not in arm_b
    assert value["tap_frames"] == [12, 24, 36]
    return counts


def text(
    svg: SvgBuilder,
    x: float,
    y: float,
    content: str,
    max_w: float,
    size: float = 16.0,
    fill: str = INK,
    anchor: str = "start",
    weight: int = 400,
) -> None:
    if size < MIN_FONT:
        raise ValueError(f"font {size} is below the print minimum for {content!r}")
    svg.label(x, y, content, max_w, size=size, mono=False, fill=fill, anchor=anchor, weight=weight)


def badge(svg: SvgBuilder, right_x: float, y: float, label: str, kind: str, solid: bool = False) -> float:
    return svg.chip_right(right_x, y, label, kind=kind, mono=True, height=24, pad_x=9, font_size=15, solid=solid)


def block(
    svg: SvgBuilder,
    x: float,
    y: float,
    w: float,
    h: float,
    kind: str,
    title: str,
    lines: list[str],
    count: str | None = None,
    title_size: float = 18.0,
) -> None:
    """One architecture component: title, optional parameter badge, short description."""
    svg.card(x, y, w, h, kind=kind, rx=9, stroke_width=1.7)
    ink = PALETTE[kind][2]
    used = 0.0
    if count is not None:
        used = badge(svg, x + w - 8, y + 8, count, kind="panel_" + kind if "panel_" + kind in PALETTE else kind)
    text(svg, x + 12, y + 26, title, w - 22 - used, size=title_size, fill=ink, weight=700)
    for index, line in enumerate(lines):
        text(svg, x + 12, y + 49 + index * 20, line, w - 20, size=16.0)


def container(svg: SvgBuilder, x: float, y: float, w: float, h: float, kind: str, dashed: bool = False) -> None:
    fill, stroke, _ = PALETTE[kind]
    dash = ' stroke-dasharray="8 5"' if dashed else ""
    svg.add(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" fill-opacity="0.45" '
        f'stroke="{stroke}" stroke-width="2"{dash} />'
    )


def tier_header(svg: SvgBuilder, x: float, y: float, w: float, tier: str, name: str, kind: str, count: str | None = None) -> None:
    ink = PALETTE[kind][2]
    tag_w = svg.chip(x + 10, y + 10, tier, kind=kind, height=25, pad_x=10, font_size=15, solid=True)
    used = 0.0
    if count is not None:
        used = badge(svg, x + w - 10, y + 10, count, kind=kind)
    text(svg, x + 18 + tag_w, y + 29, name, w - tag_w - used - 32, size=18, fill=ink, weight=700)


def line(svg: SvgBuilder, points: list[tuple[float, float]], stream: bool = False, dashed: bool = False) -> None:
    svg.arrow(points, stream=stream, dashed=dashed)


def build_svg(c: Counts) -> str:
    svg = SvgBuilder(W, H)
    svg.defs()
    svg.style_block()
    svg.add(f'<rect width="{W}" height="{H}" fill="#ffffff" />')

    top, bottom = 6.0, 504.0

    # ---- Tier 3: privileged inputs -------------------------------------------------
    t3_x, t3_w = 6.0, 212.0
    container(svg, t3_x, top, t3_w, bottom - top, "norm", dashed=True)
    ink3 = PALETTE["norm"][2]
    svg.chip(t3_x + 10, top + 10, "TIER 3", kind="norm", height=25, pad_x=10, font_size=15, solid=True)
    text(svg, t3_x + 12, top + 58, "Privileged State", t3_w - 20, size=18, fill=ink3, weight=700)
    text(svg, t3_x + 12, top + 80, "exact, not learned", t3_w - 20, size=15, fill=MUTED)
    inputs = [
        ("Player", "position, velocity"),
        ("Enemies", "box, velocity, kind"),
        ("Pattern rectangles", "box, warning, trend"),
        ("Game context", "speed, difficulty"),
    ]
    y = top + 98
    for title, sub in inputs:
        svg.card(t3_x + 10, y, t3_w - 20, 86, kind="panel_norm", rx=8, stroke_width=1.5)
        text(svg, t3_x + 22, y + 34, title, t3_w - 40, size=17, fill=ink3, weight=700)
        text(svg, t3_x + 22, y + 60, sub, t3_w - 40, size=16)
        y += 98

    # ---- Tier 1: learned world model ----------------------------------------------
    t1_x, t1_w = 246.0, 548.0
    container(svg, t1_x, top, t1_w, bottom - top, "lin")
    tier_header(svg, t1_x, top, t1_w, "TIER 1", "Learned World Model", "lin", f"{c.tier1:,} params")

    bx, bw = t1_x + 12, t1_w - 24
    pre_y = top + 46
    block(svg, bx, pre_y, bw, 62, "panel_lin", "Pre-Rollout: RectDynamicsNet",
          ["rectangle frames t = 1 to 36, computed once, shared"], f"{c.rect:,}")

    loop_y = pre_y + 86
    loop_h = bottom - 10 - loop_y
    svg.card(bx + 5, loop_y + 5, bw - 5, loop_h, kind="blk", rx=10, stroke_width=1.0, shadow=False)
    svg.card(bx, loop_y, bw - 5, loop_h, kind="blk", rx=10, stroke_width=1.8, shadow=False)
    text(svg, bx + 12, loop_y + 24, "Imagined rollout: 36 frames for each of 9 actions", bw - 30,
         size=17, fill=PALETTE["blk"][2], weight=700)
    line(svg, [(t1_x + t1_w / 2, pre_y + 62), (t1_x + t1_w / 2, loop_y)], stream=True)

    mx, mw = bx + 12, bw - 62
    cx = mx + mw / 2
    p_y = loop_y + 38
    block(svg, mx, p_y, mw, 60, "panel_lin", "Player Dynamics",
          ["learned thrust, drag, and wall clamp"], f"{c.player:,}")
    h_y = p_y + 78
    block(svg, mx, h_y, mw, 60, "panel_lin", "HNN Potential and Dissipation",
          ["smooth enemy flight: learned potential, damping"], f"{c.hnn:,}")
    e_y = h_y + 78
    e_h = loop_y + loop_h - 8 - e_y
    block(svg, mx, e_y, mw, e_h, "panel_lin", "Learned Event Core", [], f"{c.events:,}")
    chips = [
        ("Kamikaze clock", c.kamikaze),
        ("Rebound", c.rebound),
        ("Pair collision", c.collision),
        ("Blast lifecycle", c.lifecycle),
    ]
    chip_w = (mw - 30) / 2
    chip_h = (e_h - 36 - 14) / 2
    for index, (label, params) in enumerate(chips):
        col, row = index % 2, index // 2
        x = mx + 10 + col * (chip_w + 10)
        yy = e_y + 36 + row * (chip_h + 6)
        svg.card(x, yy, chip_w, chip_h, kind="lin", rx=6, stroke_width=1.3, shadow=False)
        base = yy + chip_h / 2 + 5.5
        text(svg, x + 9, base, label, chip_w - 62, size=15.5, fill=PALETTE["lin"][2], weight=600)
        svg.label(x + chip_w - 8, base, f"{params:,}", 50, size=15, mono=True, fill=PALETTE["lin"][2], anchor="end", weight=600)
    line(svg, [(cx, p_y + 60), (cx, h_y)])
    line(svg, [(cx, h_y + 60), (cx, e_y)])
    gutter = mx + mw + 22
    line(svg, [(mx + mw, e_y + e_h / 2), (gutter, e_y + e_h / 2), (gutter, p_y + 30), (mx + mw, p_y + 30)], dashed=True)
    gy = (p_y + 30 + e_y + e_h / 2) / 2
    svg.add(f'<g transform="rotate(-90 {gutter + 14:.1f} {gy:.1f})">')
    text(svg, gutter + 14, gy + 5, "state t to t+1", 150, size=15, fill=STREAM, anchor="middle", weight=600)
    svg.add("</g>")

    # ---- Tier 2: scoring heads ------------------------------------------------------
    t2_x, t2_w = 822.0, 292.0
    t2_bottom = 412.0
    container(svg, t2_x, top, t2_w, t2_bottom - top, "proj")
    tier_header(svg, t2_x, top, t2_w, "TIER 2", "Value and Spawn", "proj")
    text(svg, t2_x + 12, top + 56, "one head scores each rollout", t2_w - 20, size=15.5, fill=MUTED)

    hx, hw = t2_x + 10, t2_w - 20
    base_y = top + 68
    block(svg, hx, base_y, hw, 76, "panel_proj", "Default Clearance",
          ["fixed cost weights", "empirical spawn table"], None, title_size=17)
    a_y = base_y + 86
    block(svg, hx, a_y, hw, 76, "panel_act", "Arm A: Utility",
          [f"{c.genes} evolved scalar genes", "empirical spawn table"], None, title_size=17)
    b_y = a_y + 86
    block(svg, hx, b_y, hw, t2_bottom - 8 - b_y, "panel_blk", "Arm B: Neural",
          [f"SpawnDensityNet: {c.spawn}", f"{c.taps}-tap DeepSets value: {c.value:,}",
           f"plus {c.scalars} calibrated scalars", "replaces the spawn table",
           f"total with Tier 1: {c.arm_b:,}"],
          f"+{c.spawn + c.value:,}", title_size=17)

    sel_y = 440.0
    svg.card(t2_x, sel_y, t2_w, bottom - sel_y, kind="proj", rx=10, stroke_width=2.2)
    text(svg, t2_x + t2_w / 2, sel_y + 26, "Action Selection", t2_w - 20, size=18, fill=PALETTE["proj"][2], anchor="middle", weight=700)
    text(svg, t2_x + t2_w / 2, sel_y + 50, "argmin over 9 rollout costs", t2_w - 20, size=16, anchor="middle")
    line(svg, [(t2_x + t2_w / 2, t2_bottom), (t2_x + t2_w / 2, sel_y)])

    # ---- Inter-tier dataflow --------------------------------------------------------
    for yy in (pre_y + 31, h_y + 30):
        line(svg, [(t3_x + t3_w, yy), (t1_x, yy)], stream=True)
    line(svg, [(t1_x + t1_w, h_y + 30), (t2_x, h_y + 30)], stream=True)

    # ---- Environment loop -----------------------------------------------------------
    env_y, env_h = 530.0, 46.0
    svg.card(t3_x, env_y, W - 12, env_h, kind="func", rx=9, stroke_width=1.7, shadow=False)
    text(svg, W / 2, env_y + 29, "Dodge engine (PICO-8 rules): one decision every frame", 600, size=17, anchor="middle", weight=700)
    line(svg, [(t2_x + t2_w / 2, bottom), (t2_x + t2_w / 2, env_y)], stream=True)
    text(svg, t2_x + t2_w / 2 + 12, bottom + 19, "chosen action", 130, size=15, fill=STREAM, weight=600)
    line(svg, [(t3_x + t3_w / 2, env_y), (t3_x + t3_w / 2, bottom)], stream=True)
    text(svg, t3_x + t3_w / 2 + 12, bottom + 19, "next state", 90, size=15, fill=STREAM, weight=600)

    # ---- Legend ---------------------------------------------------------------------
    items = [
        ("Privileged input", "norm"),
        ("Learned network", "lin"),
        ("Rollout loop", "blk"),
        ("Evolved scalars", "act"),
        ("Scoring and selection", "proj"),
        ("Environment", "func"),
    ]
    widths = [26 + approx_text_width(label, 15.5) for label, _ in items]
    gap = 26.0
    cursor = (W - sum(widths) - gap * (len(items) - 1)) / 2
    for (label, kind), width in zip(items, widths):
        fill, stroke, _ = PALETTE[kind]
        svg.add(f'<rect x="{cursor:.1f}" y="592" width="18" height="18" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="2" />')
        text(svg, cursor + 25, 606, label, width - 20, size=15.5)
        cursor += width + gap
    return svg.render()


def png_size(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG file"
    return struct.unpack(">II", header[16:24])


def render_vector_pdf(svg_path: Path, pdf_path: Path) -> bool:
    """Write a vector PDF at the print width. Returns False when no rasterizer can do it."""
    nix_bin = shutil.which("nix")
    rsvg_bin = shutil.which("rsvg-convert")
    size = [
        "-f", "pdf1.5",
        "-w", f"{PRINT_WIDTH_PT:.1f}pt",
        "-h", f"{PRINT_WIDTH_PT * H / W:.1f}pt",
        "--page-width", f"{PRINT_WIDTH_PT:.1f}pt",
        "--page-height", f"{PRINT_WIDTH_PT * H / W:.1f}pt",
        str(svg_path), "-o", str(pdf_path),
    ]
    env = os.environ.copy()
    env["SOURCE_DATE_EPOCH"] = "0"  # reproducible PDF metadata
    with tempfile.TemporaryDirectory() as tmpdir:
        if nix_bin:
            plex = subprocess.run(
                [nix_bin, "eval", "--raw", "nixpkgs#ibm-plex.outPath"], capture_output=True, text=True
            ).stdout.strip()
            if plex and Path(plex).exists():
                conf = Path(tmpdir) / "fonts.conf"
                conf.write_text(
                    '<?xml version="1.0"?>\n<!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n<fontconfig>\n'
                    f"  <dir>{plex}/share/fonts</dir>\n  <dir>/System/Library/Fonts</dir>\n"
                    f"  <cachedir>{tmpdir}/fc-cache</cachedir>\n</fontconfig>\n",
                    encoding="utf-8",
                )
                env["FONTCONFIG_FILE"] = str(conf)
            cmd = [nix_bin, "shell", "nixpkgs#librsvg", "-c", "rsvg-convert", *size]
        elif rsvg_bin:
            cmd = [rsvg_bin, *size]
        else:
            return False
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    return result.returncode == 0 and pdf_path.exists()


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    counts = load_counts()
    svg_path = FIG_DIR / f"{NAME}.svg"
    png_path = FIG_DIR / f"{NAME}.png"
    svg_path.write_text(build_svg(counts), encoding="utf-8")
    png_path.unlink(missing_ok=True)  # never accept a stale raster
    # macOS Pango defaults to CoreText, which ignores the fontconfig file and embeds
    # system fonts as Type 3 glyphs. Force fontconfig so IBM Plex is used.
    os.environ["PANGOCAIRO_BACKEND"] = "fc"
    nix_bin = shutil.which("nix")
    if nix_bin:  # `nix eval` alone does not fetch the fonts into the store
        subprocess.run([nix_bin, "build", "--no-link", "nixpkgs#ibm-plex"], check=True)
    render_png_with_librsvg(svg_path, png_path, width=PNG_WIDTH)
    width, height = png_size(png_path)
    assert width == PNG_WIDTH, f"unexpected PNG width {width}; the librsvg path was not used"
    shutil.copyfile(png_path, PAPER_FIG_DIR / png_path.name)
    pdf_path = PAPER_FIG_DIR / f"{NAME}.pdf"
    pdf_path.unlink(missing_ok=True)
    assert render_vector_pdf(svg_path, pdf_path), "could not write the vector PDF"
    print(f"Wrote {svg_path.relative_to(ROOT)} and {png_path.relative_to(ROOT)} ({width}x{height})")
    print(f"Wrote {pdf_path.relative_to(ROOT)}")
    print(
        f"Verified params: Tier 1 = {counts.tier1:,} (HNN {counts.hnn:,}, events {counts.events:,}, "
        f"player {counts.player}, rect {counts.rect:,}); Arm B = {counts.arm_b:,}; Arm A genes = {counts.genes}"
    )


if __name__ == "__main__":
    main()
