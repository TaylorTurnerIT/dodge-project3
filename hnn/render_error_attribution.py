#!/usr/bin/env python3
"""Render Concept 1: 36-frame error-attribution heatmap architecture & 2x2 survival strip.

Reads exact Shapley attribution, full-game fidelity, and 2x2 uncapped survival JSON
evidence files, verifies every share sums to 100%, and outputs:
  - docs/figures/specialist_36f_error_attribution.{svg,png}
  - paper/figures/specialist_36f_error_attribution.{pdf,png}

Styled to match `arch_specialist_hnn_overview.{svg,pdf}` (7.16 in IEEE `figure*`,
IBM Plex Sans / Mono, >= 15.0 viewBox units = 6.9 pt in print).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from render_torch_canvas_arch import (
    INK,
    MUTED,
    STREAM,
    SvgBuilder,
    approx_text_width,
    esc,
    render_png_with_librsvg,
)

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_DIR = ROOT / "docs" / "evidence"
FIG_DIR = ROOT / "docs" / "figures"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
NAME = "specialist_36f_error_attribution"

# 1120 viewBox units map to 7.16 in (515.5 pt), so 1 unit is 0.4603 pt in print.
W, H = 1120, 696
PNG_WIDTH = 3360
PRINT_WIDTH_PT = 7.16 * 72.0
MIN_FONT = 15.0  # 6.9 pt in print

# Perceptually ordered colorblind-safe OrRd sequential scale for Shapley share (0%..30%).
HEAT_STOPS: list[tuple[float, tuple[int, int, int]]] = [
    (0.00, (247, 247, 250)),  # #f7f7fa  near-zero cool neutral
    (0.03, (254, 240, 217)),  # #fef0d9  very light cream
    (0.08, (253, 212, 158)),  # #fdd49e  warm apricot
    (0.14, (253, 187, 132)),  # #fdbb84  amber
    (0.20, (252, 141, 89)),   # #fc8d59  vermilion
    (0.26, (227, 74, 51)),    # #e34a33  strong red-orange
    (0.32, (179, 0, 0)),      # #b30000  deep crimson
]
HEAT_MAX = 0.30


def _lerp_rgb(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return (
        int(round(a[0] + (b[0] - a[0]) * t)),
        int(round(a[1] + (b[1] - a[1]) * t)),
        int(round(a[2] + (b[2] - a[2]) * t)),
    )


def heat_color(share: float) -> tuple[str, str, str, str]:
    """Return `(fill_hex, stroke_hex, ink_hex, muted_ink_hex)` for a Shapley share in [0, 1]."""
    val = max(0.0, min(HEAT_MAX, share))
    rgb = HEAT_STOPS[-1][1]
    for (s0, c0), (s1, c1) in zip(HEAT_STOPS, HEAT_STOPS[1:]):
        if val <= s1:
            t = 0.0 if s1 <= s0 else (val - s0) / (s1 - s0)
            rgb = _lerp_rgb(c0, c1, t)
            break
    fill_hex = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    # Darken slightly for crisp card borders.
    stroke_rgb = (
        max(0, int(rgb[0] * 0.70)),
        max(0, int(rgb[1] * 0.68)),
        max(0, int(rgb[2] * 0.68)),
    )
    if val < 0.02:
        stroke_hex = "#b8bcc8"
    else:
        stroke_hex = f"#{stroke_rgb[0]:02x}{stroke_rgb[1]:02x}{stroke_rgb[2]:02x}"
    # WCAG relative luminance check for dark vs white text.
    lum = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255.0
    if lum < 0.48:
        ink_hex = "#ffffff"
        muted_hex = "#fde8e2"
    else:
        ink_hex = "#1e1d26"
        muted_hex = "#4b4a59"
    return fill_hex, stroke_hex, ink_hex, muted_hex


def text(
    svg: SvgBuilder,
    x: float,
    y: float,
    content: str,
    max_w: float,
    size: float = 15.5,
    fill: str = INK,
    anchor: str = "start",
    weight: int = 400,
    mono: bool = False,
) -> None:
    if size < MIN_FONT:
        raise ValueError(f"font {size} is below the print minimum {MIN_FONT} for {content!r}")
    svg.label(x, y, content, max_w, size=size, mono=mono, fill=fill, anchor=anchor, weight=weight)


def fmt_pct(share: float, signed: bool = False) -> str:
    pct = share * 100.0
    if abs(pct) < 0.05:
        return "0.0%"
    if signed and pct > 0:
        return f"+{pct:.1f}%"
    return f"{pct:.1f}%"


def heat_card(
    svg: SvgBuilder,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    share: float,
    lines: list[str],
    *,
    hatched: bool = False,
    title_size: float = 16.5,
    pct_size: float = 19.5,
    sub_size: float = 15.0,
    tag: str | None = None,
) -> None:
    fill_hex, stroke_hex, ink_hex, muted_hex = heat_color(share)
    dash = ' stroke-dasharray="6 4"' if hatched else ""
    stroke_w = "2.1" if hatched else "1.8"
    svg.add(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="9" '
        f'fill="{fill_hex}" stroke="{stroke_hex}" stroke-width="{stroke_w}"{dash} filter="url(#card-shadow)" />'
    )
    if hatched:
        pat_id = "hatch-light" if ink_hex == "#ffffff" else "hatch-dark"
        svg.add(
            f'<rect x="{x + 1:.1f}" y="{y + 1:.1f}" width="{w - 2:.1f}" height="{h - 2:.1f}" '
            f'rx="8" fill="url(#{pat_id})" pointer-events="none" />'
        )

    pct_str = fmt_pct(share)
    pct_w = approx_text_width(pct_str, pct_size, mono=True) + 6
    text(
        svg,
        x + w - 10,
        y + 25,
        pct_str,
        pct_w + 10,
        size=pct_size,
        fill=ink_hex,
        anchor="end",
        weight=700,
        mono=True,
    )
    title_max_w = w - 22 - pct_w
    text(svg, x + 11, y + 25, title, title_max_w, size=title_size, fill=ink_hex, weight=700)

    if tag:
        tw = approx_text_width(tag, 15.0, mono=True) + 12
        tx = x + w - 10 - tw
        ty = y + h - 28
        tag_fill = "rgba(255,255,255,0.22)" if ink_hex == "#ffffff" else "rgba(30,29,38,0.08)"
        svg.add(
            f'<rect x="{tx:.1f}" y="{ty:.1f}" width="{tw:.1f}" height="20" rx="5" '
            f'fill="{tag_fill}" stroke="{stroke_hex}" stroke-width="1" />'
        )
        text(svg, tx + tw / 2, ty + 14.5, tag, tw - 4, size=15.0, fill=ink_hex, anchor="middle", weight=600, mono=True)

    for idx, line_txt in enumerate(lines):
        ly = y + 48 + idx * 19.5
        avail_w = w - 20
        text(svg, x + 11, ly, line_txt, avail_w, size=sub_size, fill=muted_hex, weight=500)


def load_data(split: str) -> tuple[dict, dict, dict]:
    attr = json.loads((EVIDENCE_DIR / f"specialist_tier1_error_attribution_{split}.json").read_text(encoding="utf-8"))
    fid = json.loads((EVIDENCE_DIR / f"specialist_tier1_fidelity_full_{split}.json").read_text(encoding="utf-8"))
    surv = json.loads((EVIDENCE_DIR / f"survival_2x2_spawn_ablation_{split}.json").read_text(encoding="utf-8"))

    # Strict integrity checks before drawing a single pixel.
    assert abs(attr["efficiency_check_abs_diff"]) < 1e-6, attr["efficiency_check_abs_diff"]
    share_sum = sum(f["shapley_any_share"] for f in attr["factors"])
    assert abs(share_sum - 1.0) < 1e-3, f"Shapley shares do not sum to 1.0: {share_sum}"
    gt = attr["group_totals"]
    assert abs((gt["simulated_total_share"] + gt["unsimulated_total_share"]) - 1.0) < 1e-3
    return attr, fid, surv


def build_svg(attr: dict, fid: dict, surv: dict, split_label: str) -> str:
    factors = {f["factor"]: f for f in attr["factors"]}
    origins = {o["origin"]: o for o in fid["error_36f"]["origin_breakdown"]}
    cells = {c["cell"]: c for c in surv["cells"]}
    gt = attr["group_totals"]

    svg = SvgBuilder(W, H)
    svg.defs()
    # Add diagonal hatch patterns and heat colorbar linear gradient.
    grad_stops = "\n".join(
        f'    <stop offset="{min(100.0, s / HEAT_MAX * 100.0):.1f}%" '
        f'stop-color="#{r:02x}{g:02x}{b:02x}" />'
        for s, (r, g, b) in HEAT_STOPS
        if s <= HEAT_MAX + 0.02
    )
    svg.add(
        f"""  <defs>
    <pattern id="hatch-dark" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <line x1="0" y1="0" x2="0" y2="10" stroke="#7c2d3a" stroke-opacity="0.16" stroke-width="2.2" />
    </pattern>
    <pattern id="hatch-light" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <line x1="0" y1="0" x2="0" y2="10" stroke="#ffffff" stroke-opacity="0.22" stroke-width="2.2" />
    </pattern>
    <pattern id="hatch-bg" width="12" height="12" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <line x1="0" y1="0" x2="0" y2="12" stroke="#9e3b49" stroke-opacity="0.09" stroke-width="2" />
    </pattern>
    <linearGradient id="heat-grad" x1="0%" y1="0%" x2="100%" y2="0%">
{grad_stops}
    </linearGradient>
  </defs>"""
    )
    svg.style_block()
    svg.add(f'<rect width="{W}" height="{H}" fill="#ffffff" />')

    # =========================================================================
    # Top strip: outline key (left) + continuous heatmap colorbar (right)
    # =========================================================================
    # Solid vs hatched key
    svg.add('<rect x="8" y="10" width="22" height="18" rx="4" fill="#f2f4f8" stroke="#4f5b73" stroke-width="2" />')
    text(svg, 37, 24, "Simulated (solid)", 160, size=15.5, fill=INK, weight=600)
    svg.add(
        '<rect x="200" y="10" width="22" height="18" rx="4" fill="#fdf2f3" '
        'stroke="#9e3b49" stroke-width="2" stroke-dasharray="4 2.5" />'
    )
    svg.add('<rect x="201" y="11" width="20" height="16" rx="3" fill="url(#hatch-dark)" />')
    text(svg, 229, 24, "Not simulated (hatched)", 215, size=15.5, fill=INK, weight=600)

    # Colorbar on the right
    cb_x, cb_y, cb_w, cb_h = 772.0, 9.0, 340.0, 16.0
    text(svg, cb_x - 12, 22.5, "36-frame error share:", 190, size=15.5, fill=MUTED, anchor="end", weight=600)
    svg.add(
        f'<rect x="{cb_x}" y="{cb_y}" width="{cb_w}" height="{cb_h}" rx="4" '
        f'fill="url(#heat-grad)" stroke="#9a99ab" stroke-width="1.2" />'
    )
    for tick_pct in (0, 10, 20, 30):
        tx = cb_x + cb_w * (tick_pct / 30.0)
        anchor = "start" if tick_pct == 0 else ("end" if tick_pct == 30 else "middle")
        lbl = f"{tick_pct}%" if tick_pct < 30 else "30%+"
        text(svg, tx, cb_y + cb_h + 15.5, lbl, 48, size=15.0, fill=MUTED, anchor=anchor, weight=600, mono=True)

    # =========================================================================
    # Main two-panel architecture heatmap (y = 54..438)
    # =========================================================================
    top, main_h = 54.0, 384.0

    # ---- Left panel: SIMULATED ----------------------------------------------
    lx, lw = 6.0, 750.0
    svg.add(
        f'<rect x="{lx}" y="{top}" width="{lw}" height="{main_h}" rx="12" '
        f'fill="#f9fafc" stroke="#5c6982" stroke-width="2.1" />'
    )
    # Header chip + summary
    svg.add(f'<rect x="{lx + 10}" y="{top + 9}" width="114" height="26" rx="6" fill="#3a465c" />')
    text(svg, lx + 67, top + 27, "SIMULATED", 104, size=15.0, fill="#ffffff", anchor="middle", weight=700)
    sim_pct = fmt_pct(gt["simulated_total_share"])
    net_pct = fmt_pct(gt["simulated_learned_networks_share"])
    bk_pct = fmt_pct(gt["fixed_geometry_bookkeeping_share"])
    text(
        svg,
        lx + 134,
        top + 27,
        f"7 learned networks ({net_pct}) + fixed bookkeeping ({bk_pct}) = {sim_pct}",
        lw - 148,
        size=15.5,
        fill="#3a465c",
        weight=600,
    )

    # Inner rollout loop frame around the 7 learned modules
    loop_x, loop_y, loop_w, loop_h = lx + 12, top + 44, lw - 52, 232.0
    svg.add(
        f'<rect x="{loop_x}" y="{loop_y}" width="{loop_w}" height="{loop_h}" rx="10" '
        f'fill="#ffffff" stroke="#b9c0d0" stroke-width="1.5" />'
    )

    # Row 1: Player, Free Flight (HNN), Pattern Rectangles
    r1_y, r1_h = loop_y + 10, 95.0
    gap1 = 10.0
    c1_w = (loop_w - 20 - 2 * gap1) / 3.0
    x1_0 = loop_x + 10
    x1_1 = x1_0 + c1_w + gap1
    x1_2 = x1_1 + c1_w + gap1

    f_player = factors["player"]
    f_flight = factors["flight"]
    f_rects = factors["rects"]
    p_drift = fid["nostop_36f_position_error"]["player_mean_px"]

    heat_card(
        svg,
        x1_0,
        r1_y,
        c1_w,
        r1_h,
        "Player",
        f_player["shapley_any_share"],
        [
            f"36f drift: {p_drift:.4f} px",
            f"38 params · {fmt_pct(f_player['shapley_pos_share'])} pos.",
        ],
    )
    heat_card(
        svg,
        x1_1,
        r1_y,
        c1_w,
        r1_h,
        "Enemy Flight",
        f_flight["shapley_any_share"],
        [
            f"{fmt_pct(f_flight['shapley_pos_share'])} of pos. drift",
            f"act. rate: {fmt_pct(f_flight['cond_shapley_err_rate'])}",
        ],
    )
    heat_card(
        svg,
        x1_2,
        r1_y,
        c1_w,
        r1_h,
        "Rectangles",
        f_rects["shapley_any_share"],
        [
            f"{fmt_pct(f_rects['shapley_pos_share'])} of pos. drift",
            f"act. rate: {fmt_pct(f_rects['cond_shapley_err_rate'])}",
        ],
    )

    # Clean bus connector from the 3 Row-1 cards to the 4 Row-2 cards (no arrows hitting seams)
    r2_y, r2_h = r1_y + r1_h + 18, 98.0
    gap2 = 9.0
    c2_w = (loop_w - 20 - 3 * gap2) / 4.0
    bus_y = r1_y + r1_h + 8.5
    r1_centers = [x1_0 + c1_w / 2, x1_1 + c1_w / 2, x1_2 + c1_w / 2]
    r2_centers = [loop_x + 10 + i * (c2_w + gap2) + c2_w / 2 for i in range(4)]
    bus_x0 = min(r1_centers[0], r2_centers[0])
    bus_x1 = max(r1_centers[-1], r2_centers[-1])
    svg.add(
        f'<line x1="{bus_x0:.1f}" y1="{bus_y:.1f}" x2="{bus_x1:.1f}" y2="{bus_y:.1f}" '
        f'stroke="#8e8d9e" stroke-width="1.6" />'
    )
    for cx in r1_centers:
        svg.add(
            f'<line x1="{cx:.1f}" y1="{r1_y + r1_h:.1f}" x2="{cx:.1f}" y2="{bus_y:.1f}" '
            f'stroke="#8e8d9e" stroke-width="1.6" />'
        )
    for cx in r2_centers:
        svg.arrow([(cx, bus_y), (cx, r2_y)], stream=False, dashed=False)

    # Row 2: Kamikaze Clock, Rebound, Pair Collision, Blast Lifecycle
    row2_specs = [
        (
            "Kamikaze",
            factors["kamikaze_rate"],
            [
                f"{fmt_pct(factors['kamikaze_rate']['shapley_pos_share'])} pos.",
                f"act. rate: {fmt_pct(factors['kamikaze_rate']['cond_shapley_err_rate'])}",
            ],
        ),
        (
            "Rebound",
            factors["rebound"],
            [
                f"{fmt_pct(factors['rebound']['shapley_pos_share'])} pos.",
                f"act. rate: {fmt_pct(factors['rebound']['cond_shapley_err_rate'])}",
            ],
        ),
        (
            "Collision",
            factors["pair_collision"],
            [
                f"{fmt_pct(factors['pair_collision']['shapley_fa_share'])} false al.",
                f"act. rate: {fmt_pct(factors['pair_collision']['cond_shapley_err_rate'])}",
            ],
        ),
        (
            "Lifecycle",
            factors["lifecycle"],
            [
                f"{fmt_pct(factors['lifecycle']['shapley_miss_share'])} misses",
                f"act. rate: {fmt_pct(factors['lifecycle']['cond_shapley_err_rate'])}",
            ],
        ),
    ]
    for i, (title, fdict, sublines) in enumerate(row2_specs):
        cx = loop_x + 10 + i * (c2_w + gap2)
        heat_card(
            svg,
            cx,
            r2_y,
            c2_w,
            r2_h,
            title,
            fdict["shapley_any_share"],
            sublines,
            title_size=15.5,
            pct_size=17.5,
            sub_size=15.0,
        )

    # Dashed 36-frame loop arrow in the right gutter of the Simulated panel (echoes Fig. 1)
    gx = loop_x + loop_w + 15
    svg.arrow(
        [
            (loop_x + loop_w, r2_y + r2_h / 2),
            (gx, r2_y + r2_h / 2),
            (gx, r1_y + r1_h / 2),
            (loop_x + loop_w, r1_y + r1_h / 2),
        ],
        stream=False,
        dashed=True,
    )
    gy = (r1_y + r1_h / 2 + r2_y + r2_h / 2) / 2
    svg.add(f'<g transform="rotate(-90 {gx + 14:.1f} {gy:.1f})">')
    text(svg, gx + 14, gy + 5, "36 frames (t to t+1)", 175, size=15.0, fill=STREAM, anchor="middle", weight=600)
    svg.add("</g>")

    # Sub-area 2: Fixed Geometry & Bookkeeping card (full width inside Simulated)
    f_bk = factors["fixed_geometry_bookkeeping"]
    bk_y, bk_h = loop_y + loop_h + 12, 84.0
    heat_card(
        svg,
        loop_x,
        bk_y,
        lw - 24,
        bk_h,
        "Fixed Geometry & Bookkeeping (non-neural residual)",
        f_bk["shapley_any_share"],
        [
            f"{fmt_pct(f_bk['shapley_fa_share'])} of false alarms · {fmt_pct(f_bk['shapley_timing_share'])} of >1f timing · {fmt_pct(f_bk['shapley_pos_share'])} of pos. drift",
            "dying-enemy 1-frame lag, sync vs. seq. pair order, omitted wall crush",
        ],
        title_size=16.5,
        pct_size=20.0,
        sub_size=15.0,
    )

    # ---- Right panel: NOT SIMULATED -----------------------------------------
    rx, rw = lx + lw + 14, W - (lx + lw + 14) - 6
    svg.add(
        f'<rect x="{rx}" y="{top}" width="{rw}" height="{main_h}" rx="12" '
        f'fill="#fdf7f7" stroke="#9e3b49" stroke-width="2.1" stroke-dasharray="8 5" />'
    )
    svg.add(
        f'<rect x="{rx + 1}" y="{top + 1}" width="{rw - 2}" height="{main_h - 2}" rx="11" '
        f'fill="url(#hatch-bg)" pointer-events="none" />'
    )
    svg.add(f'<rect x="{rx + 10}" y="{top + 9}" width="150" height="26" rx="6" fill="#9e3b49" />')
    text(svg, rx + 85, top + 27, "NOT SIMULATED", 140, size=15.0, fill="#ffffff", anchor="middle", weight=700)
    text(
        svg,
        rx + rw - 12,
        top + 27,
        f"{fmt_pct(gt['unsimulated_total_share'])} of errors",
        rw - 172,
        size=15.5,
        fill="#7c2432",
        anchor="end",
        weight=700,
    )

    f_sp = factors["spawns"]
    f_spd = factors["speed_escalation"]
    f_np = factors["new_patterns"]
    spawn_miss_rate = origins["enemy_spawned_in_window"]["miss_rate"]
    pat_miss_rate = origins["pattern_changed_in_window"]["miss_rate"]

    ux, uw = rx + 12, rw - 24
    sp_y, sp_h = top + 46, 134.0
    heat_card(
        svg,
        ux,
        sp_y,
        uw,
        sp_h,
        "New Enemy Spawns",
        f_sp["shapley_any_share"],
        [
            f"{fmt_pct(f_sp['shapley_miss_share'])} of all missed hits",
            f"{fmt_pct(spawn_miss_rate)} miss rate on spawned killer",
            "no spawn timer or RNG in Tier 3",
            "largest single error source",
        ],
        hatched=True,
        title_size=16.5,
        pct_size=21.0,
        sub_size=15.0,
    )

    spd_y, spd_h = sp_y + sp_h + 14, 86.0
    heat_card(
        svg,
        ux,
        spd_y,
        uw,
        spd_h,
        "Speed Escalation",
        f_spd["shapley_any_share"],
        [
            f"{fmt_pct(f_spd['shapley_pos_share'])} of 36f pos. drift",
            "game speed held fixed for 36f",
        ],
        hatched=True,
        title_size=16.0,
        pct_size=19.0,
        sub_size=15.0,
    )

    np_y, np_h = spd_y + spd_h + 14, bk_y + bk_h - (spd_y + spd_h + 14)
    heat_card(
        svg,
        ux,
        np_y,
        uw,
        np_h,
        "New Patterns",
        f_np["shapley_any_share"],
        [
            f"{fmt_pct(pat_miss_rate)} miss rate on new pattern",
            f"active in {fmt_pct(f_np['active_fraction'])} of windows",
        ],
        hatched=True,
        title_size=16.0,
        pct_size=19.0,
        sub_size=15.0,
    )

    # =========================================================================
    # Middle band: 100% stacked attribution bar (y = 450..510)
    # =========================================================================
    bar_title_y = 466.0
    n_cases = attr["cases"]
    n_errs = attr["baseline_36f"]["total_errors"]
    err_rate_pct = attr["baseline_36f"]["error_rate"] * 100.0
    text(
        svg,
        8,
        bar_title_y,
        f"100% Error Attribution Split ({n_errs:,} errors / {n_cases:,} {split_label} rollouts = {err_rate_pct:.2f}% error rate; exact 10-factor Shapley)",
        W - 16,
        size=15.5,
        fill=INK,
        weight=700,
    )
    bar_x, bar_y, bar_w, bar_h = 6.0, 475.0, W - 12.0, 34.0
    w_net = bar_w * gt["simulated_learned_networks_share"]
    w_bk = bar_w * gt["fixed_geometry_bookkeeping_share"]
    w_unsim = bar_w - w_net - w_bk

    svg.add(
        f'<clipPath id="bar-clip"><rect x="{bar_x}" y="{bar_y}" width="{bar_w}" height="{bar_h}" rx="7" /></clipPath>'
    )
    svg.add('<g clip-path="url(#bar-clip)">')
    svg.add(f'<rect x="{bar_x:.1f}" y="{bar_y}" width="{w_net:.1f}" height="{bar_h}" fill="#f5a76c" />')
    svg.add(f'<rect x="{bar_x + w_net:.1f}" y="{bar_y}" width="{w_bk:.1f}" height="{bar_h}" fill="#de5c41" />')
    svg.add(f'<rect x="{bar_x + w_net + w_bk:.1f}" y="{bar_y}" width="{w_unsim:.1f}" height="{bar_h}" fill="#a82624" />')
    svg.add(
        f'<rect x="{bar_x + w_net + w_bk:.1f}" y="{bar_y}" width="{w_unsim:.1f}" height="{bar_h}" fill="url(#hatch-light)" />'
    )
    # Crisp white dividers
    svg.add(f'<line x1="{bar_x + w_net:.1f}" y1="{bar_y}" x2="{bar_x + w_net:.1f}" y2="{bar_y + bar_h}" stroke="#ffffff" stroke-width="2" />')
    svg.add(f'<line x1="{bar_x + w_net + w_bk:.1f}" y1="{bar_y}" x2="{bar_x + w_net + w_bk:.1f}" y2="{bar_y + bar_h}" stroke="#ffffff" stroke-width="2" />')
    svg.add("</g>")
    svg.add(
        f'<rect x="{bar_x}" y="{bar_y}" width="{bar_w}" height="{bar_h}" rx="7" fill="none" stroke="#6a6978" stroke-width="1.3" />'
    )

    text(
        svg,
        bar_x + w_net / 2,
        bar_y + 22.5,
        f"Learned networks: {net_pct}",
        w_net - 12,
        size=15.5,
        fill="#1e1d26",
        anchor="middle",
        weight=700,
    )
    text(
        svg,
        bar_x + w_net + w_bk / 2,
        bar_y + 22.5,
        f"Bookkeeping: {bk_pct}",
        w_bk - 10,
        size=15.5,
        fill="#ffffff",
        anchor="middle",
        weight=700,
    )
    text(
        svg,
        bar_x + w_net + w_bk + w_unsim / 2,
        bar_y + 22.5,
        f"Not simulated: {fmt_pct(gt['unsimulated_total_share'])}",
        w_unsim - 10,
        size=15.5,
        fill="#ffffff",
        anchor="middle",
        weight=700,
    )

    # =========================================================================
    # Bottom band: 2x2 Uncapped Survival Strip (y = 524..690)
    # =========================================================================
    sx, sy, sw, sh = 6.0, 524.0, W - 12.0, 166.0
    svg.add(
        f'<rect x="{sx}" y="{sy}" width="{sw}" height="{sh}" rx="11" '
        f'fill="#fafafc" stroke="#8e94a5" stroke-width="1.6" />'
    )
    n_games = surv["games_per_cell"]
    text(
        svg,
        sx + 14,
        sy + 24,
        f"2×2 Uncapped Survival Strip ({n_games} {split_label} games, 0/{n_games} capped, identical clearance cost, no spawn table)",
        sw - 28,
        size=16.0,
        fill=INK,
        weight=700,
    )

    c_ef = cells["exact_with_foresight"]
    c_en = cells["exact_no_foresight"]
    c_lf = cells["learned_with_foresight"]
    c_ln = cells["learned_no_foresight"]
    c_dep = cells.get("learned_deployed_spawn_table")

    # 2x2 Shapley decomposition of the mean survival gap (c_ef - c_ln)
    total_gap = c_ef["mean"] - c_ln["mean"]
    dyn_effect = 0.5 * ((c_ef["mean"] - c_lf["mean"]) + (c_en["mean"] - c_ln["mean"]))
    fore_effect = 0.5 * ((c_ef["mean"] - c_en["mean"]) + (c_lf["mean"] - c_ln["mean"]))
    dyn_share = dyn_effect / total_gap if total_gap > 0 else 0.0
    fore_share = fore_effect / total_gap if total_gap > 0 else 0.0

    # Horizontal bars on left; crisp summary takeaway box on right with generous gutter.
    bar_left = sx + 204
    bar_max_w = 408.0
    max_val = max(c_ef["mean"], c_en["mean"], c_lf["mean"], c_ln["mean"]) * 1.04
    rows_2x2 = [
        ("Exact + foresight", c_ef, "#3b5b92", False),
        ("Exact, no foresight", c_en, "#7d9bc9", True),
        ("Tier 1.1 + foresight", c_lf, "#d95f3b", False),
        ("Tier 1.1, no foresight", c_ln, "#f2a679", True),
    ]
    for idx, (label, cell, color, is_nofore) in enumerate(rows_2x2):
        ry = sy + 40 + idx * 30.0
        text(svg, sx + 14, ry + 17, label, 186, size=15.0, fill=INK, weight=600)
        bw_val = max(6.0, bar_max_w * (cell["mean"] / max_val))
        dash = ' stroke-dasharray="5 3"' if is_nofore else ""
        svg.add(
            f'<rect x="{bar_left:.1f}" y="{ry + 2:.1f}" width="{bw_val:.1f}" height="21" rx="4" '
            f'fill="{color}" stroke="#3a3d4a" stroke-width="1.0"{dash} />'
        )
        # Median diamond marker inside/along bar
        med_x = bar_left + bar_max_w * (cell["median"] / max_val)
        cy_d = ry + 12.5
        svg.add(
            f'<polygon points="{med_x:.1f},{cy_d - 5:.1f} {med_x + 5:.1f},{cy_d:.1f} '
            f'{med_x:.1f},{cy_d + 5:.1f} {med_x - 5:.1f},{cy_d:.1f}" '
            f'fill="#ffffff" stroke="#1e1d26" stroke-width="1.3" />'
        )
        val_txt = f"{cell['mean'] / 1000.0:.1f}k (med {cell['median'] / 1000.0:.1f}k)"
        text(
            svg,
            bar_left + bw_val + 9,
            ry + 17.5,
            val_txt,
            200,
            size=15.0,
            fill=INK,
            weight=600,
            mono=True,
        )

    # Right callout summary box inside survival strip
    bx, by, bw_box, bh_box = sx + sw - 284, sy + 38, 270.0, 118.0
    svg.add(
        f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_box:.1f}" height="{bh_box:.1f}" rx="8" '
        f'fill="#ffffff" stroke="#c3c7d4" stroke-width="1.4" />'
    )
    text(svg, bx + 11, by + 22, "Mean Survival Gap Split", bw_box - 22, size=15.5, fill=INK, weight=700)
    text(
        svg,
        bx + 11,
        by + 45,
        f"Dynamics + bookk.: {dyn_share * 100.0:.1f}%",
        bw_box - 22,
        size=15.0,
        fill="#b83227",
        weight=700,
    )
    text(
        svg,
        bx + 11,
        by + 66,
        f"Spawn/pat. foresight: {fore_share * 100.0:.1f}%",
        bw_box - 22,
        size=15.0,
        fill="#3b5b92",
        weight=700,
    )
    if c_dep is not None:
        text(
            svg,
            bx + 11,
            by + 88,
            f"Deployed w/ table: {c_dep['mean'] / 1000.0:.1f}k",
            bw_box - 22,
            size=15.0,
            fill=MUTED,
            weight=600,
        )
    # Matching SVG median diamond key inside callout box
    dx_k, dy_k = bx + 16.0, by + 103.5
    svg.add(
        f'<polygon points="{dx_k:.1f},{dy_k - 5:.1f} {dx_k + 5:.1f},{dy_k:.1f} '
        f'{dx_k:.1f},{dy_k + 5:.1f} {dx_k - 5:.1f},{dy_k:.1f}" '
        f'fill="#ffffff" stroke="#1e1d26" stroke-width="1.3" />'
    )
    text(
        svg,
        bx + 27,
        by + 108.5,
        "marks median survival",
        bw_box - 36,
        size=15.0,
        fill=MUTED,
        weight=400,
    )

    return svg.render()


def png_size(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG file"
    return struct.unpack(">II", header[16:24])


def render_vector_pdf(svg_path: Path, pdf_path: Path) -> bool:
    nix_bin = shutil.which("nix")
    rsvg_bin = shutil.which("rsvg-convert")
    size = [
        "-f",
        "pdf1.5",
        "-w",
        f"{PRINT_WIDTH_PT:.1f}pt",
        "-h",
        f"{PRINT_WIDTH_PT * H / W:.1f}pt",
        "--page-width",
        f"{PRINT_WIDTH_PT:.1f}pt",
        "--page-height",
        f"{PRINT_WIDTH_PT * H / W:.1f}pt",
        str(svg_path),
        "-o",
        str(pdf_path),
    ]
    env = os.environ.copy()
    env["SOURCE_DATE_EPOCH"] = "0"
    with tempfile.TemporaryDirectory() as tmpdir:
        if nix_bin:
            plex = subprocess.run(
                [nix_bin, "eval", "--raw", "nixpkgs#ibm-plex.outPath"],
                capture_output=True,
                text=True,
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("test", "val"), default="test")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    attr, fid, surv = load_data(args.split)
    split_label = "held-out test" if args.split == "test" else "validation"

    suffix = "" if args.split == "test" else f"_{args.split}"
    svg_path = FIG_DIR / f"{NAME}{suffix}.svg"
    png_path = FIG_DIR / f"{NAME}{suffix}.png"
    svg_path.write_text(build_svg(attr, fid, surv, split_label), encoding="utf-8")
    png_path.unlink(missing_ok=True)

    os.environ["PANGOCAIRO_BACKEND"] = "fc"
    nix_bin = shutil.which("nix")
    if nix_bin:
        subprocess.run([nix_bin, "build", "--no-link", "nixpkgs#ibm-plex"], check=True)
    render_png_with_librsvg(svg_path, png_path, width=PNG_WIDTH)
    width, height = png_size(png_path)
    assert width == PNG_WIDTH, f"unexpected PNG width {width}"

    if args.split == "test":
        shutil.copyfile(png_path, PAPER_FIG_DIR / png_path.name)
        pdf_path = PAPER_FIG_DIR / f"{NAME}.pdf"
        pdf_path.unlink(missing_ok=True)
        assert render_vector_pdf(svg_path, pdf_path), "could not write vector PDF"
        print(f"Wrote {svg_path.relative_to(ROOT)}, {png_path.relative_to(ROOT)} ({width}x{height}), and {pdf_path.relative_to(ROOT)}")
    else:
        print(f"Wrote validation preview {svg_path.relative_to(ROOT)} and {png_path.relative_to(ROOT)} ({width}x{height})")


if __name__ == "__main__":
    main()
