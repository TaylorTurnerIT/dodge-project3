#!/usr/bin/env python3
"""Generate publication-grade Torch Canvas style architecture SVGs and PNGs.

Produces reproducible 1:1 comparable architecture diagrams for:
1. SpecialistHNNPlanner  (docs/figures/arch_specialist_hnn.{svg,png})
2. ExactLookaheadPlanner (docs/figures/arch_exact_lookahead.{svg,png})

Also constructs and round-trip verifies a Torch Canvas `#zip=` URL for the
standalone PyTorch `Physics` (4,738-parameter) port-Hamiltonian module.
"""

from __future__ import annotations

import base64
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_JSON = ROOT / "models" / "specialist_hnn_events.json"
FIG_DIR = ROOT / "docs" / "figures"

VIEWBOX_W = 1680
VIEWBOX_H = 1280
PNG_WIDTH = 2200

FONT_SANS = '"IBM Plex Sans", "IBM Plex Math", system-ui, -apple-system, "Segoe UI", sans-serif'
FONT_MONO = '"IBM Plex Mono", "IBM Plex Math", ui-monospace, "SF Mono", Menlo, monospace'

# Authentic Torch Canvas semantic palette (light publication theme from src.html).
PALETTE: dict[str, tuple[str, str, str]] = {
    "blk": ("#f1effa", "#776bc6", "#3b3275"),
    "lin": ("#e9f5ed", "#86c29a", "#2d6a43"),
    "conv": ("#e6f4f6", "#7bbcc6", "#1f5f69"),
    "norm": ("#e8eefc", "#93a9e6", "#33509c"),
    "act": ("#fce8d9", "#e2a57c", "#994d1d"),
    "proj": ("#fbe9ef", "#d998ad", "#8c3452"),
    "func": ("#f0eff5", "#b8b7c8", "#4a4958"),
    "panel": ("#ffffff", "#8e8d9e", "#24232e"),
    "panel_blk": ("#ffffff", "#776bc6", "#3b3275"),
    "panel_lin": ("#ffffff", "#86c29a", "#2d6a43"),
    "panel_conv": ("#ffffff", "#7bbcc6", "#1f5f69"),
    "panel_norm": ("#ffffff", "#93a9e6", "#33509c"),
    "panel_act": ("#ffffff", "#e2a57c", "#994d1d"),
    "panel_proj": ("#ffffff", "#d998ad", "#8c3452"),
}

CANVAS_BG = "#f4f4f8"
GRID_DOT = "#d9d8e4"
HEADER_BG = "#fafafd"
BORDER_LINE = "#dfdee8"
INK = "#24232e"
MUTED = "#6c6b7d"
EDGE = "#8e8d9e"
STREAM = "#7467d4"


STANDALONE_PHYSICS_PY = '''import torch
import torch.nn as nn
import torch.nn.functional as F


class PotentialNet(nn.Module):
    """Port-Hamiltonian potential U(q_enemy - q_player, kind): 4,737 params."""

    def __init__(self, kinds=5, width=64):
        super().__init__()
        self.kinds = kinds
        self.net = nn.Sequential(
            nn.Linear(2 + kinds, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class Physics(nn.Module):
    """Specialist HNN enemy physics (4,738 trainable params)."""

    def __init__(self, kinds=5, width=64):
        super().__init__()
        self.kinds = kinds
        self.potential = PotentialNet(kinds=kinds, width=width)
        self.raw_gamma = nn.Parameter(torch.full((1,), -3.0))

    def forward(self, offset, kind_onehot, v, rate):
        offset = offset.requires_grad_(True)
        features = torch.cat([offset / 64.0, kind_onehot], dim=-1)
        energy = self.potential(features)
        (grad,) = torch.autograd.grad(energy.sum(), offset, create_graph=True)
        force = -grad
        gamma = F.softplus(self.raw_gamma)
        v_next = v + force - gamma * v
        q_next = offset + rate * v_next
        return q_next, v_next


if __name__ == "__main__":
    model = Physics()
    offset = torch.randn(8, 2)
    kind_onehot = torch.zeros(8, 5)
    kind_onehot[:, 0] = 1.0
    v = torch.randn(8, 2)
    rate = torch.ones(8, 1)
    q_next, v_next = model(offset, kind_onehot, v, rate)
'''


@dataclass(frozen=True)
class ModelSummary:
    physics_params: int
    collision_params: int
    gamma: float
    one_minus_gamma: float
    blast_start: float
    blast_rate: float
    blast_peak: float
    kamikaze_accel: float
    kamikaze_rate_step: float
    kamikaze_radius: float
    rect_sh_step: float
    rect_lethal_at: float
    spawn_points: int
    spawn_radius: float


def load_verified_summary() -> ModelSummary:
    """Load and verify model parameter counts and empirical constants from JSON."""
    raw = json.loads(MODEL_JSON.read_text(encoding="utf-8"))

    phys_layers = raw["layers"]
    phys_linear_params = sum(
        len(layer["weights"]) * len(layer["weights"][0]) + len(layer["bias"])
        for layer in phys_layers
    )
    physics_params = phys_linear_params + 1  # +1 scalar raw_gamma
    assert physics_params == 4738, f"Expected 4738 physics params, got {physics_params}"

    coll_layers = raw["collision"]["layers"]
    collision_params = sum(
        len(layer["weights"]) * len(layer["weights"][0]) + len(layer["bias"])
        for layer in coll_layers
    )
    assert collision_params == 1441, f"Expected 1441 collision params, got {collision_params}"

    gamma = float(raw["gamma"])
    blast = raw["blast"]
    rect = raw["rect"]
    spawn = raw["spawn"]
    kami_acc = float(raw["kamikaze_acceleration"])
    kami_rate = raw["kamikaze_rate"]

    return ModelSummary(
        physics_params=physics_params,
        collision_params=collision_params,
        gamma=gamma,
        one_minus_gamma=1.0 - gamma,
        blast_start=float(blast["start"]),
        blast_rate=float(blast["rate"]),
        blast_peak=float(blast["peak"]),
        kamikaze_accel=kami_acc,
        kamikaze_rate_step=float(kami_rate["step"]),
        kamikaze_radius=float(kami_rate["radius"]),
        rect_sh_step=float(rect["sh_step"]),
        rect_lethal_at=float(rect["lethal_at"]),
        spawn_points=len(spawn["points"]),
        spawn_radius=float(spawn["radius"]),
    )


def esc(text: str) -> str:
    return html.escape(text, quote=True)


_SUB_SUP_RE = re.compile(r"(_\{[^}]+\}|\^\{[^}]+\})")
_MATH_ONLY_CHARS = frozenset("∈∇‖𝟙ΓΔσγ")


def strip_markup(text: str) -> str:
    return text.replace("_{", "").replace("^{", "").replace("}", "")


def approx_text_width(text: str, font_size: float, mono: bool = False) -> float:
    plain = strip_markup(text)
    factor = 0.61 if mono else 0.55
    return len(plain) * font_size * factor


def _esc_with_math(text: str) -> str:
    """Escape text and wrap math-only glyphs in explicit IBM Plex Math tspans."""
    out: list[str] = []
    buf: list[str] = []
    for ch in text:
        if ch in _MATH_ONLY_CHARS:
            if buf:
                out.append(esc("".join(buf)))
                buf.clear()
            out.append(
                f'<tspan font-family="IBM Plex Math, IBM Plex Sans" font-weight="400">{esc(ch)}</tspan>'
            )
        else:
            buf.append(ch)
    if buf:
        out.append(esc("".join(buf)))
    return "".join(out)


def format_rich_tspans(text: str, base_size: float) -> tuple[str, bool]:
    """Render `_{sub}`, `^{sup}`, and math glyphs cleanly as SVG <tspan> elements."""
    has_sub_sup = "_{" in text or "^{" in text
    has_math = any(ch in _MATH_ONLY_CHARS for ch in text)
    if not has_sub_sup and not has_math:
        return esc(text), False
    if not has_sub_sup:
        return _esc_with_math(text), False

    parts: list[str] = []
    tokens = _SUB_SUP_RE.split(text)
    sub_size = round(base_size * 0.76, 1)
    pending_shift = 0.0

    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("_{") and tok.endswith("}"):
            inner = _esc_with_math(tok[2:-1])
            dy = 2.6 - pending_shift
            parts.append(f'<tspan dy="{dy:.1f}" font-size="{sub_size}">{inner}</tspan>')
            pending_shift = 2.6
        elif tok.startswith("^{") and tok.endswith("}"):
            inner = _esc_with_math(tok[2:-1])
            dy = -3.4 - pending_shift
            parts.append(f'<tspan dy="{dy:.1f}" font-size="{sub_size}">{inner}</tspan>')
            pending_shift = -3.4
        else:
            rendered = _esc_with_math(tok)
            if pending_shift != 0.0:
                parts.append(f'<tspan dy="{-pending_shift:.1f}">{rendered}</tspan>')
                pending_shift = 0.0
            else:
                parts.append(rendered)
    return "".join(parts), True


class SvgBuilder:
    """Lightweight SVG builder emitting clean Torch Canvas styling."""

    def __init__(self, width: int = VIEWBOX_W, height: int = VIEWBOX_H) -> None:
        self.width = width
        self.height = height
        self.parts: list[str] = []

    def add(self, snippet: str) -> None:
        self.parts.append(snippet)

    def defs(self) -> None:
        self.add(
            f"""<defs>
  <pattern id="dot-grid" width="20" height="20" patternUnits="userSpaceOnUse">
    <circle cx="10" cy="10" r="1.25" fill="{GRID_DOT}" />
  </pattern>
  <filter id="card-shadow" x="-6%" y="-6%" width="112%" height="116%">
    <feDropShadow dx="0" dy="2" stdDeviation="3.5" flood-color="#181726" flood-opacity="0.06" />
  </filter>
  <filter id="pill-shadow" x="-10%" y="-15%" width="120%" height="140%">
    <feDropShadow dx="0" dy="1" stdDeviation="1.5" flood-color="#181726" flood-opacity="0.05" />
  </filter>
  <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{EDGE}" />
  </marker>
  <marker id="arrow-stream" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{STREAM}" />
  </marker>
</defs>"""
        )

    def style_block(self) -> None:
        self.add(
            f"""<style>
  .sans {{ font-family: {FONT_SANS}; }}
  .mono {{ font-family: {FONT_MONO}; }}
  .title {{ font-family: {FONT_SANS}; font-size: 20px; font-weight: 700; fill: {INK}; }}
  .subtitle {{ font-family: {FONT_SANS}; font-size: 12.5px; font-weight: 400; fill: {MUTED}; }}
  .sec-hdr {{ font-family: {FONT_SANS}; font-size: 14px; font-weight: 700; }}
  .node-hdr {{ font-family: {FONT_SANS}; font-size: 13px; font-weight: 600; }}
  .node-sub {{ font-family: {FONT_SANS}; font-size: 11px; font-weight: 400; }}
  .node-mono {{ font-family: {FONT_MONO}; font-size: 11px; font-weight: 500; }}
  .pill-txt {{ font-family: {FONT_MONO}; font-size: 10.5px; font-weight: 600; fill: {INK}; }}
  .edge-line {{ fill: none; stroke: {EDGE}; stroke-width: 1.65; stroke-linecap: round; stroke-linejoin: round; }}
  .stream-line {{ fill: none; stroke: {STREAM}; stroke-width: 1.9; stroke-linecap: round; stroke-linejoin: round; }}
  .loop-line {{ fill: none; stroke: {STREAM}; stroke-width: 1.8; stroke-dasharray: 6 4; stroke-linecap: round; stroke-linejoin: round; }}
</style>"""
        )

    def background(self) -> None:
        self.add(f'<rect width="{self.width}" height="{self.height}" fill="{CANVAS_BG}" />')
        self.add(f'<rect width="{self.width}" height="{self.height}" fill="url(#dot-grid)" />')

    def card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        kind: str,
        rx: float = 10,
        stroke_width: float = 1.5,
        shadow: bool = True,
    ) -> None:
        fill, stroke, _ = PALETTE[kind]
        filt = ' filter="url(#card-shadow)"' if shadow else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width:.2f}"{filt} />'
        )

    def text(
        self,
        x: float,
        y: float,
        content: str,
        cls: str = "node-hdr",
        fill: str | None = None,
        anchor: str = "start",
        size: float | None = None,
        weight: int | None = None,
    ) -> None:
        base_size = size if size is not None else (11.0 if "mono" in cls or "sub" in cls else 13.0)
        attrs = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'class="{cls}"', f'text-anchor="{anchor}"']
        if fill:
            attrs.append(f'fill="{fill}"')
        if size is not None:
            attrs.append(f'font-size="{size}"')
        if weight is not None:
            attrs.append(f'font-weight="{weight}"')
        rendered, preserve_ws = format_rich_tspans(content, base_size)
        if preserve_ws:
            attrs.append('xml:space="preserve"')
        self.add(f"<text {' '.join(attrs)}>{rendered}</text>")

    def chip(
        self,
        x: float,
        y: float,
        label: str,
        kind: str = "blk",
        mono: bool = False,
        height: float = 24,
        pad_x: float = 11,
        font_size: float = 11,
        solid: bool = False,
        bold: bool = True,
    ) -> float:
        fill, stroke, ink = PALETTE[kind]
        if solid:
            fill, ink = stroke, "#ffffff"
        w = approx_text_width(label, font_size, mono=mono) + 2 * pad_x
        rx = height / 2.0
        font_cls = "mono" if mono else "sans"
        fw = "600" if bold else "500"
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{height:.1f}" '
            f'rx="{rx:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1.3" />'
        )
        rendered, preserve_ws = format_rich_tspans(label, font_size)
        ws_attr = ' xml:space="preserve"' if preserve_ws else ""
        self.add(
            f'<text x="{x + w / 2:.1f}" y="{y + height / 2 + font_size * 0.35:.1f}" '
            f'class="{font_cls}" font-size="{font_size}" font-weight="{fw}" '
            f'fill="{ink}" text-anchor="middle"{ws_attr}>{rendered}</text>'
        )
        return w

    def chip_right(
        self,
        right_x: float,
        y: float,
        label: str,
        kind: str = "blk",
        mono: bool = False,
        height: float = 24,
        pad_x: float = 11,
        font_size: float = 11,
        solid: bool = False,
    ) -> float:
        w = approx_text_width(label, font_size, mono=mono) + 2 * pad_x
        self.chip(
            right_x - w,
            y,
            label,
            kind=kind,
            mono=mono,
            height=height,
            pad_x=pad_x,
            font_size=font_size,
            solid=solid,
        )
        return w

    def shape_pill(
        self,
        cx: float,
        cy: float,
        label: str,
        accent: str | None = None,
    ) -> None:
        font_size = 10.5
        pad_x = 8.5
        w = max(32.0, approx_text_width(label, font_size, mono=True) + 2 * pad_x)
        h = 20.0
        x = cx - w / 2.0
        y = cy - h / 2.0
        stroke = accent if accent else BORDER_LINE
        txt_fill = accent if accent else INK
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="10" fill="#ffffff" stroke="{stroke}" stroke-width="1.2" filter="url(#pill-shadow)" />'
        )
        rendered, preserve_ws = format_rich_tspans(label, font_size)
        ws_attr = ' xml:space="preserve"' if preserve_ws else ""
        self.add(
            f'<text x="{cx:.1f}" y="{cy + 3.6:.1f}" class="pill-txt" '
            f'fill="{txt_fill}" text-anchor="middle"{ws_attr}>{rendered}</text>'
        )

    def arrow(
        self,
        points: list[tuple[float, float]],
        label: str | None = None,
        label_pos: tuple[float, float] | None = None,
        stream: bool = False,
        dashed: bool = False,
    ) -> None:
        d = " ".join(
            f"{'M' if idx == 0 else 'L'} {px:.1f} {py:.1f}"
            for idx, (px, py) in enumerate(points)
        )
        if dashed:
            cls = "loop-line"
            marker = "url(#arrow-stream)"
        elif stream:
            cls = "stream-line"
            marker = "url(#arrow-stream)"
        else:
            cls = "edge-line"
            marker = "url(#arrow)"
        self.add(f'<path d="{d}" class="{cls}" marker-end="{marker}" />')
        if label:
            if label_pos is None:
                mid = len(points) // 2
                if len(points) == 2:
                    lx = 0.5 * (points[0][0] + points[1][0])
                    ly = 0.5 * (points[0][1] + points[1][1])
                else:
                    lx, ly = points[mid]
            else:
                lx, ly = label_pos
            self.shape_pill(lx, ly, label, accent=STREAM if (stream or dashed) else None)

    def node_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        kind: str,
        title: str,
        lines: list[tuple[str, bool]],
        right_pill: tuple[str, str] | None = None,
        rx: float = 10,
        line_gap: float = 15.0,
        mono_size: float = 10.6,
        sub_size: float = 10.8,
        title_size: float = 12.5,
    ) -> None:
        """Draw a semantic Torch Canvas node card."""
        self.card(x, y, w, h, kind=kind, rx=rx)
        _, _, ink = PALETTE[kind]
        if right_pill is not None:
            pill_lbl, pill_kind = right_pill
            self.text(x + 13, y + 22, title, cls="node-hdr", fill=ink, size=title_size)
            self.chip_right(x + w - 11, y + 7.5, pill_lbl, kind=pill_kind, mono=True, height=20, pad_x=8, font_size=10)
            avail_h = h - 38
            total_body_h = (len(lines) - 1) * line_gap
            y_cursor = y + 36 + max(0.0, (avail_h - total_body_h - 8) * 0.45)
            for text_line, is_mono in lines:
                cls = "node-mono" if is_mono else "node-sub"
                self.text(x + 13, y_cursor, text_line, cls=cls, fill=ink, size=mono_size if is_mono else sub_size)
                y_cursor += line_gap
        else:
            cx = x + w / 2.0
            block_h = 15 + max(0, len(lines)) * line_gap
            start_y = y + (h - block_h) / 2.0 + 11.5
            self.text(cx, start_y, title, cls="node-hdr", fill=ink, anchor="middle", size=title_size)
            for idx, (text_line, is_mono) in enumerate(lines, start=1):
                cls = "node-mono" if is_mono else "node-sub"
                self.text(
                    cx,
                    start_y + idx * line_gap,
                    text_line,
                    cls=cls,
                    fill=ink,
                    anchor="middle",
                    size=mono_size if is_mono else sub_size,
                )

    def render(self) -> str:
        inner = "\n".join(self.parts)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}">\n'
            f"{inner}\n"
            "</svg>\n"
        )


def draw_header(svg: SvgBuilder, title: str, subtitle: str, chips: list[tuple[str, str]]) -> None:
    svg.add(f'<rect x="0" y="0" width="{VIEWBOX_W}" height="72" fill="{HEADER_BG}" />')
    svg.add(f'<line x1="0" y1="72" x2="{VIEWBOX_W}" y2="72" stroke="{BORDER_LINE}" stroke-width="1.4" />')
    svg.text(44, 33, title, cls="title")
    svg.text(44, 55, subtitle, cls="subtitle")

    gap = 10.0
    widths = [approx_text_width(lbl, 11.5, mono=False) + 24.0 for lbl, _ in chips]
    cursor = VIEWBOX_W - 44.0 - sum(widths) - gap * (len(chips) - 1)
    for (lbl, kind), w in zip(chips, widths):
        svg.chip(cursor, 22, lbl, kind=kind, mono=False, height=28, pad_x=12, font_size=11.5)
        cursor += w + gap


def draw_rollout_shell(svg: SvgBuilder, subtitle_right: str) -> None:
    """Draw the shared x36 Rollout Loop container with stacked repeat shadow."""
    svg.card(50, 224, 1592, 720, kind="blk", rx=12, stroke_width=1.0, shadow=False)
    svg.card(44, 218, 1592, 720, kind="blk", rx=12, stroke_width=1.6, shadow=True)

    svg.add('<line x1="44" y1="258" x2="1636" y2="258" stroke="#d5cef2" stroke-width="1.2" />')
    svg.chip(64, 226, "×36", kind="blk", mono=True, height=24, pad_x=10, font_size=11.5, solid=True)
    svg.text(122, 243, "Rollout Loop  (t = 1..36)", cls="sec-hdr", fill="#3b3275", size=14.5)
    svg.text(1616, 243, subtitle_right, cls="node-sub", fill="#564ba3", anchor="end", size=11.5)


def draw_shared_cost_accumulator(svg: SvgBuilder) -> None:
    """Draw the identical Shared Cost Accumulator across both planners (x=68..1560)."""
    svg.card(68, 782, 1492, 132, kind="proj", rx=10, stroke_width=1.5)
    _, _, ink = PALETTE["proj"]
    svg.text(86, 807, "Shared Cost Accumulator  (Identical Per-Frame Scoring)", cls="sec-hdr", fill=ink, size=13.5)
    svg.chip_right(1542, 790, "[9] running cost", kind="proj", mono=True, height=22, pad_x=9, font_size=10.5)

    svg.node_box(
        86, 824, 300, 72, kind="panel",
        title="Hit Termination",
        lines=[("cost += 5000 − 50 t  (break)", True), ("ttc ← t,  min_gap ← 0", True)],
    )
    svg.arrow([(386, 860), (434, 860)])
    svg.node_box(
        434, 824, 370, 72, kind="panel",
        title="Proximity Cost",
        lines=[("cost += 12 / (gap + 1)²", True), ("min AABB gap (enemies + lethal rects)", False)],
    )
    svg.arrow([(804, 860), (852, 860)])
    svg.node_box(
        852, 824, 290, 72, kind="panel",
        title="Wall Margin Penalty",
        lines=[("cost += 0.05 · wall(p)", True), ("8 px border margin around [0, 128]", False)],
    )
    svg.arrow([(1142, 860), (1222, 860)], label="step", label_pos=(1182, 860))
    svg.node_box(
        1222, 824, 320, 72, kind="proj",
        title="Accumulate Rollout State",
        lines=[("cost[a] += step_cost   [9]", True), ("min_gap[a] = min(min_gap[a], gap)", True)],
    )

    # Loopback arrow centered cleanly in right gutter (x=1598, pill centered at x=1598).
    svg.arrow(
        [(1542, 860), (1598, 860), (1598, 296), (1564, 296)],
        label="t → t+1",
        label_pos=(1598, 580),
        dashed=True,
    )


def draw_shared_terminal_and_argmin(svg: SvgBuilder, benchmark_text: str) -> None:
    """Draw identical connectors, Terminal Cost, and Argmin Action Selection."""
    svg.arrow([(340, 938), (340, 994)], label="p_{T} [9, 2], min_gap [9]", label_pos=(340, 966), stream=True)
    svg.arrow([(780, 938), (780, 994)], label="running cost [9]", label_pos=(780, 966), stream=True)

    # Terminal Cost card (x=44, y=994, w=990, h=172).
    svg.card(44, 994, 990, 172, kind="proj", rx=10, stroke_width=1.5)
    _, _, ink = PALETTE["proj"]
    svg.text(64, 1020, "Terminal Cost  (t = T, Identical)", cls="sec-hdr", fill=ink, size=14)
    svg.chip_right(1014, 1003, "scalar total per action [9]", kind="proj", mono=True, height=22, pad_x=10, font_size=10.5)

    svg.node_box(
        64, 1040, 304, 106, kind="panel",
        title="Goal Center Pull",
        lines=[("0.3 · ‖p_{T} − (64, 64)‖_{2}", True), ("encourages central positioning", False)],
        line_gap=16.0,
    )
    svg.node_box(
        387, 1040, 304, 106, kind="panel",
        title="Clearance Barrier",
        lines=[("8 · exp(−min_gap / 3)", True), ("penalizes narrowest gap in rollout", False)],
        line_gap=16.0,
    )
    svg.node_box(
        710, 1040, 304, 106, kind="panel",
        title="Neutral Tie-Break",
        lines=[("+ 0.25 · 𝟙[action = Neutral]", True), ("prevents stationary hesitation", False)],
        line_gap=16.0,
    )

    svg.arrow([(1034, 1080), (1154, 1080)], label="[9] action costs", label_pos=(1094, 1080), stream=True)

    # Action Selection card (x=1154, y=994, w=482, h=172).
    svg.card(1154, 994, 482, 172, kind="panel_blk", rx=10, stroke_width=1.6)
    svg.text(1174, 1020, "Action Selection", cls="sec-hdr", fill=INK, size=14)
    svg.chip_right(1616, 1003, "a* ∈ {0..8}", kind="blk", mono=True, height=22, pad_x=10, font_size=10.5, solid=True)

    svg.node_box(
        1174, 1040, 442, 58, kind="proj",
        title="argmin_{a ∈ Action::ALL} cost[a]",
        lines=[("selects lowest-cost steering direction a*", False)],
    )

    svg.card(1174, 1108, 442, 40, kind="lin", rx=8, stroke_width=1.3, shadow=False)
    svg.text(1395, 1133, benchmark_text, cls="node-mono", fill="#2d6a43", anchor="middle", size=11.5, weight=600)


def draw_legend_footer(svg: SvgBuilder) -> None:
    svg.card(44, 1196, 1592, 52, kind="panel", rx=10, stroke_width=1.2, shadow=False)
    svg.text(64, 1226, "Torch Canvas Legend:", cls="node-hdr", fill=MUTED, size=12)

    items = [
        ("Rollout Container", "blk"),
        ("Linear Layer", "lin"),
        ("Tabulated / Empirical", "conv"),
        ("Exact Engine / Kinematics", "norm"),
        ("Activation / Autograd / Oracle", "act"),
        ("Cost / Argmin", "proj"),
        ("Tensor Op", "func"),
    ]
    cx = 224.0
    for label, kind in items:
        fill, stroke, _ = PALETTE[kind]
        svg.add(
            f'<rect x="{cx:.1f}" y="1212" width="18" height="18" rx="5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.4" />'
        )
        svg.text(cx + 25, 1225, label, cls="node-sub", fill=INK, size=11.5)
        cx += 25 + approx_text_width(label, 11.5) + 26


def build_specialist_hnn_svg(summary: ModelSummary) -> str:
    svg = SvgBuilder()
    svg.defs()
    svg.style_block()
    svg.background()

    draw_header(
        svg,
        title="SpecialistHNNPlanner",
        subtitle="Port-Hamiltonian learned enemy world model + empirical event laws (no engine cloning, no PRNG)",
        chips=[
            (f"{summary.physics_params:,} physics + {summary.collision_params:,} collision MLP params", "lin"),
            ("Horizon T = 36", "blk"),
            ("No PRNG / learned world model", "conv"),
        ],
    )

    # Row 1: Inputs at t = 0 (y=90..168).
    svg.node_box(
        44, 90, 456, 78, kind="panel",
        title="Enemies (t = 0)",
        lines=[("(x, y, vx, vy, size, kind, rate)", True), ("tracked positions, raw velocities & clock rates", False)],
        right_pill=("[N, 7]", "conv"),
    )
    svg.node_box(
        518, 90, 324, 78, kind="panel",
        title="Player (t = 0)",
        lines=[("(px, py, pvx, pvy)", True), ("current state in [2, 125]²", False)],
        right_pill=("[4]", "norm"),
    )
    svg.node_box(
        860, 90, 332, 78, kind="panel",
        title="Active Rects (t = 0)",
        lines=[("(x, y, w, h, progress, moving)", True), ("inferred box velocity from 1-frame diff", False)],
        right_pill=("[R, 6]", "conv"),
    )
    svg.node_box(
        1220, 90, 416, 78, kind="panel_blk",
        title="Candidate Actions",
        lines=[("Action::ALL  (Neutral + 8 directions)", True), ("rolled out independently for T = 36 frames", False)],
        right_pill=("[9, 2]", "blk"),
    )

    # Row 1 -> Rollout Loop connectors (y=168..218).
    svg.arrow([(272, 168), (272, 218)], label="[N, 7]", label_pos=(272, 193))
    svg.arrow([(680, 168), (680, 218)], label="[4]", label_pos=(680, 193))
    svg.arrow([(1026, 168), (1026, 218)], label="[R, 6]", label_pos=(1026, 193))
    svg.arrow([(1428, 168), (1428, 218)], label="[9, 2]", label_pos=(1428, 193), stream=True)

    # Row 2: x36 Rollout Loop shell.
    draw_rollout_shell(
        svg,
        subtitle_right="Evaluated across 9 candidate actions  |  learned dynamics + empirical event laws",
    )

    # Left Upper Block: Port-Hamiltonian Force Block (Physics) (x=68..862, w=794, y=272..748).
    svg.card(68, 272, 794, 476, kind="panel_lin", rx=10, stroke_width=1.5)
    svg.text(86, 297, "Port-Hamiltonian Force Block  (Physics)", cls="sec-hdr", fill="#2d6a43", size=13.5)
    svg.chip_right(844, 280, f"{summary.physics_params:,} trainable params", kind="lin", mono=True, height=22, pad_x=9, font_size=10.5)

    # Row P1 (y=320..374): Relative offset + one_hot -> cat.
    svg.node_box(
        86, 320, 218, 54, kind="func",
        title="Relative Offset",
        lines=[("(q_{e} − q_{p}) / 64", True)],
    )
    svg.arrow([(304, 347), (374, 347)], label="[N, 2]", label_pos=(339, 347))
    svg.node_box(
        374, 320, 128, 54, kind="func",
        title="cat",
        lines=[("dim = 1", True)],
    )
    svg.arrow([(572, 347), (502, 347)], label="[N, 5]", label_pos=(537, 347))
    svg.node_box(
        572, 320, 272, 54, kind="func",
        title="one_hot(kind, 5)",
        lines=[("normal / kamikaze / bomb / bonus", False)],
    )

    # Stepped connector from cat -> Linear(7 -> 64).
    svg.arrow([(438, 374), (438, 398), (168, 398), (168, 422)], label="[N, 7]", label_pos=(303, 398))

    # Row P2 (y=422..478): Linear(7 -> 64) -> Tanh -> Linear(64 -> 64) -> Tanh.
    svg.node_box(86, 422, 164, 56, kind="lin", title="Linear(7 → 64)", lines=[("512 params", True)])
    svg.arrow([(250, 450), (314, 450)], label="[N, 64]", label_pos=(282, 450))
    svg.node_box(314, 422, 92, 56, kind="act", title="Tanh", lines=[("smooth", False)])
    svg.arrow([(406, 450), (470, 450)], label="[N, 64]", label_pos=(438, 450))
    svg.node_box(470, 422, 172, 56, kind="lin", title="Linear(64 → 64)", lines=[("4,160 params", True)])
    svg.arrow([(642, 450), (706, 450)], label="[N, 64]", label_pos=(674, 450))
    svg.node_box(706, 422, 138, 56, kind="act", title="Tanh", lines=[("hidden rep", False)])

    # Stepped connector from Tanh -> Linear(64 -> 1).
    svg.arrow([(775, 478), (775, 503), (168, 503), (168, 528)], label="[N, 64]", label_pos=(472, 503))

    # Row P3 (y=528..594, h=66): Linear(64 -> 1) -> U(q) -> -grad U(q) -> 529x529 Grid.
    svg.node_box(86, 528, 164, 66, kind="lin", title="Linear(64 → 1)", lines=[("65 params", True)])
    svg.arrow([(250, 561), (312, 561)], label="[N, 1]", label_pos=(281, 561))
    svg.node_box(312, 528, 126, 66, kind="func", title="Potential U(q)", lines=[("scalar energy", False)])
    svg.arrow([(438, 561), (500, 561)], label="[N, 1]", label_pos=(469, 561))
    svg.node_box(500, 528, 138, 66, kind="act", title="−∇_{q} U(q)", lines=[("autograd force", False)])
    svg.arrow([(638, 561), (700, 561)], label="[N, 2]", label_pos=(669, 561))
    svg.node_box(700, 528, 144, 66, kind="conv", title="529 × 529 Grid", lines=[("0.5 px bilinear", True), ("at inference", False)], line_gap=14.0)

    # Connector from 529x529 Grid -> Semi-Implicit Euler Step.
    svg.arrow([(772, 594), (772, 622), (650, 622), (650, 650)], label="f [N, 2]", label_pos=(711, 622))

    # Row P4 (y=650..732): Dissipation + Semi-Implicit Euler Step.
    svg.node_box(
        86, 650, 290, 82, kind="act",
        title="Learned Dissipation  (1 param)",
        lines=[
            (f"Γ = softplus(raw_γ) = {summary.gamma:.5f}", True),
            (f"1 − Γ = {summary.one_minus_gamma:.5f}", True),
        ],
        line_gap=16.5,
    )
    svg.arrow([(376, 691), (450, 691)], label="Γ [1]", label_pos=(413, 691))
    svg.node_box(
        450, 650, 394, 82, kind="conv",
        title="Semi-Implicit Euler Step",
        lines=[
            ("v_{t+1} = v_{t} + f − Γ · v_{t}", True),
            ("q_{t+1} = q_{t} + r · v_{t+1}   (edge bounce)", True),
        ],
        line_gap=16.5,
    )

    # Physics -> Event Layer horizontal transfer arrow (wide 68px gap).
    svg.arrow([(862, 505), (930, 505)], label="[N, 4]", label_pos=(896, 505))

    # Top-Right Block: Learned Event Layer (x=930..1560, w=630, y=272..614).
    svg.card(930, 272, 630, 342, kind="panel_conv", rx=10, stroke_width=1.5)
    svg.text(948, 297, "Learned Event Layer", cls="sec-hdr", fill="#1f5f69", size=13.5)
    svg.chip_right(1542, 280, f"{summary.collision_params:,} MLP params + empirical laws", kind="conv", mono=True, height=22, pad_x=9, font_size=10.5)

    # Pair-Collision MLP: Row E1 (y=318..364) + Row E2 (y=398..444).
    svg.node_box(948, 318, 184, 46, kind="func", title="Pair Features (d ≤ 14)", lines=[("10 overlap/kind feats", False)])
    svg.arrow([(1132, 341), (1196, 341)], label="[P, 10]", label_pos=(1164, 341))
    svg.node_box(1196, 318, 148, 46, kind="lin", title="Linear(10 → 32)", lines=[("352 params", True)])
    svg.arrow([(1344, 341), (1410, 341)], label="[P, 32]", label_pos=(1377, 341))
    svg.node_box(1410, 318, 132, 46, kind="act", title="Tanh", lines=[("hidden", False)])

    svg.arrow([(1475, 364), (1475, 381), (1012, 381), (1012, 398)], label="[P, 32]", label_pos=(1244, 381))

    svg.node_box(948, 398, 128, 46, kind="lin", title="Linear(32→32)", lines=[("1,056 params", True)])
    svg.arrow([(1076, 421), (1134, 421)], label="[P, 32]", label_pos=(1105, 421))
    svg.node_box(1134, 398, 66, 46, kind="act", title="Tanh", lines=[("act", False)])
    svg.arrow([(1200, 421), (1258, 421)], label="[P, 32]", label_pos=(1229, 421))
    svg.node_box(1258, 398, 122, 46, kind="lin", title="Linear(32→1)", lines=[("33 params", True)])
    svg.arrow([(1380, 421), (1436, 421)], label="[P, 1]", label_pos=(1408, 421))
    svg.node_box(1436, 398, 106, 46, kind="act", title="σ > 0.3", lines=[("pair collision", False)])

    # Empirical Laws Grid (y=462..600).
    svg.node_box(
        948, 462, 190, 62, kind="conv",
        title="Blast Growth",
        lines=[(f"{summary.blast_start:.0f} → {summary.blast_peak:.0f} px, ±{summary.blast_rate:.0f}/f", True), ("kamikaze explosion law", False)],
    )
    svg.node_box(
        1150, 462, 190, 62, kind="conv",
        title="Kamikaze Law",
        lines=[(f"a={summary.kamikaze_accel:.3f}, Δr={summary.kamikaze_rate_step:.3f}", True), (f"slowdown for r ≤ {summary.kamikaze_radius:.0f} px", False)],
    )
    svg.node_box(
        1352, 462, 190, 62, kind="conv",
        title="Pattern Rects",
        lines=[(f"sh_step={summary.rect_sh_step:.3f}, lethal={summary.rect_lethal_at:.1f}", True), ("warning → active hazard", False)],
    )
    svg.node_box(
        948, 536, 291, 62, kind="conv",
        title="Speed-Conditioned Bounce Curves",
        lines=[("piecewise linear over difficulty 1..3", False), ("separate static & moving rect rebound", False)],
    )
    svg.node_box(
        1251, 536, 291, 62, kind="conv",
        title="Spawn Risk Points",
        lines=[(f"{summary.spawn_points} points, r={summary.spawn_radius:.0f} px hazard zone", True), ("expected hit penalty (no PRNG births)", False)],
    )

    # Bottom-Right Block: Player Kinematics (x=930..1424, y=634..748).
    svg.card(930, 634, 494, 114, kind="panel_norm", rx=10, stroke_width=1.5)
    svg.text(948, 659, "Player Kinematics", cls="sec-hdr", fill="#33509c", size=13.5)
    svg.chip_right(1406, 642, "exact rule", kind="norm", mono=True, height=22, pad_x=9, font_size=10.5)

    svg.node_box(946, 676, 180, 58, kind="norm", title="v ← 0.8 v + 0.5 a", lines=[("9 candidate dirs", False)])
    svg.arrow([(1126, 705), (1196, 705)], label="v [9, 2]", label_pos=(1161, 705))
    svg.node_box(1196, 676, 212, 58, kind="norm", title="p ← clamp(p+v, [2, 125])", lines=[("arena boundary clamp", False)])

    # Connectors down into Shared Cost Accumulator (y=748..782).
    svg.arrow([(465, 748), (465, 782)], label="q, v [N, 4]", label_pos=(465, 765))
    svg.arrow([(1177, 748), (1177, 782)], label="p_{t+1} [9, 2]", label_pos=(1177, 765), stream=True)
    # Dedicated right drop channel from Event Layer to Cost Accumulator (x=1492).
    svg.arrow([(1492, 614), (1492, 782)], label="events + rects", label_pos=(1492, 691))

    draw_shared_cost_accumulator(svg)
    draw_shared_terminal_and_argmin(
        svg,
        benchmark_text="48/48 @ 6k  |  55.1k @ 100k  |  10.9k fps",
    )
    draw_legend_footer(svg)

    return svg.render()


def build_exact_lookahead_svg() -> str:
    svg = SvgBuilder()
    svg.defs()
    svg.style_block()
    svg.background()

    draw_header(
        svg,
        title="ExactLookaheadPlanner",
        subtitle="Perfect-knowledge engine rollouts using cloned NativeGame state and future PicoRng outcomes",
        chips=[
            ("0 learned params", "norm"),
            ("Horizon T = 36", "blk"),
            ("Oracle PRNG + exact PicoFixed 16.16", "act"),
        ],
    )

    # Row 1: Inputs at t = 0 (y=90..168).
    svg.card(44, 90, 1148, 78, kind="norm", rx=10, stroke_width=1.5)
    svg.text(64, 115, "Full NativeGame Snapshot  (t = 0)", cls="sec-hdr", fill="#33509c", size=13.5)
    svg.chip_right(1174, 98, "cloned per candidate action", kind="norm", mono=True, height=21, pad_x=9, font_size=10)

    pill_x = 64.0
    snapshot_pills = [
        ("PicoFixed 16.16 State", "panel_norm", True),
        ("PicoRng  (Oracle Seed)", "act", False),
        ("Enemy & Kamikaze Timers", "panel_norm", True),
        ("Pattern Schedule & Rects", "panel_norm", True),
    ]
    for label, kind, is_mono in snapshot_pills:
        w = svg.chip(pill_x, 129, label, kind=kind, mono=is_mono, height=26, pad_x=12, font_size=11)
        pill_x += w + 14

    svg.node_box(
        1220, 90, 416, 78, kind="panel_blk",
        title="Candidate Actions",
        lines=[("Action::ALL  (Neutral + 8 directions)", True), ("9 independent sim = game.clone() rollouts", False)],
        right_pill=("[9, 2]", "blk"),
    )

    # Row 1 -> Rollout Loop connectors (y=168..218).
    svg.arrow([(618, 168), (618, 218)], label="NativeGame (16.16 + PicoRng)", label_pos=(618, 193))
    svg.arrow([(1428, 168), (1428, 218)], label="[9, 2]", label_pos=(1428, 193), stream=True)

    # Row 2: x36 Rollout Loop shell.
    draw_rollout_shell(
        svg,
        subtitle_right="Evaluated across 9 candidate actions  |  cloned NativeGame::advance_frame_headless",
    )

    # Upper Engine Block matching exact bounds (x=68..1560, w=1492, y=272..748).
    svg.card(68, 272, 1492, 476, kind="norm", rx=10, stroke_width=1.5)
    svg.text(88, 298, "Perfect-Knowledge NativeGame Engine  (sim.advance_frame_headless(mask))", cls="sec-hdr", fill="#33509c", size=13.5)
    svg.chip_right(1540, 281, "0 learned params  |  PicoFixed 16.16", kind="panel_norm", mono=True, height=22, pad_x=10, font_size=10.5)

    # Tier 1: collision_check -> update_player -> spawn_enemies (y=328..444, h=116).
    svg.node_box(
        92, 328, 420, 116, kind="panel_norm",
        title="1. collision_check()",
        lines=[
            ("Exact player vs. enemy / blast / lethal-rect AABB hit", False),
            ("Sets result.dead & breaks rollout immediately", False),
            ("Uses exact 16.16 fixed-point box overlap", True),
        ],
        right_pill=("AABB hit", "norm"),
        line_gap=18.5,
        mono_size=11.0,
        sub_size=11.2,
    )
    svg.arrow([(512, 386), (584, 386)], label="alive", label_pos=(548, 386))

    svg.node_box(
        584, 328, 408, 116, kind="panel_norm",
        title="2. update_player()",
        lines=[
            ("vx, vy ← vx · 0.8 ± 0.5  (PicoFixed 16.16)", True),
            ("px, py ← pico_mid(2, 125, p + v)", True),
            ("Exact cartridge movement & clamping", False),
        ],
        right_pill=("p_{t+1} [2]", "norm"),
        line_gap=18.5,
        mono_size=11.0,
        sub_size=11.2,
    )
    svg.arrow([(992, 386), (1068, 386)], label="rng", label_pos=(1030, 386))

    svg.node_box(
        1068, 328, 468, 116, kind="panel_act",
        title="3. spawn_enemies()",
        lines=[
            ("Exact future births drawn from PicoRng", False),
            ("Knows exact spawn frame, coordinates & personality", False),
            ("Timer increments & spawn suppression rules exact", False),
        ],
        right_pill=("ORACLE ADVANTAGE", "act"),
        line_gap=18.5,
        mono_size=11.0,
        sub_size=11.2,
    )

    # Stepped connector Tier 1 -> Tier 2 (y=444..496).
    svg.arrow(
        [(1302, 444), (1302, 470), (442, 470), (442, 496)],
        label="future births + live PicoRng",
        label_pos=(872, 470),
    )

    # Tier 2: update_enemies -> update_pattern_schedule (y=496..654, h=158).
    svg.node_box(
        92, 496, 702, 158, kind="panel_norm",
        title="4. update_enemies()",
        lines=[
            ("Homing accel ±655/65536   |   velocity friction 64880/65536", True),
            ("Kamikaze slowdown (r ≤ 25 px) & blast expansion / shrink", False),
            ("Exact enemy-enemy pair collisions & arena edge / rect bounces", False),
            ("Updates exact sizes, inside flags & dying resolutions", False),
        ],
        right_pill=("16.16 sim", "norm"),
        line_gap=20.0,
        mono_size=11.2,
        sub_size=11.4,
    )
    svg.arrow([(794, 575), (886, 575)], label="state", label_pos=(840, 575))

    svg.node_box(
        886, 496, 650, 158, kind="panel_act",
        title="5. update_pattern_schedule()",
        lines=[
            ("Exact upcoming pattern trigger & selection from PicoRng", False),
            ("Static patterns: warning progress sh += 0.02, lethal at 2.0", True),
            ("Moving patterns: exact sweep trajectories & enemy crush checks", False),
            ("Deterministic future hazards across the full 36-frame horizon", False),
        ],
        right_pill=("ORACLE PRNG", "act"),
        line_gap=20.0,
        mono_size=11.2,
        sub_size=11.4,
    )

    # Highlighted Oracle Advantage callout strip (y=672..728).
    svg.card(92, 672, 1444, 56, kind="act", rx=8, stroke_width=1.4, shadow=False)
    svg.chip(108, 688, "ORACLE BOUNDARY", kind="act", mono=False, height=24, pad_x=10, font_size=10.5, solid=True)
    svg.text(
        252,
        704,
        "ExactLookahead reads the hidden PicoRng stream and exact PicoFixed 16.16 timers to simulate unspawned enemies and future patterns.",
        cls="node-sub",
        fill="#994d1d",
        size=12,
        weight=600,
    )

    # Connectors down into Shared Cost Accumulator (y=748..782).
    svg.arrow([(442, 748), (442, 782)], label="enemies + active rects", label_pos=(442, 765))
    svg.arrow([(1210, 748), (1210, 782)], label="result.dead, p_{t+1} [9, 2]", label_pos=(1210, 765), stream=True)

    draw_shared_cost_accumulator(svg)
    draw_shared_terminal_and_argmin(
        svg,
        benchmark_text="48/48 @ 6k  |  81.3k @ 100k  |  16.3k fps",
    )
    draw_legend_footer(svg)

    return svg.render()


def render_png_with_librsvg(svg_path: Path, png_path: Path, width: int = PNG_WIDTH) -> None:
    """Rasterize SVG cleanly using nix librsvg + ibm-plex fonts, with qlmanage fallback."""
    nix_bin = shutil.which("nix")
    rsvg_bin = shutil.which("rsvg-convert")

    if nix_bin:
        try:
            plex_out = subprocess.check_output(
                [nix_bin, "eval", "--raw", "nixpkgs#ibm-plex.outPath"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except subprocess.SubprocessError:
            plex_out = ""

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            env = os.environ.copy()
            if plex_out and Path(plex_out).exists():
                fonts_conf = tmp / "fonts.conf"
                fonts_conf.write_text(
                    "<?xml version=\"1.0\"?>\n"
                    "<!DOCTYPE fontconfig SYSTEM \"fonts.dtd\">\n"
                    "<fontconfig>\n"
                    f"  <dir>{plex_out}/share/fonts</dir>\n"
                    "  <dir>/System/Library/Fonts</dir>\n"
                    f"  <cachedir>{tmp}/fc-cache</cachedir>\n"
                    "</fontconfig>\n",
                    encoding="utf-8",
                )
                env["FONTCONFIG_FILE"] = str(fonts_conf)

            cmd = [
                nix_bin,
                "shell",
                "nixpkgs#librsvg",
                "-c",
                "rsvg-convert",
                "-w",
                str(width),
                str(svg_path),
                "-o",
                str(png_path),
            ]
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if res.returncode == 0 and png_path.exists():
                return

    if rsvg_bin:
        res = subprocess.run(
            [rsvg_bin, "-w", str(width), str(svg_path), "-o", str(png_path)],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and png_path.exists():
            return

    qlmanage_bin = "/usr/bin/qlmanage"
    if Path(qlmanage_bin).exists():
        with tempfile.TemporaryDirectory() as tmpdir:
            subprocess.run(
                [qlmanage_bin, "-t", "-s", str(width), "-o", tmpdir, str(svg_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            generated = Path(tmpdir) / f"{svg_path.name}.png"
            shutil.copyfile(generated, png_path)
            return

    raise RuntimeError("No SVG rasterizer available (tried nix librsvg, rsvg-convert, qlmanage)")


def make_torch_canvas_zip_link(source_code: str) -> str:
    """Encode PyTorch code into a Torch Canvas #zip= link and verify round-trip decode."""
    compressor = zlib.compressobj(9, zlib.DEFLATED, -15)
    raw_deflate = compressor.compress(source_code.encode("utf-8")) + compressor.flush()
    payload = base64.urlsafe_b64encode(raw_deflate).decode("ascii").rstrip("=")
    url = f"https://jessetnroberts.github.io/torch-canvas/#zip={payload}"

    padded = payload + "=" * (-len(payload) % 4)
    decoded = zlib.decompress(base64.urlsafe_b64decode(padded), -15).decode("utf-8")
    assert decoded == source_code, "Torch Canvas #zip= round-trip mismatch!"
    return url


def verify_standalone_physics_module() -> int:
    """Execute STANDALONE_PHYSICS_PY in an isolated namespace and check parameter count."""
    ns: dict[str, object] = {}
    exec(STANDALONE_PHYSICS_PY, ns)
    physics_cls = ns["Physics"]
    model = physics_cls()  # type: ignore[operator]
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert param_count == 4738, f"Expected 4738 params in standalone Physics, got {param_count}"
    import torch

    offset = torch.randn(4, 2)
    kind = torch.zeros(4, 5)
    kind[:, 0] = 1.0
    v = torch.randn(4, 2)
    rate = torch.ones(4, 1)
    q_next, v_next = model(offset, kind, v, rate)
    assert tuple(q_next.shape) == (4, 2) and tuple(v_next.shape) == (4, 2)
    return param_count


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = load_verified_summary()

    hnn_svg_path = FIG_DIR / "arch_specialist_hnn.svg"
    hnn_png_path = FIG_DIR / "arch_specialist_hnn.png"
    exact_svg_path = FIG_DIR / "arch_exact_lookahead.svg"
    exact_png_path = FIG_DIR / "arch_exact_lookahead.png"

    hnn_svg_path.write_text(build_specialist_hnn_svg(summary), encoding="utf-8")
    exact_svg_path.write_text(build_exact_lookahead_svg(), encoding="utf-8")

    render_png_with_librsvg(hnn_svg_path, hnn_png_path, width=PNG_WIDTH)
    render_png_with_librsvg(exact_svg_path, exact_png_path, width=PNG_WIDTH)

    param_count = verify_standalone_physics_module()
    zip_url = make_torch_canvas_zip_link(STANDALONE_PHYSICS_PY)

    print(f"Wrote {hnn_svg_path.relative_to(ROOT)} and {hnn_png_path.relative_to(ROOT)}")
    print(f"Wrote {exact_svg_path.relative_to(ROOT)} and {exact_png_path.relative_to(ROOT)}")
    print(f"Verified standalone Physics trainable params: {param_count}")
    print(f"Verified Torch Canvas #zip= link ({len(zip_url)} chars):")
    print(zip_url)


if __name__ == "__main__":
    main()
