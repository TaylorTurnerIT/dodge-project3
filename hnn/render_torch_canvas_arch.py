#!/usr/bin/env python3
"""Generate publication-grade Torch Canvas style architecture SVGs and PNGs.

Produces reproducible 1:1 comparable portrait architecture diagrams (flow runs
top to bottom, independent branches sit side by side) for:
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

VIEWBOX_W = 1360
VIEWBOX_H = 2344
PNG_WIDTH = 1900
LINE_H = 16.0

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
    spawn_xy: tuple[tuple[float, float], ...]
    collision_near: float
    narrow_target: float
    knots_d1: tuple[float, float]
    knots_max: float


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
    curves = raw["bounce_curve"]
    # The diagram omits these optional laws, so fail if a new model turns them on.
    assert "crush" not in raw, "model gained a crush MLP; add it to the diagram"
    assert rect["lethal_frames"] == 0 and not rect["size_oscillation"], "update the RectLaw steps"

    def knots(*difficulties: str) -> list[float]:
        return [point[0] for d in difficulties for series in curves[d].values() for point in series]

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
        spawn_xy=tuple((float(p["x"]), float(p["y"])) for p in spawn["points"]),
        collision_near=float(raw["collision"]["near"]),
        narrow_target=float(rect["narrow_target"]),
        knots_d1=(min(knots("1")), max(knots("1"))),
        knots_max=max(knots("2", "3")),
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


def band_height(lines: int, stacked: bool) -> float:
    return lines * LINE_H + (28.0 if stacked else 10.0)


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

    def label(
        self,
        x: float,
        y: float,
        content: str,
        max_w: float,
        size: float = 11.3,
        mono: bool = True,
        fill: str = INK,
        anchor: str = "start",
        weight: int = 500,
    ) -> None:
        """Draw one line of text and fail loudly if it cannot fit in `max_w`."""
        need = approx_text_width(content, size, mono=mono)
        if need > max_w + 0.5:
            raise ValueError(f"text needs {need:.0f}px but only {max_w:.0f}px: {content!r}")
        family = "mono" if mono else "sans"
        rendered, _ = format_rich_tspans(content, size)
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" class="{family}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}" xml:space="preserve">{rendered}</text>'
        )

    def title_row(
        self,
        x: float,
        y: float,
        w: float,
        kind: str,
        title: str,
        badge: tuple[str, str] | None = None,
        size: float = 14.0,
    ) -> None:
        ink = PALETTE[kind][2]
        badge_w = 0.0
        if badge is not None:
            text, badge_kind = badge
            badge_w = approx_text_width(text, 10.5, mono=True) + 16
            self.chip_right(x + w - 8, y + 6, text, kind=badge_kind, mono=True, height=20, pad_x=8, font_size=10.5)
        self.label(x + 12, y + 21, title, w - 24 - badge_w, size=size, mono=False, fill=ink, weight=700)

    def io_band(
        self,
        x: float,
        y: float,
        w: float,
        tag: str,
        lines: list[str],
        kind: str,
        stacked: bool = False,
        size: float = 11.3,
    ) -> float:
        """Draw an `IN:` or `OUT:` band and return its height."""
        _, stroke, _ = PALETTE[kind]
        h = band_height(len(lines), stacked)
        is_out = tag == "OUT:"
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="6" fill="#ffffff" '
            f'stroke="{INK if is_out else stroke}" stroke-width="{1.25 if is_out else 1.0}" />'
        )
        tag_w = 38.0
        self.add(
            f'<rect x="{x + 5:.1f}" y="{y + 5:.1f}" width="{tag_w:.1f}" height="16" rx="4" '
            f'fill="{INK if is_out else "#ffffff"}" stroke="{INK}" stroke-width="1.2" />'
        )
        self.label(x + 5 + tag_w / 2, y + 17, tag, tag_w, size=10.8, fill="#ffffff" if is_out else INK, anchor="middle", weight=700)
        text_x = x + 8 if stacked else x + tag_w + 13
        cursor = y + (36 if stacked else 17)
        for line in lines:
            self.label(text_x, cursor, line, x + w - 5 - text_x, size=size)
            cursor += LINE_H
        return h

    def io_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        kind: str,
        title: str,
        ins: list[str],
        outs: list[str],
        body: list[str] | None = None,
        badge: tuple[str, str] | None = None,
        stacked: bool = False,
        size: float = 11.3,
        body_gap: float = 17.0,
        center_body: bool = True,
    ) -> None:
        """A module card: title, `IN:` band on top, equations, `OUT:` band at the bottom."""
        self.card(x, y, w, h, kind=kind)
        self.title_row(x, y, w, kind, title, badge)
        pad = 8.0
        in_y = y + 31
        in_h = self.io_band(x + pad, in_y, w - 2 * pad, "IN:", ins, kind, stacked=stacked, size=size)
        out_h = band_height(len(outs), stacked)
        out_y = y + h - pad - out_h
        self.io_band(x + pad, out_y, w - 2 * pad, "OUT:", outs, kind, stacked=stacked, size=size)
        top = in_y + in_h
        free = out_y - top
        lines = body or []
        need = len(lines) * body_gap
        if need > free + 0.5:
            raise ValueError(f"box {title!r} body needs {need:.0f}px but only {free:.0f}px")
        cursor = top + ((free - need) / 2 if center_body else 4) + body_gap * 0.74
        ink = PALETTE[kind][2]
        for line in lines:
            self.label(x + 14, cursor, line, w - 22, size=size, fill=ink)
            cursor += body_gap

    def layer(self, x: float, y: float, w: float, h: float, kind: str, text: str, size: float = 11.5) -> None:
        self.card(x, y, w, h, kind=kind, rx=6, stroke_width=1.3, shadow=False)
        self.label(x + w / 2, y + h / 2 + size * 0.36, text, w - 10, size=size, fill=PALETTE[kind][2], anchor="middle", weight=600)

    def down(self, x: float, y0: float, y1: float, note: str | None = None, note_w: float = 130.0) -> None:
        """Short in-stack arrow with its tensor shape written beside it."""
        self.arrow([(x, y0), (x, y1)])
        if note:
            self.label(x + 10, (y0 + y1) / 2 + 3.6, note, note_w, size=10.8, fill=MUTED, weight=600)

    def side_pill(self, cx: float, cy: float, label: str) -> None:
        """A shape pill rotated to run along a vertical gutter arrow."""
        self.add(f'<g transform="rotate(-90 {cx:.1f} {cy:.1f})">')
        self.shape_pill(cx, cy, label, accent=STREAM)
        self.add("</g>")

    def render(self) -> str:
        inner = "\n".join(self.parts)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}">\n'
            f"{inner}\n"
            "</svg>\n"
        )


# Shared band geometry: both diagrams use the same y positions for 1:1 comparison.
OUTER_X, OUTER_W = 24.0, VIEWBOX_W - 48.0
INNER_X, INNER_R = 64.0, VIEWBOX_W - 76.0
INNER_W = INNER_R - INNER_X
HEADER_H = 110.0
INPUT_Y, INPUT_H = 146.0, 150.0
LOOP_Y, LOOP_END = 336.0, 1884.0
GATE_Y, GATE_H = 386.0, 120.0
PLAYER_Y, PLAYER_H = 538.0, 120.0
STAGE_Y, STAGE_END = 712.0, 1664.0
ACC_Y, ACC_H = 1718.0, 152.0
TERM_Y, TERM_H = 1928.0, 196.0
ACT_Y, ACT_H = 2164.0, 92.0
LEGEND_Y, LEGEND_H = 2272.0, 54.0


def mid(a: float, b: float) -> float:
    return (a + b) / 2.0


def start_svg() -> SvgBuilder:
    svg = SvgBuilder()
    svg.defs()
    svg.style_block()
    svg.background()
    return svg


def draw_header(svg: SvgBuilder, title: str, subtitle: str, chips: list[tuple[str, str]]) -> None:
    svg.add(f'<rect x="0" y="0" width="{VIEWBOX_W}" height="{HEADER_H}" fill="{HEADER_BG}" />')
    svg.add(f'<line x1="0" y1="{HEADER_H}" x2="{VIEWBOX_W}" y2="{HEADER_H}" stroke="{BORDER_LINE}" stroke-width="1.4" />')
    svg.label(32, 48, title, 600, size=28, mono=False, weight=700)
    svg.label(32, 86, subtitle, VIEWBOX_W - 64, size=14.5, mono=False, fill=MUTED, weight=400)
    gap = 10.0
    widths = [approx_text_width(lbl, 12) + 24.0 for lbl, _ in chips]
    cursor = VIEWBOX_W - 32.0 - sum(widths) - gap * (len(chips) - 1)
    for (lbl, kind), w in zip(chips, widths):
        svg.chip(cursor, 23, lbl, kind=kind, height=30, pad_x=12, font_size=12)
        cursor += w + gap
    svg.label(32, INPUT_Y - 12, "INPUTS  (t = 0)", 300, size=12.5, mono=False, fill=MUTED, weight=700)


def draw_input_card(
    svg: SvgBuilder,
    x: float,
    w: float,
    kind: str,
    title: str,
    outs: list[str],
    badge: tuple[str, str] | None = None,
    size: float = 11.0,
) -> None:
    svg.card(x, INPUT_Y, w, INPUT_H, kind=kind)
    svg.title_row(x, INPUT_Y, w, kind, title, badge)
    svg.io_band(x + 8, INPUT_Y + 31, w - 16, "OUT:", outs, kind, stacked=True, size=size)


def draw_rollout_shell(svg: SvgBuilder, subtitle_right: str) -> None:
    """The shared x36 Rollout Loop container with a stacked repeat shadow."""
    h = LOOP_END - LOOP_Y
    svg.card(OUTER_X + 6, LOOP_Y + 6, OUTER_W, h, kind="blk", rx=12, stroke_width=1.0, shadow=False)
    svg.card(OUTER_X, LOOP_Y, OUTER_W, h, kind="blk", rx=12, stroke_width=1.6)
    svg.add(f'<line x1="{OUTER_X}" y1="{LOOP_Y + 39}" x2="{OUTER_X + OUTER_W}" y2="{LOOP_Y + 39}" stroke="#d5cef2" stroke-width="1.2" />')
    svg.chip(40, LOOP_Y + 8, "×36", kind="blk", mono=True, height=24, pad_x=10, font_size=12, solid=True)
    svg.label(100, LOOP_Y + 26, "Rollout Loop  (t = 1..36)  ·  9 independent actions", 520, size=15, mono=False, fill="#3b3275", weight=700)
    # Kept left of the input arrows, which end on the loop's top edge.
    svg.label(VIEWBOX_W - 40, LOOP_Y + 25, subtitle_right, 600, size=12, mono=False, fill="#564ba3", anchor="end", weight=500)


def draw_accumulator(svg: SvgBuilder, ins: list[str], carry: str) -> None:
    """Per-frame scoring: the same formula and I/O style in both planners."""
    svg.io_box(
        INNER_X, ACC_Y, INNER_W, ACC_H, "proj",
        "Shared Per-Frame Cost Accumulator  (identical scoring formula)",
        ins=ins,
        body=[
            "gap = min AABB clearance(player, enemies and lethal rects);     min_gap = min(min_gap, gap)",
            "cost += 12 / (gap + 1)² + 0.05·wall(p_{t+1}) + spawn_cost      (wall: depth into the 8 px border)",
        ],
        outs=[carry],
        badge=("per action, per frame", "proj"),
        size=12.0,
    )
    # Carry-over arrow in the right gutter.
    gx = VIEWBOX_W - 48.0
    ya, yb = ACC_Y + ACC_H / 2, GATE_Y + GATE_H / 2
    svg.arrow([(INNER_R, ya), (gx, ya), (gx, yb), (INNER_R, yb)], dashed=True)
    svg.side_pill(gx, STAGE_Y + 444, "carry state  t → t+1")


def draw_terminal_and_argmin(svg: SvgBuilder, benchmark_text: str) -> None:
    """Identical Terminal Cost, Action Selection and benchmark badge."""
    term_x = [150.0, 546.0, 942.0]
    term_w = 378.0
    sum_y = TERM_Y + 152
    svg.card(OUTER_X, TERM_Y, OUTER_W, TERM_H, kind="proj")
    ink = PALETTE["proj"][2]
    svg.label(110, TERM_Y + 22, "Terminal Cost  (t = T)", 215, size=14.5, mono=False, fill=ink, weight=700)
    svg.label(366, TERM_Y + 22, "three independent terms", 340, size=12.5, mono=False, fill=ink, weight=400)

    terms = [
        ("Center Pull", ["p_{T} [2]  (last position)"], ["0.3·‖p_{T} − (64, 64)‖_{2}  [1]"], "p_{T} [2]"),
        ("Clearance Barrier", ["min_gap [1]  (0 after a hit)"], ["8·exp(−min_gap / 3)  [1]"], "min_gap [1]"),
        ("Neutral Tie-Break", ["action a  (this rollout)"], ["+0.25·𝟙[a = Neutral]  [1]"], "action a"),
    ]
    for x, (title, ins, outs, edge) in zip(term_x, terms):
        svg.io_box(x, TERM_Y + 32, term_w, 100, "panel_proj", title, ins=ins, outs=outs)
        cx = x + term_w / 2
        svg.arrow([(cx, LOOP_END), (cx, TERM_Y + 32)], label=edge, label_pos=(cx, mid(LOOP_END, TERM_Y)), stream=True)
        svg.arrow([(cx, TERM_Y + 132), (cx, sum_y)])

    svg.arrow([(88, LOOP_END), (88, sum_y)], stream=True)
    svg.shape_pill(88, mid(LOOP_END, TERM_Y), "running cost", accent=STREAM)
    svg.io_band(40, sum_y, VIEWBOX_W - 80, "OUT:", [
        "cost[a] = running cost + center pull + clearance barrier + neutral tie-break      → costs [9], one per action",
    ], "proj", size=12.0)

    arrow_x = VIEWBOX_W / 2
    svg.arrow([(arrow_x, TERM_Y + TERM_H), (arrow_x, ACT_Y)], label="costs [9]", label_pos=(arrow_x, mid(TERM_Y + TERM_H, ACT_Y)), stream=True)

    svg.card(OUTER_X, ACT_Y, OUTER_W, ACT_H, kind="panel_blk", stroke_width=1.8)
    svg.label(40, ACT_Y + 24, "Action Selection  (argmin)", 400, size=14.5, mono=False, weight=700)
    row = ACT_Y + 42
    svg.io_band(40, row + 4, 190, "IN:", ["costs [9]"], "panel_blk", size=12.0)
    svg.arrow([(230, row + 17), (252, row + 17)])
    svg.layer(252, row - 1, 360, 36, "proj", "a* = argmin_{a} cost[a]   (a ∈ Action::ALL)", size=12.0)
    svg.arrow([(612, row + 17), (634, row + 17)])
    svg.io_band(634, row + 4, 250, "OUT:", ["a* ∈ {0..8}  [1]"], "panel_blk", size=12.0)
    svg.card(906, ACT_Y + 14, 414, 64, kind="lin", rx=8, stroke_width=1.5, shadow=False)
    svg.label(1113, ACT_Y + 33, "Benchmark", 380, size=12, mono=False, fill="#2d6a43", anchor="middle", weight=700)
    svg.label(1113, ACT_Y + 59, benchmark_text, 400, size=13, fill="#2d6a43", anchor="middle", weight=700)


def draw_legend_footer(svg: SvgBuilder) -> None:
    svg.card(OUTER_X, LEGEND_Y, OUTER_W, LEGEND_H, kind="panel", stroke_width=1.2, shadow=False)
    items = [
        ("Rollout", "blk"),
        ("Linear layer", "lin"),
        ("Tabulated / empirical", "conv"),
        ("Exact engine / kinematics", "norm"),
        ("Activation / autograd / oracle", "act"),
        ("Cost / argmin", "proj"),
        ("Tensor op", "func"),
    ]
    cx = 44.0
    for text, kind in items:
        fill, stroke, _ = PALETTE[kind]
        svg.add(
            f'<rect x="{cx:.1f}" y="{LEGEND_Y + 18:.1f}" width="18" height="18" rx="5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.4" />'
        )
        svg.label(cx + 24, LEGEND_Y + 32, text, 220, size=12, mono=False, weight=400)
        cx += 24 + approx_text_width(text, 12) + 22
    svg.arrow([(cx, LEGEND_Y + 27), (cx + 38, LEGEND_Y + 27)], dashed=True)
    svg.label(cx + 46, LEGEND_Y + 32, "state carried", 120, size=12, mono=False, weight=400)


def draw_force_network(svg: SvgBuilder, s: ModelSummary) -> None:
    """Port-Hamiltonian force block: potential MLP beside the two scalar laws."""
    y = STAGE_Y
    svg.card(64, y, 748, 398, kind="panel_lin")
    svg.title_row(64, y, 748, "panel_lin", "Port-Hamiltonian Force Network  (Physics)", (f"{s.physics_params:,} trainable params", "lin"), size=14.5)

    # Potential MLP, strictly top to bottom.
    x, w, top = 76.0, 316.0, y + 30
    cx = x + 100
    svg.card(x, top, w, 360, kind="panel_lin", rx=8)
    svg.title_row(x, top, w, "panel_lin", "Potential MLP", (f"{s.physics_params - 1:,} params", "lin"), size=13)
    svg.io_band(x + 8, top + 28, w - 16, "IN:", ["Δq = (q_{e} − p_{t+1}) / 64   [N, 2]", "one_hot(kind)            [N, 5]"], "panel_lin", size=11.0)
    svg.down(cx, top + 70, top + 84)
    svg.layer(x + 16, top + 84, w - 32, 22, "func", "concat → [N, 7]")
    svg.down(cx, top + 106, top + 120)
    svg.layer(x + 16, top + 120, 206, 26, "lin", "Linear(7 → 64) · 512")
    svg.layer(x + 226, top + 120, 74, 26, "act", "Tanh")
    svg.down(cx, top + 146, top + 162, "[N, 64]")
    svg.layer(x + 16, top + 162, 206, 26, "lin", "Linear(64 → 64) · 4,160")
    svg.layer(x + 226, top + 162, 74, 26, "act", "Tanh")
    svg.down(cx, top + 188, top + 204, "[N, 64]")
    svg.layer(x + 16, top + 204, w - 32, 26, "lin", "Linear(64 → 1) · 65")
    svg.down(cx, top + 230, top + 246, "energy U(q) [N, 1]", 190)
    svg.card(x + 16, top + 246, w - 32, 76, kind="act", rx=6, stroke_width=1.3, shadow=False)
    ink = PALETTE["act"][2]
    for dy, text, weight in (
        (17, "−∇_{q} U(q)", 700),
        (34, "train: autograd", 500),
        (50, "inference: 529×529 grid, 0.5 px", 500),
        (66, "bilinear lookup table (LUT)", 500),
    ):
        svg.label(x + w / 2, top + 246 + dy, text, w - 40, size=11.3, fill=ink, anchor="middle", weight=weight)
    svg.io_band(x + 8, top + 328, w - 16, "OUT:", ["force f = (fx, fy)  [N, 2]"], "panel_lin", size=11.0)

    svg.io_box(
        402, top, 176, 360, "act", "Dissipation",
        ins=["raw_γ  [1]", "(learned)"],
        body=[
            "1 learned param",
            "",
            "Γ = softplus(raw_γ)",
            f"  = {s.gamma:.5f}",
            "",
            f"1 − Γ = {s.one_minus_gamma:.5f}",
            "",
            "velocity kept",
            "per frame",
        ],
        outs=["Γ  [1]"],
        stacked=True,
        size=11.0,
    )
    svg.io_box(
        588, top, 212, 360, "conv", "Kamikaze Laws",
        ins=["q_{e}, p_{t+1}   [N, 2]", "rate [N], global_rate"],
        body=[
            "empirical, kind = 1 only",
            "",
            f"if ‖q_{{e}} − p‖ ≤ {s.kamikaze_radius:.0f} px:",
            f" rate −= {s.kamikaze_rate_step:.6f}·global",
            "else rate += same step,",
            " capped at global_rate",
            "",
            "force override (not U):",
            f" f = −{s.kamikaze_accel:.6f}·sign(Δq)",
        ],
        outs=["rate            [N]", "f (kind = 1)    [N, 2]"],
        stacked=True,
        size=10.5,
    )


def draw_event_layer(svg: SvgBuilder, s: ModelSummary, y: float) -> None:
    h = STAGE_END - y
    svg.card(64, y, 748, h, kind="panel_conv")
    svg.title_row(64, y, 748, "panel_conv", "Learned Event Layer  (apply_events)", ("two independent sub-branches", "conv"), size=14.5)

    x, w, top = 76.0, 360.0, y + 30
    cx = x + 110
    svg.card(x, top, w, h - 38, kind="panel_lin", rx=8)
    svg.title_row(x, top, w, "panel_lin", "Pair-Collision MLP", (f"{s.collision_params:,} params", "lin"), size=13)
    svg.io_band(x + 8, top + 28, w - 16, "IN:", [
        f"close pairs (d ≤ {s.collision_near:.0f} px)  [P, 10]",
        "ox_0,oy_0,min_0, ox_1,oy_1,min_1,",
        "size_a/4, size_b/4, kind_a, kind_b",
    ], "panel_lin", size=11.0)
    svg.down(cx, top + 86, top + 101)
    svg.layer(x + 16, top + 101, 244, 25, "lin", "Linear(10 → 32) · 352")
    svg.layer(x + 264, top + 101, 80, 25, "act", "Tanh")
    svg.down(cx, top + 126, top + 142, "[P, 32]")
    svg.layer(x + 16, top + 142, 244, 25, "lin", "Linear(32 → 32) · 1,056")
    svg.layer(x + 264, top + 142, 80, 25, "act", "Tanh")
    svg.down(cx, top + 167, top + 183, "[P, 32]")
    svg.layer(x + 16, top + 183, 190, 25, "lin", "Linear(32 → 1) · 33")
    svg.layer(x + 210, top + 183, 134, 25, "act", "σ(logit) > 0.3")
    svg.down(cx, top + 208, top + 224, "p_coll [P, 1]")
    svg.io_band(x + 8, top + 224, w - 16, "OUT:", ["p_coll > 0.3 → dying flags", "pair held 1 frame, then removed"], "panel_lin", size=11.0)

    svg.io_box(
        448, top, 352, h - 38, "conv", "Blast Growth + Dying Resolution",
        ins=["blasts (size, growing)  [B]", "dying enemies, kind  [N]"],
        body=[
            "empirical law, fixed blast centre",
            "",
            f"grow {s.blast_start:.0f} → {s.blast_peak:.0f} px  (+{s.blast_rate:.0f} px/frame)",
            f"then shrink −{s.blast_rate:.0f} px/frame",
            "remove blast at size ≤ 0",
            "",
            "remove previously dying enemies",
            "dead kamikaze (kind = 1) → new blast",
        ],
        outs=["updated blasts and", "live enemies_{t+1}  [N′]"],
        size=11.0,
        body_gap=16.0,
    )


def draw_rect_law(svg: SvgBuilder, s: ModelSummary) -> None:
    x, w = 824.0, 248.0
    h = STAGE_END - STAGE_Y
    svg.card(x, STAGE_Y, w, h, kind="panel_conv")
    svg.title_row(x, STAGE_Y, w, "panel_conv", "Pattern Rect Evolution", size=14)
    svg.label(x + 12, STAGE_Y + 39, "empirical RectLaw · no PRNG", w - 20, size=11, mono=False, fill=PALETTE["conv"][2])
    svg.io_band(x + 8, STAGE_Y + 50, w - 16, "IN:", [
        "rects_{t}  [R], each:",
        "x, y, w, h, vx, vy, vw, vh,",
        "progress, trend, moving",
    ], "conv", stacked=True, size=11.0)

    steps = [
        ["1. narrow movers (24×64,", "   64×24): long-side v", f"   steers box to {s.narrow_target:.0f}"],
        ["2. (x, y) += (vx, vy)", "   (w, h) += (vw, vh)", "   w, h ≥ 0"],
        ["3. progress +=", f"     trend·{s.rect_sh_step:.5f}", f"   clamp [0, {s.rect_lethal_at:.1f}]"],
        ["4. lethal if moving or", f"   progress ≥ {s.rect_lethal_at:.1f}", "   (warning → hazard)"],
        ["5. static rect turns", "   lethal: overlapping", "   non-blast enemies", "   are marked dying"],
    ]
    outs = ["rects_{t+1}        [R, 6]", "lethal_mask        [R]", "dying marks → enemies_{t+1}"]
    out_y = STAGE_END - 8 - band_height(len(outs), True)
    cursor = STAGE_Y + 160
    boxes = sum(20 + len(lines) * LINE_H for lines in steps)
    step_gap = (out_y - 34 - cursor - boxes) / (len(steps) - 1)
    if step_gap < 18:
        raise ValueError("rect law steps overlap the OUT band")
    for index, lines in enumerate(steps):
        box_h = 20 + len(lines) * LINE_H
        svg.card(x + 10, cursor, w - 20, box_h, kind="conv", rx=6, stroke_width=1.3, shadow=False)
        for row, line in enumerate(lines):
            svg.label(x + 20, cursor + 23 + row * LINE_H, line, w - 34, size=11.0, fill=PALETTE["conv"][2])
        cursor += box_h
        if index < len(steps) - 1:
            svg.down(x + w / 2, cursor, cursor + step_gap)
            cursor += step_gap
    svg.down(x + w / 2, cursor, out_y)
    svg.io_band(x + 8, out_y, w - 16, "OUT:", outs, "conv", stacked=True, size=11.0)


def draw_spawn_law(svg: SvgBuilder, s: ModelSummary) -> None:
    x, w = 1084.0, INNER_R - 1084.0
    h = STAGE_END - STAGE_Y
    ink = PALETTE["conv"][2]
    svg.card(x, STAGE_Y, w, h, kind="panel_conv")
    svg.title_row(x, STAGE_Y, w, "panel_conv", "Spawn Risk Law", size=14)
    svg.label(x + 12, STAGE_Y + 39, "empirical · no PRNG", w - 20, size=11, mono=False, fill=ink)
    svg.io_band(x + 8, STAGE_Y + 50, w - 16, "IN:", [
        "p_{t+1}          [2]",
        "frame t          [1]",
        "rect_count (t=0) [1]",
        f"{s.spawn_points} learned zones",
    ], "conv", stacked=True, size=11.0)

    # Mini map drawn from the learned zone centres: 1 viewBox unit = 1 game pixel.
    map_y = STAGE_Y + 168
    side = 168.0
    ox, oy = x + (w - side) / 2 + 20, map_y + 20
    svg.card(x + (w - side) / 2, map_y, side, side, kind="func", rx=6, stroke_width=1.2, shadow=False)
    svg.add(f'<rect x="{ox:.1f}" y="{oy:.1f}" width="128" height="128" fill="#ffffff" stroke="{EDGE}" stroke-width="1.4" />')
    svg.add(f'<rect x="{ox + 2:.1f}" y="{oy + 2:.1f}" width="123" height="123" fill="none" stroke="{STREAM}" stroke-width="1" stroke-dasharray="4 3" />')
    for px, py in s.spawn_xy:
        svg.add(f'<circle cx="{ox + px:.1f}" cy="{oy + py:.1f}" r="{s.spawn_radius:.1f}" fill="#7bbcc6" fill-opacity="0.4" stroke="{ink}" stroke-width="1.2" />')
    svg.label(ox + 64, oy + 60, "arena", 100, size=11, fill=MUTED, anchor="middle")
    svg.label(ox + 64, oy + 76, "128 × 128", 100, size=11, fill=MUTED, anchor="middle")
    svg.label(x + w / 2, map_y + side + 17, f"{s.spawn_points} zones, r = {s.spawn_radius:.0f} px", w - 16, size=11, fill=ink, anchor="middle", weight=600)

    steps = [
        ["for each zone k with", f"‖p_{{t+1}} − z_{{k}}‖ < {s.spawn_radius:.0f}:"],
        ["rate_{k} = default_{k}", " + by_rects_{k}[count]"],
        ["spawn_cost +=", " rate_{k}·(5000 − 50t)"],
    ]
    svg.label(x + w / 2, map_y + side + 32, "dashed: player range", w - 16, size=11, fill=MUTED, anchor="middle")
    cursor = map_y + side + 48
    for index, lines in enumerate(steps):
        box_h = 20 + len(lines) * LINE_H
        svg.card(x + 8, cursor, w - 16, box_h, kind="conv", rx=6, stroke_width=1.3, shadow=False)
        for row, line in enumerate(lines):
            svg.label(x + 16, cursor + 23 + row * LINE_H, line, w - 28, size=11.0, fill=ink)
        cursor += box_h
        if index < len(steps) - 1:
            svg.down(x + w / 2, cursor, cursor + 44)
            cursor += 44

    for row, line in enumerate(["Stands in for future", "births. No PRNG birth", "is ever simulated."]):
        svg.label(x + w / 2, cursor + 44 + row * 16, line, w - 16, size=11.2, mono=False, fill=MUTED, anchor="middle")
    outs = ["spawn_cost       [1]"]
    out_y = STAGE_END - 8 - band_height(len(outs), True)
    if cursor + 88 > out_y:
        raise ValueError("spawn law steps overlap the OUT band")
    svg.io_band(x + 8, out_y, w - 16, "OUT:", outs, "conv", stacked=True, size=11.0)


def build_specialist_hnn_svg(s: ModelSummary) -> str:
    svg = start_svg()
    draw_header(
        svg,
        title="SpecialistHNNPlanner",
        subtitle="Port-Hamiltonian learned enemy world model + empirical event laws  (no engine cloning, no PRNG)",
        chips=[
            (f"{s.physics_params:,} physics + {s.collision_params:,} collision MLP params", "lin"),
            ("Horizon T = 36", "blk"),
            ("No PRNG / learned world model", "conv"),
        ],
    )

    card_w = (OUTER_W - 3 * 12) / 4
    xs = [OUTER_X + i * (card_w + 12) for i in range(4)]
    draw_input_card(svg, xs[0], card_w, "norm", "Player State (t=0)", [
        "p_{0} = (px, py)        [2]",
        "v_{0} = (pvx, pvy)      [2]",
        "size                [1]",
    ])
    draw_input_card(svg, xs[1], card_w, "panel_blk", "Candidate Actions", [
        "Action::ALL = Neutral + 8 dirs",
        "a = (dx, dy) ∈ {−1,0,1}²  [9, 2]",
        "9 independent rollouts",
    ])
    draw_input_card(svg, xs[2], card_w, "panel_conv", "Enemy State (t=0)", [
        "[N] q=(x,y), v=(vx,vy), size, rate",
        "kind ∈ {0 normal, 1 kamikaze}",
        "blast, moves, growing, inside, dying",
        "global_rate, speed  [1]",
        "difficulty ∈ {1,2,3} · no pickups",
    ], size=10.8)
    draw_input_card(svg, xs[3], card_w, "panel_conv", "Active Rects (t=0)", [
        "[R] x, y, w, h, progress, moving",
        "from RectSnapshot",
        "+ 1-frame diff → vx, vy, vw, vh",
        "  and progress trend",
    ])
    for x, text in zip(xs, ["p_{0}, v_{0}, size", "a [9, 2]", "enemies_{0} [N]", "rects_{0} [R]"]):
        cx = x + card_w / 2
        svg.arrow([(cx, INPUT_Y + INPUT_H), (cx, LOOP_Y)], label=text, label_pos=(cx, mid(INPUT_Y + INPUT_H, LOOP_Y)), stream=True)

    draw_rollout_shell(svg, "learned dynamics + empirical event laws")

    svg.io_box(
        INNER_X, GATE_Y, INNER_W, GATE_H, "proj", "Gate 1 · Pre-Move Hit Check",
        ins=["p_{t} [2],  size [1],  enemies_{t} incl. blasts [N],  lethal rects_{t} [R]"],
        body=["on hit:  cost += 5000 − 50t,   min_gap ← 0,   break  → Terminal Cost"],
        outs=["hit ∈ {bool}   (player box overlaps any enemy, blast or lethal rect)"],
        badge=("checked before any motion", "proj"),
        size=12.0,
    )
    cx = VIEWBOX_W / 2
    svg.arrow([(cx, GATE_Y + GATE_H), (cx, PLAYER_Y)], label="hit = false", label_pos=(cx + 58, mid(GATE_Y + GATE_H, PLAYER_Y)))
    svg.io_box(
        INNER_X, PLAYER_Y, INNER_W, PLAYER_H, "norm", "Stage A · Player Kinematics",
        ins=["p_{t} [2],  v_{p} [2],  a [2]"],
        body=["v_{t+1} = 0.8·v_{p} + 0.5·a            p_{t+1} = clamp(p_{t} + v_{t+1}, [2, 125])"],
        outs=["p_{t+1} [2],  v_{t+1} [2]"],
        badge=("known motion rule", "norm"),
        size=12.0,
    )

    # Stage B: three independent columns.
    gap_y = mid(PLAYER_Y + PLAYER_H, STAGE_Y)
    svg.arrow([(438, PLAYER_Y + PLAYER_H), (438, STAGE_Y)], label="p_{t+1} [2]   (+ carried enemies_{t} [N])", label_pos=(438, gap_y))
    svg.arrow([(1184, PLAYER_Y + PLAYER_H), (1184, STAGE_Y)], label="p_{t+1} [2]", label_pos=(1184, gap_y))
    svg.shape_pill(948, gap_y + 1, "carried rects_{t} [R]", accent=STREAM)
    svg.arrow([(948, gap_y + 11), (948, STAGE_Y)], stream=True)

    draw_force_network(svg, s)
    integ_y, integ_h = STAGE_Y + 438, 176.0
    force_end = STAGE_Y + 398
    for x, text in ((234, "f [N, 2]"), (490, "Γ [1]"), (694, "rate [N], f_{kami}")):
        svg.arrow([(x, force_end), (x, integ_y)], label=text, label_pos=(x, mid(force_end, integ_y)))

    lo, hi = s.knots_d1
    svg.io_box(
        64, integ_y, 748, integ_h, "conv", "Semi-Implicit Euler + Rebound Integrator",
        ins=[
            "q_{t}, v_{t} [N, 4],  f [N, 2],  Γ [1],  rate [N],  rects_{t} [R]",
            "bounce_curve[difficulty](speed) → (static, moving) speed, fixed at t = 0",
        ],
        body=[
            "v′ = v_{t} + f − Γ·v_{t}                  (blasts: same friction, no f)",
            "full rect (progress ≥ 2): push the enemy out at ± bounce speed",
            f"curve speed knots  D1: {lo:.2f}..{hi:.2f}      D2 / D3: up to {s.knots_max:.2f}",
            "arena edge: flip v at −2 and 129 − size       q_{t+1} = q_{t} + rate·v′",
        ],
        outs=["updated enemies (q_{t+1}, v_{t+1})  [N, 4]"],
        badge=("empirical rules", "conv"),
        size=11.3,
        body_gap=16.5,
    )
    event_y = STAGE_Y + 648
    svg.arrow([(438, integ_y + integ_h), (438, event_y)], label="updated enemies [N, 4]", label_pos=(438, mid(integ_y + integ_h, event_y)))
    draw_event_layer(svg, s, event_y)

    draw_rect_law(svg, s)
    draw_spawn_law(svg, s)

    # Merge into Stage C.
    merge_y = mid(STAGE_END, ACC_Y)
    for x, text in ((438, "enemies_{t+1} [N′]  → carry"), (948, "rects_{t+1}, lethal_mask [R]"), (1184, "spawn_cost [1]")):
        svg.arrow([(x, STAGE_END), (x, ACC_Y)], label=text, label_pos=(x, merge_y))
    # The planner scores the gap on post-move bodies, before apply_events runs.
    ya = integ_y + integ_h / 2
    svg.arrow([(INNER_X, ya), (44, ya), (44, ACC_Y - 20), (130, ACC_Y - 20), (130, ACC_Y)], stream=True)
    svg.side_pill(44, STAGE_Y + 784, "post-move, pre-event q_{t+1} [N] → gap")

    draw_accumulator(
        svg,
        ins=[
            "p_{t+1} [2],  size [1],  enemies q_{t+1} (post-move, pre-event) [N],",
            "lethal rects_{t+1} [R],  spawn_cost [1]",
        ],
        carry="running (cost, min_gap)  +  carry (p, v)_{t+1}, enemies_{t+1} [N′], rects_{t+1} [R]",
    )
    draw_terminal_and_argmin(svg, "47/48 @ 6k  |  65.2k @ 100k  |  10.5k fps")
    draw_legend_footer(svg)
    return svg.render()


def build_exact_lookahead_svg() -> str:
    svg = start_svg()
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

    left_w = 800.0
    right_x = OUTER_X + left_w + 12
    right_w = OUTER_X + OUTER_W - right_x
    draw_input_card(svg, OUTER_X, left_w, "norm", "Full NativeGame Snapshot (t=0)", [
        "PicoFixed 16.16 player [p, v, size], enemies [N], rects [R]",
        "hidden PicoRng state          ← not visible to a player",
        "enemy_timer, pattern_timer, active_pattern, score",
        "difficulty, speed, freeze_rate",
    ], badge=("ORACLE INPUT", "act"), size=12.0)
    draw_input_card(svg, right_x, right_w, "panel_blk", "Candidate Actions", [
        "Action::ALL = Neutral + 8 directions",
        "action.mask()  for a ∈ {0..8}  [9]",
        "9 independent rollouts:",
        "  sim = game.clone()",
    ], size=12.0)
    for x, w, text in ((OUTER_X, left_w, "NativeGame snapshot (cloned per action)"), (right_x, right_w, "action mask [9]")):
        cx = x + w / 2
        svg.arrow([(cx, INPUT_Y + INPUT_H), (cx, LOOP_Y)], label=text, label_pos=(cx, mid(INPUT_Y + INPUT_H, LOOP_Y)), stream=True)

    draw_rollout_shell(svg, "sim.advance_frame_headless(mask), in engine order")

    svg.io_box(
        INNER_X, GATE_Y, INNER_W, GATE_H, "proj", "1. collision_check()",
        ins=["player_{t},  enemies_{t} [N],  blasts_{t} [B],  lethal rects_{t} [R]   (PicoFixed 16.16)"],
        body=["on hit:  cost += 5000 − 50t,   min_gap ← 0,   break  → Terminal Cost"],
        outs=["result.dead ∈ {bool}   (exact box overlap; the planner reads it after the frame)"],
        badge=("exact engine", "norm"),
        size=12.0,
    )
    cx = VIEWBOX_W / 2
    svg.arrow([(cx, GATE_Y + GATE_H), (cx, PLAYER_Y)], label="alive", label_pos=(cx + 40, mid(GATE_Y + GATE_H, PLAYER_Y)))
    svg.io_box(
        INNER_X, PLAYER_Y, INNER_W, PLAYER_H, "norm", "2. update_player(mask)",
        ins=["p_{t} [2],  v_{t} [2],  action.mask()"],
        body=["vx, vy = vx·0.8 ± 0.5  (per held button)        p_{t+1} = clamp(p_{t} + v_{t+1}, [2, 125])"],
        outs=["p_{t+1} [2],  v_{t+1} [2]   (PicoFixed 16.16)"],
        badge=("exact engine", "norm"),
        size=12.0,
    )

    spawn_y, spawn_h = STAGE_Y, 208.0
    enemy_y, enemy_h = STAGE_Y + 248, 352.0
    pattern_y, pattern_h = STAGE_Y + 640, 208.0
    svg.arrow([(cx, PLAYER_Y + PLAYER_H), (cx, spawn_y)], label="p_{t+1} [2]   (engine then updates particles, freeze, size)", label_pos=(cx, mid(PLAYER_Y + PLAYER_H, spawn_y)))
    svg.io_box(
        INNER_X, spawn_y, INNER_W, spawn_h, "act", "3. spawn_enemies()",
        ins=["PicoRng,  enemy_timer,  spawn points,  enemy_stats (difficulty),  active_pattern,  p_{t+1} [2]"],
        body=[
            "enemy_timer += 1;   birth when enemy_timer > spawn_threshold()",
            "size ← PicoRng.rnd(100);    corner ← spawn point nearest p_{t+1};    personality ← PicoRng",
            "the rollout sees the exact birth frame, position, size and personality",
        ],
        outs=["exact enemy births  +  updated PicoRng, enemy_timer"],
        badge=("ORACLE ADVANTAGE", "act"),
        size=12.0,
        body_gap=24.0,
    )
    svg.arrow([(cx, spawn_y + spawn_h), (cx, enemy_y)], label="enemies_{t} + births [N]", label_pos=(cx, mid(spawn_y + spawn_h, enemy_y)))
    svg.io_box(
        INNER_X, enemy_y, INNER_W, enemy_h, "norm", "4. update_enemies()",
        ins=["all enemies incl. births [N],  p_{t+1} [2],  rects_{t} [R],  speed,  freeze_rate,  PicoRng"],
        body=[
            "for each enemy, in engine list order:",
            "a.  v ← v·64880/65536 (friction);   grow size;   blast grows to 30 px, then shrinks",
            "b.  marked dying → resolve now: kamikaze becomes a blast, others shatter (draws PicoRng)",
            "c.  homing:  v ± 655/65536 per axis, toward p_{t+1}",
            "d.  full pattern rect: capped rebound;   crush at the arena edge → dying",
            "e.  exact enemy–enemy box overlap → both marked dying",
            "f.  inside the arena: flip v at −2 and 129 − size",
            "g.  kamikaze speed slows within 25 px;   q += v·speed·freeze_rate·enemy.speed",
        ],
        outs=["enemies_{t+1} [N′]  (q, v, size, dying flags, kamikaze blasts)  +  updated PicoRng"],
        badge=("exact engine", "norm"),
        size=12.0,
        body_gap=28.0,
    )
    svg.arrow([(cx, enemy_y + enemy_h), (cx, pattern_y)], label="enemies_{t+1} [N′],  PicoRng", label_pos=(cx, mid(enemy_y + enemy_h, pattern_y)))
    svg.io_box(
        INNER_X, pattern_y, INNER_W, pattern_h, "act", "5. update_pattern_schedule()",
        ins=["PicoRng,  score,  pattern_timer,  active_pattern,  freeze_rate,  enemies_{t+1} [N′]"],
        body=[
            "no active pattern: when the timer expires, PicoRng picks among score-eligible patterns",
            "static:  sh += 0.02·freeze_rate, lethal at sh = 2;  a newly full rect marks enemies dying",
            "moving:  exact target sweeps, waits and spawn-point changes",
        ],
        outs=["active_pattern_{t+1},  lethal rects_{t+1} [R],  dying marks,  updated PicoRng"],
        badge=("ORACLE PRNG", "act"),
        size=12.0,
        body_gap=24.0,
    )

    # Oracle boundary strip sits left of the main downward arrow.
    strip_y, strip_w = STAGE_Y + 870, 856.0
    svg.card(INNER_X, strip_y, strip_w, STAGE_END - strip_y, kind="act", rx=8, stroke_width=1.5, shadow=False)
    svg.chip(76, strip_y + 29, "ORACLE BOUNDARY", kind="act", mono=True, height=24, pad_x=10, font_size=11, solid=True)
    ink = PALETTE["act"][2]
    for row, line in enumerate([
        "ExactLookahead reads the hidden PicoRng and exact PicoFixed 16.16 timers, so it",
        "simulates unspawned enemies and future patterns. SpecialistHNN has no PRNG access:",
        "it learns enemy motion and replaces future births with a spawn risk cost.",
    ]):
        svg.label(224, strip_y + 25 + row * 21, line, strip_w - 168, size=12.5, mono=False, fill=ink, weight=600)

    ax = 1100.0
    svg.arrow([(ax, pattern_y + pattern_h), (ax, ACC_Y)])
    for dy, text in ((894, "p_{t+1} [2]"), (926, "enemies_{t+1} [N′]"), (958, "lethal rects_{t+1} [R]")):
        svg.shape_pill(ax, STAGE_Y + dy, text)

    draw_accumulator(
        svg,
        ins=[
            "p_{t+1} [2],  size [1],  enemies_{t+1} with personality < 2 [N′],",
            "lethal rects_{t+1} [R],  spawn_cost = 0 (exact births are already simulated)",
        ],
        carry="running (cost, min_gap)  +  carry cloned NativeGame (state at t+1)",
    )
    draw_terminal_and_argmin(svg, "48/48 @ 6k  |  81.3k @ 100k  |  16.3k fps")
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
