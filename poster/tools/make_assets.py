"""Build poster images from the cartridge and from poster_frames dumps.

Usage (project venv with numpy + Pillow):
  python poster/tools/make_assets.py RUN_D3_DIR NEUTRAL_D1_DIR
RUN_D3_DIR:     poster_frames dump, specialist, seed 32002, D3, cap 30000, snap 250
NEUTRAL_D1_DIR: poster_frames dump with POLICY=neutral, seed 32001, D1, cap 2000, snap 50
"""
import json, math, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "poster" / "assets"
PAL = np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in
                "000000 1D2B53 7E2553 008751 AB5236 5F574F C2C3C7 FFF1E8 FF004D FFA300 FFEC27 00E436 29ADFF 83769C FF77A8 FFCCAA".split()], dtype=np.uint8)
DIRS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)]
NAMES = ["neutral", "left", "right", "up", "down", "up_left", "up_right", "down_left", "down_right"]


def load(run):
    frames = np.fromfile(Path(run) / "frames.bin", dtype=np.uint8).reshape(-1, 128, 128)
    labels = [json.loads(line) for line in open(Path(run) / "frames.jsonl")]
    return frames, labels


def png(arr, path, scale=8):
    Image.fromarray(PAL[arr]).resize((128 * scale, 128 * scale), Image.NEAREST).save(path)


def logo():
    lines = (ROOT / "assets" / "dodge.p8").read_text().split("\n")
    i = lines.index("__gfx__") + 1
    rows = []
    while not lines[i].startswith("__"):
        rows.append(lines[i]); i += 1
    sheet = Image.new("RGBA", (128, len(rows)))
    for y, row in enumerate(rows):
        for x, c in enumerate(row[:128]):
            v = int(c, 16)
            sheet.putpixel((x, y), tuple(PAL[v]) + ((0,) if v == 0 else (255,)))
    sprite = sheet.crop((8, 8, 8 + 112, 8 + 56))  # sprite 17, 14x7 tiles
    sprite.resize((112 * 12, 56 * 12), Image.NEAREST).save(OUT / "logo.png")


def player_path(p, d, n=36):
    # Player rule used by the planner: v = 0.8 v + 0.5 a, position clamped to [2, 125].
    x, y, vx, vy = p[:4]
    pts = [(x, y)]
    for _ in range(n):
        vx = 0.8 * vx + 0.5 * d[0]; vy = 0.8 * vy + 0.5 * d[1]
        x = min(max(x + vx, 2), 125); y = min(max(y + vy, 2), 125)
        pts.append((x, y))
    return pts


CROP_TOP = 152 / (580 / 128)  # game row at the top of the poster's hero crop (.hero img top:-152px)


def components(mask):
    """4-connected components of a boolean 128x128 mask, as lists of (x, y)."""
    seen = np.zeros_like(mask, bool); out = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]: continue
        st = [(x0, y0)]; seen[y0, x0] = True; comp = []
        while st:
            x, y = st.pop(); comp.append((x, y))
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= nx < 128 and 0 <= ny < 128 and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True; st.append((nx, ny))
        out.append(comp)
    return out


def scene(frames, labels, frame, out, G=2, UP=8):
    """Hero picture redrawn from game state on one pixel grid (G cells per game pixel), then upscaled.

    Pillars (the timed hazard pattern) come from the frame, because the label stores only their count.
    Enemies, the player, the imagined enemy positions and the 9 rollouts come from the labels.
    """
    i = next(k for k, l in enumerate(labels) if l["frame"] == frame); l = labels[i]; f = frames[i]
    BG, INK, CREAM, RED, YEL = (41, 173, 255), (29, 43, 83), (255, 241, 232), (255, 0, 77), (255, 236, 39)
    N = 128 * G
    im = Image.new("RGB", (N, N), BG); d = ImageDraw.Draw(im)
    cell = lambda x, y, c, w=1, h=1: d.rectangle([x * G, y * G, (x + w) * G - 1, (y + h) * G - 1], fill=c)
    px, py, vx, vy = l["player"][:4]
    # pattern pillars: large cream components of the frame, away from the player and the enemies
    for comp in components(f == 7):
        xs = [x for x, _ in comp]; ys = [y for _, y in comp]
        if len(comp) < 60 or min(math.hypot(x - px, y - py) for x, y in comp) < 3: continue  # skip the player's own trail
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        cell(x0, y0 + 1, INK, x1 - x0 + 1, y1 - y0 + 1); cell(x0, y0, CREAM, x1 - x0 + 1, y1 - y0 + 1)
    # imagined enemy positions for the chosen move (learned model, every 4 frames), oldest faintest
    chosen = NAMES.index(l["action"]); R = l["imagined"]; smp = R[chosen]["samples"]
    lay = Image.new("RGBA", (N, N), (0, 0, 0, 0)); dl = ImageDraw.Draw(lay)
    for t, s_ in enumerate(smp[1:], 1):
        a = int(70 + 130 * t / len(smp))
        for x, y, sz, kind in s_:
            if kind == -1: continue
            x, y, sz = int(x), int(y), int(sz)
            dl.rectangle([x * G, y * G, (x + sz + 1) * G - 1, (y + sz + 1) * G - 1], outline=INK + (a,), width=G)
    im.paste(lay, (0, 0), lay); d = ImageDraw.Draw(im)
    # enemies now (filled squares, outlined squares, round ones), with the game's 1-pixel navy shadow
    for x, y, sz, kind in l["enemies"]:
        x, y, sz = int(x), int(y), int(sz)
        if kind >= 2:
            for c, dy in ((INK, 1), (CREAM, 0)): d.ellipse([(x - 4) * G, (y - 4 + dy) * G, (x + 5) * G - 1, (y + 5 + dy) * G - 1], fill=c)
        elif kind == 1:
            for c, dy in ((INK, 1), (CREAM, 0)): d.rectangle([x * G, (y + dy) * G, (x + sz + 1) * G - 1, (y + sz + 1 + dy) * G - 1], outline=c, width=G)
        else:
            cell(x, y + 1, INK, sz + 1, sz + 1); cell(x, y, CREAM, sz + 1, sz + 1)
    # rollouts on the same grid: aliased lines, 1 game pixel wide, navy shadow 1 game pixel down
    def path(P, c, w):
        Q = [(x * G, y * G) for x, y in P]
        d.line([(x, y + G) for x, y in Q], fill=INK, width=w); d.line(Q, fill=c, width=w)
    def cross(x, y, s=2.6 * G):
        for c, dy in ((INK, G), (RED, 0)):
            d.line([(x - s, y - s + dy), (x + s, y + s + dy)], fill=c, width=2 * G)
            d.line([(x - s, y + s + dy), (x + s, y - s + dy)], fill=c, width=2 * G)
    CP = player_path(l["player"], DIRS[chosen]); CPq = [(x * G, y * G) for x, y in CP]
    ends = []
    for j in range(9):
        if j == chosen: continue
        pts = player_path(l["player"], DIRS[j]); fh = R[j]["first_hit"]
        if fh is not None: pts = pts[:fh + 1]
        path(pts, RED if fh is not None else (0, 228, 54), 3)
        ends.append((pts[-1], fh, j))
    k = next(i for i, (x, y) in enumerate(CP) if y < CROP_TOP + 3.5)
    (ax, ay), (bx, by) = CP[k - 1], CP[k]; ux, uy = bx - ax, by - ay; n = math.hypot(ux, uy); ux, uy = ux / n, uy / n
    hs = 4.0
    tri = [(bx, by), (bx - ux * hs - uy * hs * 0.7, by - uy * hs + ux * hs * 0.7), (bx - ux * hs + uy * hs * 0.7, by - uy * hs - ux * hs * 0.7)]
    d.polygon([(x * G, (y + 1) * G) for x, y in tri], fill=INK)
    path(CP[:k] + [(bx - ux * hs * 0.6, by - uy * hs * 0.6)], YEL, 4)
    d.polygon([(x * G, y * G) for x, y in tri], fill=YEL)
    for (ex, ey), fh, j in ends:
        ex, ey = ex * G, ey * G
        if fh is None: continue
        dp = math.hypot(ex - px * G, ey - py * G)
        if dp < 5.5 * G:  # hit right next to the player: place the mark 7.5 px out along the move's direction
            ux, uy = DIRS[j]; n = math.hypot(ux, uy)
            nx, ny = (px + ux / n * 7.5) * G, (py + uy / n * 7.5) * G
        elif min(math.hypot(ex - x, ey - y) for x, y in CPq) < 2.5 * G:  # keep hit marks off the chosen path
            nx, ny = ex - 2.5 * G, ey + 2.5 * G
        else:
            nx = None
        if nx is not None:
            d.line([(ex, ey + G), (nx, ny + G)], fill=INK, width=3); d.line([(ex, ey), (nx, ny)], fill=RED, width=3)
            ex, ey = nx, ny
        cross(round(ex), round(ey))
    # player: the poster's pixel disc (same rule as circ() in index.html), navy outline and shadow
    cx, cy = round(px), round(py)
    def disc(r, c, dy=0):
        for yy in range(-r, r + 1):
            hw = int(math.sqrt(r * r - yy * yy) + 0.35)
            cell(cx - hw, cy + yy + dy, c, 2 * hw + 1, 1)
    disc(4, INK, 1); disc(4, INK); disc(3, CREAM)
    im.resize((N * UP, N * UP), Image.NEAREST).save(out)



if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    logo()
    b, L = load(sys.argv[1])
    F = {l["frame"]: i for i, l in enumerate(L)}
    scene(b, L, 13750, OUT / "hero_imagined.png")
    for f in (250, 5500, 11750, 18000): png(b[F[f]], OUT / f"ramp_{f}.png")
    for f in (246, 248, 250): png(b[F[f]], OUT / f"stack_{f}.png")
    nb, nL = load(sys.argv[2])
    png(nb[-1], OUT / f"stationary_f{nL[-1]['frame']}.png")
