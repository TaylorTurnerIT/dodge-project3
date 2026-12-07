# Dodge research poster

- `index.html`: poster source (1600×1200 artboard; prints at 48×36 in).
- `dodge_poster_48x36.pdf`: print file. `dodge_poster_preview.png`: 4800×3600 preview.
- `assets/`: real game frames from the deterministic recreation, the cartridge logo, embedded fonts (Silkscreen, Space Mono; SIL OFL), and `qr_repo.svg` (QR code to https://github.com/TaylorTurnerIT/dodge-project3).
- `assets/hero_imagined.png` (panel 3A) is redrawn from the game state on one pixel grid by `scene()` in `tools/make_assets.py`. `assets/fan_thumb.png` is a crop of it. Its `CROP_TOP` must match `.hero img{top:…}` in `index.html`.
- `tools/render.sh OUT` renders a 4800×3600 preview PNG, 48×36 in PDF, quadrant crops, and runs the layout audit (`tools/audit.js`).

Rebuild the images:

1. Copy `tools/poster_frames.rs` to `crates/dodge-danger/examples/` and run `cargo build --release -p dodge-danger --example poster_frames`.
2. `target/release/examples/poster_frames models/specialist_tier1_events.json RUN 32002 3 30000 250`
3. `POLICY=neutral target/release/examples/poster_frames models/specialist_tier1_events.json STILL 32001 1 2000 50`
4. `python poster/tools/make_assets.py RUN STILL`
5. Crop the panel 2 thumbnail: `hero_imagined.png` box (800, 720, 1504, 1424), resized to 264×264 with nearest-neighbour scaling, saved as `assets/fan_thumb.png`.

Rebuild the PDF with headless Chromium: `chrome-headless-shell --headless --allow-file-access-from-files --virtual-time-budget=5000 --no-pdf-header-footer --print-to-pdf=poster/dodge_poster_48x36.pdf file://$PWD/poster/index.html`
