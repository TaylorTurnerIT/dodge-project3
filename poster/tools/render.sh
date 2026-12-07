#!/bin/sh
# Usage: tools/render.sh OUTDIR  -> poster.png (4800x3600), poster_1600.png, quadrants, poster.pdf, audit.json
set -e
D=$(cd "$(dirname "$0")/.." && pwd); O=$1; mkdir -p "$O"
CH=${CHROME:-$HOME/Library/Caches/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-mac-arm64/chrome-headless-shell}
"$CH" --headless --disable-gpu --allow-file-access-from-files --hide-scrollbars --window-size=1600,1200 --force-device-scale-factor=3 --virtual-time-budget=6000 --screenshot="$O/poster.png" "file://$D/index.html" 2>/dev/null
"$CH" --headless --disable-gpu --allow-file-access-from-files --virtual-time-budget=6000 --no-pdf-header-footer --print-to-pdf="$O/poster.pdf" "file://$D/index.html" 2>/dev/null
"$D/tools/audit.sh" "$D/index.html" > "$O/audit.json"
${PY:-$D/../.venv/bin/python} - "$O" <<'PY'
import sys; from PIL import Image
o=sys.argv[1]; im=Image.open(f'{o}/poster.png'); w,h=im.size
for n,(x,y) in {'tl':(0,0),'tr':(w//2,0),'bl':(0,h//2),'br':(w//2,h//2)}.items(): im.crop((x,y,x+w//2,y+h//2)).save(f'{o}/quadrant_{n}.png')
im.resize((1600,1200),Image.LANCZOS).save(f'{o}/poster_1600.png')
PY
