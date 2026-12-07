#!/bin/sh
# Usage: tools/audit.sh [poster/index.html] -> prints audit JSON
CH=${CHROME:-$HOME/Library/Caches/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-mac-arm64/chrome-headless-shell}
F=$(cd "$(dirname "${1:-$(dirname "$0")/../index.html}")" && pwd)/$(basename "${1:-index.html}")
"$CH" --headless --disable-gpu --allow-file-access-from-files --window-size=1600,1200 --virtual-time-budget=6000 --dump-dom "file://$F?audit" 2>/dev/null \
 | /usr/bin/python3 -c "import sys,re,html;m=re.search(r'<pre id=\"audit-out\"[^>]*>(.*?)</pre>',sys.stdin.read(),re.S);print(html.unescape(m.group(1)) if m else 'NO AUDIT OUTPUT')"
