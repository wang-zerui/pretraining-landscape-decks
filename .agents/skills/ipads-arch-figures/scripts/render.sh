#!/usr/bin/env bash
# render.sh <fig.svg> [outdir]  — SVG -> vector PDF (exact pt MediaBox) + PNG preview.
# Requires: Google Chrome (preferred) or rsvg-convert. Env: SCALE=3 (PNG zoom).
set -euo pipefail

SVG="${1:?usage: render.sh <fig.svg> [outdir]}"
OUTDIR="${2:-$(cd "$(dirname "$SVG")" && pwd)}"
BASE="$(basename "${SVG%.svg}")"
SCALE="${SCALE:-3}"

[ -f "$SVG" ] || { echo "error: $SVG not found" >&2; exit 1; }
mkdir -p "$OUTDIR"

# Width/height in pt from the root <svg> tag (must be width="Npt" height="Npt").
read -r W H < <(python3 - "$SVG" <<'PY'
import re, sys
head = open(sys.argv[1], encoding="utf-8").read(4096)
m = re.search(r'<svg[^>]*?\swidth="([\d.]+)pt"[^>]*?\sheight="([\d.]+)pt"', head, re.S)
if not m:
    sys.exit('error: root <svg> needs width="...pt" height="...pt"')
print(m.group(1), m.group(2))
PY
)

CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
[ -x "$CHROME" ] || CHROME="$(command -v google-chrome || command -v chromium || true)"

if [ -n "$CHROME" ] && [ -x "$CHROME" ]; then
  # Work in a temp dir with a plain relative filename: immune to spaces/unicode paths.
  TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
  cp "$SVG" "$TMP/fig.svg"
  cat > "$TMP/wrap.html" <<EOF
<!doctype html><html><head><meta charset="utf-8">
<style>@page{size:${W}pt ${H}pt;margin:0}html,body{margin:0;padding:0}</style></head>
<body><img src="fig.svg" style="display:block;width:${W}pt;height:${H}pt"></body></html>
EOF
  # CSS px = pt * 96/72; screenshot window sized exactly to the figure.
  read -r PXW PXH < <(python3 -c "import math;print(math.ceil($W*4/3), math.ceil($H*4/3))")
  "$CHROME" --headless=new --disable-gpu --no-first-run --hide-scrollbars \
    --force-color-profile=srgb --virtual-time-budget=4000 \
    --print-to-pdf="$TMP/fig.pdf" --no-pdf-header-footer \
    "file://$TMP/wrap.html" >/dev/null 2>&1
  "$CHROME" --headless=new --disable-gpu --no-first-run --hide-scrollbars \
    --force-color-profile=srgb --virtual-time-budget=4000 \
    --screenshot="$TMP/fig.png" --window-size="${PXW},${PXH}" \
    --force-device-scale-factor="$SCALE" --default-background-color=FFFFFFFF \
    "file://$TMP/fig.svg" >/dev/null 2>&1
  [ -s "$TMP/fig.pdf" ] && [ -s "$TMP/fig.png" ] || { echo "error: Chrome render failed" >&2; exit 1; }
  cp "$TMP/fig.pdf" "$OUTDIR/$BASE.pdf"; cp "$TMP/fig.png" "$OUTDIR/$BASE.png"
elif command -v rsvg-convert >/dev/null; then
  rsvg-convert -f pdf -o "$OUTDIR/$BASE.pdf" "$SVG"
  rsvg-convert -f png --zoom "$SCALE" -o "$OUTDIR/$BASE.png" "$SVG"
else
  echo "error: need Google Chrome or rsvg-convert (brew install librsvg)" >&2; exit 1
fi

echo "rendered ${W}x${H}pt:"
ls -la "$OUTDIR/$BASE.pdf" "$OUTDIR/$BASE.png"
