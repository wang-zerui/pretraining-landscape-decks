#!/usr/bin/env bash
# preview.sh <deck.md> [outdir]  — build PPTX + HTML twin, print the HTML to PDF with headless Chrome,
# render page PNGs + contact sheets. Then READ <outdir>/pages/sheet_01.png and check every slide.
# Env: WIDTH=512 (page PNG width), NO_BUILDS=1 (collapse build steps).
set -euo pipefail
MD="${1:?usage: preview.sh <deck.md> [outdir]}"
MD="$(cd "$(dirname "$MD")" && pwd)/$(basename "$MD")"
OUTDIR="${2:-$(dirname "$MD")}"
mkdir -p "$OUTDIR"
BASE="$(basename "${MD%.md}")"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PPTX="$OUTDIR/$BASE.pptx"; HTML="$OUTDIR/$BASE.html"; PDF="$OUTDIR/$BASE.pdf"
EXTRA=""; [ "${NO_BUILDS:-0}" = "1" ] && EXTRA="--no-builds"

# pyrun <pkgs...> -- <script> [args]: uv if available, else python3 with pip-installed packages.
pyrun() {
  local pkgs=() mods=()
  while [ "$1" != "--" ]; do pkgs+=("$1"); shift; done; shift
  if command -v uv >/dev/null 2>&1; then
    local w=(); for p in "${pkgs[@]}"; do w+=(--with "$p"); done
    uv run --python 3.12 "${w[@]}" python "$@"
  else
    for p in "${pkgs[@]}"; do case "$p" in python-pptx) mods+=(pptx);; pillow) mods+=(PIL);; *) mods+=("$p");; esac; done
    python3 -c "import $(IFS=,; echo "${mods[*]}")" 2>/dev/null || \
      python3 -m pip install -q "${pkgs[@]}" 2>/dev/null || python3 -m pip install -q --break-system-packages "${pkgs[@]}"
    python3 "$@"
  fi
}

# shellcheck disable=SC2086
pyrun python-pptx pillow qrcode -- "$HERE/build_deck.py" "$MD" -o "$PPTX" --html "$HTML" $EXTRA

CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
[ -x "$CHROME" ] || CHROME="$(command -v google-chrome || command -v chromium || command -v chromium-browser || command -v chrome || true)"
if [ -n "$CHROME" ] && [ -x "$CHROME" ]; then
  rm -f "$PDF"
  "$CHROME" --headless=new --disable-gpu --no-first-run --hide-scrollbars --allow-file-access-from-files \
    --force-color-profile=srgb --virtual-time-budget=5000 --no-pdf-header-footer \
    --print-to-pdf="$PDF" "file://$HTML" >/dev/null 2>&1 || true
  if [ -s "$PDF" ]; then
    pyrun pymupdf pillow -- "$HERE/render_pdf_pages.py" "$PDF" --out "$OUTDIR/pages" --width "${WIDTH:-512}"
    echo "preview: $PDF ; sheets: $OUTDIR/pages/sheet_*.png ; editable deck: $PPTX"
  else
    echo "warn: Chrome print-to-pdf produced nothing; open $HTML in a browser instead" >&2
  fi
else
  echo "warn: Google Chrome not found; open $HTML in a browser to preview" >&2
fi
