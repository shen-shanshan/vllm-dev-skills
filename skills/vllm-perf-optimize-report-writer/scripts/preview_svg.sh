#!/usr/bin/env bash
# Render every SVG of a tutorial to PNG so the agent can look at each figure (Read the PNG) and fix overflow,
# overlap and missing glyphs before finishing.
# usage: preview_svg.sh <tutorial_dir>/images [png_out_dir (default /tmp/svg_preview)]
# Uses rsvg-convert when present (sudo apt-get install -y librsvg2-bin fonts-noto-cjk); otherwise cairosvg in a
# throwaway venv. Chinese needs a CJK font: if `fc-list :lang=zh` is empty, put one in ~/.fonts, e.g.
#   curl -sSfL -o ~/.fonts/NotoSansSC.ttf \
#     "https://github.com/google/fonts/raw/main/ofl/notosanssc/NotoSansSC%5Bwght%5D.ttf" && fc-cache -f
# cairosvg reads only the first font family, so the preview copies use the installed CJK family alone.
set -euo pipefail
src="${1:?usage: preview_svg.sh <images_dir> [png_out_dir]}"
out="${2:-/tmp/svg_preview}"
mkdir -p "$out"
fam="$(fc-list :lang=zh family 2>/dev/null | head -1 | cut -d, -f1)"
[[ -n "$fam" ]] || echo "preview_svg.sh: no CJK font found (fc-list :lang=zh); Chinese will render as boxes" >&2
render=""
if command -v rsvg-convert >/dev/null; then
  render=rsvg
else
  venv=/tmp/svg_preview_venv
  [[ -x "$venv/bin/python" ]] || { python3 -m venv "$venv" && "$venv/bin/pip" install -q cairosvg; }
  render=cairo
fi
for f in "$src"/*.svg; do
  b="$(basename "$f" .svg)"
  tmp="$out/$b.svg"
  if [[ -n "$fam" ]]; then
    sed -E "s/font-family='[^']*'/font-family='$fam'/g; s/font-family=\"[^\"]*\"/font-family=\"$fam\"/g" "$f" > "$tmp"
  else
    cp "$f" "$tmp"
  fi
  if [[ "$render" == rsvg ]]; then
    rsvg-convert -w 1400 "$tmp" -o "$out/$b.png"
  else
    "$venv/bin/python" -c "import cairosvg, sys; cairosvg.svg2png(url=sys.argv[1], write_to=sys.argv[2], output_width=1400)" \
      "$tmp" "$out/$b.png"
  fi
  echo "$out/$b.png"
done
