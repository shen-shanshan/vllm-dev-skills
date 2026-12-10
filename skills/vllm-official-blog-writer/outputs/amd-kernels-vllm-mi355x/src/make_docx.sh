#!/usr/bin/env bash
# Export the post to Word: SVG figures rendered to PNG, the lead's document styles, no duplicate captions.
#   bash src/make_docx.sh            (needs pandoc and rsvg-convert)
set -euo pipefail
cd "$(dirname "$0")/.."
STEM=2026-12-10-amd-kernels-vllm-mi355x
B=$(mktemp -d)
for f in assets/figures/$STEM/*; do
  case $f in
    *.svg) rsvg-convert -w 2000 -o "$B/$(basename "${f%.svg}").png" "$f" ;;
    *.png) cp "$f" "$B/" ;;
  esac
done
python3 - "$STEM.md" "$B" <<'PY'
import re, sys
src, b = sys.argv[1], sys.argv[2]
s = open(src).read()
fm, body = re.match(r"^---\n(.*?)\n---\n(.*)$", s, re.S).groups()
get = lambda k: re.search(rf'^{k}: "(.*)"$', fm, re.M).group(1)
body = re.sub(r"\]\(assets/figures/[^/]+/([\w-]+)\.(?:svg|png)\)", lambda m: f"]({b}/{m.group(1)}.png)", body)
meta = f'---\ntitle: "{get("title")}"\nauthor: "{get("author")}"\nsubtitle: "{get("summary")}"\n---\n'
open(f"{b}/post.md", "w").write(meta + body)
PY
# Reference doc: pandoc's default parts with the lead draft's styles, plus the pandoc styles it lacks.
python3 - amd-kernels-vllm-blog.docx "$B" <<'PY'
import re, subprocess, sys, zipfile
lead, b = sys.argv[1], sys.argv[2]
dflt = subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"], capture_output=True, check=True).stdout
open(f"{b}/default.docx", "wb").write(dflt)
zd, zl = zipfile.ZipFile(f"{b}/default.docx"), zipfile.ZipFile(lead)
styles, base = zl.read("word/styles.xml").decode(), zd.read("word/styles.xml").decode()
have = set(re.findall(r'w:styleId="([^"]+)"', styles))
extra = [m.group(0) for m in re.finditer(r'<w:style [^>]*w:styleId="([^"]+)".*?</w:style>', base, re.S)
         if m.group(1) not in have]
styles = styles.replace("</w:styles>", "".join(extra) + "</w:styles>")
with zipfile.ZipFile(f"{b}/ref.docx", "w", zipfile.ZIP_DEFLATED) as z:
    for n in zd.namelist():
        data = styles.encode() if n == "word/styles.xml" else (
            zl.read(n) if n == "word/theme/theme1.xml" and n in zl.namelist() else zd.read(n))
        z.writestr(n, data)
PY
pandoc "$B/post.md" -f markdown-implicit_figures-tex_math_dollars --shift-heading-level-by=-1 \
  --reference-doc="$B/ref.docx" --resource-path="$B" -o "$STEM.docx"
rm -rf "$B"
echo "wrote $STEM.docx"
