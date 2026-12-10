#!/usr/bin/env python3
"""Check a vLLM blog post before handing it over; optionally build the submission copy.

    python3 check_post.py outputs/<slug>/YYYY-MM-DD-<slug>.md            # check the working copy
    python3 check_post.py outputs/<slug>/YYYY-MM-DD-<slug>.md --submit   # + write outputs/<slug>/submit/
    python3 check_post.py _posts/YYYY-MM-DD-<slug>.md --blog-root .      # a post inside the blog repo

Errors (exit 1): bad file name, missing/invalid front matter, summary > 240
characters, referenced figure or `image` missing, CJK characters, AI-generated
disclaimers. Warnings: TODO placeholders, hard-wrapped prose, figure directory
not matching the post stem, figures without alt text.

The working copy under outputs/ links figures relatively (assets/figures/<stem>/<file>), so any
Markdown viewer shows them. Jekyll needs site paths, so --submit writes submit/_posts/<stem>.md with
those links made absolute (/assets/figures/...) and copies the figures to submit/assets/figures/<stem>/;
copy the contents of submit/ into the root of vllm-project.github.io. With --blog-root (a post already
in the blog repo), body links must be absolute. The front matter `image` is always a site path.
"""

import shutil

import argparse
import os
import re
import sys

NAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})-([a-z0-9]+(?:-[a-z0-9]+)*)\.md$")
CJK_RE = re.compile(r"[　-〿㐀-䶿一-鿿＀-￯]")
AI_RE = re.compile(
    r"(generated|drafted|written|assisted|produced|created)\s+(with|by|using)\s+"
    r"(the\s+help\s+of\s+)?(an?\s+)?(ai|llm|claude|chatgpt|gpt|copilot|agent|skill)\b"
    r"|\bai[- ]generated\b|vllm-(official|technical)-blog-writer|本文由",
    re.IGNORECASE,
)
LINK_RE = re.compile(r"!\[([^\]]*)\]\(((?:\./|/)?assets/[^)\s]+)\)|\b(?:src|href)=\"((?:\./|/)?assets/[^\"]+)\"")
REQUIRED = ("layout", "title", "author", "summary", "image", "tags")


def parse_front_matter(text):
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if not m:
        return None, text
    fm, key = {}, None
    for line in m.group(1).splitlines():
        kv = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", line)
        if kv:
            key, val = kv.group(1), kv.group(2).strip()
            fm[key] = val.strip("'\"") if val else []
        elif key and re.match(r"^\s*-\s+", line) and isinstance(fm.get(key), list):
            fm[key].append(re.sub(r"^\s*-\s+", "", line).strip("'\""))
    if isinstance(fm.get("tags"), str) and fm["tags"].startswith("["):
        fm["tags"] = [t.strip(" '\"") for t in fm["tags"].strip("[]").split(",") if t.strip()]
    return fm, text[m.end():]


def prose_lines(body):
    """Yield (lineno, line) for prose lines outside code fences, HTML and front matter."""
    in_code = in_raw = False
    for i, line in enumerate(body.splitlines(), 1):
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        if re.match(r"^\s*<(script|style)\b", line):
            in_raw = True
        if not in_code and not in_raw:
            yield i, line
        if re.search(r"</(script|style)>", line):
            in_raw = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("post")
    ap.add_argument("--blog-root", help="blog repo root, for a post already in vllm-project.github.io")
    ap.add_argument("--submit", nargs="?", const="", metavar="DIR",
                    help="write the Jekyll copy to DIR (default: <post dir>/submit)")
    args = ap.parse_args()

    path = os.path.abspath(args.post)
    post_dir = os.path.dirname(path)
    root = os.path.abspath(args.blog_root) if args.blog_root else post_dir
    text = open(path, encoding="utf-8").read()
    errors, warnings = [], []

    name = NAME_RE.match(os.path.basename(path))
    stem = os.path.basename(path)[:-3]
    if not name:
        errors.append("file name must be YYYY-MM-DD-<kebab-slug>.md")

    fm, body = parse_front_matter(text)
    if fm is None:
        errors.append("missing front matter (--- ... ---) at the top")
        fm = {}
    for key in REQUIRED:
        if not fm.get(key):
            errors.append(f"front matter: missing `{key}`")
    if fm.get("layout") and fm["layout"] != "post":
        errors.append("front matter: layout must be `post`")
    summary = fm.get("summary") or ""
    if isinstance(summary, str) and len(summary) > 240:
        errors.append(f"front matter: summary is {len(summary)} characters (max 240)")
    tags = fm.get("tags") or []
    if isinstance(tags, list):
        for t in tags:
            if t != t.lower() or " " in t:
                warnings.append(f"tag `{t}` is not lowercase kebab-case")
        if not 1 <= len(tags) <= 6:
            warnings.append(f"{len(tags)} tags (usually 2–6)")
    if "TODO" in str(fm.get("author", "")):
        warnings.append("author is still a TODO placeholder — ask the user")
    if fm.get("math") != "true":
        unescaped = body.replace("\\$", "")
        if re.search(r"\$\$|\$[^$\n]*[\\^_{][^$\n]*\$", unescaped):
            warnings.append("post seems to use LaTeX but front matter lacks `math: true`")

    # Figures
    figs = []
    img = fm.get("image")
    if isinstance(img, str) and img:
        figs.append(("", img, "front matter image"))
    for key in ("social_image",):
        if isinstance(fm.get(key), str) and fm[key]:
            figs.append(("", fm[key], f"front matter {key}"))
    for m in LINK_RE.finditer(body):
        alt, url = m.group(1), m.group(2) or m.group(3)
        figs.append((alt, url, "body"))
        if m.group(2) is not None and not alt.strip():
            warnings.append(f"figure without alt text: {url}")
    for _, url, where in figs:
        absolute = url.startswith("/")
        if where == "body":
            if args.blog_root and not absolute:
                errors.append(f"{url}: posts in the blog repo link figures as /assets/figures/{stem}/<file>")
            if not args.blog_root and absolute:
                errors.append(f"{url}: the working copy links figures relatively, as assets/figures/{stem}/<file> "
                              "(--submit makes them absolute)")
        elif not absolute:
            errors.append(f"{where}: {url} must be a site path, /assets/figures/{stem}/<file>")
        f = os.path.join(root, re.split(r"[#?]", re.sub(r"^\.?/", "", url))[0])
        if not os.path.isfile(f):
            errors.append(f"{where}: missing file {url} (looked for {f})")
        elif name and "assets/figures/" in url and f"assets/figures/{stem}/" not in url:
            warnings.append(f"{url} is not under assets/figures/{stem}/")
    if re.search(r"!\[[^\]]*\]\((?:\.\./|images/)", body):
        errors.append(f"image links must point into assets/figures/{stem}/")

    # Language and disclaimers
    for i, line in enumerate(text.splitlines(), 1):
        if CJK_RE.search(line):
            errors.append(f"line {i}: CJK characters (post must be English): {line.strip()[:80]}")
        if AI_RE.search(line):
            errors.append(f"line {i}: AI-generated disclaimer or generator credit: {line.strip()[:80]}")

    # Placeholders and hard wraps
    prev, wrapped = "", []
    for i, line in prose_lines(body):
        if re.search(r"\bTODO\b|\bTBD\b|\[placeholder\]|XXX", line):
            warnings.append(f"body line {i}: placeholder: {line.strip()[:80]}")
        plain = lambda s: s and not re.match(r"^\s*([#>|<*\-+]|\d+\.|!\[|\[\^|$)", s)
        if plain(prev) and plain(line) and len(prev) < 110 and not prev.rstrip().endswith(("  ", "<br>")):
            wrapped.append(i)
        prev = line
    if wrapped:
        shown = ", ".join(map(str, wrapped[:8])) + (" …" if len(wrapped) > 8 else "")
        warnings.append(f"{len(wrapped)} line(s) look hard-wrapped, body lines {shown} "
                        "(one paragraph per line; ignore for intentional line lists)")

    for w in dict.fromkeys(warnings):
        print(f"WARN  {w}")
    for e in dict.fromkeys(errors):
        print(f"ERROR {e}")

    if args.submit is not None and not args.blog_root:
        if errors:
            print("submission copy not written: fix the errors first")
        else:
            out = os.path.abspath(args.submit or os.path.join(post_dir, "submit"))
            jekyll = re.sub(r"(\]\(|src=\"|href=\")(?:\./)?assets/", lambda m: m.group(1) + "/assets/", text)
            os.makedirs(os.path.join(out, "_posts"), exist_ok=True)
            with open(os.path.join(out, "_posts", stem + ".md"), "w", encoding="utf-8") as f:
                f.write(jekyll)
            figs_src = os.path.join(post_dir, "assets", "figures", stem)
            figs_dst = os.path.join(out, "assets", "figures", stem)
            if os.path.isdir(figs_src):
                shutil.rmtree(figs_dst, ignore_errors=True)
                shutil.copytree(figs_src, figs_dst)
            print(f"wrote {out}/_posts/{stem}.md and {out}/assets/figures/{stem}/ "
                  "(copy both into the root of vllm-project.github.io)")

    print(f"{len(errors)} error(s), {len(set(warnings))} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
