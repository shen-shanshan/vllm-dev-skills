#!/usr/bin/env python3
"""Regenerate zhihu.md and weixin.md from the article (run from anywhere)."""
import os
import re

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SKILL_URL = "https://github.com/shen-shanshan/vllm-dev-skills/tree/master/skills/vllm-technical-blog-writer"
src = open(os.path.join(D, "vllm-dynamic-eplb-lpt-2d.md"), encoding="utf-8").read()
body = src.split("\n", 2)[2]  # drop the title line and the blank line after it

z = re.sub(r"^(#{2,4}) ", lambda m: m.group(1)[1:] + " ", body, flags=re.M)
z = re.sub(r"\./images/([\w-]+)\.svg", r"./images/\1.png", z)
open(os.path.join(D, "zhihu.md"), "w", encoding="utf-8").write(z)

out, pending, in_code, in_refs = [], [], False, False


def flush():
    if pending:
        if out and out[-1] != "":
            out.append("")
        out.extend(f"> - {t}：{u}" for t, u in pending)
        out.append("")
        pending.clear()


def rep(m):
    text, url = m.group(1), m.group(2)
    if re.fullmatch(r"[\w./-]*#\d+", text):
        return text
    pending.append((text.strip("`"), url))
    return text


for ln in body.split("\n"):
    if ln.startswith("```"):
        in_code = not in_code
        out.append(ln)
        continue
    if in_code:
        out.append(ln)
        continue
    if ln.startswith("## "):
        flush()
        in_refs = "参考资料" in ln
        out.append(ln)
        continue
    if re.match(r"!\[.*\]\(\./images/", ln):
        out.append("image")
        continue
    if ln.startswith("> 🤖"):
        out.append(re.sub(r"\[(`vllm-technical-blog-writer`)\]\([^)]*\)", r"\1", ln))
        continue
    if in_refs and ln.startswith("- "):
        out.append(re.sub(r"\[[^\]]*\]\(([^)]*)\)", r"\1", ln))
        continue
    ln = re.sub(r"\[(`[^`]+`)\]\(([^)]+)\)", rep, ln)
    parts = re.split(r"(`[^`]*`)", ln)
    out.append("".join(p if p.startswith("`") else re.sub(r"\[([^\]]+)\]\(([^)]+)\)", rep, p) for p in parts))
flush()
w = "\n".join(out).rstrip("\n") + f"\n- vllm-technical-blog-writer Skill：{SKILL_URL}\n"
open(os.path.join(D, "weixin.md"), "w", encoding="utf-8").write(re.sub(r"\n{3,}", "\n\n", w))
