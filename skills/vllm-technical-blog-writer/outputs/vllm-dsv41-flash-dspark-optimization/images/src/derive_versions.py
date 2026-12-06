"""Regenerate zhihu.md and weixin.md from the article (vllm-technical-blog-writer rules). Run from the article dir."""
import re

ART = "vllm-dsv41-flash-dspark-optimization.md"
SKILL_URL = "https://github.com/shen-shanshan/vllm-dev-skills/tree/master/skills/vllm-technical-blog-writer"
STMT_OLD = f"[`vllm-technical-blog-writer`]({SKILL_URL})"

lines = open(ART).read().splitlines()
assert lines[0].startswith("# ") and lines[1] == ""
body = lines[2:]

zh, incode = [], False
for ln in body:
    if ln.startswith("```"):
        incode = not incode
    if not incode and re.match(r"^#{2,4} ", ln):
        ln = ln[1:]
    zh.append(re.sub(r"\(\./images/([^)]+)\.svg\)", r"(./images/\1.png)", ln))
open("zhihu.md", "w").write("\n".join(zh) + "\n")

out, pending, incode, in_refs = [], [], False, False


def flush():
    global pending
    if pending:
        if out and out[-1] != "":
            out.append("")
        out.extend(f"> - {t}：{u}" for t, u in pending)
        out.append("")
        pending = []


for ln in body:
    if ln.startswith("```"):
        incode = not incode
        out.append(ln)
        continue
    if incode:
        out.append(ln)
        continue
    if ln.startswith("## "):
        flush()
        in_refs = "参考资料" in ln
        out.append(ln)
        continue
    if ln.startswith("!["):
        out.append("image")
        continue
    if in_refs and ln.startswith("- "):
        ln = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: m.group(2), ln)
        out.append(ln)
        continue
    ln = ln.replace(STMT_OLD, "`vllm-technical-blog-writer`")

    def sub(m):
        text, url = m.group(1), m.group(2)
        if not re.fullmatch(r"#\d+", text):
            pending.append((text, url))
        return text

    out.append(re.sub(r"\[([^\]]+)\]\(([^)]+)\)", sub, ln))
flush()
while out and out[-1] == "":
    out.pop()
out.append(f"- vllm-technical-blog-writer Skill：{SKILL_URL}")
open("weixin.md", "w").write("\n".join(out) + "\n")
