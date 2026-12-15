#!/usr/bin/env python3
"""Replace the Performance section of a GitHub PR description.

The section starts at the first Markdown heading whose text matches --heading
(case-insensitive substring, default "Performance") and ends before the next
heading of the same or a higher level. If there is no such heading, a new
"### <heading>" section is inserted before "### Details" (vLLM template) or
appended at the end. The body before the edit is saved to --backup-dir.

  update_pr_perf.py --pr 74254 --section-file perf.md --backup-dir <results_dir>
      [--repo vllm-project/vllm] [--heading Performance] [--dry-run]

--section-file holds the section content without its heading line.
"""
import argparse
import datetime
import difflib
import os
import re
import subprocess
import sys
import tempfile

HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")


def replace_section(body, heading, content):
    lines = body.split("\n")
    in_code = False
    start = level = None
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        m = None if in_code else HEADING.match(line)
        if not m:
            continue
        if start is None and heading.lower() in m.group(2).lower():
            start, level = i, len(m.group(1))
        elif start is not None and len(m.group(1)) <= level:
            end = i
            break
    else:
        end = len(lines)
    new = content.strip("\n").split("\n")
    if start is not None:
        return "\n".join(lines[:start + 1] + [""] + new + [""] + lines[end:]), "replaced"
    block = [f"### {heading}", ""] + new + [""]
    for i, line in enumerate(lines):
        m = HEADING.match(line)
        if m and m.group(2).strip().lower() == "details":
            return "\n".join(lines[:i] + block + lines[i:]), "inserted before Details"
    tail = len(lines)
    for i in range(len(lines) - 1, -1, -1):  # keep a trailing "Generated with" footer last
        if "Generated with" in lines[i]:
            tail = i
            break
    return "\n".join(lines[:tail] + [""] + block + lines[tail:]), "appended"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pr", required=True)
    ap.add_argument("--repo", default="vllm-project/vllm")
    ap.add_argument("--heading", default="Performance")
    ap.add_argument("--section-file", required=True)
    ap.add_argument("--backup-dir", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    body = subprocess.run(["gh", "pr", "view", a.pr, "-R", a.repo, "--json", "body", "-q", ".body"],
                          check=True, capture_output=True, text=True, timeout=120).stdout.rstrip("\n")
    content = open(a.section_file).read()
    new, how = replace_section(body, a.heading, content)
    if new == body:
        print("no change")
        return
    os.makedirs(a.backup_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = os.path.join(a.backup_dir, f"pr{a.pr}_body_before_{stamp}.md")
    open(backup, "w").write(body + "\n")
    after = os.path.join(a.backup_dir, f"pr{a.pr}_body_after_{stamp}.md")
    open(after, "w").write(new + "\n")
    sys.stdout.writelines(difflib.unified_diff(body.splitlines(True), new.splitlines(True),
                                               "before", "after", n=1))
    print(f"\nsection {how}; before: {backup}; after: {after}")
    if a.dry_run:
        return
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
        f.write(new + "\n")
    subprocess.run(["gh", "pr", "edit", a.pr, "-R", a.repo, "--body-file", f.name], check=True, timeout=120)
    os.unlink(f.name)
    print(f"updated {a.repo}#{a.pr}")


if __name__ == "__main__":
    main()
