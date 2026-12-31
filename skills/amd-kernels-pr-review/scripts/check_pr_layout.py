#!/usr/bin/env python3
"""Mechanical checks of an Inferact/amd-kernels PR against the repo's layout and writing rules.

Reads everything through git (no checkout needed), comparing the PR head with the merge base on the base branch:

    git -C <amd-kernels> fetch upstream main pull/<N>/head:pr-<N>
    python3 check_pr_layout.py --repo <amd-kernels> --head pr-<N> [--base upstream/main] [--json out.json]

Findings are leads for the reviewer, not verdicts: ERROR = a rule is very likely broken, WARN = look at it,
INFO = context or something only a reader can judge. Every finding names the rule it comes from (README "Kernel
rules" K1-K7, AGENTS.md, the add-kernel skill, docs/op_entries.md). Verify each one in the code before it goes into a
report. The checks are shallow by design: a clean run does not mean the PR follows the rules.
"""

import argparse
import json
import os
import re
import subprocess
import sys

FORBIDDEN_EXT = (".hip", ".cu", ".cuh", ".cpp", ".cc", ".c", ".h", ".hpp")
# Deployment / release / iteration tokens that must not appear in a package name (rule K6).
BAD_NAME = re.compile(r"(^|_)(dsv\d\w*|deepseek\w*|glm\w*|kimi\w*|qwen\w*|llama\w*|minimax\w*|dspark|ergo|v\d+|new|old|"
                      r"final|tmp|test|iter\d*|opt\d*|fast|try\d*)(_|$)")
HISTORY = re.compile(r"\b(20\d\d-\d\d(-\d\d)?|previously|used to|no longer|was replaced|old version|new version|"
                     r"(we|this) (now|changed))\b", re.I)
AITER_CMP = re.compile(r"(faster|slower|better|worse|speed-?up|vs\.?|than|compared?)\W+(\w+\W+){0,4}aiter|"
                       r"aiter\W+(\w+\W+){0,4}(faster|slower|baseline|is slow)", re.I)
ATOMIC_ADD = re.compile(r"atomic\w*_?(f?add|rmw)|atomicAdd|global_atomic_(f?add|pk_add)|buffer_atomic_(f?add|pk_add)",
                        re.I)
# A module-level table of tuned numbers: NAME = (16, 32, 64) / {...: ...} / parse_rows(...).
CONST_TABLE = re.compile(r"[A-Z][A-Z0-9_]*\s*(:[^=]+)?=\s*(parse_rows|[(\[{][^#]*\d[^#]*,[^#]*\d[^#]*,[^#]*\d)")


def git(repo, *args):
    out = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {out.stderr.strip()}")
    return out.stdout


def show(repo, ref, path):
    try:
        return git(repo, "show", f"{ref}:{path}")
    except RuntimeError:
        return None


def tree(repo, ref, path):
    try:
        return git(repo, "ls-tree", "-r", "--name-only", ref, "--", path).split()
    except RuntimeError:
        return []


def added_lines(repo, base, head, path):
    """(new-file line number, text) of the lines the PR adds to `path`."""
    diff = git(repo, "diff", "-U0", f"{base}...{head}", "--", path)
    out, line = [], 0
    for raw in diff.splitlines():
        m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)", raw)
        if m:
            line = int(m.group(1))
        elif raw.startswith("+") and not raw.startswith("+++"):
            out.append((line, raw[1:]))
            line += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="path of a local amd-kernels clone")
    ap.add_argument("--head", required=True, help="PR head ref, e.g. pr-109")
    ap.add_argument("--base", default="upstream/main", help="base branch ref (default upstream/main)")
    ap.add_argument("--json", help="also write the findings to this JSON file")
    a = ap.parse_args()

    repo, head = a.repo, a.head
    if not os.path.exists(os.path.join(repo, ".git")):
        sys.exit(f"--repo {repo}: not a git checkout (~ expands to $HOME={os.path.expanduser('~')}; "
                 f"pass the clone's real path)")
    base = git(repo, "merge-base", a.base, head).strip()
    findings = []

    def add(level, rule, where, msg):
        findings.append({"level": level, "rule": rule, "where": where, "msg": msg})

    status = [line.split("\t") for line in git(repo, "diff", "--name-status", "-M", f"{base}...{head}").splitlines()]
    changed = {row[-1]: row[0][0] for row in status}

    # Packages touched: amd_kernels/<category>/<package>/...
    packages = {}
    for path, st in changed.items():
        parts = path.split("/")
        if len(parts) >= 4 and parts[0] == "amd_kernels" and parts[1] != "common":
            packages.setdefault(f"{parts[1]}/{parts[2]}", set()).add(st)
        if path.endswith(FORBIDDEN_EXT) and path.startswith("amd_kernels/") and st != "D":
            add("ERROR", "K2 FlyDSL only", path, "non-FlyDSL source file (HIP / C / C++)")
    index = show(repo, head, "amd_kernels/README.md") or ""

    for pkg in sorted(packages):
        cat, name = pkg.split("/")
        new = not tree(repo, base, f"amd_kernels/{pkg}/")
        files = {p.split("/")[-1] for p in tree(repo, head, f"amd_kernels/{pkg}/")}
        if not files:
            add("INFO", "layout", pkg, "package deleted")
            continue
        family = name.endswith("_common")
        # A package with only host.py holds tuned rows for shared kernels; it has no kernel of its own.
        rows_only = not family and not (files - {"README.md", "__init__.py", "host.py"})
        touched = sorted(p.split("/", 3)[3] for p in changed if p.startswith(f"amd_kernels/{pkg}/"))
        add("INFO", "layout", pkg, f"{'new' if new else 'changed'} {'family' if family else 'shape package'}; "
            f"changed by the PR: {', '.join(touched)}; files at head: {', '.join(sorted(files))}")
        if new and BAD_NAME.search(name):
            add("WARN", "K6 names", pkg, "name carries a model / release / iteration token; names hold the "
                "computation and the shape only")
        need = {"README.md", "__init__.py"} | (set() if family or rows_only else {"reference.py"})
        for f in sorted(need - files):
            add("ERROR" if new else "WARN", "add-kernel layout", pkg, f"missing {f}")
        if rows_only:
            add("INFO", "layout", pkg, "rows-only package (host.py only): kernel, reference and tests live in "
                "the family")
        if not family and not rows_only:
            tests = [p for p in tree(repo, head, f"tests/{pkg}/") if p.split("/")[-1].startswith("test_")]
            if not tests:
                add("ERROR" if new else "WARN", "add-kernel tests", pkg, f"no tests/{pkg}/test_*.py")
            test_src = "".join(show(repo, head, p) or "" for p in tests)
            if tests and "reference" not in test_src:
                add("WARN", "K3 reference is the contract", f"tests/{pkg}", "tests do not import reference.py")
            if re.search(r"^def\s+(_?ref\w*|reference\w*)\s*\(", test_src, re.M):
                add("WARN", "K3 reference is the contract", f"tests/{pkg}", "tests define their own reference")
            if tests and not re.search(r"compile|warm", test_src, re.I):
                add("WARN", "K4 warm-up", f"tests/{pkg}", "no warm-up / no-compile-after test found")
            elif tests:
                add("INFO", "K4 warm-up", f"tests/{pkg}", "a warm-up test exists: check by reading that it covers "
                    "every mode / tier of the entry (count the modes in host.py)")
            if new and not tree(repo, head, f"benchmarks/{pkg}/"):
                add("WARN", "add-kernel benchmark", pkg, f"no benchmarks/{pkg}/ (graph-replay benchmark)")
            pkg_src = "".join(show(repo, head, f"amd_kernels/{pkg}/{f}") or "" for f in files if f.endswith(".py"))
            if new and "entry(" not in pkg_src and "warm_up" not in pkg_src and "prepare" not in pkg_src:
                add("WARN", "K4 warm-up", pkg, "no warm_up.entry / prepare_* in the package")
            if re.search(r"\bRESIDENT\b", pkg_src):
                add("INFO", "co-residency", pkg, "declares RESIDENT: check the number against the launch grid")
            routed = any(name in (show(repo, head, p) or "")
                         for p in tree(repo, head, f"amd_kernels/{cat}/") if p.endswith(".py") and "_common/" in p)
            if new and not routed:
                add("WARN", "op entries", pkg, "no *_common family routes to this package (Routes table)")
        elif family:
            cat_init = show(repo, head, f"amd_kernels/{cat}/__init__.py") or ""
            if new and name not in cat_init:
                add("ERROR", "op entries", f"amd_kernels/{cat}/__init__.py", f"family {name} is not re-exported")
        if new and f"{cat}/{name}" not in index:
            add("ERROR", "AGENTS.md index", "amd_kernels/README.md", f"no line for {pkg}")
        readme_path = f"amd_kernels/{pkg}/README.md"
        readme = show(repo, head, readme_path)
        if readme and len(readme.splitlines()) > 60:
            before = len((show(repo, base, readme_path) or "").splitlines())
            n = len(readme.splitlines())
            add("ERROR" if n > before else "WARN", "AGENTS.md README", readme_path,
                f"{n} lines > 60" + (f" (was {before})" if before else ""))
        if readme and readme_path in changed and not family and not rows_only:
            perf = re.search(r"^#+\s*Performance.*?(?=^#|\Z)", readme, re.S | re.M | re.I)
            if not perf:
                add("WARN", "AGENTS.md README", readme_path, "no Performance section")
            elif not re.search(r"baseline|today|served|current path|before", perf.group(0), re.I):
                add("INFO", "AGENTS.md README", readme_path,
                    "performance table names no baseline (the path the server runs today); many merged READMEs "
                    "lack one too, so it matters most when Rows spans rest on it")

    for path, st in sorted(changed.items()):
        if st == "D" or not path.endswith((".py", ".md")):
            continue
        lines = added_lines(repo, base, head, path)
        in_pkg = path.startswith("amd_kernels/")
        if path.endswith(".py") and st == "A" and in_pkg:
            first = (show(repo, head, path) or "").lstrip().splitlines()[:1]
            if not first or not first[0].startswith("# SPDX-License-Identifier"):
                add("WARN", "AGENTS.md attribution", path, "new file does not start with the SPDX lines")
        for no, text in lines:
            if path.endswith(".py") and re.match(r"\s*(import|from)\s+(triton|gluon)\b", text):
                add("ERROR", "K2 FlyDSL only", f"{path}:{no}", text.strip())
            if not in_pkg:
                continue
            if path.endswith(".py") and ATOMIC_ADD.search(text) and not text.lstrip().startswith("#"):
                add("WARN", "K7 no atomic adds into outputs", f"{path}:{no}", f"atomic add: check it only counts "
                    f"tickets / flags: {text.strip()[:100]}")
            if path.endswith(".py") and CONST_TABLE.match(text) and \
                    not any(t.lstrip().startswith("#") for n2, t in lines if no - 3 <= n2 < no):
                add("INFO", "AGENTS.md measured constant", f"{path}:{no}",
                    f"constant table with no comment above it (measured? where is the sweep?): {text.strip()[:80]}")
            # Whole added lines, so docstring bodies and Markdown are covered; code rarely matches these words.
            if HISTORY.search(text):
                add("WARN", "AGENTS.md no history", f"{path}:{no}", text.strip()[:120])
            if "aiter" in text.lower() and AITER_CMP.search(text):
                add("WARN", "AGENTS.md no AITER comparison", f"{path}:{no}", text.strip()[:120])

    order = {"ERROR": 0, "WARN": 1, "INFO": 2}
    findings.sort(key=lambda f: (order[f["level"]], f["where"]))
    print(f"base {base[:10]}  head {git(repo, 'rev-parse', head).strip()[:10]}  "
          f"{len(changed)} files, {len(packages)} packages")
    for f in findings:
        print(f"{f['level']:5} [{f['rule']}] {f['where']}: {f['msg']}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(findings, fh, ensure_ascii=False, indent=1)
    return 1 if any(f["level"] == "ERROR" for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
