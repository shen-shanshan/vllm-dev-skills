#!/usr/bin/env python3
"""Summarize the critical-path shape of AMDGPU kernels in an ISA dump (FLYDSL_DEBUG_DUMP_ASM=1 output).

Per kernel: static instruction count, register / LDS / scratch use, and the "tail" after the last instruction
matching --tail-after (default: the last v_readlane, i.e. the end of a wave-wide reduction), with the waits, memory
ops and branches in it. Give two files to compare a baseline and a candidate side by side.

usage:
  isa_stats.py new.s                      # one dump
  isa_stats.py old.s new.s                # baseline vs candidate
  isa_stats.py old.s new.s --kernel eplb --tail-after 'v_readlane' --show-tail
"""
import argparse
import re
import sys

WAIT = re.compile(r"^s_waitcnt\b")
VMEM = re.compile(r"^(buffer|global|flat|scratch)_(load|store|atomic)")
ATOMIC = re.compile(r"atomic")
LDS = re.compile(r"^ds_")
BRANCH = re.compile(r"^s_(cbranch|branch|setpc)")
EXEC = re.compile(r"^s_\w*saveexec")
META = {
    "vgpr": re.compile(r"\.amdhsa_next_free_vgpr\s+(\d+)"),
    "agpr_off": re.compile(r"\.amdhsa_accum_offset\s+(\d+)"),
    "sgpr": re.compile(r"\.amdhsa_next_free_sgpr\s+(\d+)"),
    "lds_bytes": re.compile(r"\.amdhsa_group_segment_fixed_size\s+(\d+)"),
    "scratch_bytes": re.compile(r"\.amdhsa_private_segment_fixed_size\s+(\d+)"),
}


def parse(path):
    """Return {kernel: {"insts": [str], meta...}} for every .amdhsa_kernel in the dump."""
    kernels, cur = {}, None
    for raw in open(path):
        line = raw.split(";")[0].rstrip()
        s = line.strip()
        m = re.match(r"^([A-Za-z_][\w.$]*):$", line)
        if m and not m.group(1).startswith(".L"):
            cur = kernels.setdefault(m.group(1), {"insts": []})
            continue
        if s.startswith(".amdhsa_kernel "):
            cur = kernels.setdefault(s.split()[1], {"insts": []})
            continue
        if cur is None or not s:
            continue
        if s.startswith(".Lfunc_end"):
            continue
        for key, rx in META.items():
            mm = rx.search(s)
            if mm:
                cur[key] = int(mm.group(1))
        if raw[:1] == "\t" and not s.startswith(".") and not s.endswith(":") and re.match(r"^[a-z_]\w*", s):
            cur["insts"].append(s)
    return {k: v for k, v in kernels.items() if v["insts"]}


def stats(k, tail_rx):
    insts = k["insts"]
    last = max((i for i, s in enumerate(insts) if tail_rx.search(s)), default=-1)
    tail = insts[last + 1:] if last >= 0 else []
    count = lambda xs, rx: sum(1 for s in xs if rx.search(s))  # noqa: E731
    return {
        "insts": len(insts),
        "waits": count(insts, WAIT),
        "vmem": count(insts, VMEM),
        "branches": count(insts, BRANCH),
        "exec_masks": count(insts, EXEC),
        "vgpr": k.get("vgpr"),
        "agpr_off": k.get("agpr_off"),
        "sgpr": k.get("sgpr"),
        "lds_bytes": k.get("lds_bytes"),
        "scratch_bytes": k.get("scratch_bytes"),
        "tail_insts": len(tail) if last >= 0 else None,
        "tail_waits": count(tail, WAIT) if last >= 0 else None,
        "tail_vmem_loads": count(tail, re.compile(r"^(buffer|global|flat)_load")) if last >= 0 else None,
        "tail_atomics": count(tail, ATOMIC) if last >= 0 else None,
        "tail_lds": count(tail, LDS) if last >= 0 else None,
        "tail_branches": count(tail, BRANCH) if last >= 0 else None,
        "_tail": tail,
    }


def pick(kernels, sub, path):
    names = [n for n in kernels if sub is None or sub in n]
    if not names:
        sys.exit(f"{path}: no kernel matching {sub!r}; found: {', '.join(kernels) or 'none'}")
    if len(names) > 1:
        print(f"{path}: {len(names)} kernels match, using {names[0]} (others: {', '.join(names[1:])})",
              file=sys.stderr)
    return names[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="one dump, or baseline then candidate")
    ap.add_argument("--kernel", help="substring of the kernel name (default: first kernel in each file)")
    ap.add_argument("--tail-after", default=r"^v_readlane", help="regex marking the start of the tail")
    ap.add_argument("--show-tail", action="store_true", help="print the tail instructions")
    a = ap.parse_args()
    if len(a.files) > 2:
        ap.error("give one or two files")
    tail_rx = re.compile(a.tail_after)
    cols = []
    for path in a.files:
        ks = parse(path)
        name = pick(ks, a.kernel, path)
        cols.append((path, name, stats(ks[name], tail_rx)))
    keys = [k for k in cols[0][2] if not k.startswith("_")]
    hdr = ["metric"] + [f"{c[0]} ({c[1]})" for c in cols] + (["delta"] if len(cols) == 2 else [])
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for k in keys:
        vals = [c[2][k] for c in cols]
        row = [k] + ["-" if v is None else str(v) for v in vals]
        if len(cols) == 2:
            row.append(f"{vals[1] - vals[0]:+d}" if None not in vals else "-")
        print("| " + " | ".join(row) + " |")
    if a.show_tail:
        for path, name, st in cols:
            print(f"\n# tail of {name} in {path} ({len(st['_tail'])} instructions)")
            print("\n".join(st["_tail"]))


if __name__ == "__main__":
    main()
