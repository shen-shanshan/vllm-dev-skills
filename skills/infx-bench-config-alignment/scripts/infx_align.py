#!/usr/bin/env python3
"""Diff a local InferenceX / AgentX run against the CI config it is compared with.

Reads the CI side from an InferenceX git ref with ``git show`` only (no code from
that ref is executed): the master-config entry, the srt-slurm recipe (base +
override, nulls removed), the golden acceptance length the CI connector
(infx/srt_slurm/synthetic_acceptance.py) injects into the vLLM
speculative-config, and the agentx-harness pin in
infx/bench/agentic/requirements.txt. Reads the local side from the live
processes (/proc/<pid>/cmdline and environ) or from expanded command files,
plus the harness / router / engine venvs and the vLLM checkout. Prints a
Markdown report with one row per item: ok / DIFF / CI only / local only.

Usage (server and router already up, client not started yet):
  infx_align.py --pr 5323 --config-key dsv41flash-fp4-mi355x-vllm-agentic-dspark-dep8 \\
      --override override_dep8_c512 --server-pid auto --router-pid auto \\
      --agentx-runtime ~/vllm/agentx_runtime_1014 --vllm-repo ~/vllm/vllm \\
      --engine-python ~/vllm/vllm/.venv/bin/python --out report.md
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

E2E = "inferencex-e2e"
RECIPES = f"{E2E}/benchmarks/single_node/srt-slurm-recipes"
MASTERS = (f"{E2E}/configs/amd-master.yaml", f"{E2E}/configs/nvidia-master.yaml")
GOLDEN = f"{E2E}/infx/golden_al_distribution"
HARNESS_REQ = f"{E2E}/infx/bench/agentic/requirements.txt"
# Local env vars worth reporting when CI does not set them.
ENV_PREFIXES = ("VLLM_", "AITER", "MORI_", "HIP_", "ROCM", "HSA_", "NCCL_", "RCCL_",
                "PYTORCH_", "TORCH", "OMP_", "CUDA_", "TRITON_", "AMD_", "GPU_", "UCX_",
                "LD_PRELOAD", "LISTEN_BACKLOG")
# Engine args that differ by design between a cluster and a local box.
BENIGN_ARGS = {"host", "port", "model"}
ENGINE_PACKAGES = ("vllm", "torch", "triton", "amd-aiter", "aiter", "amd-kernels",
                   "mori", "flydsl", "transformers")
SUSPECT_SUBJECT = re.compile(r"\b(debug|wip|tmp|temp|hack|print|trace|do not merge)\b", re.I)


# --------------------------------------------------------------------------- git / CI side
def git(repo: Path, *args: str, check: bool = True) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if check and result.returncode:
        raise SystemExit(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout if result.returncode == 0 else ""


def show(repo: Path, ref: str, path: str) -> str | None:
    result = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{path}"],
                            capture_output=True, text=True)
    return result.stdout if result.returncode == 0 else None


def find_master_entry(repo: Path, ref: str, key: str) -> tuple[str, dict, list[str]]:
    for path in MASTERS:
        text = show(repo, ref, path)
        if not text:
            continue
        data = yaml.safe_load(text) or {}
        if key in data:
            return path, data[key], entry_comments(text, key)
    raise SystemExit(f"config key {key!r} not found in {MASTERS} at {ref}")


def entry_comments(text: str, key: str) -> list[str]:
    lines = text.splitlines()
    try:
        start = lines.index(f"{key}:")
    except ValueError:
        return []
    out = []
    for line in lines[start + 1:]:
        if not line.lstrip().startswith("#"):
            break
        out.append(line.strip().lstrip("#").strip())
    return out


def deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def null_paths(value, prefix: str = "") -> list[str]:
    if not isinstance(value, dict):
        return []
    out = []
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        out += [path] if item is None else null_paths(item, path)
    return out


def without_nulls(value):
    if isinstance(value, dict):
        return {k: without_nulls(v) for k, v in value.items() if v is not None}
    return value


def select_variant(raw: dict, override: str) -> tuple[dict, list[str]]:
    if "base" not in raw:
        return raw, []
    if override == "base":
        return without_nulls(raw["base"]), null_paths(raw["base"])
    if override not in raw:
        names = ", ".join(sorted(k for k in raw if k.startswith(("override_", "zip_override_"))))
        raise SystemExit(f"override {override!r} not in recipe; available: {names}")
    merged = deep_merge(raw["base"], raw[override])
    return without_nulls(merged), null_paths(raw[override])


def golden_al(repo: Path, ref: str, model_prefix: str, spec: dict, thinking: str,
              verify: str) -> tuple[str, float]:
    """Mirror of infx.golden_al_distribution select_curve + golden_length (vLLM only)."""
    identities = yaml.safe_load(show(repo, ref, f"{GOLDEN}/identities.yaml") or "{}") or {}
    method = str(spec.get("method", "")).lower()
    if method in ("eagle", "nextn"):
        method = "eagle3" if model_prefix == "minimaxm3" else "mtp"
    matches = []
    for name, data in identities.items():
        sel = data.get("select", {})
        if model_prefix not in sel.get("model_prefixes", []) or sel.get("method") != method:
            continue
        family = "gqa" if "gqa" in str(spec.get("model", "")).lower() else "default"
        if sel.get("draft_family") and sel["draft_family"] != family:
            continue
        if sel.get("verify") and sel["verify"] != verify:
            continue
        kv = spec.get("kv_cache_dtype")
        if sel.get("draft_kv_cache_dtype") and str(kv).lower() != sel["draft_kv_cache_dtype"]:
            continue
        if sel.get("draft_sample") and spec.get("draft_sample_method") != sel["draft_sample"]:
            continue
        rank = sum(sel.get(k) is not None for k in
                   ("draft_family", "draft_sample", "verify", "draft_kv_cache_dtype"))
        matches.append((rank, name))
    if not matches:
        raise SystemExit(f"no golden curve for {model_prefix} {method} verify={verify}")
    best = max(rank for rank, _ in matches)
    names = [name for rank, name in matches if rank == best]
    if len(names) > 1:
        raise SystemExit(f"several golden curves match: {names}")
    curve = yaml.safe_load(show(repo, ref, f"{GOLDEN}/{names[0]}.yaml") or "{}")
    curve.pop("collection", None)
    curve.pop("source_run", None)
    [(_, modes)] = curve.items()
    return names[0], float(modes[thinking][int(spec["num_speculative_tokens"])])


def ci_speculative_config(repo: Path, ref: str, args: dict, model_prefix: str,
                          thinking: str, spec_decoding: str) -> dict | None:
    """What synthetic_acceptance.build_overrides does to a vLLM role (throughput run)."""
    raw = args.get("speculative-config")
    if raw is None:
        return None
    spec = json.loads(raw) if isinstance(raw, str) else dict(raw)
    info = {"recipe": dict(spec), "curve": None, "al": None}
    if spec_decoding == "none":
        info["note"] = "spec-decoding none in the master config: real verification"
    elif spec.get("enable_adaptive_verification") is True:
        if spec.get("rejection_sample_method") == "synthetic" or "synthetic_acceptance_length" in spec:
            spec["rejection_sample_method"] = "block"
            spec.pop("synthetic_acceptance_length", None)
        info["note"] = "adaptive verification: no golden AL"
    else:
        method = spec.get("rejection_sample_method")
        verify = "block" if method == "synthetic" else (method or "standard")
        info["curve"], info["al"] = golden_al(repo, ref, model_prefix, spec, thinking, verify)
        spec.update(rejection_sample_method="synthetic", synthetic_acceptance_length=info["al"])
    info["ci"] = spec
    return info


# --------------------------------------------------------------------------- local side
def find_pid(kind: str) -> int:
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        argv = [a.decode(errors="replace") for a in argv if a]
        if kind == "server" and server_args_start(argv) is not None:
            pids.append(int(entry.name))
        if kind == "router" and router_args_start(argv) is not None:
            pids.append(int(entry.name))
    if not pids:
        raise SystemExit(f"no running {kind} process found; pass --{kind}-cmd instead")
    return min(pids)  # the launching (parent) process


def server_args_start(argv: list[str]) -> int | None:
    for i, token in enumerate(argv[:-1]):
        if Path(token).name == "vllm" and argv[i + 1] == "serve":
            return i + 2
        if token == "vllm.entrypoints.openai.api_server":
            return i + 1
    return None


def router_args_start(argv: list[str]) -> int | None:
    for i, token in enumerate(argv):
        if Path(token).name in ("vllm-router", "vllm_router"):
            return i + 1
    return None


def read_cmd_file(path: str) -> list[str]:
    text = Path(path).expanduser().read_text().replace("\\\n", " ")
    return shlex.split(text, comments=True)


def read_env_file(path: str) -> dict[str, str]:
    env = {}
    for line in Path(path).expanduser().read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):]
        if "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            env[key] = value.strip("'\"")
    return env


def proc_argv(pid: int) -> list[str]:
    raw = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    return [a.decode(errors="replace") for a in raw if a]


def proc_env(pid: int) -> dict[str, str]:
    raw = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    return dict(a.decode(errors="replace").split("=", 1) for a in raw if b"=" in a)


def parse_flags(tokens: list[str]) -> tuple[dict, list[str]]:
    """``--k v`` / ``--k=v`` / ``--flag`` / ``--no-flag`` -> {k: value}; leftovers positional."""
    flags, positional, i = {}, [], 0
    while i < len(tokens):
        token = tokens[i]
        if not token.startswith("--"):
            positional.append(token)
            i += 1
            continue
        key, eq, value = token[2:].partition("=")
        key = key.replace("_", "-")
        if eq:
            flags[key] = value
        elif i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
            flags[key] = tokens[i + 1]
            i += 1
        elif key.startswith("no-"):
            flags[key[3:]] = False
        else:
            flags[key] = True
        i += 1
    return flags, positional


def norm(value):
    """Compare values the way the CLI sees them: JSON strings as objects, numbers as floats."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [norm(v) for v in value] if len(value) != 1 else norm(value[0])
    if isinstance(value, dict):
        return {k: norm(v) for k, v in value.items()}
    text = str(value)
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    try:
        parsed = json.loads(text)
    except ValueError:
        return text
    return norm(parsed) if isinstance(parsed, (dict, list, int, float)) else text


def show_value(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, (dict, list)):
        value = json.dumps(value, separators=(",", ":"))
    return f"`{value}`".replace("|", "\\|")


def compare(ci: dict, local: dict | None, benign: set[str] = frozenset()) -> list[tuple]:
    rows = []
    for key in sorted(set(ci) | set(local or {})):
        c, l = ci.get(key), (local or {}).get(key)
        if local is None:
            status = "(local not given)"
        elif key in benign:
            status = "expected"
        elif key not in ci:
            status = "local only"
        elif key not in local:
            status = "ok" if norm(c) is False else "CI only"
        else:
            status = "ok" if norm(c) == norm(l) else "DIFF"
        rows.append((key, c, l, status))
    return rows


def dist_versions(site: Path, names: tuple[str, ...]) -> dict[str, str]:
    found = {}
    for info in site.glob("*.dist-info"):
        name, _, version = info.name[: -len(".dist-info")].partition("-")
        if name.replace("_", "-").lower() in names:
            found[name.replace("_", "-").lower()] = version
    return found


def venv_versions(venv: Path, names: tuple[str, ...]) -> dict[str, str]:
    for site in venv.expanduser().glob("**/lib/python*/site-packages"):
        found = dist_versions(site, names)
        if found:
            return found
    return {}


def engine_versions(python: str) -> dict[str, str]:
    code = ("import importlib.metadata as m, json\nout = {}\n"
            f"for p in {list(ENGINE_PACKAGES)!r}:\n"
            "    try: out[p] = m.version(p)\n    except Exception: pass\n"
            "print(json.dumps(out))")
    result = subprocess.run([os.path.expanduser(python), "-c", code],
                            capture_output=True, text=True)
    return json.loads(result.stdout) if result.returncode == 0 else {}


def vllm_code(repo: Path, hints: list[str]) -> list[str]:
    lines = [f"- local HEAD: `{git(repo, 'rev-parse', '--short=10', 'HEAD').strip()}` "
             f"(`{git(repo, 'rev-parse', '--abbrev-ref', 'HEAD').strip()}`)"]
    dirty = git(repo, "status", "--porcelain", "--untracked-files=no").strip()
    lines.append(f"- working tree: {'**DIRTY**: ' + ', '.join(dirty.split()[1::2][:10]) if dirty else 'clean'}")
    for hint in hints:
        sha = git(repo, "rev-parse", "--verify", "-q", f"{hint}^{{commit}}", check=False).strip()
        if not sha:
            lines.append(f"- CI hint `{hint}`: not in the local repo (fetch it, or not a vLLM commit)")
            continue
        ancestor = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", sha, "HEAD"]).returncode == 0
        if not ancestor:
            lines.append(f"- CI hint `{hint}`: **not an ancestor of HEAD**")
            continue
        log = git(repo, "log", "--oneline", "--no-decorate", f"{sha}..HEAD").splitlines()
        lines.append(f"- CI hint `{hint}`: ancestor of HEAD, {len(log)} local commit(s) on top")
        for entry in log[:40]:
            mark = " **← suspect**" if SUSPECT_SUBJECT.search(entry) else ""
            lines.append(f"  - `{entry}`{mark}")
    return lines


# --------------------------------------------------------------------------- report
def table(title: str, rows: list[tuple], headers=("Key", "CI", "Local", "Status")) -> list[str]:
    out = [f"### {title}", "", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for key, c, l, status in rows:
        bold = f"**{status}**" if status in ("DIFF", "CI only", "local only") else status
        out.append(f"| `{key}` | {show_value(c)} | {show_value(l)} | {bold} |")
    return out + [""]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="/home/shashen/vllm/InferenceX", help="InferenceX clone")
    ref = p.add_mutually_exclusive_group(required=True)
    ref.add_argument("--pr", type=int, help="fetch pull/<N>/head into refs/remotes/pr/<N> and use it")
    ref.add_argument("--ref", help="git ref / SHA the CI run used")
    p.add_argument("--config-key", required=True, help="master-config key, e.g. dsv41flash-fp4-mi355x-vllm-agentic-dspark-dep8")
    p.add_argument("--recipe", help="recipe path under srt-slurm-recipes (default: from the master config)")
    p.add_argument("--override", help="override_* variant (default: from the master config srt-recipe)")
    p.add_argument("--role", default=None, help="recipe role (default: decode, else agg)")
    p.add_argument("--thinking", default="thinking_on", choices=("thinking_on", "thinking_off"),
                   help="CI THINKING_MODE (benchmark-tmpl.yml sets thinking_on)")
    p.add_argument("--server-pid", help="'auto' or a PID of the running vllm serve")
    p.add_argument("--server-cmd", help="file with the expanded vllm serve command line")
    p.add_argument("--server-env", help="file with KEY=VALUE lines (with --server-cmd)")
    p.add_argument("--router-pid", help="'auto' or a PID of the running vllm-router")
    p.add_argument("--router-cmd", help="file with the expanded router command line")
    p.add_argument("--router-env", help="file with KEY=VALUE lines (with --router-cmd)")
    p.add_argument("--agentx-runtime", help="AGENTX_RUNTIME dir (its venv holds agentx-harness)")
    p.add_argument("--router-venv", help="venv holding vllm-router")
    p.add_argument("--engine-python", help="python of the engine venv (package versions)")
    p.add_argument("--vllm-repo", help="local vLLM checkout to compare with the image code")
    p.add_argument("--vllm-hint", action="append", default=[],
                   help="vLLM commit the CI image is built from (repeatable; default: SHAs in the image tag/comments)")
    p.add_argument("--out", help="write the Markdown report here as well")
    p.add_argument("--json", help="write the resolved CI config as JSON")
    a = p.parse_args()

    repo = Path(a.repo).expanduser()
    if a.pr:
        git(repo, "fetch", "-q", "origin", f"+pull/{a.pr}/head:refs/remotes/pr/{a.pr}")
        a.ref = f"pr/{a.pr}"
    sha = git(repo, "rev-parse", "--short=10", a.ref).strip()

    master_path, entry, comments = find_master_entry(repo, a.ref, a.config_key)
    space = entry["scenarios"]
    space = next(iter(space.values()))[0]["search-space"][0] if isinstance(space, dict) else {}
    srt_recipe = str(space.get("srt-recipe", ""))
    recipe_file, _, recipe_override = srt_recipe.partition(":")
    recipe_path = a.recipe or f"{entry['srt-recipe-dir']}/{recipe_file}"
    override = a.override or recipe_override or "base"
    text = show(repo, a.ref, f"{RECIPES}/{recipe_path}")
    if text is None:
        raise SystemExit(f"recipe {RECIPES}/{recipe_path} not found at {a.ref}")
    recipe, removed = select_variant(yaml.safe_load(text), override)

    roles = recipe.get("roles", {})
    role_name = a.role or ("decode" if "decode" in roles else "agg")
    role = roles[role_name]
    ci_args = dict(role.get("args") or {})
    ci_env = {**(recipe.get("environment") or {}), **(role.get("env") or {})}
    spec = ci_speculative_config(repo, a.ref, ci_args, entry["model-prefix"], a.thinking,
                                 str(space.get("spec-decoding", "mtp")))
    if spec:
        ci_args["speculative-config"] = spec["ci"]
    frontend = recipe.get("frontend") or {}
    harness_pins = [l.strip() for l in (show(repo, a.ref, HARNESS_REQ) or "").splitlines()
                    if l.strip() and not l.startswith("#")]
    router_meta = space.get("router") or entry.get("router")
    hints = a.vllm_hint or sorted({h for line in [entry["image"], *comments]
                                   for h in re.findall(r"(?<![0-9a-f:])[0-9a-f]{7,40}(?![0-9a-f])",
                                                       line.split("@sha256")[0])})

    # local side
    server_flags = server_env = None
    if a.server_pid or a.server_cmd:
        if a.server_pid:
            pid = find_pid("server") if a.server_pid == "auto" else int(a.server_pid)
            argv, server_env = proc_argv(pid), proc_env(pid)
        else:
            argv = read_cmd_file(a.server_cmd)
            server_env = read_env_file(a.server_env) if a.server_env else None
        start = server_args_start(argv)
        server_flags, positional = parse_flags(argv[start:] if start is not None else argv)
        if positional:
            server_flags.setdefault("model", positional[0])
    router_flags = router_env = None
    if a.router_pid or a.router_cmd:
        if a.router_pid:
            pid = find_pid("router") if a.router_pid == "auto" else int(a.router_pid)
            argv, router_env = proc_argv(pid), proc_env(pid)
        else:
            argv = read_cmd_file(a.router_cmd)
            router_env = read_env_file(a.router_env) if a.router_env else None
        start = router_args_start(argv)
        router_flags, _ = parse_flags(argv[start:] if start is not None else argv)

    def env_rows(ci: dict, local: dict | None) -> list[tuple]:
        if local is None:
            return compare(ci, None)
        picked = {k: v for k, v in local.items() if k in ci or k.startswith(ENV_PREFIXES)}
        return compare(ci, picked)

    out = [f"# InferenceX config alignment: `{a.config_key}` / `{override}`", "",
           f"- InferenceX ref: `{a.ref}` = `{sha}`; master config `{master_path}`",
           f"- recipe: `{RECIPES}/{recipe_path}` : `{override}` (role `{role_name}`)",
           f"- image: `{entry['image']}`"]
    out += [f"  - {c}" for c in comments]
    out += [f"- removed by null in the override: {', '.join(f'`{r}`' for r in removed) or 'none'}",
            f"- CI THINKING_MODE: `{a.thinking}`; spec-decoding: `{space.get('spec-decoding')}`", ""]

    out += ["## 1. Synthetic acceptance", ""]
    if spec:
        out.append(f"- recipe speculative-config: {show_value(spec['recipe'])}")
        if spec.get("al") is not None:
            out.append(f"- golden curve `{spec['curve']}.yaml`, {a.thinking}, "
                       f"{spec['recipe']['num_speculative_tokens']} tokens → **AL {spec['al']:g}**")
        if spec.get("note"):
            out.append(f"- {spec['note']}")
        out.append(f"- CI speculative-config: {show_value(spec['ci'])}")
        if server_flags is not None:
            l = server_flags.get("speculative-config")
            out.append(f"- local speculative-config: {show_value(l)} → "
                       f"**{'ok' if norm(l) == norm(spec['ci']) else 'DIFF'}**")
    else:
        out.append("- no speculative decoding in this role")
    out.append("")

    out += ["## 2. agentx-harness", "", f"- CI pins (`{HARNESS_REQ}`): {', '.join(f'`{x}`' for x in harness_pins)}"]
    if a.agentx_runtime:
        local = venv_versions(Path(a.agentx_runtime), ("agentx-harness",))
        want = next((x.split("==")[1] for x in harness_pins if x.startswith("agentx-harness==")), None)
        got = local.get("agentx-harness")
        out.append(f"- local `{a.agentx_runtime}`: agentx-harness `{got}` → "
                   f"**{'ok' if got and got == want else 'DIFF'}**")
    out.append("")

    out += ["## 3. Engine args and env", ""]
    out += table("Engine args (CI speculative-config already has the golden AL)",
                 compare(ci_args, server_flags, BENIGN_ARGS))
    out += table("Engine env", env_rows(ci_env, server_env))

    out += ["## 4. Router", "", f"- frontend type: `{frontend.get('type', 'none')}`; "
            f"setup_script: `{recipe.get('setup_script', 'none')}`; CI router meta: {show_value(router_meta)}"]
    if a.router_venv:
        out.append(f"- local router venv: {venv_versions(Path(a.router_venv), ('vllm-router',))}")
    out.append("")
    if frontend.get("type") not in (None, "vllm"):
        out += table("Router args", compare(frontend.get("args") or {}, router_flags,
                                            {"worker-urls", "host", "port", "intra-node-data-parallel-size"}))
        out += table("Router env", env_rows(frontend.get("env") or {}, router_env))
    bench_env = (recipe.get("benchmark") or {}).get("env") or {}
    out += ["### Benchmark env (client side, check by hand)", ""]
    out += [f"- `{k}={v}`" for k, v in bench_env.items()] + [""]

    out += ["## 5. vLLM code", ""]
    out += [f"- image vLLM commit hints: {', '.join(f'`{h}`' for h in hints) or 'none (pass --vllm-hint)'}"]
    if a.vllm_repo:
        out += vllm_code(Path(a.vllm_repo).expanduser(), hints)
    out.append("")

    out += ["## 6. Not alignable locally", ""]
    if a.engine_python:
        versions = engine_versions(a.engine_python)
        out.append("- local engine venv: " + ", ".join(f"{k} `{v}`" for k, v in versions.items()))
    out += ["- CI image packages: read them from the CI run log or `docker run --rm <image> pip list`", ""]

    diffs = [l for l in out if (l.startswith("| `") or "agentx-harness `" in l) and
             ("**DIFF**" in l or "**CI only**" in l or "**local only**" in l)]
    out += ["## Summary", "", f"- {len(diffs)} item(s) differ (DIFF / CI only / local only); "
            "every one must be either the change under test or listed as a known gap."]
    report = "\n".join(out) + "\n"
    print(report)
    if a.out:
        Path(a.out).expanduser().write_text(report)
    if a.json:
        Path(a.json).expanduser().write_text(json.dumps(
            {"ref": sha, "config_key": a.config_key, "image": entry["image"], "recipe": recipe_path,
             "override": override, "removed": removed, "args": ci_args, "env": ci_env,
             "frontend": frontend, "benchmark_env": bench_env, "harness": harness_pins,
             "golden": spec}, indent=2, default=str))


if __name__ == "__main__":
    sys.exit(main())
