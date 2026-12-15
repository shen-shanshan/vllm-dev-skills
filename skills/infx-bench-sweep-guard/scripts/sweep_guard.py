#!/usr/bin/env python3
"""Run an InferenceX / AgentX sweep with guard rails.

For every group in the plan, in order:
  1. GPU idle check with amd-smi (no process, used VRAM under a limit). Busy
     GPUs stop the whole sweep: foreign jobs make the numbers untrustworthy.
  2. Run the group command in its own process group under a wall-clock timeout.
  3. Validate the run (result JSON present, duration, error count, no dead
     engine/worker in the log). An unclean run is retried once; a second
     unclean run is recorded as skipped and the sweep moves on.
  4. Copy the small result files into results_dir/<group>/try<n>, then commit
     and push them right away (container rebuilds wipe local data).

Usage:
  sweep_guard.py run   --plan plan.json [--resume]
  sweep_guard.py check --plan plan.json     # preflight + GPU check only
"""
import argparse
import datetime
import glob
import gzip
import json
import os
import shutil
import signal
import subprocess
import sys
import time

DEFAULT_DEATH_PATTERNS = [
    "died unexpectedly",
    "Engine core initialization failed",
    "EngineDeadError",
    "Worker proc .* died",
]
DEFAULT_COPY_GLOBS = [
    "run.log",
    "summary.json",
    "agentic/*.json",
    "agentic/benchmark_command.txt",
    "agentic/workload_distribution_summary.txt",
]
DEFAULT_GZIP_GLOBS = ["engine.log", "agentic/client.log"]
MAX_COPY_BYTES = 50 << 20
CO_AUTHOR = "Co-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>"

_child = None  # running group process, killed if the driver is terminated


def now():
    return datetime.datetime.now().strftime("%F %T")


class Guard:
    def __init__(self, plan_path):
        self.plan_path = os.path.abspath(plan_path)
        p = json.load(open(plan_path))
        self.p = p
        self.task = p["task"]
        self.sweep = p["sweep"]
        self.results = os.path.abspath(os.path.expanduser(p["results_dir"]))
        self.run_root = os.path.abspath(os.path.expanduser(p["run_root"]))
        self.duration = int(p.get("duration_s", 3600))
        self.group_timeout = int(p.get("group_timeout_s") or self.duration + 3 * 3600)
        self.max_errors = int(p.get("max_errors", 100))
        self.min_duration = float(p.get("min_duration_s", self.duration - 100))
        self.gpus = p.get("gpus")
        self.max_vram_mb = int(p.get("max_used_vram_mb", 2048))
        self.release_wait = int(p.get("release_wait_s", 300))
        self.amd_smi = p.get("amd_smi", "amd-smi")
        self.death = p.get("death_patterns", DEFAULT_DEATH_PATTERNS)
        self.engine_log = p.get("engine_log", "engine.log")
        self.result_glob = p.get("result_glob", "agentic/*.json")
        self.copy_globs = DEFAULT_COPY_GLOBS + p.get("extra_copy_globs", [])
        self.gzip_globs = DEFAULT_GZIP_GLOBS + p.get("extra_gzip_globs", [])
        os.makedirs(self.run_root, exist_ok=True)
        os.makedirs(self.results, exist_ok=True)
        self.log_path = os.path.join(self.run_root, "driver.log")
        self.status_path = os.path.join(self.results, "status.tsv")
        self.repo = self._git_root(self.results)

    # ---------------------------------------------------------------- utils
    def log(self, msg):
        line = f"{now()} {msg}"
        print(line, flush=True)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")

    @staticmethod
    def sh(cmd, timeout, cwd=None, env=None):
        """Run a shell command with a timeout; returns (rc, combined output)."""
        try:
            r = subprocess.run(cmd, shell=True, cwd=cwd, env=env, timeout=timeout,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            return r.returncode, r.stdout
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            return 124, out + f"\n[timeout after {timeout} s]"

    def _git_root(self, path):
        rc, out = self.sh(f"git -C '{path}' rev-parse --show-toplevel", 30)
        if rc != 0:
            sys.exit(f"results_dir {path} is not inside a git repository")
        return out.strip()

    def git(self, args, timeout=120):
        return self.sh(f"git -C '{self.repo}' {args}", timeout)

    def record(self, group, tri, outcome, reason="", m=None):
        m = m or {}
        new = not os.path.exists(self.status_path)
        with open(self.status_path, "a") as f:
            if new:
                f.write("time\tgroup\ttry\toutcome\treason\ttput_per_gpu_tok_s\tintvty_p90\n")
            f.write(f"{now()}\t{group}\t{tri}\t{outcome}\t{reason}\t"
                    f"{m.get('tput_per_gpu_tok_s', '')}\t{m.get('intvty_p90', '')}\n")

    def done_groups(self):
        if not os.path.exists(self.status_path):
            return set()
        rows = [line.rstrip("\n").split("\t") for line in open(self.status_path)][1:]
        return {r[1] for r in rows if len(r) > 3 and r[3] == "ok"}

    # ------------------------------------------------------------ preflight
    def preflight(self):
        problems = []
        rc, out = self.sh(f"{self.amd_smi} version", 60)
        if rc != 0:
            problems.append(f"amd-smi not usable: {out.strip()[:200]}")
        report = self.p.get("alignment_report")
        if not report or not os.path.isfile(os.path.expanduser(report)):
            problems.append("alignment_report missing: run infx-bench-config-alignment and save its "
                            "report first (the user must have confirmed the diff table)")
        for c in self.p.get("preflight_cmds", []):
            rc, out = self.sh(c, 300)
            self.log(f"preflight `{c}` rc={rc}")
            if rc != 0:
                problems.append(f"preflight command failed (rc={rc}): {c}\n{out.strip()[-500:]}")
        for g in self.p["groups"]:
            if not g.get("name") or not g.get("cmd"):
                problems.append(f"group without name/cmd: {g}")
        names = [g["name"] for g in self.p["groups"]]
        if len(set(names)) != len(names):
            problems.append(f"duplicate group names: {names}")
        rc, out = self.git("push --dry-run", 120)
        if rc != 0:
            problems.append(f"git push --dry-run failed in {self.repo}: {out.strip()[-300:]}")
        return problems

    # ------------------------------------------------------------ GPU check
    def gpu_state(self):
        """Returns (busy list, raw text). Busy = any process or used VRAM over the limit."""
        busy, raw = [], []
        rc, out = self.sh(f"{self.amd_smi} process --json", 120)
        raw.append(out)
        if rc != 0:
            return [f"amd-smi process failed rc={rc}"], "\n".join(raw)
        try:
            for g in json.loads(out):
                if self.gpus is not None and g["gpu"] not in self.gpus:
                    continue
                procs = [x for x in g.get("process_list", [])
                         if x.get("process_info") != "No running processes detected"]
                if procs:
                    desc = ", ".join(str(x.get("process_info", x))[:120] for x in procs)
                    busy.append(f"GPU{g['gpu']}: {len(procs)} process(es) {desc}")
        except (ValueError, KeyError, TypeError) as e:
            return [f"cannot parse amd-smi process output: {e}"], "\n".join(raw)
        rc, out = self.sh(f"{self.amd_smi} metric -m --json", 120)
        raw.append(out)
        if rc != 0:
            return busy + [f"amd-smi metric failed rc={rc}"], "\n".join(raw)
        try:
            data = json.loads(out)
            data = data.get("gpu_data", data) if isinstance(data, dict) else data
            for g in data:
                if self.gpus is not None and g["gpu"] not in self.gpus:
                    continue
                used = g["mem_usage"]["used_vram"]["value"]
                if used > self.max_vram_mb:
                    busy.append(f"GPU{g['gpu']}: used VRAM {used} MB > {self.max_vram_mb} MB")
        except (ValueError, KeyError, TypeError) as e:
            return busy + [f"cannot parse amd-smi metric output: {e}"], "\n".join(raw)
        return busy, "\n".join(raw)

    def wait_idle(self, wait_s):
        """Polls until idle or wait_s elapsed; returns the last busy list."""
        deadline = time.time() + wait_s
        while True:
            busy, raw = self.gpu_state()
            if not busy or time.time() >= deadline:
                return busy, raw
            time.sleep(15)

    # -------------------------------------------------------------- one try
    def run_group(self, g, tri):
        tag = f"{g['name']}_try{tri}"
        out = os.path.join(self.run_root, tag)
        if os.path.exists(out):
            shutil.move(out, f"{out}.old{int(time.time())}")
        os.makedirs(out)
        env = dict(os.environ)
        env.update({k: str(v) for k, v in self.p.get("env", {}).items()})
        env.update({k: str(v) for k, v in g.get("env", {}).items()})
        env.update({"OUT": out, "TAG": tag, "DURATION": str(self.duration),
                    "SWEEP_GROUP": g["name"], "SWEEP_TRY": str(tri)})
        global _child
        t0 = time.time()
        with open(os.path.join(out, "group.out"), "w") as f:
            _child = subprocess.Popen(g["cmd"], shell=True, env=env, stdout=f,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = _child.wait(timeout=self.group_timeout)
            except subprocess.TimeoutExpired:
                self.log(f"{tag}: group timeout {self.group_timeout} s, killing process group")
                kill_tree(_child)
                rc = 124
            _child = None
        self.log(f"{tag}: cmd rc={rc} after {int(time.time() - t0)} s")
        return out, rc

    def validate(self, out, rc):
        """Returns (metrics or None, reason). Reason is empty for a clean run."""
        m = metrics(out, self.result_glob)
        reasons = []
        if rc == 124:
            reasons.append("group timeout")
        if m is None:
            reasons.append("no AgentX result JSON")
        else:
            if m["duration_s"] < self.min_duration:
                reasons.append(f"duration {m['duration_s']} < {self.min_duration}")
            if m["errors"] > self.max_errors:
                reasons.append(f"errors {m['errors']} > {self.max_errors}")
        log = os.path.join(out, self.engine_log)
        if os.path.exists(log) and self.death:
            pat = "|".join(f"({x})" for x in self.death)
            r, hit = self.sh(f"grep -m3 -E '{pat}' '{log}'", 120)
            if r == 0 and hit.strip():
                reasons.append("engine/worker died: " + hit.strip().splitlines()[0][-200:])
        return m, "; ".join(reasons)

    def cleanup(self):
        c = self.p.get("cleanup_cmd")
        if c:
            rc, out = self.sh(c, 300)
            self.log(f"cleanup rc={rc}")

    # -------------------------------------------------------------- publish
    def publish(self, g, tri, out, msg_tail):
        dst = os.path.join(self.results, g["name"], f"try{tri}")
        os.makedirs(dst, exist_ok=True)
        for pat in self.copy_globs + ["group.out", "metrics.json"]:
            for f in glob.glob(os.path.join(out, pat)):
                if os.path.isfile(f) and os.path.getsize(f) <= MAX_COPY_BYTES:
                    shutil.copy2(f, dst)
        for pat in self.gzip_globs:
            for f in glob.glob(os.path.join(out, pat)):
                with open(f, "rb") as src, gzip.open(os.path.join(dst, os.path.basename(f) + ".gz"), "wb") as z:
                    shutil.copyfileobj(src, z)
        self.commit_push(f"{self.task}: {self.sweep} {g['name']} try{tri} ({msg_tail})")

    def commit_push(self, subject):
        shutil.copy2(self.log_path, os.path.join(self.results, "driver.log"))
        shutil.copy2(self.plan_path, os.path.join(self.results, "plan.json"))
        rel = os.path.relpath(self.results, self.repo)
        self.git(f"add -A -- '{rel}'")
        msg = subject.replace("'", "") + "\n\n" + CO_AUTHOR
        rc, out = self.git(f"commit -q -m '{msg}' -- '{rel}'")
        if rc != 0 and "nothing to commit" not in out:
            self.log(f"commit failed: {out.strip()[-300:]}")
        for _ in range(3):
            r1, o1 = self.git("pull -q --rebase --autostash", 300)
            r2, o2 = self.git("push -q", 300) if r1 == 0 else (r1, "")
            if r1 == 0 and r2 == 0:
                _, head = self.git("rev-parse --short HEAD")
                self.log(f"pushed {head.strip()}: {subject}")
                return True
            self.log(f"push attempt failed: {(o1 + o2).strip()[-300:]}")
            time.sleep(30)
        self.log("PUSH FAILED 3 times; results are committed locally only")
        return False

    def stop(self, why, raw):
        snap = os.path.join(self.results, f"gpu_busy_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt")
        with open(snap, "w") as f:
            f.write(why + "\n\n" + raw)
        self.log(f"STOP: {why}")
        self.commit_push(f"{self.task}: {self.sweep} stopped ({why[:80]})")
        sys.exit(3)

    # ----------------------------------------------------------------- main
    def run(self, resume):
        problems = self.preflight()
        if problems:
            for x in problems:
                self.log(f"PREFLIGHT FAIL: {x}")
            sys.exit(2)
        self.log(f"sweep {self.sweep}: {len(self.p['groups'])} groups, duration {self.duration} s, "
                 f"group timeout {self.group_timeout} s, results {self.results}")
        done = self.done_groups() if resume else set()
        first = True
        for g in self.p["groups"]:
            if g["name"] in done:
                self.log(f"{g['name']}: already ok, skip (resume)")
                continue
            for tri in (1, 2):
                # Right after our own cleanup the VRAM takes a while to be released;
                # before the very first run GPUs must already be idle.
                busy, raw = self.wait_idle(0 if first else self.release_wait)
                first = False
                if busy:
                    self.record(g["name"], tri, "stopped", "GPU busy: " + " | ".join(busy))
                    self.stop("GPU busy before " + g["name"] + f" try{tri}: " + " | ".join(busy), raw)
                out, rc = self.run_group(g, tri)
                m, why = self.validate(out, rc)
                self.cleanup()
                if not why:
                    self.record(g["name"], tri, "ok", "", m)
                    self.log(f"{g['name']} try{tri}: ok tput {m['tput_per_gpu_tok_s']} p90 {m['intvty_p90']}")
                    self.publish(g, tri, out, "ok")
                    break
                outcome = "retry" if tri == 1 else "skipped"
                self.record(g["name"], tri, outcome, why, m)
                self.log(f"{g['name']} try{tri}: NOT CLEAN ({why}) -> {outcome}")
                self.publish(g, tri, out, f"{outcome}: {why[:60]}")
        self.log("sweep done")
        self.commit_push(f"{self.task}: {self.sweep} done")


def metrics(out, result_glob):
    """Headline numbers from the AgentX (aiperf) result JSON; also writes metrics.json."""
    res = None
    for f in sorted(glob.glob(os.path.join(out, result_glob))):
        try:
            d = json.load(open(f))
        except (ValueError, OSError):
            continue
        if isinstance(d, dict) and "request_metrics" in d:
            res = d
            break
    if res is None:
        return None
    lat, tp = res["request_metrics"]["latency"], res["request_metrics"]["throughput"]
    m = {
        "requests_ok": res.get("num_requests_successful"),
        "errors": res.get("request_accounting", {}).get("records_error_dropped", 0),
        "duration_s": round(tp["duration_seconds"], 1),
        "tput_per_gpu_tok_s": round(tp["per_gpu"]["total_tput_tps"]),
        "output_tput_per_gpu_tok_s": round(tp["per_gpu"]["output_tput_tps"], 1),
        "intvty_p90": round(lat["intvty"]["p90"], 2),
        "intvty_p50": round(lat["intvty"]["p50"], 2),
        "ttft_mean_s": round(lat["ttft"]["mean"], 3),
        "ttft_p95_s": round(lat["ttft"]["p95"], 3),
        "tpot_mean_ms": round(1000 * lat["tpot"]["mean"], 2),
        "e2el_mean_s": round(lat["e2el"]["mean"], 2),
    }
    cache = res.get("server_metrics", {}).get("cache", {})
    if "gpu_cache_hit_rate" in cache:
        m["gpu_cache_hit"] = round(cache["gpu_cache_hit_rate"], 4)
    json.dump(m, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    return m


def kill_tree(p):
    for sig, wait in ((signal.SIGTERM, 60), (signal.SIGKILL, 30)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            pass


def on_signal(signum, _frame):
    if _child is not None:
        kill_tree(_child)
    sys.exit(128 + signum)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "check"])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--resume", action="store_true", help="skip groups already ok in status.tsv")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    g = Guard(a.plan)
    if a.mode == "check":
        problems = g.preflight()
        busy, _ = g.gpu_state()
        for x in problems:
            print("PREFLIGHT FAIL:", x)
        for x in busy:
            print("GPU BUSY:", x)
        print("OK" if not problems and not busy else "NOT READY")
        sys.exit(0 if not problems and not busy else 2)
    g.run(a.resume)


if __name__ == "__main__":
    main()
