#!/usr/bin/env bash
# AgentX c512 3600 s with the InferenceX #5323 c512 recipe (prefill hold w 0.16 / max-wait 1.0, router, no EPLB,
# expert_plan_S49, synthetic rejection at the golden acceptance length 3.51, agentx-harness 1.0.14), one arm after the
# other. Arm spec "<arm>:<vllm branch>:<amd-kernels pip spec>". An arm that does not finish cleanly (no summary,
# under 3500 s, over 100 request errors, or a worker died) is retried once. After each arm the small result files are copied
# to RESULTS/<arm>/<try> and committed and pushed in vllm-work-files.
#   OUT=<dir> bash run_agentx_l1_l0.sh l1:dsv41f-hold-l1:/home/shashen/vllm/amd-kernels l0:dsv41f-hold-l0:<git spec>
set -uo pipefail
OUT=${OUT:?}
VLLM=/home/shashen/vllm/vllm
WF=/home/shashen/vllm/vllm-work-files
RUN=$WF/tasks/dsv41_flash_dep8_eplb/infx5195/scripts/run_5195.sh
RESULTS=${RESULTS:-$WF/tasks/dsv41_flash_dspark_decode/results/agentx_c512_3600}
export AGENTX_RUNTIME=${AGENTX_RUNTIME:-/home/shashen/vllm/agentx_runtime_1014}
SPEC='{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","enable_adaptive_verification":false,"synthetic_acceptance_length":3.51}'
mkdir -p "$OUT"
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/run.log"; }

ok_run() {  # <run dir> -> 0 when the run finished cleanly
  local d=$1 s="$1/summary.json"
  [[ -f $s ]] || { echo "no summary"; return 1; }
  python3 - "$s" <<'EOF' || return 1
import json, sys
s = json.load(open(sys.argv[1]))
bad = []
if s["duration_s"] < 3500: bad.append(f"duration {s['duration_s']}")
if s["errors"] > 100: bad.append(f"errors {s['errors']}")
if bad: print("; ".join(bad)); sys.exit(1)
EOF
  if grep -qE "died unexpectedly|Engine core initialization failed|EngineDeadError" "$d/engine.log"; then
    echo "engine/worker died"; return 1
  fi
}

publish() {  # <arm> <try> <run dir>
  local dst="$RESULTS/$1/$2" d=$3
  mkdir -p "$dst"
  cp "$d"/run.log "$d"/summary.json "$dst"/ 2>/dev/null
  cp "$d"/agentic/*.json "$d"/agentic/benchmark_command.txt "$d"/agentic/workload_distribution_summary.txt "$dst"/ 2>/dev/null
  gzip -c "$d/engine.log" > "$dst/engine.log.gz" 2>/dev/null
  gzip -c "$d/agentic/client.log" > "$dst/client.log.gz" 2>/dev/null
  cp "$OUT/run.log" "$RESULTS/driver_run.log"
  git -C "$WF" add -A "$RESULTS" "$WF/tasks/dsv41_flash_dspark_decode/scripts" "$WF/tasks/dsv41_flash_dep8_eplb"
  git -C "$WF" commit -q -m "dsv41_flash_dspark_decode: AgentX c512 3600 s $1 ($2)

Co-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>" || true
  for _ in 1 2 3; do
    git -C "$WF" pull -q --rebase && git -C "$WF" push -q && { log "$1 $2: pushed $(git -C "$WF" rev-parse --short HEAD)"; return; }
    sleep 30
  done
  log "$1 $2: push failed"
}

for a in "$@"; do
  arm=${a%%:*}; rest=${a#*:}; branch=${rest%%:*}; akr=${rest#*:}
  git -C "$VLLM" checkout -q "$branch" || { log "$arm: checkout $branch failed"; exit 1; }
  (cd /tmp && uv pip install -q --reinstall --python "$VLLM/.venv/bin/python" --no-deps "$akr") >> "$OUT/akr_install_$arm.log" 2>&1 \
    || { log "$arm: amd-kernels install failed"; exit 1; }
  akv=$("$VLLM/.venv/bin/python" -c "import importlib.metadata as m; print(m.version('amd-kernels'))")
  top3=$(cd /tmp && "$VLLM/.venv/bin/python" -c "import amd_kernels.moe as m; print((8,5120,2304,3) in m.expert_parallel_shapes())")
  hv=$("$AGENTX_RUNTIME/venv/bin/python" -c "import importlib.metadata as m; print(m.version('agentx-harness'))")
  log "$arm: vllm $branch $(git -C "$VLLM" rev-parse --short HEAD), amd-kernels $akv, top3 key $top3, harness $hv"
  for t in 1 2; do
    tag="${arm}_try$t"
    BRANCH=$branch TAG=$tag OUT=$OUT FAST=0 DURATION=3600 \
      PREFILL_SCHED_ARGS="--enable-prefill-hold --prefill-hold-ttft-weight 0.16 --prefill-hold-max-wait 1.0" \
      SERVE_EXTRA_ARGS="--speculative-config $SPEC" \
      bash "$RUN" > "$OUT/$tag.out" 2>&1
    log "$arm try$t: run_5195 rc=$?"
    if why=$(ok_run "$OUT/$tag"); then
      log "$arm try$t: ok $(python3 -c "import json; s=json.load(open('$OUT/$tag/summary.json')); print({k: s[k] for k in ('tput_per_gpu_tok_s','output_tput_per_gpu_tok_s','intvty_p90','intvty_p50','duration_s','errors')})")"
      publish "$arm" "try$t" "$OUT/$tag"
      break
    fi
    log "$arm try$t: not clean ($why)"
    publish "$arm" "try$t" "$OUT/$tag"
    sleep 60
  done
done
log done
