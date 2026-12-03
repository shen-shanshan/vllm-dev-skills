#!/usr/bin/env bash
# Decode torch traces of DSpark A/B/C/D vs the same-node baseline under AgentX c512 (agentx-fast 1200 s, #5195
# recipe with prefill hold, router, no EPLB, synthetic rejection at acceptance length 3.51 as the w600 reference
# trace). For each "<arm>:<vllm branch>:<amd-kernels pip spec>" argument: check the branch out, install the
# amd-kernels build, run AgentX and capture three 60-step profiler windows at 600 / 690 / 780 s into the profiling
# phase (as profile_traces/dsv41_flash/gpu-vllm-dep8c512/scripts/profile_trigger.sh); traces land in <arm>/w<off>.
#   OUT=<dir> bash run_abcd_trace.sh r1:dsv41f-hold-dspark-base:<spec> r2:dsv41f-hold-dspark-abcd:<spec>
set -uo pipefail
OUT=${OUT:?}
VLLM=/home/shashen/vllm/vllm
RUN=/home/shashen/vllm/vllm-work-files/tasks/dsv41_flash_dep8_eplb/infx5195/scripts/run_5195.sh
OFFSETS=${OFFSETS:-"600 690 780"}
PORT=8333
mkdir -p "$OUT"
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/run.log"; }
SPEC='{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","enable_adaptive_verification":false,"synthetic_acceptance_length":3.51}'

trigger() {  # <arm dir> <client log> <trace tmp dir>
  local D=$1 CL=$2 T=$3
  for _ in $(seq 1 720); do grep -q "Phase profiling (profiling) started" "$CL" 2>/dev/null && break; sleep 5; done
  grep -q "Phase profiling (profiling) started" "$CL" 2>/dev/null || { echo "no profiling phase"; return; }
  local t0; t0=$(date +%s); echo "profiling phase seen at $(date -u +%FT%T) epoch $t0"
  for off in $OFFSETS; do
    while (( $(date +%s) - t0 < off )); do sleep 1; done
    echo "start_profile offset=$off at $(date -u +%FT%T.%N)"
    curl -s -m 600 -X POST "localhost:$PORT/start_profile"; echo " rc=$?"
    sleep 25
    echo "stop_profile at $(date -u +%FT%T.%N)"
    curl -s -m 600 -X POST "localhost:$PORT/stop_profile"; echo " rc=$? done $(date -u +%FT%T.%N)"
    # the 8 ranks write their files after max_iterations; wait until all 8 are complete
    for _ in $(seq 1 120); do
      (( $(find "$T" -maxdepth 1 -name '*.pt.trace.json.gz' | wc -l) >= 8 )) && break; sleep 5
    done
    sleep 20
    mkdir -p "$D/w$off"; mv "$T"/*.pt.trace.json.gz "$D/w$off/" 2>/dev/null
    echo "w$off: $(ls "$D/w$off" | wc -l) files $(du -sh "$D/w$off" | cut -f1)"
  done
}

for a in "$@"; do
  arm=${a%%:*}; rest=${a#*:}; branch=${rest%%:*}; akr=${rest#*:}
  D="$OUT/$arm"; T="$D/trace_tmp"; mkdir -p "$T"
  git -C "$VLLM" checkout -q "$branch" || { log "$arm: checkout $branch failed"; exit 1; }
  (cd /tmp && uv pip install -q --reinstall --python "$VLLM/.venv/bin/python" --no-deps "$akr") >> "$D/akr_install.log" 2>&1 \
    || { log "$arm: amd-kernels install failed"; exit 1; }
  akv=$("$VLLM/.venv/bin/python" -c "import importlib.metadata as m; print(m.version('amd-kernels'))")
  top3=$(cd /tmp && "$VLLM/.venv/bin/python" -c "import amd_kernels.moe as m; print((8,5120,2304,3) in m.expert_parallel_shapes())")
  log "$arm: vllm $branch $(git -C "$VLLM" rev-parse --short HEAD), amd-kernels $akv, top3 key $top3"
  PROF="{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$T\",\"torch_profiler_with_stack\":false,\"ignore_frontend\":true,\"torch_profiler_use_gzip\":true,\"torch_profiler_dump_cuda_time_total\":false,\"max_iterations\":60}"
  BRANCH=$branch TAG=$arm OUT=$OUT FAST=1 \
    PREFILL_SCHED_ARGS="--enable-prefill-hold --prefill-hold-ttft-weight 0.16 --prefill-hold-max-wait 1.0" \
    SERVE_EXTRA_ARGS="--speculative-config $SPEC --profiler-config $PROF" \
    bash "$RUN" > "$D/run_5195.out" 2>&1 &
  rpid=$!
  trigger "$D" "$D/agentic/client.log" "$T" > "$D/profile.log" 2>&1 &
  tpid=$!
  wait "$rpid"; log "$arm: run_5195 rc=$?"
  wait "$tpid"
  log "$arm: $(grep -h '^w[0-9]*:' "$D/profile.log" | xargs)"
  rmdir "$T" 2>/dev/null
done
log done
