#!/usr/bin/env bash
# A/B of one vLLM change on the DEP8 DSpark server: for each "<arm>:<branch>" argument, check the branch
# out, serve the #5195 recipe (hold prefill scheduling, real rejection sampling), run GSM8K 8-shot (all
# 1319) and two `vllm bench serve` runs (random 2048 in / 1024 out, 1024 prompts, concurrency 256), and
# record the spec-decode counters around each phase.
#   OUT=<dir> bash run_mhc_post_ab.sh base:dsv41f-hold-dyn-eplb pr:dsv41f-hold-mhc-post-ab
# GSM8K_RUNS (default 1): GSM8K repeats. PROFILE=1: torch-profile 40 engine steps of every rank 25 s into
# bench 1 (traces in <arm>/traces).
set -uo pipefail
OUT=${OUT:?}
VLLM=/home/shashen/vllm/vllm
S=/home/shashen/vllm/vllm-work-files/tasks/dsv41_flash_dep8_eplb
MODEL=/shared/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6
export PORT=8333
mkdir -p "$OUT"
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/run.log"; }
spec() { curl -s "localhost:$PORT/metrics" | grep -E '^vllm:spec_decode_num_(drafts|accepted_tokens|draft_tokens)_total' \
  | awk '{k=$1; sub(/\{.*/,"",k); s[k]+=$2} END {for (k in s) printf "%s %d\n", k, s[k]}' | sort; }
for arm_branch in "$@"; do
  arm=${arm_branch%%:*}; branch=${arm_branch#*:}
  D="$OUT/$arm"; mkdir -p "$D"
  git -C "$VLLM" checkout -q "$branch" || { log "$arm: checkout $branch failed"; exit 1; }
  busy=$(rocm-smi --showmemuse 2>/dev/null | grep -i vram | awk '{print $NF}' | grep -vc '^0$')
  [[ "$busy" == 0 ]] || { log "$arm: $busy GPUs busy"; exit 1; }
  log "$arm: $branch $(git -C "$VLLM" rev-parse --short HEAD)"
  PROF=()
  [[ "${PROFILE:-0}" == 1 ]] && PROF=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$D/traces\",\"torch_profiler_with_stack\":false,\"ignore_frontend\":true,\"torch_profiler_use_gzip\":true,\"torch_profiler_dump_cuda_time_total\":false,\"max_iterations\":40}")
  PREFILL_SCHED_ARGS="--enable-prefill-hold --prefill-hold-ttft-weight 0.16 --prefill-hold-max-wait 1.0" \
    VLLM_ENGINE_READY_TIMEOUT_S=2400 setsid bash "$S/infx5195/scripts/serve_dep8_5195.sh" "${PROF[@]}" > "$D/server.log" 2>&1 &
  ok=0
  for _ in $(seq 1 300); do
    curl -sf "localhost:$PORT/health" >/dev/null && { ok=1; break; }
    grep -q "Traceback\|Engine core initialization failed" "$D/server.log" && break
    sleep 10
  done
  [[ $ok == 1 ]] || { log "$arm: server not ready"; bash "$S/scripts/stop_server.sh" >/dev/null; exit 1; }
  log "$arm: ready"
  spec > "$D/spec_0.txt"
  for g in $(seq 1 "${GSM8K_RUNS:-1}"); do
    PORT=$PORT bash "$S/scripts/run_gsm8k.sh" "$D/gsm8k_$g" > "$D/gsm8k_$g.log" 2>&1
    log "$arm: gsm8k $g $(grep -E '^\|.*(strict-match|flexible-extract)' "$D/gsm8k_$g.log" | awk -F'|' '{print $4 $8}' | xargs)"
  done
  spec > "$D/spec_1.txt"
  for i in 1 2; do
    if [[ $i == 1 && "${PROFILE:-0}" == 1 ]]; then
      (sleep 25; curl -s -m 900 -X POST "localhost:$PORT/start_profile"; sleep 20
       curl -s -m 900 -X POST "localhost:$PORT/stop_profile") > "$D/profile.log" 2>&1 &
      prof_pid=$!
    fi
    "$VLLM/.venv/bin/vllm" bench serve --backend openai --base-url "http://localhost:$PORT" \
      --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer "$MODEL" --dataset-name random \
      --random-input-len 2048 --random-output-len 1024 --num-prompts 1024 --max-concurrency 256 \
      --ignore-eos --seed $i --percentile-metrics ttft,tpot,itl --metric-percentiles 50,90 \
      > "$D/bench_$i.log" 2>&1
    log "$arm: bench $i $(grep -E 'Output token throughput|Median TPOT|P90 TPOT' "$D/bench_$i.log" | awk -F: '{gsub(/ /,"",$2); printf "%s=%s ", $1, $2}')"
    spec > "$D/spec_$((i + 1)).txt"
  done
  [[ -n "${prof_pid:-}" ]] && wait "$prof_pid"
  prof_pid=
  bash "$S/scripts/stop_server.sh" >/dev/null
  log "$arm: stopped"
done
log done
