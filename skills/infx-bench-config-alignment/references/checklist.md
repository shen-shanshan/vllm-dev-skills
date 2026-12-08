# 核对清单

每一项都给出了 CI 侧以什么为准、本地怎么查、常见的坑。路径相对于 InferenceX 仓库，且都以
对比 PR 的 head 为准（`git show <ref>:<path>`）。

## 1. synthetic 接受长度

- **CI 侧**：recipe 里写的 `"rejection_sample_method":"block"` 不是 CI 实际使用的值。CI 跑
  AgentX 吞吐测试时（`IS_AGENTIC=1`、`EVAL_ONLY` 不为 true、`SPEC_DECODING` 不为 `none`），
  `inferencex-e2e/infx/srt_slurm/synthetic_acceptance.py` 的 `build_overrides` 会把它替换成
  `"rejection_sample_method":"synthetic"` 加上 `synthetic_acceptance_length`。
- **长度从哪里来**：`infx/golden_al_distribution/<curve>.yaml`。曲线由 `identities.yaml` 的
  `select` 块按模型前缀、method、verifier 等条件选出，再按 `THINKING_MODE` 和
  `num_speculative_tokens` 查表。`THINKING_MODE` 在 `.github/workflows/benchmark-tmpl.yml` 中
  固定为 `thinking_on`。
  - DSv4.1-Flash、DSpark、5 个 token：曲线是
    `deepseek-v4.1-flash__dspark__native__probabilistic-block`，`thinking_on` 下为 **3.51**。
- **例外**：`enable_adaptive_verification: true` 时不注入接受长度；eval-only 运行用真实验证。
- **本地写法**：`--speculative-config '{..., "rejection_sample_method":"synthetic", "synthetic_acceptance_length":3.51}'`。
- **坑**：`infx-bench-script-generator` 生成的脚本默认用真实验证，要和 CI 比较时必须改成 synthetic。

## 2. agentx-harness 版本

- **CI 侧**：对比 PR 那个版本的 `inferencex-e2e/infx/bench/agentic/requirements.txt`（截至
  2026-12-03 是 `agentx-harness==1.0.14`）。
- **本地**：`$AGENTX_RUNTIME/venv` 中 `agentx_harness-<ver>.dist-info` 的版本号。
- **需要升级时，新建一个干净的运行环境，不要在原环境里原地升级**：

  ```bash
  R=~/vllm/agentx_runtime_<ver>; mkdir -p $R
  uv venv --python 3.11 $R/venv
  git -C ~/vllm/InferenceX show <ref>:inferencex-e2e/infx/bench/agentic/requirements.txt > $R/requirements.txt
  UV_CACHE_DIR=$R/uv-cache uv pip install --no-config --python $R/venv/bin/python -r $R/requirements.txt
  export AGENTX_RUNTIME=$R
  ```

  当前可用的是 `~/vllm/agentx_runtime_1014`（1.0.14）。旧的 `~/vllm/agentx_runtime`（1.0.12）已部分损坏，不要再用。

## 3. 引擎参数和环境变量

- **合并规则**：从 recipe 的 `base` 出发，用 `override_*` 递归覆盖（与 `srtctl apply` 相同）。
  override 中值为 `null` 的项会被**删掉**，例如 `monokernel: null` 表示不传 `--monokernel`，
  不是传 false。顶层 `environment` 和 role 的 `env` 都会生效。
- **调度参数要特别留意**，常常是 PR 之间的唯一区别：
  - prefill hold：`--enable-prefill-hold --prefill-hold-ttft-weight --prefill-hold-max-wait`，要求 `prefill-schedule-interval` 保持默认值 1。
  - prefill delayer：`prefill-schedule-policy: delayer`、`prefill-max-wait-ms`。
  - 还有 `max-num-seqs`、`max-num-batched-tokens`、`long-prefill-token-threshold`、`max-cudagraph-capture-size`。
- **env 中容易漏掉的项**：`VLLM_USE_RUST_FRONTEND=1`（写在 base 里，override 继承）、
  `VLLM_RANDOMIZE_DP_DUMMY_INPUTS`、`MORI_SHMEM_HEAP_SIZE`、`VLLM_RPC_TIMEOUT`。
- **本地只有、CI 没有的 env**（`local only`）也要逐个说明。例如本地调试用的 trace 或计数
  开关（`VLLM_EPLB_TRACE_DIR`、`VLLM_AKR_EXPERT_COUNTS`）会影响性能，正式运行时必须关掉。
  `VLLM_ENGINE_READY_TIMEOUT_S` 这类只影响启动的项可以保留。

## 4. router 与 client

- **router**：`frontend.type`（如 `vllm-router`）、`frontend.args`（`policy consistent_hash`、
  prometheus、`request-timeout-secs`、`disable-retries`）、`frontend.env`，以及 master config 中的
  router 版本（如 `vllm-router 0.1.14`）。
- **listen-backlog shim**：vllm-router 0.1.14 的 listen backlog 写死为 128，AgentX warmup 的
  突发请求会导致连接被重置。CI 镜像通过 `LD_PRELOAD=/opt/dsv41f/lib/listen_backlog_shim.so`
  和 `LISTEN_BACKLOG_MIN=4096` 把它提高到 4096。本地如果没有 `/opt/dsv41f`，用
  `vllm-work-files/tasks/dsv41_flash_dep8_eplb/infx5195/scripts/listen_backlog_shim.c` 编译一个
  替代版本，并确认 `net.core.somaxconn` 不小于 4096。
- **client**：正式结果必须跑完整 warmup（`AIPERF_EXPERIMENTAL_FAST=0`），并且
  `DURATION=3600`；初筛可以用 agentx-fast（1200 s），不要用 600 s。并发数等于 recipe 的
  `benchmark.env.CONC`；数据集与 CI 一致（如 `semianalysis_cc_traces_weka_062126`）。跑完后
  检查 `benchmark_command.txt`。

## 5. vLLM 代码

- **CI 侧**：镜像 tag（如 `nightly-<sha>`、`...-hold-3a97f87`）和 master config 中这个 key 上方
  的注释（例如“main 647a76866 + amd_kernels bridge + #66927 at 3a97f879c8”），就是镜像中 vLLM
  代码的来源。需要时可以向 PR 作者或从 CI 日志确认（启动日志中的 vLLM 版本号带 commit）。
- **本地**：`git log --oneline <镜像基线>..HEAD`，逐个说明多出来的 commit：
  - 本次要测的改动：保留。
  - 和镜像内容等价的移植，例如把 #66927 的 hold 移植到 `dsv41f-amd-kernels` 系分支：注明它和镜像中的哪个 commit 对应。
  - DEBUG、日志、计数、实验性的 commit：**去掉**。建议基于镜像基线新建一个干净的分支，只 cherry-pick 需要的 commit。
- 工作区必须干净，不能有未提交的改动。
- 其他编译进镜像的组件也要对齐，例如 amd-kernels 的 pin（如 `ba58826`）。本地用
  `pip show amd-kernels` 或其版本字符串中的 `+g<sha>` 核对。

## 6. 本地无法对齐的部分

开发容器和 CI 镜像通常不是同一个镜像，下面这些差异要明确列在表里：

- torch、triton、AITER（`amd-aiter`）、MORI、FlyDSL 的版本，以及编译扩展（`_C`、`_rocm_C`）。
- 驱动和 ROCm 版本、GPU 数量与型号；本节点如果有已知的故障 GPU，也要注明。
- CI 镜像里额外打的层，例如 `/opt/dsv41f` 下的文件和 expert plan。

如果对照表中只剩这一类差异，并且以前的本地运行和 CI 的差距在 3% 以内，就可以认为本地数据
能和 CI 直接比较。否则先跑一次本地基线，复现 CI 的结果。

## 7. 对比对象的数据

- 用对方 **CI run 的 artifact 中的数字**（`gh run view <id> --repo SemiAnalysisAI/InferenceX`、
  `gh run download <id> ...`），不要用对方 PR 描述中的本地参考值。
- 记录 run id、镜像和时间。对方 PR 换了镜像但还没有新的 CI 结果时，明确写“待新 CI 结果后重算”。
- 我方的数字同样以 CI 或对齐后的本地运行为准，单次 3600 s 运行的 p90 波动可以达到约 10%。
  headline 指标是引擎总吞吐和 p90 interactivity。
