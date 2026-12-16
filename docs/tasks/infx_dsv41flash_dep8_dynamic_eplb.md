## Summary

Follows #5416 (MI355X vLLM DeepSeek-V4.1-Flash AgentX on the upstream ROCm nightly, DEP8 on the cross-DP prefill hold, points trimmed to the Pareto frontier) and changes three things. It contains #5416's changes, rebased on current main, so it can replace it.

- **Image: newest ROCm nightly.** All three keys (9 points: TP4 c1, TP2 c4-16, TP8 c1, DEP8 c256/c512/c1024/c1280) move to `vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8@sha256:ea5b6b6861252c8fc048353626b7df3809ecea01918f60ba8caec72014d1adac` (vLLM main `44d15cc43d`, 2026-12-14), instead of #5416's `nightly-a7969e711d…`.
- **DEP8: dynamic EPLB with the `lpt_2d` policy instead of the static S49 placement.** `--eplb-config '{"policy":"lpt_2d","num_redundant_experts":8,"draft_num_redundant_experts":8,"window_size":1000,"step_interval":1000}'` (vllm-project/vllm#74254, with #74259 and #74531). `lpt_2d` balances decode and prefill-carrying expert load as two objectives, moves at most a few experts per layer per rearrangement, and keeps the placement when the gain is under 1%; the DSpark draft MoE layers join EPLB with 8 redundant experts.
- **DEP8 router: `vllm-router` 0.1.18.1 with `listen-backlog: 4096`.** 0.1.18 added `--listen-backlog` (vllm-project/router#712). The AgentX warm-up opens about 1,000 connections within a second, and the default backlog of 128 reset them and aborted DEP8 c1024 runs (#5416's risk list, #5056).

Everything else is #5416 as is: prefill-hold settings, `kernel-config` with every `amd_kernels` route on, all non-DEP8 settings, and the removed points and retired `dspark-umbp` key.

### Blockers before the sweep (draft)

- **The pinned nightly does not contain `lpt_2d` yet.** #74254, #74259 and #74531 merged on 2026-12-15/16, after `44d15cc43d`; this image has only the `default` EPLB policy, so the DEP8 points would fail at startup. No nightly has been published since 2026-12-14. The image will be moved to the first nightly that contains `b922cd8e6f` (#74254) and `d1fcf9bb7c` (#74259) before a sweep label is requested.
- **`vllm-router` 0.1.18.1 is not on PyPI yet** (GitHub release of 2026-12-15; PyPI has 0.1.17). `vllm-router.sh` installs `vllm-router==${ROUTER_VERSION}` from PyPI, so DEP8 setup fails until it is published.

### Evidence (local, not CI)

AgentX c512, 3600 s, DeepSeek-V4.1-Flash DEP8 on 8 × MI355X, #5323's c512 recipe (prefill hold 0.16 / 1.0, vllm-router 0.1.14, synthetic acceptance length 3.51, agentx-harness 1.0.14, full warm-up), one run each (from vllm-project/vllm#74254):

| DEP8 expert placement | `--eplb-config` | Throughput (tok/s/GPU) | P90 interactivity |
| --- | --- | --- | --- |
| Static S49 (#5416) | `{"initial_placement":"expert_plan_S49.npz","rebalance":false}` | 358,481 | 127.83 |
| Dynamic `lpt_2d` (this PR) | `{"policy":"lpt_2d","num_redundant_experts":8,"draft_num_redundant_experts":8,"window_size":1000,"step_interval":1000}` | 357,356 | 127.99 |

The static row ran on vLLM main `7917ef88ad` + #74254 (before its review fixes) + #74259, the dynamic row a day later on another node of the same type, on `a171ea09aa` + #74254 + #74531. Dynamic `lpt_2d` matches the static plan within run-to-run noise, without a placement fitted offline to this workload. Not run on c256, c1024, c1280 or on the CI image.

### Checks

- `python -m infx.matrix.changed --base origin/main`: the three kept keys plus the retired `dspark-umbp` key.
- `infx.matrix.generate test-config` for the kept keys: 9 jobs, all on the pinned nightly; the 4 DEP8 jobs use `vllm-router` 0.1.18.1.
- `infx.workflows.validate_perf_changelog` passes.
- pytest `infx/tests/matrix`, `srt_slurm`, `workflows`: 1834 passed, 7 failed; the same 7 fail on `origin/main` in this environment (AMD host hooks, launch layout, video canary, changelog merge-ingest).

### Sweep

This changes the image of all 9 points and the DEP8 expert placement, so it needs a full sweep (`full-sweep-fail-fast` or `non-canary-full-sweep-enabled`), applied by a maintainer once the two blockers are cleared.

<details><summary>AI model disclosure</summary>

Claude Opus 5.5 (`claude-opus-5-5[1m]`), via Claude Code, made the change on top of #5416 (written with Claude Opus 5.5 and Claude Sonnet 5.5) and wrote this description. Shanshan Shen is the human owner, and reviews and defends it.
</details>

<details><summary>中文</summary>

本 PR 基于 #5416（MI355X vLLM DeepSeek-V4.1-Flash AgentX 切换到上游 ROCm nightly、DEP8 使用跨 DP prefill hold、按帕累托前沿精简点位），并已 rebase 到当前 main，包含 #5416 的全部改动，可取代它。在此基础上改了三处：

- **镜像：最新的 ROCm nightly。** 三个配置键（9 个点位）全部切换到 `vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8@sha256:ea5b6b68…`（vLLM main `44d15cc43d`，2026-12-14）。
- **DEP8：用 `lpt_2d` 策略的动态 EPLB 取代静态 S49 放置。** `--eplb-config '{"policy":"lpt_2d","num_redundant_experts":8,"draft_num_redundant_experts":8,"window_size":1000,"step_interval":1000}'`（vllm-project/vllm#74254，以及 #74259、#74531）。`lpt_2d` 把 decode 负载和含 prefill 的负载作为两个目标分别均衡，每次重排每层只迁移少量专家，收益不足 1% 时保留原放置；DSpark draft 的 MoE 层也加入 EPLB（8 个冗余专家）。
- **DEP8 路由：`vllm-router` 0.1.18.1，并设置 `listen-backlog: 4096`。** AgentX warm-up 在 1 秒内新建约 1000 个连接，默认 backlog 128 会重置连接，曾导致 DEP8 c1024 运行中止。

其余设置与 #5416 相同。

**sweep 之前的阻塞项（因此为 draft）：**
- 当前固定的 nightly 尚不包含 `lpt_2d`（#74254、#74259、#74531 于 2026-12-15/16 合入，晚于 `44d15cc43d`），DEP8 点位会在启动时失败。待首个包含这些提交的 nightly 发布后再切换镜像，然后申请 sweep 标签。
- `vllm-router` 0.1.18.1 目前只在 GitHub 发布，PyPI 最新为 0.1.17；`vllm-router.sh` 从 PyPI 安装，发布前 DEP8 的 setup 会失败。

**本地证据（非 CI）：** AgentX c512、3600 s，DEP8，8 × MI355X，#5323 的 c512 recipe：静态 S49 为 358,481 tok/s/GPU、P90 交互性 127.83；动态 `lpt_2d`（本 PR 的配置）为 357,356、127.99，在单次运行的噪声范围内持平，且不需要针对该负载离线拟合放置方案。c256、c1024、c1280 以及 CI 镜像上均未测试。
</details>

🤖 Generated with [Claude Code](https://claude.com/claude-code)
