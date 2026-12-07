---
pr: 71891
repo: vllm-project/vllm
head_sha: f1b89749c957c7da73e3b101ae3d27a8abe92f6c
verdict: needs-work
reviewed_at: 2026-12-07T02:57:59Z
skill: vllm-rocm-pr-review
---

# PR #71891: [Recipe][ROCm] DeepSeek-V4.1-Flash MI355X AgentX PD disaggregation over Mooncake

> **Author**: @whx-sjtu | **State**: OPEN | **Date**: 2026-12-04
> **Branch**: `recipe/dsv41f-mi355x-pd-atomesh` → `main` | **Labels**: rocm, deepseek, kv-connector, mooncake, recipe
> **Changes**: +291 -2 lines across 1 file | **ROCm 相关性**: 完全相关（MI355X 专属 recipe preset；纯 YAML/文档，无 Python/kernel 代码）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

本 PR 在 `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` 中新增一个 opt-in preset `mi355x_agentx_pd`，把 InferenceX #5383 的 MI355X PD 分离 AgentX lane（`dsv41flash-fp4-mi355x-vllm-agentic-dspark-disagg`）写进 vLLM 官方 recipe。拓扑：prefill 为 2–3 个 DEP2 worker（c2048 为 2 个 DEP4），每个 DP rank 独立成一个 vLLM server，并带 `SimpleCPUOffloadConnector` 主机 KV 层；decode 为单个 DEP8 server（MoRI all-to-all + AITER MegaMoE + amd_kernels 路由）；KV 经 `MooncakeConnector` 走 RDMA，前端路由为 ATOMesh。PR 不做性能声明，只承诺渲染出的命令与 InferenceX 源 recipe 的服务参数一致。

## 2. 背景与动机 (Background & Motivation)

InferenceX 要求每个提交 lane 的所有 serving 角色在上游有已合入的 recipe。#5383 为 DSv4.1-Flash 增加了 MI355X 的 PD 分离 AgentX lane，因此需要本 PR 把 prefill/decode/router 配置落到 vLLM recipes。

该 lane 依赖若干尚未合入的 vLLM PR（作者在描述与 runbook 中都列出）：

| PR | 作用 | 状态（2026-12-07 核对） |
|----|------|------|
| #71196 | `MooncakeConnector` opt-in `canonical_kv`（两个角色） | OPEN |
| #71862 | `SimpleCPUOffloadConnector` 同款 opt-in（prefill 主机 KV 层） | OPEN |
| #72215 | 提高 Mooncake 的 ZMQ socket 上限，避免 c2048 下 EMFILE | OPEN |
| #71195 | Mooncake 在 ROCm padded KV 存储上选取 packed rows | OPEN（已在固定镜像中） |
| #69415 | amd_kernels 路由上游 PR | 已于 2026-12-07 合入 main |
| #71878 | DP dummy batch 后 device sync | OPEN，作者实测不需要 |

作者明确表示 reviewer 可能更希望在 #71196、#71862 合入后再合本 PR。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 位置 | 改动 |
|------|------|
| `meta.date_updated` | 2026-11-30 → 2026-12-04 |
| `strategy_overrides.pd_cluster` 注释 | 增加指向 `mi355x_agentx_pd` 的说明 |
| `presets.mi355x_agentx_pd`（新增约 280 行） | preset 主体：公共 args/env/json_args、prefill/decode `roles`、5 个 `points`（c512/c768/c1024/c1280/c2048）、长篇 `runbook` |
| `guide` 的 "AgentX on MI355X" 段 | 新增一段指向该 preset 的介绍 |

### 3.2 架构 / 流程图

部署拓扑（以 c512/c768 为例，12 GPU）：

```mermaid
graph LR
    C[AgentX 客户端<br/>X-Session-ID] --> R[ATOMesh 路由<br/>dp_sticky / dp_sticky]
    subgraph PN[Prefill 节点]
      PR0[DEP2 worker A<br/>rank0 server] 
      PR1[DEP2 worker A<br/>rank1 server]
      PR2[DEP2 worker B<br/>rank0 server]
      PR3[DEP2 worker B<br/>rank1 server]
      H[(主机 DRAM<br/>SimpleCPUOffload<br/>300 GB / rank)]
    end
    subgraph DN[Decode 节点]
      D[DEP8 server<br/>MoRI A2A + MegaMoE<br/>amd_kernels S49]
    end
    R -->|prefill + bootstrap port| PR0 & PR1 & PR2 & PR3
    R -->|decode| D
    PR0 & PR1 & PR2 & PR3 -.->|eager store / LRU| H
    PR0 & PR1 & PR2 & PR3 ==>|Mooncake RDMA<br/>canonical_kv| D
```

recipe 构建器的配置分层（preset 是 baseline 之上的 delta）：

```mermaid
flowchart TD
    A[base_args / base_env] --> B[hardware_overrides.amd<br/>gpu-mem 0.9, moe aiter, AITER env]
    B --> C[strategy_overrides.pd_cluster<br/>max-num-seqs 32]
    C --> D[preset 公共层<br/>fp8_e4m3 KV, MXFP4 indexer, Mooncake env,<br/>MooncakeConnector canonical_kv]
    D --> RL1[roles.prefill<br/>aiter MoE, engram offload, 128 seqs,<br/>SimpleCPUOffload 300 GB]
    D --> RL2[roles.decode<br/>mori, aiter_mega_moe, amd_kernels S49,<br/>72 seqs, graph 6..432]
    RL1 --> F[points 覆盖<br/>c1024/c1280: 150 GB<br/>c2048: DEP4 prefill, decode 128 seqs, graph..768]
    RL2 --> F
    F --> G[参数去重 last-wins<br/>json_args 深合并, null 删除键]
```

### 3.3 关键实现细节

- **公共层（两角色）**：`--attention-config {"indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}`、`--block-size 128`、`--kv-cache-dtype fp8_e4m3`（#66036 的 per-tensor FP8 KV）、`--max-model-len 1048576`、prefix caching；env 含 `VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=1`、BF16 all-reduce（`VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE`）、`PYTHONHASHSEED=0`、Mooncake 相关 `MC_*` 与 `VLLM_MOONCAKE_*` 超时。
- **json_args**：`--speculative-config` 关闭 adaptive verification；`--kv-transfer-config` 以连接器名 `MooncakeConnector` 做命名编辑：`kv_load_failure_policy: null`（删除构建器默认的 `fail`，回落到 vLLM 默认值，main 上默认也是 `fail`，语义等价）、`mooncake_protocol: rdma`、`num_workers: 10`、`canonical_kv: true`。
- **prefill 角色**：`devices: [0, 1]`（schema 支持的 per-role 设备掩码）、`--moe-backend aiter`、amd_kernels 关闭、`--engram-config {"cpu_offload":true}`、`--gpu-memory-utilization 0.85`、`--max-num-seqs 128`、`--max-num-batched-tokens 32768`、`--long-prefill-token-threshold 8192`；`SimpleCPUOffloadConnector` 设 `cpu_bytes_to_use: 300e9`、`lazy_offload: false`、`cpu_lru_eviction: true`、`canonical_kv: true`。
- **decode 角色**：`--all2all-backend mori`、`--moe-backend aiter_mega_moe`、`--kernel-config {"amd_kernels":{"enabled":true,"expert_perm":"expert_plan_S49.npz","serving_transient_gib":4}}`、engram GPU 常驻且 `embedding_across_dp`、`--max-num-seqs 72`、`--max-num-batched-tokens 1024`；`cudagraph_capture_sizes` 为 6 的倍数直到 432（72 × (1+5)）；env `MORI_SHMEM_HEAP_SIZE=16G`、`VLLM_RANDOMIZE_DP_DUMMY_INPUTS=0`。
- **points**：c1024/c1280 只对 `SimpleCPUOffloadConnector` 做部分编辑（150 GB），依赖 json_args 深合并保留其余键；c2048 把 prefill 设为 `devices: [0,1,2,3]`（DEP4），decode `--max-num-seqs 128` + 粗粒度图网格到 768。
- **runbook**：依赖 PR 清单、每 DP rank 独立 server 的布局（`--data-parallel-external-lb` + 独立 `VLLM_MOONCAKE_BOOTSTRAP_PORT`）、ATOMesh 启动参数、Mooncake fabric 环境变量、memlock 设置、调优规则。

**与 InferenceX 源 recipe 的对齐核对**（源文件 `disagg-variants.yaml` @ `c3759d4`）：prefill/decode 的 args、env、两种连接器的 `kv_connector_extra_config`、各 point 的覆盖、`VLLM_RANDOMIZE_DP_DUMMY_INPUTS=0`、decode 图尺寸，逐项一致；`VLLM_USE_RUST_FRONTEND=0` 对应 preset 的 `frontend: python`；`MC_GID_INDEX`/`MC_IB_TC` 在源 recipe 中是 `@fabric.*` 占位符，preset 写成了具体值 `1`/`104`。

## 4. 涉及的技术原理 (Technical Principles)

- **PD 分离 + Mooncake**：prefill 集群算完 prompt 的 KV 后由 decode 集群接着生成；`MooncakeConnector` 由 prefill 启动 bootstrap server，decode 侧经 RDMA 拉取 KV。每个 DP rank 独立成 server 时，每个 rank 有自己的 bootstrap 端口，路由需要逐 rank 列出。
- **canonical KV**：DSv4.1 在 ROCm 上的 aiter sparse MLA 快路径不清洗 NaN，要求 KV cache 只由 vLLM 自身的 canonical writer 写过。连接器通过 `only_restores_canonical_kv` 声明自己只恢复完整的 canonical block，模型侧 `kv_connector_may_load_foreign_kv()` 据此保留快路径。#71196/#71862 给 Mooncake 和 SimpleCPUOffload 增加了 opt-in 开关，`MultiConnector` 要求所有子连接器都 canonical。
- **SimpleCPUOffloadConnector 容量语义**：`cpu_bytes_to_use` 是 server 级预算，按 `parallel_config.world_size`（TP×PP，不含 DP）均分。本 lane 每个 server 为 TP1，因此 runbook 说的“每个 prefill rank 300/150 GB”与代码语义一致。
- **DEP + DSpark 图尺寸**：DSpark 每个 decode 行占 1+5 个 token，所以 capture size 取 6 的倍数，最大值 = `max-num-seqs × 6`（72→432，128→768），与 `--max-num-batched-tokens 1024` 兼容。
- **recipe preset 语义**：preset 是 baseline 命令上的 delta；参数去重 last-wins，`json_args` 深合并、`null` 删除键、可按连接器名编辑 MultiConnector 的子项；`roles.<role>.devices` 记录角色的本地设备掩码。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有实质性人工 review。仅有 mergify 的预览链接，以及 claude[bot] 因 fork PR 未执行自动 review 的提示。
- 作者在描述中主动说明了合入顺序（建议在 #71196、#71862 之后），并说明 #71878 经成对 3600 s 运行验证后不需要。
- 描述称“五个 point 在最新改动后没有全部重新渲染”，但 head `f1b8974` 上的 `Recipes / Validate` 检查已通过。按 schema，该检查会渲染每个 preset 的每个 point。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 发布的 preset 在固定镜像上无法直接启动 | Medium | 见 §7 ⚠️【兼容性】依赖 PR 均未合入 |
| `cpu_lru_eviction` 为镜像专属键，在 main 上被静默忽略 | Medium | 见 §7 ⚠️【兼容性】 |
| guide 与 preset 的 worker 数描述不一致 | Low | 见 §7 ⚠️【注释/文档】 |
| fabric 相关 env 写死为具体值 | Low | 见 §7 📝【可维护性】 |
| 正确性 / 数值 | Low | 纯配置改动；GSM8K 评测仍在 InferenceX#5383 中运行，PR 未给出精度数据 |
| 性能 | Low | 不做性能声明；结果待 InferenceX sweep 发布 |
| 测试覆盖 | Low | 仅 schema/渲染校验（CI 已通过），没有 ROCm 硬件 CI，属于 recipe 类 PR 的常规情况 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 兼容性 | — | 2 | — |
| 注释/文档 | — | 1 | 2 |
| 可维护性 | — | — | 1 |
| 设计 | — | — | 1 |

本 PR 只改 recipe YAML，不涉及 kernel、dispatch 或 Python 代码。kernel 正确性、cudagraph、torch.compile 相关的 ROCm 检查项不适用。已逐项核对：preset 引用的 CLI 参数（`--renderer-num-workers`、`--long-prefill-token-threshold`、`--data-parallel-external-lb`、`--device-ids` 等）、env var（`VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`、`VLLM_MOONCAKE_CONNECTOR_TIMEOUT`、`VLLM_HTTP_TIMEOUT_KEEP_ALIVE`、`VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA` 等）、配置键（engram 的 `cpu_offload`/`embedding_across_dp`、Mooncake 的 `mooncake_protocol`/`num_workers`、amd_kernels 的 `expert_perm`/`serving_transient_gib`）都有真实定义，位置在 main 或固定镜像分支 `8a136163b6` 上。

---

**⚠️【兼容性】preset 发布时依赖的 3 个 vLLM PR 仍未合入，固定镜像无法直接启动该配置** `[已验证]`

- **问题**: preset 两个角色都依赖 `canonical_kv: true`，该键需要 #71196（Mooncake）和 #71862（SimpleCPUOffload）。c2048 还依赖 #72215。截至 2026-12-07，这三个 PR 都是 OPEN。runbook（`DeepSeek-V4.1-Flash.yaml:1843-1864`）自己也写明：缺少这些 PR 时，vLLM 会拒绝“per-tensor `fp8_e4m3` KV + sparse MLA + KV connector”这一组合，而固定镜像 `deepseek-v41-flash-8a13616` 不含这些 PR。InferenceX 侧靠 `setup_script: vllm-upstream-prs.sh` 在运行时打补丁，recipe 构建器渲染出的 docker 命令没有这一步。
- **影响**: 用户在 recipes 站点选中该 preset，复制渲染出的命令，在固定镜像上启动时 prefill/decode 都会失败。runbook 是唯一的提示，构建器生成的命令本身不可运行。
- **行动**: 建议作者按描述中的提议，在 #71196、#71862（以及 c2048 用到的 #72215）合入后再合本 PR，并把 `image` 换成已包含这些 PR 的镜像 digest。如需先合，建议 review 时请 recipe 维护者确认：上游 recipe 能否接受“固定镜像需手动打补丁”的 preset。

**⚠️【兼容性】`cpu_lru_eviction` 只存在于固定镜像分支，runbook 未把它列为镜像专属键** `[已验证]`

- **问题**: prefill 的 `SimpleCPUOffloadConnector` 设置了 `cpu_lru_eviction: true`（`DeepSeek-V4.1-Flash.yaml:1763`）。该键来自本地分支 `dsv41f-amd-kernels` 的提交 `eedac6f491`，固定镜像的源码 `8a136163b6` 包含它。但 `upstream/main`、#71196、#71862 中都没有任何代码读取这个键：main 上 `SimpleCPUOffloadConnector.__init__` 只认 `cpu_bytes_to_use`、`lazy_offload`、`num_cpu_blocks`、`kv_offload_backend` 等，未知键静默忽略。runbook 的 Image 段只把 `expert_perm`、`serving_transient_gib` 列为镜像专属，并给出替代路径“or an image built with them”（`:1861-1862`）。Host KV tier 段（`:1897-1900`）还写明 “stores eagerly with LRU eviction”。
- **影响**: 按 runbook 的替代路径，用 main + 依赖 PR 自建镜像时，该键被无声忽略，CPU 层退回默认淘汰顺序。该提交说明指出，默认顺序下先淘汰 block 0 会让整条前缀链失效。多轮 AgentX 场景的主机 KV 命中率会与 lane 不同，且没有任何报错提示。
- **行动**: 建议作者在 runbook 的 Image 段把 `cpu_lru_eviction` 和 `expert_perm`、`serving_transient_gib` 一起列为“仅固定镜像支持”，并链接其上游 PR（若有）；或者说明自建镜像时需要带上提交 `eedac6f491` 对应的改动。

**⚠️【注释/文档】guide 段写 “two or four DEP2 prefill workers”，与 preset 实际布局不符** `[已验证]`

- **问题**: 新增 guide 段（`DeepSeek-V4.1-Flash.yaml:2501-2505`）写 “two or four DEP2 prefill workers”。preset 的 `description`、points 注释和 runbook 的 Worker layout 表都是：c512/c768 为 2 个 DEP2，c1024/c1280 为 3 个 DEP2，c2048 为 2 个 DEP4。没有“4 个 DEP2”的布局。从提交历史看，3 个 DEP2 来自 `5ba24af44a`，DEP4 来自 `f1b89749c9`，guide 段没有随之更新。
- **影响**: 读者按 guide 规划 GPU 预算时会得出错误的 prefill 节点/GPU 数（4×DEP2 = 8 GPU，实际最多 6 或 2×DEP4 = 8 GPU，组合不同）。这与 runbook 表格直接矛盾。
- **行动**: 作者应当把 guide 改为 “two or three DEP2 prefill workers (two DEP4 at 2048)”，与 `description` 保持一致。

**📝【注释/文档】runbook 中关于 #69415 的表述已过时** `[已验证]`

- **问题**: runbook（`:1869-1873`）写 “The upstream PR for the `amd_kernels` routes is #69415 … keys exist only in the pinned image, not yet in #69415 or main”。#69415 已于 2026-12-07 合入 main（`890899c762`）。main 的 `AmdKernelsConfig` 确实只有 `enabled`、`disabled_routes`、`indexer_max_ctx`、`prefill_warmup`，所以结论仍成立，只是措辞像是 #69415 还在审。
- **行动**: 建议作者改为 “#69415 (merged) added the routes to main; `expert_perm` and `serving_transient_gib` are still image-only”。

**📝【注释/文档】PR 描述的 Result 段与 CI 状态不一致** `[已验证]`

- **问题**: 描述写 “all five were not re-rendered after the latest changes; the YAML parses”。但 head `f1b8974` 上 `Recipes / Validate` 已通过。按 recipes SCHEMA，该检查会渲染每个 preset 的每个 point，任一渲染失败都会让检查失败。
- **行动**: 建议作者更新 Result 段，注明最新 head 已通过渲染校验，避免 reviewer 误以为 c2048 等 point 未经验证。

**📝【可维护性】fabric 相关 env 写死为具体值** `[已验证]`

- **问题**: 公共 env 中 `MC_GID_INDEX: "1"`、`MC_IB_TC: "104"` 会进入两个角色的渲染命令。源 recipe 用的是 `@fabric.rdma-gid-index`、`@fabric.rdma-tc` 占位符，runbook 也说明这两个值取决于集群 fabric。
- **行动**: 建议作者在 env 旁的注释里更显眼地标注 “site-specific, replace with `show_gids` output”；若构建器支持 env 占位符，可考虑改用占位符，避免用户直接复制错误的 RoCE GID。

**📝【设计】ZMQ 上限的触发条件解释不充分** `[推测]`

- **问题**: runbook 称 libzmq 默认 1023 socket/context，即每个 worker 最多 341 个并发 KV 拉取，“Needed at 2048 (both roles); the lower points stay under the cap”。按 decode 每 rank `--max-num-seqs` 128（c2048）、prefill 8 个 rank 估算，每 rank 在飞请求约 256，看起来低于 341。因此 “worker” 的计数口径（每进程、每 DP rank，还是含排队中的拉取）不清楚。
- **行动**: 建议 review 时追问作者：341 的口径是什么，c2048 实测的并发拉取峰值是多少，c1280 的余量有多大，以便判断 #72215 是否也应列为 c1280 的推荐项。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

preset 与 InferenceX 源 recipe 逐项对齐，schema 用法（per-role `devices`、按连接器名的 `json_args` 深合并、point 覆盖）正确，渲染 CI 通过，未做不实的性能声明。但目前该配置在固定镜像上不能直接启动（依赖的 3 个 PR 均未合入），`cpu_lru_eviction` 的镜像专属性未写入 runbook，guide 段的 worker 数也与 preset 矛盾。建议修正文档，并在依赖 PR 合入、镜像更新后再合入。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml:2502` — ⚠️ comment

```text
The guide says "two or four DEP2 prefill workers", but the preset never runs four DEP2 workers: the description, the point comments and the runbook's worker-layout table all say two DEP2 workers at 512/768, three at 1024/1280, and two DEP4 workers at 2048. This sentence looks like it was not updated when the three-worker and DEP4 points were added. Could you change it to "two or three DEP2 prefill workers (two DEP4 at 2048)" so readers size the prefill node correctly?
```

**C2** `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml:1763` — ⚠️ comment

```text
`cpu_lru_eviction: true` is only read by the pinned image's branch (dsv41f-amd-kernels at 8a136163b6). Neither main nor #71196/#71862 reads it, and SimpleCPUOffloadConnector ignores unknown extra-config keys silently. The runbook lists only `expert_perm` and `serving_transient_gib` as image-only, and it offers "an image built with these PRs" as an alternative. Anyone who takes that path loses the LRU eviction the lane was measured with, gets no warning, and sees different host-KV hit rates. Could you add `cpu_lru_eviction` to the image-only list and link the change that introduces it?
```

**C3** `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml:1843-1864` — ⚠️ comment

```text
As the runbook says, both roles depend on #71196 and #71862, and the 2048 point also depends on #72215. All three are still open, and the pinned image does not include them. InferenceX patches them in through its setup script, but the command the recipe builder renders has no equivalent step. So the published preset fails at startup on its own pinned image. I'd suggest merging this after those PRs land and switching `image` to a digest that includes them. If it needs to go in earlier, could a recipes maintainer confirm that a preset requiring manual patches is acceptable?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
This preset faithfully restates the InferenceX MI355X disaggregated lane: its flags, env vars, connector settings and point overrides match the source recipe, and the render check passes. A few things should change before merge. The guide says "two or four" DEP2 prefill workers, while the preset runs two or three, or two DEP4 at 2048. cpu_lru_eviction exists only in the pinned image, so the runbook should list it among the image-only keys. Since #71196, #71862 and #72215 are still open, please merge after them, ideally on an image that includes them. Changes needed before merge.
```
