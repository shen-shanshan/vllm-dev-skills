---
pr: 77580
repo: vllm-project/vllm
head_sha: f8b04f51d48fb1de49a550536873b872266fe5b8
verdict: needs-work
reviewed_at: 2026-12-29T02:27:09Z
skill: vllm-rocm-pr-review
---

# PR #77580: [ROCm][Perf][MoE] DP8 x EP8: run the AITER MXFP8 MoE as one fused EP launch per rank (amd_kernels moe.mxfp8_expert_parallel)

> **Author**: @chao-xu-spec | **State**: OPEN | **Date**: 2026-12-24
> **Branch**: `glm54-fused-ep-mxfp8-moe` → `main` | **Labels**: rocm, quantization, documentation 等 15 个（大部分与当前 diff 无关，见 §7）
> **Changes**: +476 -0 lines across 5 files | **ROCm 相关性**: 完全相关（新路径只在 ROCm gfx950 + amd_kernels 上启用；`modular_kernel.py` 是各后端共用文件，但新增的钩子在其他后端上不起作用）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
> 静态 review，未运行任何 PR 代码。PR head `f8b04f51d4`（3 个 commit），base `001a766dfa`；GitHub 显示可合并（mergify 早前提示的冲突已经解决）。对照的 main 为 `4dafedfdf2`，amd-kernels 对照 Inferact/amd-kernels#108 的 head `ee6b9ad590`。

---

## 1. 总结 (Summary)

在 8 × MI355X、DP8 × EP8 的部署下，每次 routed-expert MoE 调用原本分三步：all-gather 所有 DP rank 的 token、在全部 gather 来的行上跑 32 个本地专家、reduce-scatter 回去。decode 时每个 rank 只有几到几百行，这两次集合通信、打包以及 DP padding 行上的计算占了 MoE 的大部分时间。本 PR 在 `FusedMoEKernelModularImpl.apply` 开头加了一个钩子：满足条件时（hidden 6144、intermediate 2048、每 rank 32 个专家、top-8 SiLU、无 SwiGLU clamp、无 EPLB，并且所有 DP rank 中最大的行数 ≤ 256），直接调用 amd_kernels 的 `moe.mxfp8_expert_parallel` 持久化 kernel，一次 launch 完成量化、dispatch、两次专家 GEMM 和 combine；否则走原来的 AITER MXFP8 分步路径。该 kernel 原地读取 AITER experts 已经 preshuffle 过的权重和 scale，不额外复制权重。

## 2. 背景与动机 (Background & Motivation)

- 目标模型是 GLM-5.x（GLM-5.3 / 5.4 的 routed expert 形状正好是 h6144 / i2048 / 256 专家 / top-8）。kernel 来自 Inferact/amd-kernels#108（**仍为 OPEN**）。
- 本版本不再依赖 #77220（GLM-5.4 模型）和 #77252（amd_kernels MXFP8 MoE 后端），直接挂在 main 的 `AiterMxfp8Experts` 上：AITER 的 gate/up 交错 preshuffle 布局与 launch 的布局逐字节相同，因此省掉了上一版每层约 25 MiB 的 w13 scale 拷贝。
- 作者给出的收益（GLM-5.3，`--quantization-config '{"moe": "mxfp8"}'`，DP8 × EP8，AgentX c16，3600 s，3 对）：总吞吐 +15.0% / +15.4% / +15.5%，输出吞吐 +8.4% ~ +9.0%，P90 interactivity +14.1% ~ +17.4%；c32 一对：总吞吐 +8.4%，P90 interactivity +2.0%。精度（GSM8K 全集、AIME25、GPQA-Diamond、长上下文、prompt logprobs）无可测变化。数据附带完整 serve / client 命令，可追溯；吞吐测试使用合成 draft 接受长度 2.98。
- 作者说明：被测的补丁是本 PR 首个 commit 应用在 main `a2bf3a188a` 上的版本，不含后续两个 commit（SwiGLU clamp 判断、改为命名 route、改用 `max_num_tokens_across_dp()`）。这两个 commit 对 GLM-5.3 不改变行为（GLM 没有 clamp）。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/layers/fused_moe/experts/fused_ep_mxfp8_moe.py`（新） | `make_fused_ep`：部署检查 + 全 rank 投票；`FusedEpMxfp8Moe.maybe_apply`：按 DP 最大行数逐次决定是否走融合 launch；route `fused_ep_mxfp8`（`AmdKernelsRoutes("mxfp8_moe", ...)`） |
| `vllm/model_executor/layers/fused_moe/experts/aiter_mxfp8_moe.py` | `AiterMxfp8Experts.process_weights_after_loading` 调用 `make_fused_ep`，结果存为 `self.fused_ep` |
| `vllm/model_executor/layers/fused_moe/modular_kernel.py` | `FusedMoEExperts` 新增类属性 `fused_ep = None`；`FusedMoEKernelModularImpl.apply` 开头先问 `fused_ep.maybe_apply`，返回非 None 即直接返回 |
| `tests/kernels/moe/test_fused_ep_mxfp8_moe.py`（新） | CPU 单测（用替身模拟 amd_kernels）：逐次决策、padding mask、无 DP 元数据、单 rank 失败投票、其他部署、开关、钩子；以及 AITER 布局 = launch 布局的逐字节比较（需要真实 aiter 和 #108，否则 skip） |
| `docs/features/amd_kernels.md` | 新增 “Fused EP MXFP8 MoE (DP8 x EP8)” 一节，说明适用条件、route 名、关闭方式，以及当前 pin 的 amd-kernels 还没有 #108 |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[加载: AiterMxfp8Experts.process_weights_after_loading] --> B{route fused_ep_mxfp8<br/>被用户关闭?}
    B -->|是| Z[fused_ep = None<br/>始终走 AITER 分步路径]
    B -->|否| C{部署检查<br/>DP8 EP8 / AG-RS / 无 EPLB / linear<br/>h6144 i2048 32 专家 top-8 SiLU<br/>无 clamp / 不在输入上乘路由权重}
    C -->|不满足| Z
    C -->|满足| D{_agreed 已有结果?}
    D -->|否| E[_agree: 每个 rank 检查<br/>route 可用 + blocker + 同一节点<br/>EP CPU 组 MIN all-reduce]
    E --> F
    D -->|是| F{全体同意?}
    F -->|否| Z
    F -->|是| G[fused_ep = FusedEpMxfp8Moe]
    G --> H[前向: modular apply 开头调用 maybe_apply]
    H --> I{首次调用?}
    I -->|是, profile run| J[创建全局 launch + warm_up<br/>集合操作, 编译所有 tier]
    I -->|否| K
    J --> K{max_num_tokens_across_dp<br/>非 None 且 ≤ 256 且无 DBO?}
    K -->|否| L[返回 None → 原 _prepare / experts / _finalize]
    K -->|是| M[padding 行 topk_ids 置 -1]
    M --> N[launch bf16 输入, rows_hint=DP 最大行数<br/>返回 bf16 结果]
```

```mermaid
sequenceDiagram
    participant R0 as rank r 的 MoE 层
    participant L as 融合 launch (每 rank 一个)
    participant P as 其他 7 个 rank
    R0->>L: x[m,6144] bf16, topk_ids, topk_weights, rows_hint
    L->>L: MXFP8 量化本 rank 的行
    L->>P: 按专家所属 rank 写入对方 IPC pool
    P->>L: 收到属于本 rank 专家的行
    L->>L: GEMM1 + SwiGLU + 量化 + GEMM2 + 路由权重
    L->>P: 结果写回 token 所在 rank
    P->>R0: 合并后的 bf16 输出 [m,6144]
```

### 3.3 关键实现细节

- **一致性**：kernel 横跨 8 个 rank，任一 rank 走另一条路径就会使所有 GPU 互相等待。所以：用户开关（各 rank 相同）在投票前判断；能力检查（package、blocker、同节点）通过 EP CPU 组的 MIN all-reduce 达成一致，检查中抛异常也算“否”并照常投票；逐次决策只用 DP 元数据里的最大行数（各 rank 相同），没有 DP 元数据或开启 DBO 时所有 rank 都退回分步路径。
- **launch 生命周期**：模块级全局变量 `_launch`，第一次 `maybe_apply`（profile run，早于 graph capture）时创建并 `warm_up`，所有层（包括 MTP 层）共用。`_agreed` 也是模块级缓存，只投一次票。
- **padding 行**：`get_moe_padding_mask` 标出的 CUDA graph / DP padding 行，其 `topk_ids` 以 out-of-place 方式置为 -1，kernel 跳过范围外的 id，这些行既不发送也不计算。分步路径拿到的 id 不变。
- **权重**：`ExpertWeights(layer.w13_weight.data, experts.w1_scale_val, layer.w2_weight.data, experts.w2_scale_val)` 每次调用时现取，不持有副本。字段顺序与 #108 `ExpertWeights` 的 dataclass（w13, w13_scale, w2, w2_scale）一致。
- **与 #108 的 API 对照**：`mxfp8_expert_parallel_blocker(rank, world, group, device, *, hidden, inter, top_k, experts_per_rank=32, max_tokens)`、`mxfp8_expert_parallel(...)`、`launch(x, x_scales, w, topk_weights, topk_ids, out=None, rows_hint=None)` 的签名都与 PR 的调用一致；kernel 的 `MAX_TOKENS` 为 1024，大于本 PR 的 256 上限；`warm_up` 是集合操作。
- **共享专家**：分步路径中，AG/RS 的 prepare/finalize `supports_async()` 为 False，共享专家不会传进 modular kernel 内部执行，因此钩子跳过 `_finalize` 不会丢掉共享专家的输出。同时，在 ROCm 上把共享专家融合进 routed 专家时每 rank 会有 33 个本地专家，会被 `num_local_experts != 32` 拒绝（单测覆盖）。

## 4. 涉及的技术原理 (Technical Principles)

- **DP + EP 的 all-gather / reduce-scatter 后端**：每个 DP rank 先算路由，再把所有 rank 的 token all-gather，各 rank 只在本地专家上计算，最后 reduce-scatter 回各自 rank。实现简单，但通信量与 DP 总行数成正比，decode 小 batch 时 padding 行和两次集合通信是主要开销。
- **融合 EP MoE（dispatch + experts + combine 一次 launch）**：每个 rank 一个持久化 kernel，通过 IPC 映射的 peer 内存直接把 token 写到专家所在 rank 的 inbox，计算后写回。它省掉了 all-gather 的冗余数据和多次 kernel launch，代价是所有 rank 必须在每一层同时进入同一个 kernel，任何分歧都会死锁。
- **MXFP8**：e4m3 数据加每 32 个元素一个 e8m0 scale。AITER 的 FlyDSL MoE 在加载时把 w13 及其 scale 做 gate/up 交错的 preshuffle；本 PR 依赖“这是一个纯字节置换，与 launch 的布局相同”这一事实，单测逐字节验证。
- **CUDA graph 与 DP**：DP 下各 rank 被 pad 到同一个 graph 尺寸，所以 capture 时的决策（行数 ≤ 256 走融合）与 replay 时一致；`rows_hint` 作为 Python int 固定在 graph 中，等于 capture 尺寸。

## 5. 评论区讨论亮点 (Discussion Highlights)

@okorzh-amd 在旧 head `91c6fc89ef` 上留下了 5 条行内评论，当前 head 的后两个 commit 已逐条处理：

| 评论 | 当前 head 的处理 |
|------|-----------------|
| 资格检查没看 SwiGLU clamp，launch 没有 clamp；K-EXAONE-2.0 恰好是这个形状且 62-77 层 `swiglu_limits=7.0`，会静默丢掉 clamp | 已加 `experts.quant_config.gemm1_clamp_limit is not None` 判断，并加入单测参数 |
| `moe.mxfp8_expert_parallel` 只在未合入的 amd-kernels#108 中，`Dockerfile.rocm` 的 pin（`v20261222.00+e6a4e44`）没有它 | 文档中写明需要 #108，pin 留给后续 PR（未改 pin） |
| 没有测试覆盖钩子和 `process_weights_after_loading` | 已加 `test_modular_kernel_tries_the_fused_path_first`、`test_aiter_experts_prepare_the_fused_path` |
| 应作为命名的 `AmdKernelsRoutes` route，以便 `disabled_routes` 关闭并出现在启动日志 | 已改为 route `fused_ep_mxfp8`（模型键 `mxfp8_moe`），投票仍保留 |
| 改用 main 新增的 `max_num_tokens_across_dp()` | 已采用 |

另有 8 位 reviewer 被自动请求 review（含 NVIDIA / MoE 方向的 maintainer），这与 PR 上多余的标签有关，见 §7。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性 | Medium | 决策一致性、padding、共享专家、clamp 都处理得当；剩下融合路径固定输出 bf16，见 §7 “非 bf16 模型 dtype 下输出 dtype 不一致” |
| 性能 | Low | 收益数据可追溯；256 行上限的依据只有 ≤96 行的 kernel 数据和 c16/c32 端到端数据，见 §7 |
| 兼容性 | Low | 只在严格匹配的部署上启用，其他部署（包括 CUDA）只多一次属性读取 |
| 测试覆盖 | Medium | 当前 pin 的 amd-kernels 没有该 kernel，CI 中真实路径和布局等价测试都不会运行，见 §7 |
| 可维护性 | Low | 在共用的 `modular_kernel.py` 中为一个 ROCm 形状加了钩子；改动很小，但是否接受这种扩展点需要 MoE maintainer 拍板 |

---

## 7. Review 意见 (Findings)

| 意见类型 | 数量 |
|---------|------|
| 【正确性】 | 1 |
| 【测试】 | 1 |
| 【设计】 | 1 |
| 【性能】 | 1 |
| 【注释/文档】 | 1 |

**⚠️【正确性】非 bf16 模型 dtype 下输出 dtype 不一致** `[已验证]`
- **问题**：`fused_ep_mxfp8_moe.py:171-178` 把输入转成 `hidden_states.bfloat16()`，#108 的 `ExpertParallel.__call__` 固定分配 bf16 输出（`host.py`：`torch.empty((max(m, 1), H), dtype=torch.bfloat16)`）。分步路径的 `AiterMxfp8Experts.apply` 则按 `output.dtype`（即 `hidden_states.dtype`）输出。部署检查（`:95-109`）没有判断 `moe.in_dtype`，`Mxfp8TritonExpertsBase` / `AiterMxfp8Experts` 也不限制激活 dtype。
- **影响**：以 `--dtype float16` 启动 GLM-5.3 MXFP8 DP8 × EP8 时，≤256 行的步骤返回 bf16，>256 行的步骤返回 fp16。后续与共享专家输出相加、残差相加或 RMSNorm 可能被提升到 fp32 或直接报 dtype 错误，并且 decode 与 prefill 的行为不同。
- **行动**：建议作者在部署检查中加上 `moe.in_dtype != torch.bfloat16` 时拒绝，并在 `test_other_deployments_keep_the_staged_path` 中加一个用例。

**📝【测试】当前 pin 下真实 launch 在 CI 中完全不运行** `[已验证]`
- **问题**：Inferact/amd-kernels#108 仍是 OPEN，amd-kernels main 的 `amd_kernels/moe/` 下没有 `fused_ep_mxfp8_*` 或 `mxfp8_experts_common`；`docker/Dockerfile.rocm:612` 的 `AMD_KERNELS_TAG` 为 `v20261222.00+e6a4e44`（最新 tag 为 `v20261222.02+3b70bbe`，同样没有）。因此在本仓库构建的镜像里，每个 rank 都会记录 warning 并保留 AITER experts；`test_aiter_layout_is_the_launch_layout` 会被 `importorskip` 跳过；其余单测都用替身。新测试文件会在 L4 和 MI300 的 MoE Kernels 步骤中运行，但没有覆盖真实 kernel。
- **影响**：合入后，这条路径在官方镜像中是不可达代码，直到后续 bump pin。布局等价（正确性的关键前提）目前只在作者本地验证过。
- **行动**：文档已经写明这一点。建议 maintainer 在 #108 合入并打 tag 后再合入本 PR，或者把 pin bump 一起放进来，这样 `test_aiter_layout_is_the_launch_layout` 能在 MI355 CI 上实际运行。

**📝【设计】launch 创建失败时不会退回分步路径** `[已验证]`
- **问题**：投票（`_agree`）只检查 package、blocker 和同节点；真正的 `mxfp8_expert_parallel(...)`（分配并交换 IPC pool、`dist.barrier`）和 `warm_up`（编译并运行所有 tier，也是集合操作）在第一次 `maybe_apply` 中执行（`:160-161`, `:141-149`），没有异常处理，也没有第二次投票。
- **影响**：如果某个环境中 IPC 句柄无法打开或 hipMalloc 失败，服务会在 profile run 中崩溃，而不是像文档说的那样“记录原因并保留 AITER experts”；如果只有部分 rank 失败，其余 rank 会卡在 `_exchange` / `barrier` 中。
- **行动**：可选。建议作者在投票通过后、加载阶段就创建 launch，并把创建结果再做一次 MIN all-reduce；失败时设置 `_agreed = False`。

**📝【性能】256 行上限缺少 128–256 行的 kernel 数据** `[推测]`
- **问题**：PR 描述中的 kernel 时间表只到每 rank 96 行（fused 227.8 µs vs staged 309.6 µs）。端到端数据中，c32 的 P90 interactivity 只提升 2.0%，而 c16 为 14–17%。`_MAX_ROWS = 256` 与 `--max-cudagraph-capture-size 256` 相同，但看不出 160–256 行时融合路径仍然更快。
- **行动**：建议 review 时追问 128、192、256 行的 kernel 时间，确认上限的取值。

**📝【注释/文档】标签和 PR 描述与当前 head 不一致** `[已验证]`
- **问题**：diff 只有 5 个文件，但 PR 带有 nvidia、rust、mooncake、kv-connector、kv-cache-manager、multi-modality、new-model、mrv2、speculative-decoding、ci/build、deepseek、glm 等标签，应该是旧版本堆叠在 #77220 / #77252 上时留下的，并因此自动请求了 8 位 reviewer。描述 “Modifications” 中关闭方式仍写 `--kernel-config '{"amd_kernels": {"enabled": false}}'`，没有提到当前的 route 名 `fused_ep_mxfp8`、`disabled_routes` 和 clamp 判断。CI 上 `pre-run-check` 失败只是因为缺少 `ready` / `verified` 标签（作者有 3 个已合入 PR，不足 4 个），Read the Docs 因此被跳过。
- **行动**：建议作者删掉无关标签，在描述中补充最后两个 commit 的改动；合入前由 maintainer 加 `ready` 标签，让 pre-commit 和文档构建跑一次。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**：跨 rank 一致性的设计（配置判断 → 全 rank 投票 → 按 DP 最大行数决策）严谨，与 #108 的 API 逐项对得上，上一轮 review 的 5 条意见都已处理。需要补一个 bf16 dtype 的部署检查；另外建议在 amd-kernels#108 打 tag 后再合入，或者把 pin bump 一起合入。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/layers/fused_moe/experts/fused_ep_mxfp8_moe.py:171-178` — ⚠️ comment

```text
The fused path casts the input to bf16, and the launch in amd-kernels#108 always allocates a bf16 output, while the staged AiterMxfp8Experts path writes output.dtype. The deployment check does not look at moe.in_dtype, and the MXFP8 experts do not restrict it either, so with --dtype float16 steps of up to 256 rows would return bf16 and larger steps fp16. Could you also decline when moe.in_dtype is not torch.bfloat16, and add that case to test_other_deployments_keep_the_staged_path?
```

**C2** `docs/features/amd_kernels.md:143-147` — 📝 nit

```text
Thanks for documenting this. Since amd-kernels#108 is still open and the pinned tag lacks it, this path is unreachable in the image built from this repo, and test_aiter_layout_is_the_launch_layout is skipped in CI, so the layout equality the path relies on is only checked locally. Would it be possible to land this together with the pin bump once #108 is tagged, so the layout test runs on MI355?
```

**C3** `vllm/model_executor/layers/fused_moe/experts/fused_ep_mxfp8_moe.py:160-161` — 📝 nit

```text
The vote covers the package, the blocker and the node, but the launch itself (IPC pool exchange, barrier, warm_up of every tier) is created here on the first call without a fallback. If opening a peer IPC handle fails, the server stops in the profile run, or the ranks that succeeded wait in the barrier, instead of keeping the AITER experts as the docs say. Optional: create the launch at load right after the vote and agree on its success with a second MIN all-reduce.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
The rank-consistency design holds up: user switches skip the vote, capability is agreed with a MIN all-reduce, and every call decides from the DP-wide maximum row count, so no rank can enter the launch alone. The calls match the amd-kernels#108 API, and all earlier review comments are addressed. One change before merge: the launch always returns bf16, so please decline when the MoE input dtype is not bf16. Since #108 is not in the pinned tag yet, landing this with the pin bump would let the layout test run on MI355. Approve after the dtype guard.
```
