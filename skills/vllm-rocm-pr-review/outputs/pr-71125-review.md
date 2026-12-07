---
pr: 71125
repo: vllm-project/vllm
head_sha: c4cfa3c0baab770b6433773a7cb55b4ce3c1aeca
verdict: lgtm
reviewed_at: 2026-12-07T03:05:56Z
skill: vllm-rocm-pr-review
---

# PR #71125: [ROCm][Perf] Restore the uniform-batch gate of the AITER DP AG/RS under Model Runner V2

> **Author**: @llying-001 | **State**: OPEN | **Date**: 2026-12-01
> **Branch**: `llying/aiter-agrs-uniform-gate-main` → `main` | **Labels**: rocm, ready, ci/build, nvidia, mrv2, verified
> **Changes**: +153 -7 lines across 6 files | **ROCm 相关性**: 部分相关（门控只在 ROCm + AITER 的 DP 组上生效，但改动落在 CUDA/ROCm 共享的 `forward_context.py`、`cuda_communicator.py` 与 Model Runner V2 的 `CudaGraphManager.capture`）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

#48247 为 ROCm 上 DP 组的 MoE dispatch / combine 引入了 AITER custom all-gather / reduce-scatter（下称 AITER AG/RS），只在 uniform batch 的 FULL CUDA graph 捕获时启用。Model Runner V1 被移除（#63373）后，门控所依赖的 `forward_context.batch_descriptor.uniform` 再无任何代码设置，快路径从此永远不会被捕获，DP decode 静默回退到 RCCL。本 PR 用一个模块级标志 `_capturing_uniform_full_cudagraph` 替代 `batch_descriptor.uniform`：V2 所有 graph manager 的公共基类 `CudaGraphManager.capture` 在每次 FULL 捕获时按 `desc.uniform_token_count is not None` 设置该标志，`_can_use_aiter_ag_rs` 改读这个标志。作者在 GLM-5.2-MXFP4 DP4 + MTP / MI355X 上报告 decode step 时间 −2.4% / −3.3%，1k/1k ITL −3%～−7%，精度不变。

## 2. 背景与动机 (Background & Motivation)

- **原始特性**：#48247 在 `CudaCommunicator` 中为名字含 `dp` 的组（world size 2/4/8、ROCm、`VLLM_ROCM_USE_AITER_CUSTOM_AR` 开启）创建 `AiterCustomAllreduce`，并在 `all_gatherv` / `reduce_scatterv` 中通过 `_can_use_aiter_ag_rs(sizes)` 决定走 AITER 自定义 AG/RS 还是 RCCL。条件是：各 rank token 数相同（`sizes is None`）、当前处于 FULL CUDA graph、且 batch 为 uniform。
- **回归根因**：V1 的 `CudagraphDispatcher` 会给 uniform decode batch 设置 `BatchDescriptor.uniform=True`；V2 把 uniform 信息放在 `BatchExecutionDescriptor.uniform_token_count`，FULL 捕获时 forward context 里根本没有 batch descriptor（只有 PIECEWISE 有）。经核对 PR head，全树已无任何地方给 `BatchDescriptor.uniform` 赋值，所以该门控在 V1 被删后恒为 False。
- **为什么只在捕获时判断**：collective 的选择发生在 Python 代码中，FULL graph replay 不运行 Python，选择在捕获那一刻就被"烧进"图里——只要捕获时选了 RCCL，之后每次 replay 都是 RCCL。
- **作者考虑过的替代方案**：在每个 FULL 捕获的 forward context 中设置 `BatchDescriptor.uniform`。但 model manager 和 5 个 speculator 各自构建 descriptor，需要改很多调用点，新加的 manager 也容易漏。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/forward_context.py` (+23) | 新增模块全局 `_capturing_uniform_full_cudagraph`、上下文管理器 `full_cudagraph_capture(uniform)`（保存/恢复旧值，`finally` 中复位）、查询函数 `capturing_uniform_full_cudagraph()` |
| `vllm/v1/worker/gpu/cudagraph_utils.py` (+8 -1) | `CudaGraphManager.capture` 在 `torch.cuda.graph(...)` 同一个 `with` 中套上 `full_cudagraph_capture(uniform=desc.uniform_token_count is not None)` |
| `vllm/distributed/device_communicators/cuda_communicator.py` (+12 -6) | `_can_use_aiter_ag_rs` 改为检查 `cudagraph_runtime_mode == FULL and capturing_uniform_full_cudagraph()`；命中时 `logger.info_once("Using AITER custom AG/RS for group %s.")` |
| `tests/distributed/test_aiter_ag_rs_gate.py`（新增 54 行） | CPU-only 门控单测：FULL/PIECEWISE/NONE × uniform/mixed × 等长/不等长 sizes，以及 AITER 关闭的情况 |
| `tests/v1/cudagraph/test_cudagraph_manager.py` (+54) | `uniform_token_count ∈ {1, 5, None}` 时 base `capture` 是否正确设置/清除标志（warmup 为 NONE 且不标记） |
| `.buildkite/test_areas/distributed.yaml` (+2) | 把新测试加进 `(L4) Distributed Comm Ops` 及其 AMD 镜像 `(MI300 DPX) Distributed Comm Ops` |

### 3.2 架构 / 流程图

捕获期决定 collective 的控制流（PR 之后）：

```mermaid
flowchart TD
    A["CudaGraphManager.capture(create_forward_fn)<br/>(Model / Speculator / DFlash 都经 super().capture 进入)"] --> B{"desc.cg_mode"}
    B -- "PIECEWISE" --> P["forward_fn(PIECEWISE)<br/>不设标志 → RCCL"]
    B -- "FULL" --> W["warmup: forward_fn(NONE)<br/>标志为 False → RCCL"]
    W --> C["with torch.cuda.graph(...),<br/>full_cudagraph_capture(uniform = desc.uniform_token_count is not None)"]
    C --> D["forward_fn(FULL)<br/>MoE dispatch/combine → all_gatherv / reduce_scatterv"]
    D --> E{"_can_use_aiter_ag_rs(sizes)"}
    E -- "use_aiter_ag_rs=False / sizes≠None" --> R["RCCL / pynccl"]
    E -- "runtime_mode≠FULL 或 标志=False" --> R
    E -- "FULL 且 uniform 标志=True" --> F{"should_custom_ag / should_custom_rs"}
    F -- "是" --> G["AITER custom AG/RS 被捕获进图"]
    F -- "否" --> R
    C --> H["finally: 标志恢复旧值"]
```

DP 各 rank 如何对 replay 的图达成一致（核对 `dp_utils.py` 得出）：

```mermaid
sequenceDiagram
    participant R0 as DP rank 0
    participant R1 as DP rank 1
    participant DP as sync_cudagraph_and_dp_padding
    participant M as CudaGraphManager.dispatch
    R0->>DP: num_tokens / cg_mode / uniform_token_count
    R1->>DP: num_tokens / cg_mode / uniform_token_count
    DP-->>R0: synced_uniform_token_count（不一致则 None）、max num_tokens
    DP-->>R1: 同上
    R0->>M: dispatch(synced 值)
    R1->>M: dispatch(synced 值)
    M-->>R0: 同一个 decode desc（n = cdiv(synced_tokens, q)）
    M-->>R1: 同一个 decode desc
    Note over R0,R1: 两边 replay 同一 uniform FULL graph，<br/>都含 AITER AG/RS → collective 一致
```

### 3.3 关键实现细节

- **模块全局而不是 ContextVar**：DBO microbatch 线程在同一次捕获中运行 forward，ContextVar 不会传播到这些线程，模块全局可以；`try/finally` 保证异常时复位。
- **标志只在 `torch.cuda.graph` 的 with 块内为 True**：warmup（`forward_fn(NONE)`）与 PIECEWISE / breakable PIECEWISE 路径（在 `continue` 前已返回）都不受影响。
- **uniform 的定义**：`desc.uniform_token_count is not None`。decode 描述符（`uniform_token_count=q`，包括 MTP 的 q=1+k 和 speculator 的 q=1）为 True；token-keyed 的 mixed FULL 描述符与 varlen decode 描述符（`uniform_token_count=None`）为 False；`_maybe_ubatch_twin` 生成的 DBO 双胞胎描述符带 `uniform_token_count`，也只会被 uniform batch dispatch 到。
- **覆盖面**：`ModelCudaGraphManager`、`SpeculatorCudaGraphManager`、`DFlashCudaGraphManager` 的 `capture` 都调用 `super().capture(...)`，`multi_module_mtp`、`hy_v4/dfly_speculator` 与 `deepseek_v41/nvidia/decoder_replay_cudagraph` 也都走基类 capture；唯一绕过基类的 `deepseek_v41/nvidia/.../metadata_graphs.py` 是 NVIDIA 专属路径。
- **门控其他条件不变**：`use_aiter_ag_rs`、`aiter_ar_comm` 未 disabled、`sizes is None`（`all_gatherv` 已把全相等的 sizes 归一成 None）、`cudagraph_runtime_mode == FULL`。
- **graph buffer 注册**：`parallel_state.graph_capture` 会对 DP 组进入 `aiter_ar_comm.capture()`，与 V1 时代一样，AITER AG/RS 在捕获期使用注册过的 graph buffer。

## 4. 涉及的技术原理 (Technical Principles)

- **DP attention + EP MoE 的 dispatch/combine**：DP 模式下每个 rank 处理自己的请求，MoE 层前需要把各 rank 的 hidden states all-gather 到 EP 组，计算后 reduce-scatter 回去。decode 时每 rank token 数少，延迟主要由 collective 的启动开销决定。AITER 基于 IPC 共享缓冲区的 custom AG/RS 在小消息下比 RCCL 快。
- **CUDA/HIP Graph 的"捕获即决定"**：graph replay 只回放捕获到的 kernel 序列，不执行 Python。所以 `if fast_path: aiter() else: rccl()` 这类 Python 分支只在捕获时求值一次，结果永久固化在图里。这也是本 bug 静默的原因：没有报错，只是图里一直是 RCCL。
- **uniform batch 与 collective 一致性**：所有 DP rank 必须对同一次 collective 选择同一种实现，否则会死锁或读到错误数据。V2 中 `sync_cudagraph_and_dp_padding` 会把 `uniform_token_count` 做 all-reduce 后统一（不一致就置 None），并用同步后的 token 数 dispatch，所以各 rank replay 的是同一类图（uniform 或都不是）。
- **Model Runner V2 的 CUDA graph 描述符**：`BatchExecutionDescriptor(cg_mode, num_tokens, num_reqs, uniform_token_count, num_active_loras, num_ubatches, max_query_len)` 既是捕获 key 也是 dispatch key；decode 图按 `(q, loras, ubatches)` 分表，按请求数查找。
- **MTP 推测解码**：每个 decode step 的 target verify 是 `q = 1 + num_spec_tokens` 的 uniform batch，draft 步是 q=1 的 uniform batch，所以两者都能拿到快路径。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 暂无实质性的人工 review 讨论：评论区只有 `/ci run`、`/ci retry` 触发记录、mergify 冲突提醒（之后已 merge main 解决，当前 `mergeable=MERGEABLE`，`mergeStateStatus=BLOCKED`，即还在等 approve）以及 claude[bot] "fork PR 自动 review 已禁用"的说明。
- PR 描述自带完整的验证记录：nightly 镜像 md5 核对过 3 个被改文件、两轮交换 GPU 半区的 A/B、GSM8K 全量 + acceptance-length gate、长上下文 decode 与 1k/1k 扫并发、单测在 nightly 与 nightly+PR 下的通过数对比（新加的 9 个用例在 nightly 下失败、加上 PR 后通过；剩下 1 个与 PR 无关的既有失败）。
- PR 描述声明使用了 AI 辅助（Claude）编写代码、测试与描述，并跑了验证。根因与机制都解释清楚（WHY 而不只是 WHAT），没有发现 AI 代码的典型信号。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| DP rank 间 collective 选择不一致导致 hang | Low | 已核对：捕获的描述符各 rank 相同，replay 时 `uniform_token_count` 与 token 数经 DP 同步后再 dispatch，各 rank 选到同一类图 |
| 模块全局可变状态 | Low | 只在 capture 的 with 块内为 True、`finally` 复位；捕获期间没有其他线程跑 collective。见 §7 📝【设计】 |
| 数值差异（AITER vs RCCL 的 reduce 顺序） | Low | 恢复的是 #48247 原有行为；GSM8K 差 0.0046，约 1 个标准误（±0.0047），acceptance length 持平 |
| 启动日志可能夸大命中情况 | Low | 见 §7 📝【可维护性】日志位置 |
| `BatchDescriptor.uniform` 成为无人读写的死字段 | Low | 见 §7 📝【可维护性】 |
| 测试覆盖：门控与 capture 标志都是 mock 单测 | Low | 真实 DP 捕获只有作者在 MI355X 上的手动 A/B 验证；新门控单测已在 AMD `(MI300 DPX) Distributed Comm Ops` 跑通 |
| CUDA / 非 DP 路径 | Low | `use_aiter_ag_rs` 只在 ROCm DP 组为 True；对其他组，新增的只是一次全局布尔读取 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 可维护性 | — | — | 2 |
| 设计 | — | — | 1 |
| 性能 | — | — | 1 |
| 测试 / CI | — | — | 1 |

没有发现必须修复或建议修复级别的问题。下面 5 条都是备注。

**📝【可维护性】"Using AITER custom AG/RS" 日志打在 `should_custom_ag/rs` 判断之前** `[已验证]`

- **问题**: `cuda_communicator.py:927` 在 `_can_use_aiter_ag_rs` 返回 True 前就打 `info_once`；但两个调用点（`reduce_scatterv` 和 `all_gatherv`）之后还要通过 `aiter_comm.should_custom_rs(...)` / `should_custom_ag(...)` 检查（大小、对齐等），不满足就回退 RCCL。`all_gatherv` 里 `custom_all_gather` 返回 None 时也会回退。
- **影响**: 不影响正确性。但 PR 描述把这行日志当作"快路径已被捕获"的证据，实际上它只能说明门控放行了。如果将来某个模型的 dispatch 张量都超过 AITER 缓冲上限，日志仍然会出现，同样的静默回退会再次被掩盖（这正是本 PR 修的那类问题）。
- **行动**: 建议作者把日志挪到 `should_custom_*` 判断通过、确实调用 AITER kernel 的分支里，或者改成"gate open"之类不会误导的措辞。

**📝【可维护性】`BatchDescriptor.uniform` 成为死字段** `[已验证]`

- **问题**: 本 PR 删除了 `ctx.batch_descriptor.uniform` 唯一的读取点。在 PR head 上 grep 确认：全树没有任何代码写入 `uniform=`，也没有其他代码读 `.uniform`。但 `forward_context.py:42` 中的字段与 docstring（"True if all the requests in the batch have the same number of tokens."）还在。
- **影响**: 将来的开发者可能以为设置或读取 `BatchDescriptor.uniform` 有效果，重演 V1 → V2 迁移时的静默失效。
- **行动**: 建议作者删除该字段（或在本 PR / 后续 PR 中注明它已不再使用，并指向 `capturing_uniform_full_cudagraph()`）。

**📝【设计】模块全局标志依赖"所有 FULL 捕获都经过 `CudaGraphManager.capture`"这一不变式** `[已验证]`

- **问题**: 当前所有 V2 manager（model、autoregressive speculator、DFlash、multi-module MTP、hy_v4 DFly、deepseek_v41 decoder replay）都调用基类 `capture`；唯一自己调 `torch.cuda.graph` 的 `deepseek_v41/nvidia/.../metadata_graphs.py` 是 NVIDIA 专属。不过这个不变式目前只写在 PR 描述里，代码中没有说明。
- **影响**: 将来如果 ROCm 上新增一个绕过基类、自己捕获 FULL graph 的 manager，它会静默拿不到快路径（只是性能退化，不会算错，因为标志默认是 False）。
- **行动**: 建议作者在 `full_cudagraph_capture` 的注释里写明：只有经过 `CudaGraphManager.capture` 的 FULL 捕获才会被标记，自定义捕获必须自己套这个上下文。

**📝【性能】varlen decode graph 仍走 RCCL；长上下文 step-time 的统计脚本未公开** `[已验证]`

- **问题**: ① 开启 adaptive verification（`varlen_decode=True`）时，decode 图是 token-keyed 且 `uniform_token_count=None`，即使经过 DP padding 后各 rank token 数相同，也不会被标记为 uniform，这类配置拿不到快路径。这与 #48247 的范围一致，PR 的 Scope 段落也写了。② "step time = 窗口内 per-request ITL" 的 p50/p90 是从 `vllm bench serve` 的输出二次加工得到的，提取脚本没有给出，无法直接复现。
- **影响**: ① 是已知的范围限制，不是回归；② 数字本身合理（两轮交换 GPU 半区，方向一致），但不能独立复核。
- **行动**: 建议作者在 Details 里补一句 varlen decode 不在范围内，并附上 step-time 窗口的提取方法或脚本。

**📝【测试 / CI】两个红色 check 与本 PR 无关；新门控单测已在 AMD 队列跑通** `[已验证]`

- **问题**: Build #107677 中，`(B200) FusedMoE Layer Kernels` 失败的原因是 `NixlEplbCommunicator` 初始化报 `NIXL_ERR_BACKEND`（96/96 子用例全挂，属于环境问题）；`Check every test ran` 失败只是因为上一个 shard 没有留下运行记录（"no record from shard 2"）。`(MI300 DPX) Distributed Comm Ops`（包含新加的 `test_aiter_ag_rs_gate.py`）以及 `(L4) Distributed Comm Ops` 都已通过。
- **影响**: 两个失败都不需要作者处理；真实 DP + FULL graph 捕获路径仍然没有 CI 覆盖，这与 #48247 当初的情况一样。
- **行动**: 建议作者 `/ci retry` B200 那个 job 以拿到全绿；如果 AMD CI 资源允许，可以考虑后续补一条 DP2 + FULL_DECODE_ONLY 的小模型 e2e 用例，断言快路径确实被捕获。

## 8. 结论 (Verdict)

**✅ LGTM**

根因分析准确：已在 PR head 上确认 V2 中没有任何代码设置 `BatchDescriptor.uniform`。修复把标志放在所有 V2 manager 共用的捕获入口，改动小且只影响 ROCm DP 组。DP rank 间对 collective 的一致性由 DP 同步后的 dispatch 保证。精度与性能证据完整，可以复现。上面几条备注（日志位置、死字段、不变式注释、提取脚本）都是可选改进，不阻塞合入。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/distributed/device_communicators/cuda_communicator.py:927` — 📝 nit

```text
Nit: this info_once fires when the gate opens, but both callers still check `should_custom_ag` / `should_custom_rs` (and `custom_all_gather` may return None) before actually using AITER, falling back to RCCL otherwise. Since the PR uses this log line as proof that the fast path is captured, could you move it into the branch that actually calls the AITER kernel, or reword it to something like "AITER AG/RS gate open"? Otherwise a size-based fallback would be silent again, which is exactly the kind of regression this PR fixes.
```

**C2** `vllm/forward_context.py:217-220` — 📝 nit

```text
With this change nothing reads or writes `BatchDescriptor.uniform` anymore (its reader was the old gate, and no code in the tree sets `uniform=`). The field and its docstring at line 42 of this file are now dead and could mislead future code into relying on it. Could you remove it, or note that it is unused and point to `capturing_uniform_full_cudagraph()`? Anchored here because line 42 is not part of the diff.
```

**C3** `vllm/forward_context.py:223-232` — 📝 nit

```text
The design relies on every FULL capture going through `CudaGraphManager.capture` (true today: model, speculators, DFlash, DFly and decoder-replay managers all call the base method). Consider stating that in this docstring, e.g. "Only FULL captures done by CudaGraphManager.capture are marked; a manager that captures on its own must enter this context itself", so a future ROCm-specific manager does not silently lose the fast path.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
This restores the AITER custom all-gather/reduce-scatter for uniform FULL CUDA graphs on ROCm DP groups under Model Runner V2 by marking each FULL capture in CudaGraphManager.capture, which every model and speculator manager reaches through the base method. The root cause is correct, DP ranks agree on the replayed graph, and the accuracy and latency evidence is thorough. Optional follow-ups: log only when the AITER kernel is actually used, remove the now-unused BatchDescriptor.uniform field, and share the step-time extraction script. Approve.
```
