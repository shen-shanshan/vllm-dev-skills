---
pr: 78245
repo: vllm-project/vllm
head_sha: 668cef378d53216c18032f74a27a5834b9ec19b1
verdict: lgtm
reviewed_at: 2026-12-29T02:27:41Z
skill: vllm-rocm-pr-review
---

# PR #78245: [Bugfix][PCP][Spec Decode] Fix MTP with prefill context and data parallelism

> **Author**: @chao-xu-spec | **State**: OPEN | **Date**: 2026-12-27
> **Branch**: `pcp-mtp-dp-fix` → `main` | **Labels**: bug, speculative-decoding, nvidia, mrv2
> **Changes**: +348 -18 lines across 3 files | **ROCm 相关性**: 部分相关（改的是 MRV2 的通用 MTP speculator，所有改动只在 PCP 打开时生效；作者的 GPU 数据全部来自 MI355X）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
> 静态 review，未运行任何 PR 代码。PR head `668cef378d`，merge base `6b9904885c`（落后 main 94 个提交）；`target_dependent_ar/speculator.py` 在 merge base 与当前 main 之间没有变化，GitHub 显示可合并。

---

## 1. 总结 (Summary)

PCP + DP + MTP 同时打开时，服务在 warmup 的第一个 decode step 就会在所有 worker 上报 `AssertionError: reusing a DP sync taken over a different batch`。绕过这个崩溃后，draft 的接受率也很低（每次 draft 1.97 个 token，不开 PCP 时是 3.43）。本 PR 在 `TargetDependentARSpeculator` 里修复了四个相关的 bug：DP sync 复用时用错了 uniform 长度；PIECEWISE draft prefill 的图在捕获和回放时读的是不同的 buffer；dummy step 里 draft decode 读到旧 batch 的 block table；draft decode 的 MoE padding mask 在捕获后一直是全 True。在 GLM-5.3、8×MI355X、DP4×PCP2 上，接受率恢复到与不开 PCP 相同的水平。

## 2. 背景与动机 (Background & Motivation)

- PCP 下目标模型只在本 rank 的那一份 batch 上做 prefill，而 MTP 的 draft prefill 复用目标模型的输入形状、attention metadata 和 DP sync。#56107 给 MTP 加 PCP 支持时，draft prefill 改成在 PCP 切分后的本地 batch 上运行，但 uniform 长度、图的输入 buffer 和后续 decode 步骤没有跟着调整。
- 四个 bug 中，第 1 个让服务无法启动，第 2 个让第一个 draft token 用错 hidden state，第 3、4 个被前两个掩盖。#72644 曾为 DFlash/DSpark 修过与第 3 个相同的问题。
- 有几个打开的 PR 与本 PR 部分重叠（#71518、#62998、#63208、#71655），作者在描述里逐个说明了差异，并承诺对方先合入时 rebase 后只保留剩余的修复。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py` | 四处修复：uniform 长度提前到 PCP 切分之前计算；PCP 下 draft prefill 的 cudagraph 模式取 `mixed_mode()`，并在 draft 图尺寸与目标不一致时退回 eager；PIECEWISE 时用 PCP manager 的 buffer；dummy step 重置全局 block table；新增 `_mark_padding` 写 padding mask |
| `tests/v1/worker/test_gpu_target_dependent_ar_speculator.py` | 四个 CPU 测试，各对应一个 bug，用 stand-in 替代 GPU 步骤 |
| `tests/v1/cudagraph/test_cudagraph_manager.py` | `test_pcp_draft_prefill_keeps_the_target_size`：用真实的 graph manager 比较目标与 draft prefill 的尺寸（12 vs 16、3 vs 4 两个反例和一个一致的用例） |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[propose: 全局 batch] --> B[prepare_prefill_inputs<br/>写 speculator.input_buffers]
    B --> C["uniform_token_count<br/>用全局 num_tokens 计算（修复 1）"]
    C --> D{PCP?}
    D -->|是, 真实 batch| E["prepare_draft_prefill<br/>num_tokens 换成本 rank 的份额"]
    D -->|是, dummy batch| F["_mark_padding(input_batch.is_padding)（修复 4）"]
    E --> G[dispatch_cg_and_sync_dp<br/>复用目标的 DP sync]
    F --> G
    G --> H{"draft 图尺寸 ≠ 目标尺寸?"}
    H -->|是| I["退回 eager，尺寸 = 目标尺寸<br/>sync = 目标的 sync"]
    H -->|否| J[按 dispatch 结果运行]
    I --> K[_prefill → _run_model]
    J --> K
    K --> L{"PIECEWISE?"}
    L -->|是| M["输入取 pcp_manager.input_buffers<br/>与捕获时地址一致（修复 2）"]
    L -->|否| N[输入取 speculator.input_buffers]
    M --> O[restore_draft_prefill<br/>all_gather 回全局]
    N --> O
    O --> P{"PCP 且未跳过 attention"}
    P -->|dummy| Q["get_dummy_block_tables（修复 3）"]
    P -->|真实| R[gather_block_tables]
    Q --> S["_run_multi_step_decode<br/>_prepare_decode_inputs 写 mask（修复 4）"]
    R --> S
```

### 3.3 关键实现细节

- **修复 1（DP sync）**：`dispatch_cg_and_sync_dp` 复用 sync 时断言 `uniform_token_count == dp_sync_state.uniform_token_count`。目标模型的 sync 是在全局 batch 上算的，而 main 上 draft 在 `num_tokens` 被换成本 rank 份额之后才算 uniform 长度，两者对不上，触发断言。PR 把计算提前到 PCP 块之前。对非 PCP 路径这只是语句换位，结果不变。
- **修复 2（PIECEWISE 输入地址）**：PIECEWISE draft prefill 图在捕获时 `draft_prefill_batch` 为 None。PR 让 `_run_model` 在 PIECEWISE 下把 `pcp_manager.input_buffers` 传给 `get_draft_input_buffers`，捕获时就用 PCP manager 的 buffer。回放时返回的本地 batch 的 `input_ids`、`positions` 也是这组 buffer 的切片（`partition_batch` 中 `input_buffers.input_ids[:num_local_tokens_padded]`），所以地址一致。padding mask 也同样一致：两边都是 `pcp_manager.input_buffers.is_padding` 的切片，或者在 MoE gather token 时都是 `_moe_is_padding`。
- **FULL draft prefill 关闭**：PCP 下 `prefill_mode = cudagraph_mode.mixed_mode()`，`FULL_AND_PIECEWISE` 得到 PIECEWISE。理由是 FULL 图捕获时没有 PCP rank 之间的交换。ROCm 平台在 PCP 下本来就把 cudagraph 模式强制改为 PIECEWISE（`vllm/platforms/rocm.py` 的 `check_and_update_config`），所以这一行对 ROCm 没有影响。
- **尺寸不一致时退回 eager**：draft prefill 和目标共享 gather 后的 slot mapping，而后者的长度是目标的 padded 尺寸。CUDA 上目标可以跑 FULL decode 图（如 12 token），draft 只有 PIECEWISE 尺寸（16 token），如果再 pad 就会与 slot mapping 不一致。PR 在 `prefill_batch_desc.num_tokens != num_tokens_padded` 时改为 eager，`num_tokens_across_dp` 取目标的 sync。各 DP rank 复用同一个 sync，又有同一套 draft 图尺寸，所以这个分支的判断在所有 rank 上一致，EP 的 token 数也一致。
- **修复 3（block table）**：PCP 下 draft decode 在所有 PCP rank 上重复运行，读的是全局 `block_tables.input_block_tables`，而目标模型用的是 PCP manager 的本地表。main 只在非 dummy 时 gather，dummy step 会读到上一个真实 batch 的 block。PR 改为 dummy 时调用 `BlockTables.get_dummy_block_tables`，它把行清零，指向保留的 null block；条件也从 `not dummy_run` 改为 `not skip_attn_for_dummy_run`。
- **修复 4（padding mask）**：`cudagraph_utils` 在捕获任何图之前都会执行 `input_buffers.is_padding.fill_(True)`，而 main 上没有代码再把 speculator 的这块 mask 写回。`VLLM_MOE_SKIP_PADDING` 默认为 1，router 会按这个 mask 跳过行。PR 在 `_prepare_decode_inputs` 里用 `input_batch.is_padding[last_token_indices]` 写 mask，在 PCP 未切分的 draft prefill 分支也写一次。
- **非 PCP 路径**：所有新逻辑都以 `self.pcp_manager is not None` 或 `prefill_context_parallel_size > 1` 为条件，唯一的无条件改动是 uniform 长度计算的位置，所以 CUDA 和 ROCm 的非 PCP 路径行为不变。

## 4. 涉及的技术原理 (Technical Principles)

- **PCP（prefill context parallel）**：把每个 prefill 请求按 zigzag 分成 2×PCP 段，分到各 PCP rank 上计算，目标模型的输入、slot mapping 和 block table 都是本 rank 的份额；decode 请求要么复制到每个 rank，要么按请求分片。前向结束后用 `restore_hidden_states` 做 all_gather 并恢复全局顺序。
- **MTP draft prefill 复用目标形状**：MRV2 的 target-dependent AR speculator 让 draft prefill 与目标模型的 batch 形状完全相同（包括 padding），从而直接复用目标的 attention metadata、slot mapping 和 DP sync，省去一次 DP 集合通信。这个前提要求两边对 uniform 长度、padded 尺寸的理解严格一致，所以 PCP 改变 token 数时三处都会出问题。
- **CUDA graph 的地址绑定**：无论 FULL 还是 PIECEWISE，图回放都读取捕获时记录的 tensor 地址，调用时传入的参数不起作用。因此捕获和回放必须使用同一组持久 buffer；MoE 自定义 op 内部从 forward context 读取的 `is_padding` 也被一起捕获，同样要求地址一致。
- **DP + EP 的 token 数一致性**：EP 下各 DP rank 必须以相同的 padded token 数进入 MoE，所以 cudagraph 选择要先在 DP 组内同步；draft 复用目标的同步结果时，必须保证自己的尺寸与之完全相同，否则只能报错或回退。

## 5. 评论区讨论亮点 (Discussion Highlights)

- @okorzh-amd 指出：在 CUDA 的 `FULL_AND_PIECEWISE` 下，目标可以跑 FULL decode 图，而 PCP 下 draft prefill 只有 PIECEWISE 尺寸，两者会不一致（PCP2+DCP2、3 个请求、3 个 draft token 时为 12 vs 16；PCP2、1 个请求、2 个 draft token 时为 3 vs 4），并在 CPU 上复现到 `attention/ops/pcp.py` 中断言失败。作者复现后在 668cef378d 加入了 eager 回退和 `test_pcp_draft_prefill_keeps_the_target_size`，并在 MI355X 上用测试专用改动强制走该分支验证过（GSM8K 198/200，3.449 token/draft）。
- 同一 reviewer 指出 #62998、#63208 与本 PR 重叠，描述中未列出。作者已补进描述，并请 @LucasWilkinson 和 @ibrahimnd2000 决定 draft prefill 图的处理方式。
- 目前没有 approve 或 change request。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性 | Low | 四个修复与 main 上的 `dispatch_cg_and_sync_dp`、`PCPManager`、`BlockTables` 的实现逐一核对一致；非 PCP 路径不变 |
| 性能 | Low | PCP 下的 TPOT 仍约为不开 PCP 的 2 倍（16 并发），原因是 ROCm 在 PCP 下关闭 FULL 图，不是本 PR 引入；CUDA 上部分尺寸的 draft prefill 改为 eager，见 §7 |
| 兼容性 | Low | 纯 `FULL` 模式下 `mixed_mode()` 不会去掉 FULL，见 §7 |
| 测试覆盖 | Medium | 新测试全部是 CPU + stand-in，只检查 buffer、尺寸和调用；CI 中没有 PCP + DP + MTP 的 GPU 用例；本 head 尚未跑过 Buildkite |
| 可维护性 | Low | 与 4 个打开的 PR 重叠，合入顺序需要 maintainer 决定 |

---

## 7. Review 意见 (Findings)

| 意见类型 | 数量 |
|---------|------|
| 【兼容性】 | 1 |
| 【测试】 | 1 |
| 【设计】 | 1 |
| 【注释/文档】 | 1 |

**📝【兼容性】纯 `FULL` 模式下 `mixed_mode()` 仍保留 FULL draft prefill 图** `[已验证]`
- **问题**：`speculator.py:44-47` 用 `cudagraph_mode.mixed_mode()` 去掉 PCP 下的 FULL draft prefill 图。`CUDAGraphMode.mixed_mode()` 只对 `FULL_AND_PIECEWISE` 这类分开的模式取第二项，对 `FULL` 返回 `FULL` 本身（`vllm/config/compilation.py` 中 `mixed_mode`）。注释 "A FULL graph would hold the unpartitioned batch" 在这种配置下不成立。
- **影响**：ROCm 不受影响，因为平台在 PCP 下强制改为 PIECEWISE。CUDA 上如果用户显式设置 `cudagraph_mode=FULL` 且 PCP 能在该模式下启动，draft prefill 仍会回放没有 PCP 交换的 FULL 图，即本 PR 想避免的情况。这种配置在 CUDA 上是否可达，我没有静态确认。
- **行动**：建议作者改成显式判断，例如有 PIECEWISE 时用 `CUDAGraphMode.PIECEWISE`，否则用 `CUDAGraphMode.NONE`；或者在注释里说明只考虑 `FULL_AND_PIECEWISE`。

**📝【测试】新测试只覆盖 CPU stand-in，本 head 还没跑过 CI** `[已验证]`
- **问题**：五个新测试用 Mock 替代 `_prefill`、`_run_multi_step_decode` 等 GPU 步骤，检查的是 buffer 地址、尺寸和调用，不检查输出；CI 中没有 PCP + DP + MTP 的 GPU 用例（作者已在描述中说明需要 4 张以上 GPU 和带 MTP 的模型）。`pre-run-check` 失败是因为缺少 `ready`/`verified` 标签（作者只有 3 个已合入 PR），pre-commit 和 Buildkite 都没有运行。
- **影响**：功能上的证据只有作者在 MI355X 上的 GSM8K 和接受率数据；CUDA 路径（包括 eager 回退的尺寸）只有 CPU 测试。
- **行动**：建议 maintainer 合入前加 `ready` 标签，让 `tests/v1/worker` 和 `test_cudagraph_manager.py` 在 CI 中跑一次；CUDA 上 PCP + MTP 的端到端验证可以由有 CUDA 机器的 reviewer 补上。

**📝【设计】与 #71518、#62998、#63208、#71655 重叠** `[已验证]`
- **问题**：#71518 已包含修复 1 和修复 2；#62998 包含修复 2 和 `mixed_mode()`；#63208 用全 eager 的 draft prefill 绕过修复 2；#71655 为 EAGLE 做了与修复 3 类似的 block table 重置。描述的 overlap 小节已经逐个说明差异。
- **影响**：几个 PR 可能互相冲突，或者以不同方式重复修同一个问题。
- **行动**：@okorzh-amd 已经提出这一点，作者也已回复，这里不再重复评论；建议 maintainer 先定下 draft prefill 图的方案（本 PR / #62998 / #63208），再决定合入顺序。

**📝【注释/文档】修复 4 只影响 CUDA 的说法可以再确认一下** `[推测]`
- **问题**：描述说修复 4 需要 draft decode 图，ROCm 在 PCP 下没有 FULL 图，所以 main 上只会在 CUDA 出现。静态看，`cudagraph_utils` 在捕获 PIECEWISE draft prefill 图时也会执行 `input_buffers.is_padding.fill_(True)`，但 target-dependent speculator 的 prefill 捕获传入的是 `target_input_buffers`，draft decode 在 ROCm 上是 NONE、不捕获，所以 speculator 自己的 mask 在 ROCm 上可能确实不会被写成全 True。作者 "only fixes 1 and 3" 的数据中，位置 2、3 的条件接受率没有塌陷，也支持这一点。
- **影响**：只影响描述的准确性，代码改动对两种情况都正确。
- **行动**：不需要修改；如果 review 时有疑问，可以请作者确认 ROCm 上 main 的 draft decode mask 的实际内容。

## 8. 结论 (Verdict)

✅ **LGTM**：四个修复都对准了根因，并与 main 上 DP sync 复用、PCP 本地 batch、block table 和 graph 捕获的实现核对一致；非 PCP 路径行为不变，ROCm 上的数据显示接受率恢复到与不开 PCP 时一致。意见都是可选项，主要是纯 `FULL` 模式下的守卫和 CI 覆盖。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:44-47` — 📝 nit

```text
`mixed_mode()` only splits the separate-routine modes: for a plain `CUDAGraphMode.FULL` it returns FULL itself, so under PCP the draft prefill would still get FULL graphs captured without the PCP exchange. ROCm forces PIECEWISE under PCP, so this only matters on CUDA if FULL with PCP can start there. Consider choosing the mode explicitly, e.g. PIECEWISE when the mode has it and NONE otherwise, or noting in the comment that only FULL_AND_PIECEWISE is expected here.
```

**C2** `tests/v1/worker/test_gpu_target_dependent_ar_speculator.py:884` — 📝 nit

```text
These tests check buffers, sizes and calls with stand-ins for the GPU steps, which is a good fit for the four bugs, but no CI job has run on this head yet: pre-run-check stops at the label gate, so neither pre-commit nor Buildkite ran. Could a maintainer add the ready label so tests/v1/worker and test_cudagraph_manager.py run in CI before merge?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
LGTM. Each fix matches main: the uniform length now comes from the whole batch the target synced over, the PIECEWISE draft prefill captures and replays on the PCP manager's buffers so inputs and the padding mask keep their addresses, dummy steps no longer read stale block tables, and draft steps unmask real rows. The eager fallback keeps every DP rank at the target's size. Paths without PCP are unchanged. Optional: plain FULL mode still keeps FULL draft prefill graphs via mixed_mode(). Please run CI before merge, and settle the order with #71518, #62998 and #63208.
```
