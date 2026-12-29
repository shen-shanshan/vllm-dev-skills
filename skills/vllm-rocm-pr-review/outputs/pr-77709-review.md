---
pr: 77709
repo: vllm-project/vllm
head_sha: de930f4470ee46ab4e8d3b4e6686034ff7b31d79
verdict: lgtm
reviewed_at: 2026-12-29T02:25:03Z
skill: vllm-rocm-pr-review
---

# PR #77709: [Bugfix][ROCm] Count the DSA MoE output once under TP with DP + EP

> **Author**: @chao-xu-spec | **State**: OPEN | **Date**: 2026-12-25
> **Branch**: `glm-dsa-tp-ep-moe-reduce` → `main` | **Labels**: bug, rocm, ci/build, deepseek
> **Changes**: +167 -4 lines across 3 files | **ROCm 相关性**: 完全相关（只改 ROCm 专属的 `vllm/models/deepseek_v32/amd/model.py`，外加一个 CPU 测试和 CI 列表）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
> 静态 review，未运行任何 PR 代码。PR head `de930f4470`（CI 自动把 main 合入后的提交，PR 自身改动在 `2e718db0cb`）；代码引用均按该 head 读取。

---

## 1. 总结 (Summary)

ROCm 上 DeepSeek-V3.2 / GLM-5.x（DSA 架构）的 decoder 在 TP > 1、DP > 1 且开启 expert parallel 时，会把每个 MoE 层的输出累加 `tp_size` 次。原因是这一布局会开启 sequence-parallel MoE：`DeepseekV2MoE.forward` 在 MoE 之后把各 TP rank 的 token 分片 all-gather 回来，每个 TP rank 都拿到完整输出；而 ROCm decoder 又把 MoE 输出交给下一层的 `fused_allreduce_rms_norm`，在 TP 组上再求一次和。本 PR 把 #58589 已经给 MoRI 用的做法推广到所有 sequence-parallel 情形：只保留 TP rank 0 的 MoE 输出，其他 rank 置零，再由下一次 fused all-reduce 恢复为恰好一份。

## 2. 背景与动机 (Background & Motivation)

- `ParallelConfig.use_sequence_parallel_moe` 在 all2all 后端属于 `allgather_reducescatter`、DeepEP、MoRI 等列表，且 EP 开启、TP > 1、DP > 1 时为真。默认后端 `allgather_reducescatter` 就在列表中，所以 `TP4 x DP2 + EP` 这种常见部署直接命中。
- #58589（已合入）为 MoRI 引入了 `zero_mlp_output`，但条件只写了 `use_mori_epv1_kernels / use_mori_epv2_kernels`，其他后端在 sequence-parallel 时走 `else` 分支：设置 `skip_final_all_reduce = True`，然后由下一层的 fused norm 再求和。
- `skip_final_all_reduce` 在 sequence-parallel 下没有作用：`FusedMoE` runner 本来就不在 sequence-parallel 时做 TP all-reduce（`moe_runner.py` 中的条件是 `not is_sequence_parallel and not skip_final_all_reduce`）。所以 all-gather 之后每个 rank 都持有完整输出，fused norm 再求和就是 `tp_size` 倍。
- 作者给出的 GPU 结果（8 x MI355X，GLM-5.3）：FP8 TP4 x DP2 修复前 GSM8K 前 32 题 0/32 且全部跑到 `max_tokens`，修复后 31/32，200 题 194–196/200；MXFP4 TP2 x DP4 修复前 26/32（10 题循环），修复后 31/32。命令和镜像都写明，属于作者自测数据，没有附原始日志。
- CUDA decoder 不受影响：它在 sequence-parallel 时保持 residual 按 token 分片，不对 MoE 输出做 all-reduce。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/models/deepseek_v32/amd/model.py` | `DeepseekV32DecoderLayer.__init__` 中 `zero_mlp_output` 的条件加上 `pc.is_sequence_parallel`；更新注释 |
| `tests/models/deepseek_v32/test_amd_moe_tp_reduce.py` | 新增 gloo（CPU）多进程测试：TP2 和 TP2 x DP2 + EP4 两种布局下，decoder 的 MoE 输出经下一次 fused all-reduce + norm 后恰好计一次 |
| `.buildkite/test_areas/models_basic.yaml` | 把新测试加入 `(CPU) Basic Models Other` 的 `source_file_dependencies` 和 `pytest` 命令 |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[post_attention fused_allreduce_rms_norm<br/>每个 TP rank 得到相同的完整 hidden] --> B{MoE 是否 sequence-parallel?}
    B -->|否：纯 TP| C[FusedMoE TP 分片计算<br/>skip_final_all_reduce=True<br/>输出为各 rank 的部分和]
    B -->|是：TP>1, DP>1, EP| D[sequence_parallel_chunk<br/>每个 TP rank 取自己的 token 分片]
    D --> E[FusedMoE + allgather_reducescatter<br/>返回本分片的完整 MoE 输出]
    E --> F[tensor_model_parallel_all_gather<br/>每个 TP rank 持有全部 token 的完整输出]
    F --> G{本 PR 之前}
    G -->|直接返回| H[下一层 fused_allreduce_rms_norm<br/>TP 求和 → 输出 × tp_size ❌]
    F --> I{本 PR 之后}
    I -->|TP rank 0 保留, 其他 rank 置零| J[下一层 fused_allreduce_rms_norm<br/>TP 求和 → 输出 × 1 ✅]
    C --> K[下一层 fused_allreduce_rms_norm<br/>部分和求和 → 完整输出 ✅]
```

### 3.3 关键实现细节

- 新条件 `pc.is_sequence_parallel or use_mori_epv1 or use_mori_epv2`：`FusedMoEParallelConfig.is_sequence_parallel` 等价于 `sp_size > 1`，而 `sp_size` 只在 `use_sequence_parallel_moe` 为真时等于 TP。MoRI 后端本身也在 sequence-parallel 列表里，所以 MoRI + TP>1 + DP>1 的情形两个条件都命中，行为不变；MoRI 在 TP = 1 时置零条件为 `rank > 0`，等于无操作。
- 非 sequence-parallel 的 DeepEP / pplx 等仍走原来的 `skip_final_all_reduce = True` 分支，没有改动。
- 置零发生在 `DecoderLayer.forward` 里，是 `torch.zeros_like`，形状固定，不引入分支，对 CUDA graph 捕获安全（分支在 `__init__` 中按配置确定）。
- 同目录的 `mtp.py` 复用 `DeepseekV32DecoderLayer` 作为 `mtp_block`，之后显式 `tensor_model_parallel_all_reduce(hidden_states) + residual`。修复前 MTP 层在同一布局下同样会累加 `tp_size` 次，修复后也只计一次，属于顺带修好的路径（作者的 GPU 结果没有开 MTP）。
- 测试中的 `_Experts` 用 `all_gather + all_reduce + chunk` 模拟 `allgather_reducescatter` 的语义，decoder 的 `__init__`/`forward`、`sequence_parallel_chunk_impl`、`DeepseekV2MoE` 中的 all-gather 和 `fused_allreduce_rms_norm` 的回退路径都是真实代码；attention、norm、experts 是替身。作者给出了“去掉 `model.py` 修改后 `tp2-dp2-ep4` 用例失败”的结果，说明测试确实能抓到该 bug。

## 4. 涉及的技术原理 (Technical Principles)

- **Sequence-parallel MoE**：TP>1 且 DP>1 + EP 时，同一 DP rank 内的各 TP rank 原本持有完全相同的 token。vLLM 先按 TP 把 token 切片（`sequence_parallel_chunk`），每个 rank 只为自己的分片做路由和 dispatch/combine，避免 TP 倍的重复专家计算，最后再 all-gather 回全部 token。MoE 输出因此在所有 TP rank 上是“完整且相同”的，而不是“部分和”。
- **延迟 all-reduce + fused norm**：ROCm decoder 让 row-parallel 层（attention o_proj、MoE）输出不做 all-reduce，交给下一个 `fused_allreduce_rms_norm`，在一个 AITER kernel 里完成 all-reduce + residual add + RMSNorm。这要求输入必须是各 rank 的“部分和”；如果输入已经是完整值，就会被放大 `tp_size` 倍。置零非 0 号 rank 是把“完整值”转换成“部分和”的最简单方式。
- **DSA（DeepSeek Sparse Attention）模型族**：DeepSeek-V3.2 和 GLM-5.x 共用 `DeepseekV32ForCausalLM` 的 ROCm 实现，因此一次修复覆盖两者。

## 5. 评论区讨论亮点 (Discussion Highlights)

- @Rohan138（member）已 approve（基于 `de930f4470`）。
- @okorzh-amd 两条行内意见：
  - **aux hidden states**：置零后，`DeepseekV32Model.forward` 在第 246–247 行记录的 `hidden_states + residual` 在 TP rank > 0 上会缺少上一层的 MoE 输出，EAGLE3 / DFlash / DSpark 等草稿模型按 rank 读取它，没有后续 reduce。他在 CPU 上用本 PR 的测试验证了 rank 1 的值不对，并指出纯 TP > 1 时所有 rank 本来就不对（既有问题）。建议改成 `residual + tensor_model_parallel_all_reduce(hidden_states)`（与第 253 行 PP send 的写法一致），可以作为后续 PR。见 §7。
  - **注释过时**：“Validated on MoRI only” 已不准确，建议写成 MoRI 和 `allgather_reducescatter`。见 §7。
- 作者在描述中说明与 #61653（open，修 TP = 1 时 MoRI/DeepEP 的 assert）有关联：后者的测试把本布局固定为“reduced twice (pre-existing)”，后合入的一方需要更新这个预期。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性 | Low | 主路径推导成立：sequence-parallel 下 runner 不做 TP reduce，all-gather 后每个 rank 是完整值，置零后 fused norm 恰好恢复一份。草稿模型读取的 aux hidden states 在 rank > 0 上不完整，见 §7 |
| 性能 | Low | 置零前的 all-gather 在 rank > 0 上算完即丢，每个 MoE 层多一次 TP 集合通信，见 §7 |
| 兼容性 | Low | 只在 ROCm DSA decoder 且 sequence-parallel 时生效；纯 TP、非 SP 的 DeepEP/pplx 行为不变；MTP 层同时被修好 |
| 测试覆盖 | Low | 新 CPU 测试在 `(CPU) Basic Models Other` 中已通过（Buildkite #113491，`Check every test ran` 也通过）；AITER fused all-reduce kernel 本身没有被 CPU 测试覆盖，由作者 MI355X 的 GSM8K 结果间接验证 |
| 可维护性 | Low | 注释“Validated on MoRI only”与新条件不符；与 #61653 的测试预期需协调，见 §7 |

`pre-run-check` 红灯只是标签门控（作者合入 PR 数 3，少于 4，且没有 `ready`/`verified` 标签）；Buildkite 中的 `GitHub pre-commit check` 已通过，与改动无关。

---

## 7. Review 意见 (Findings)

| 意见类型 | 数量 |
|---------|------|
| 【正确性】 | 1 |
| 【性能】 | 1 |
| 【注释/文档】 | 1 |
| 【测试】 | 1 |

**📝【正确性】置零后 TP rank > 0 上的 aux hidden states 缺少 MoE 输出** `[已验证]`
- **问题**：`vllm/models/deepseek_v32/amd/model.py:245-248` 在每层之前把 `hidden_states + residual` 记为 aux hidden state。修复前 sequence-parallel 布局下 `hidden_states` 在每个 rank 上都是完整 MoE 输出，aux 值在所有 rank 上正确；修复后 rank > 0 上 `hidden_states` 为零，aux 只剩 residual。纯 TP > 1 时 `hidden_states` 是部分和，aux 在所有 rank 上本来就不对（既有问题）。
- **影响**：使用 EAGLE3 / DFlash / DSpark 草稿模型且 TP > 1 时，草稿模型在 rank > 0 上拿到错误的输入，至少会降低接受率。修复前这一布局的主模型输出本身是乱码，所以这不算从可用状态退化，但在本 PR 修好的布局里它会成为下一个问题。
- **行动**：建议作者在 `residual is not None` 时改为 `residual + tensor_model_parallel_all_reduce(hidden_states)`（与第 253 行 PP send 一致），一次覆盖纯 TP 和 sequence-parallel 两种布局；同意 reviewer 的判断，可以放在后续 PR，但建议在本 PR 描述中注明。

**📝【性能】sequence-parallel 下先 all-gather 再置零，多了一次集合通信** `[已验证]`
- **问题**：`DeepseekV2MoE.forward` 在 sequence-parallel 时对 MoE 输出做 `tensor_model_parallel_all_gather`，随后本 PR 在 rank > 0 上把结果整体置零，再由下一层的 fused all-reduce 求和。等价的做法是跳过 all-gather（调用时传 `already_sequence_parallel=True` 并自行切片），把本 rank 的分片写进一个零张量的对应行，fused all-reduce 会直接拼出完整输出。
- **影响**：每个 MoE 层多一次 TP all-gather（decode 时数据量小，主要是 launch 和同步开销；prefill 时与 token 数成正比）。收益未测量。
- **行动**：可选。建议作者在描述的“Why in the decoder”中说明这个取舍，或作为后续优化；本 PR 作为正确性修复可以保持现状。

**📝【注释/文档】“Validated on MoRI only” 已与新条件不符** `[已验证]`
- **问题**：`model.py:98-99` 的注释仍写“Validated on MoRI only”，但新条件覆盖了所有 sequence-parallel 后端，作者的 GPU 验证用的是 `allgather_reducescatter`。
- **行动**：建议作者按 reviewer 的建议改为“Validated on MoRI and allgather_reducescatter”，并注明 DeepEP 等其他 sequence-parallel 后端未在 GPU 上验证。

**📝【测试】与 #61653 的测试预期冲突需在合入时协调** `[已验证]`
- **问题**：#61653（open）的测试把本布局固定为“reduced twice (pre-existing)”。两者都合入后，后合入的一方会让该测试失败或固定一个错误的预期。
- **行动**：建议 review 时在 #61653 中留言，提醒它在本 PR 合入后更新该预期。

## 8. 结论 (Verdict)

✅ **LGTM**：根因分析准确（sequence-parallel 下 runner 不做 TP reduce，all-gather 后再进入 fused all-reduce 导致 `tp_size` 倍放大），修复最小、只影响 ROCm DSA decoder，并顺带修好了 MTP 层；新 CPU 测试能复现原 bug 并已在 CI 中通过，GPU 精度数据完整。剩余意见都可以放到后续 PR。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/models/deepseek_v32/amd/model.py:105-108` — 📝 comment

```text
This also changes what the aux hidden states see: model.py records hidden_states + residual before each layer, and on TP ranks > 0 hidden_states is now zero under sequence-parallel MoE, so EAGLE3 / DFlash / DSpark drafts get the residual only on those ranks. The main path was garbled before, so this is not a regression from a working state, and plain TP > 1 already has partial sums there. I agree with the suggestion of residual + tensor_model_parallel_all_reduce(hidden_states), as the PP send does; could you note in the description that this is left for a follow-up?
```

**C2** `vllm/models/deepseek_v32/amd/model.py:105-108` — 📝 nit

```text
Optional: under sequence parallelism, DeepseekV2MoE all-gathers the MoE output and this then zeros it on every rank but 0, so the gather result is discarded on most ranks. Calling the MoE with already_sequence_parallel=True and writing the local shard into a zero tensor at its row offset would let the next fused all-reduce assemble the full output and save one TP all-gather per MoE layer. Fine to keep as is for this fix; maybe mention the trade-off under "Why in the decoder".
```

**C3** `vllm/models/deepseek_v32/amd/model.py:98-99` — 📝 nit

```text
"Validated on MoRI only" no longer matches the condition; the GPU runs in the description use allgather_reducescatter. Suggest "Validated on MoRI and allgather_reducescatter", and noting that the other sequence-parallel backends (e.g. DeepEP) were not run on GPU.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
LGTM. The root cause is right: under sequence-parallel MoE the runner does not reduce over TP, so after DeepseekV2MoE's all-gather every TP rank holds the full output, and the next fused all-reduce multiplied it by the TP size. Zeroing ranks above 0 restores one copy, also fixes the MTP block, and the new CPU test fails without the change. Optional follow-ups: sum the aux hidden states over TP for draft models, update the "MoRI only" comment, and consider skipping the now-redundant all-gather. Please coordinate the test expectation with #61653.
```
