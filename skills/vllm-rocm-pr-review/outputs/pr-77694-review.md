---
pr: 77694
repo: vllm-project/vllm
head_sha: 72b0fd3279d5014678ecfcaac166b63629ec48d3
verdict: lgtm
reviewed_at: 2026-12-28T07:45:52Z
skill: vllm-rocm-pr-review
---

# PR #77694: [ROCm][Perf] HY4.1 Flash: select the IndexPool groups in one Triton kernel

> **Author**: @ZhengGong-amd | **State**: OPEN | **Date**: 2026-12-25
> **Branch**: `hyperloom/4c22da755988-flash-rocm-select-groups` → `main` | **Labels**: rocm
> **Changes**: +217 -1 lines across 4 files | **ROCm 相关性**: 完全相关（只改 `vllm/models/hy_v4_flash/amd/`，新 kernel 只在 gfx950 启用）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
> 静态 review，未运行任何 PR 代码。PR head `72b0fd3279`，merge base `59e27f24ef`；与当前 main（`c1697d115a`）无冲突，与 #77695 在 `compressed_indexer.py` 上可以自动合并。

---

## 1. 总结 (Summary)

HY4.1 Flash 的 12 个 sparse 层，每次 forward 都要在 IndexPool 打分结果中为每一行选出得分最高的 511 个 group。ROCm 上原来的 `select_groups` 是一串 torch 算子（`masked_fill`、`topk`、`where`、`sort`、`pad`），decode 时每次调用 112 µs。本 PR 新增 `select_groups_triton`：每个程序处理一行中最多 8192 个分数，用对分数位模式逐位二分的方式找到第 `budget` 大的阈值，然后按列序写出入选的列；行宽超过一个 block 时多跑一到两轮。gfx950 上 `FlashCompressedIndexer` 改用该 kernel，其他 GPU 保持原实现。

## 2. 背景与动机 (Background & Motivation)

- 在 `--max-model-len 24576` 下每行有 6144 个 group，12 层合计每步约 1.3 ms；NVIDIA 路径（#68770）已经用单个 op 完成这一步。
- 作者对比过 AITER 的 `indexer_top_k_decode(stable=True)`：更快（15.6 vs 24.1 µs），但 vLLM 只接受 k=512/1024/2048（这里需要 511），而且可能选中 `-inf` 列，所以没有采用。
- 作者给出的收益（TP2，MI355X）：TPOT 降低 2.7–5.5%；单独的选择步骤在 6144 列时 112.3 → 24.3 µs，prefill（8192 行）1080 → 259 µs。精度 GPQA/GSM8K 无显著变化。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/models/hy_v4_flash/amd/indexpool_ops.py` | 新增 `_select_groups_kernel`（Triton）和 host 侧 `select_groups_triton`，签名与返回值同 `select_groups` |
| `vllm/models/hy_v4_flash/amd/compressed_indexer.py` | `__init__` 中按 `on_gfx950()` 选择 `self.select_groups`；`forward` 调用 `self.select_groups` |
| `tests/kernels/test_hy_v4_flash_kernels.py` | 新增与逐行参考实现的对比（宽度 200–262144、5 种分数分布、边界）、空输入、CUDA graph replay 三组测试 |
| `tests/models/hy_v4_flash/test_rocm_modules.py` | 新增断言：gfx950 上 indexer 选用 Triton 版本 |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[logits 行, width 列<br/>FP32] --> B{width > BLOCK=8192?}
    B -->|否| C[一轮: 每行一个程序]
    B -->|是| D[第一轮: 每 8192 列一个程序<br/>各选 budget 个, 输出列号+分数]
    D --> E[第二轮: 在 blocks*budget 个候选上再选]
    E -->|仍超过 BLOCK| F[第三轮]
    E --> G[输出 rows x budget<br/>列号升序, 不足补 -1]
    F --> G
    C --> G
    subgraph 单个程序
        H[分数转为可比较的 uint32 key<br/>-inf 映射为 0x007FFFFF] --> I{有效分数数 > budget?}
        I -->|是| J[32 步逐位二分<br/>找第 budget 大的 key]
        I -->|否| K[全部有效分数入选]
        J --> L[大于阈值的全选<br/>等于阈值的按列号从小到大补齐]
        L --> M[cumsum 求槽位, 按列序写出]
        K --> M
    end
```

### 3.3 关键实现细节

- **key 映射**：负数取反、非负数置最高位，得到与 `torch.topk` 一致的无符号顺序；NaN 映射到最大值，`-inf` 映射为 `0x007FFFFF`，只有严格大于它的才算有效，所以不会选中 `-inf`。
- **阈值二分**：从第 31 位到第 0 位逐位尝试，保留“`key >= candidate` 的个数 ≥ budget”的最大阈值；`above` 记录最后一次失败时的计数，正好等于严格大于阈值的个数，于是 `ties_kept = budget - above`。
- **多轮正确性**：第一轮每个 block 按“分数降序、列号升序”保留前 budget 个；全局前 budget 个在任一 block 中的部分必然是该 block 顺序的前缀，所以不会被提前丢掉。各 block 输出按列序拼接，第二轮的“位置序”即列序，平局规则保持一致。
- **边界**：`upper` 超过宽度时截断到宽度，`upper ≤ 0` 时整行输出 -1；宽度为 0、行数为 0 都有处理。`row` 转为 int64，避免大偏移溢出。`width` 用 `do_not_specialize`，eager 下不同上下文长度不会反复编译。
- **与原实现的差别**：阈值处有并列时，新 kernel 固定保留列号最小的；原 `select_groups` 交给 `torch.topk`，作者观察到在 ROCm 上同一输入多次调用结果会不同。105 个用例中 91 个与原实现逐位一致，其余 14 个是并列分数选了不同的列。

## 4. 涉及的技术原理 (Technical Principles)

- **IndexPool 稀疏注意力**：HY4 Flash 的 sparse 层先把历史 KV 按 `compress_ratio` 压缩成 group 并打分，再为每个 query 选出得分最高的若干 group 展开成具体的 token 索引，交给稀疏 MLA。选择步骤在每层每步都要执行，对 decode 延迟敏感。
- **基于位模式的 radix select**：IEEE-754 浮点数经过符号相关的位变换后，其无符号整数顺序与数值顺序一致，因此可以逐位二分求第 k 大的值，只需要 32 次全 block 的计数归约，不需要排序。
- **平局与确定性**：top-k 在阈值处的并列需要一个规则；固定按列号选使结果可复现，也让所有 TP rank 得到相同的选择。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有 reviewer 评论或 review。
- 描述中的数据有命令可追溯；作者明确说明未测试 `--max-model-len` 大于 24576 的服务场景和 TP≠2；1024/1024/8 的中位 TTFT 从 483.7 ms 升到 564.1 ms，但均值在两组的区间重叠内。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性 | Low | 逐位二分与多轮合并的推导成立；测试覆盖并列、`-inf`、越界分数、1–3 轮、空输入和 CUDA graph |
| 性能 | Low | 一个程序处理 8192 个元素、32 次归约，单步 24 µs；更大宽度时为多次 launch |
| 兼容性 | Low | 只在 gfx950 启用；平局选择规则改变，但原实现本身不确定 |
| 测试覆盖 | Low | kernel 测试在 MI355 的 Miscellaneous Kernels 步骤中执行；本 head 尚未跑过 Buildkite |
| 可维护性 | Low | 与 #77695 都在 `__init__` 里加了一次 `from vllm.platforms.rocm import on_gfx950`，见 §7 |

---

## 7. Review 意见 (Findings)

| 意见类型 | 数量 |
|---------|------|
| 【可维护性】 | 1 |
| 【测试】 | 1 |

**📝【可维护性】与 #77695 重复的函数内 `on_gfx950` 导入** `[已验证]`
- **问题**：`compressed_indexer.py:38-41` 在 `__init__` 中局部导入 `on_gfx950` 并据此选择实现。同一作者的 #77695 在同一个 `__init__` 中（`:50-54`）也加了同样的局部导入来设置 `self.fused`。两个 PR 能自动合并，但合并后同一函数里会有两处相同的导入和两处独立的 gfx950 门控。
- **影响**：功能上没有问题，只是重复代码；以后扩展到其他架构时需要改两处。
- **行动**：可选。建议后合入的 PR 把导入移到文件顶部（这是 AMD 专属模块），并把两个门控放在一起。

**📝【测试】本 head 尚未跑过 Buildkite** `[已验证]`
- **问题**：只跑了 pre-commit、DCO 等轻量检查。新 kernel 测试在 `kernels.yaml` 的 `:amd: (MI355) Miscellaneous Kernels` 中执行，indexer 测试在 MI355 的 Basic Models 中执行。
- **行动**：建议 maintainer 合入前 `/ci run`。

## 8. 结论 (Verdict)

✅ **LGTM**：kernel 的阈值二分、平局处理和多轮合并逻辑都正确，测试覆盖全面，结果比原实现更确定；收益有可追溯的数据。只需合入前跑一次 MI355 CI。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/models/hy_v4_flash/amd/compressed_indexer.py:38-41` — 📝 nit

```text
#77695 adds the same function-local `from vllm.platforms.rocm import on_gfx950` to this __init__ for self.fused. The two PRs merge cleanly, but the result has two identical imports and two separate gfx950 gates in one function. Whichever lands second could move the import to the top of this AMD-only module and keep the gates together.
```

**C2** `tests/kernels/test_hy_v4_flash_kernels.py:922-947` — 📝 nit

```text
No Buildkite job has run on this head yet. Could a maintainer trigger /ci run so the new kernel tests run in the MI355 Miscellaneous Kernels step before merge?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
LGTM. The bit-pattern radix select is correct: the threshold and tie count are exact, -inf is never selected, and the multi-pass merge keeps the global top groups with ties broken by lowest column, which also makes the result reproducible where torch.topk was not. The tests cover ties, out-of-bound scores, one to three passes, empty inputs and graph replay. Optional: share the gfx950 gate and import with #77695. Please run the MI355 CI before merge.
```
