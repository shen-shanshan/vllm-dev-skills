---
pr: 73566
repo: vllm-project/vllm
head_sha: 0ff7b566812392f20d8f339e7210d04802a4c699
verdict: needs-work
reviewed_at: 2026-12-15T11:23:54Z
skill: vllm-rocm-pr-review
---

# PR #73566: [Bugfix][ROCm][MoRIIO] WRITE: select sliding-window prompt spans with speculative decoding

> **Author**: @ChangLi811 | **State**: OPEN | **Date**: 2026-12-11
> **Branch**: `moriio-write-spec-swa` → `main` | **Labels**: bug, rocm, kv-connector
> **Changes**: +495 -30 lines across 3 files | **ROCm 相关性**: 完全相关（MoRIIO 是 AMD 的 KV 传输 connector）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
> Review 基于 head `0ff7b566`（merge-base `700f104e33`），静态审查，未运行 PR 代码。

---

## 1. 总结 (Summary)

MoRIIO WRITE 模式下，sliding-window 模型（如 DeepSeek-V4.1-Flash）一开投机解码（DSpark）就在初始化时直接 `NotImplementedError`。原因是 WRITE 路径的 prompt-block clamp（`_clamp_to_prompt_blocks`）只裁剪 full-attention group，sliding-window group 原样传输：一端多出的 lookahead 块和 prefill 端已退休的 SWA 块会让 P/D 两端按位置前对齐的块列表错位。

本 PR 在非 Mamba 路径上引入 `_prompt_block_span(group, num_prompt_tokens)`：每个 transfer group 都裁成 `[start, end)`。`end = cdiv(N, block_size)` 丢掉 lookahead 块；SWA group 的 `start = max(0, N - sliding_window_reach) // block_size`，即 decode 端分配后保留的第一个块。区间只依赖 prompt 长度和 group，两端算出的结果一致。另外新增 `write_swa_backoff`（默认开启）：decode 少加载最后一个 prompt token，自己重算它，避免这个 token 的窗口读到 null block。投机解码的 fail-closed 守卫收窄为只拒绝 Mamba hybrid。

## 2. 背景与动机 (Background & Motivation)

- DSv4.1-Flash 的 KV cache 包含 compressed-KV 的 full-attention group（block 128）、SWA MLA group（`DeepseekV4SWACache`，block 32，window 128）和 compressor ring（circular buffer）。在 HMA 下，SWA group 由 `SlidingWindowManager` 管理，窗口外的块会被退休成 null block。
- WRITE 模式由 decode 端分配块后把块列表 notify 给 prefill，prefill 再 RDMA write 进去；两端列表**前对齐配对**。只要任一端多了块（producer 的投机 lookahead）或少了块（退休的 SWA 块被 null 填充），KV 就会写错位置。所以之前的实现在 sliding-window + 投机解码时直接 fail closed。
- 相关 PR：#68621 在 Mamba hybrid 上做了同类 guard 和 clamp；#65550 / #65584 是 NIXL / Mooncake 的“最后一个 prompt token 的窗口”修复；#69253 是 READ 模式的 SWA handoff。本 PR 把 WRITE + SWA + spec 这一格补上，目标是 DSv4.1-Flash + DSpark 的 1P1D。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_connector.py` (+130/−21) | `MoRIIOConnectorScheduler`：DCP 感知的 `_group_block_sizes`、新增 `_group_window_reach`、`_write_load_backoff`；放宽 spec guard；`get_num_new_matched_tokens` 的 WRITE backoff；`_clamp_to_prompt_blocks` 改为按区间裁剪所有 group；新增 `_write_prompt_tokens`、`_prompt_block_span` |
| `tests/v1/kv_connector/unit/moriio/test_moriio_write_spec_swa.py` (+356，新文件) | 658 个参数化用例：初始化放行、Mamba 仍拒绝、backoff 开/关的加载 token 数、P/D 块列表按绝对位置配对（长度 × lookahead × chunked × backoff × extra retained）、DCP 分片 group |
| `tests/v1/kv_connector/unit/moriio/test_moriio_connector.py` (+9/−9) | `test_spec_decode_rejected_with_sliding_window_groups` 改名为 `..._allowed_..._without_mamba`，断言从“抛异常”改为“能构造” |

### 3.2 架构 / 流程图

WRITE 模式下 P/D 两端如何得到同一个块区间：

```mermaid
sequenceDiagram
    participant D as Decode scheduler (consumer)
    participant P as Prefill scheduler (producer)
    participant W as Prefill worker (RDMA write)

    Note over D: get_num_new_matched_tokens<br/>backoff 开：加载 N-1-hit 个 token
    D->>D: allocate_slots（SWA 退休 < N-1-reach 的块为 null）
    D->>D: _clamp_to_prompt_blocks<br/>每个 group 取 [start, end)
    D->>P: notify(block_notify_list)
    Note over P: chunked prefill 累积块列表<br/>（可能含 lookahead 块）
    P->>P: 最后一个 chunk: _get_write_blocks<br/>→ _clamp_to_prompt_blocks 同样取 [start, end)
    P->>W: write task（local=P 区间, remote=D 区间）
    W->>D: 前对齐逐块 RDMA write
    Note over D: 重算第 N-1 个 token，<br/>窗口 [N-128, N-1] 全部在已加载块内
```

`_prompt_block_span` 的决策：

```mermaid
flowchart TD
    A["_clamp_to_prompt_blocks(req, block_ids)"] --> B{"_has_mamba?"}
    B -- 是 --> M["原 Mamba hybrid clamp（不变）"]
    B -- 否 --> C{"payload 按 kv_cache_groups 排列?"}
    C -- 是 --> C2["select_transfer_block_ids 映射到 transfer-group 顺序"]
    C -- 否 --> D
    C2 --> D["num = _write_prompt_tokens = max(N - backoff, 1)"]
    D --> E["逐 group: end = cdiv(num, block_size_dcp)"]
    E --> F{"reach > 0 且 HMA?"}
    F -- 否 --> G["[0, end)"]
    F -- 是 --> H["start = max(0, num - reach) // block_size<br/>[min(start,end), end)"]
```

### 3.3 关键实现细节

- **区间公式**（`moriio_connector.py:1621-1630`）：`end = cdiv(num, bs)`；SWA group 的 `start = max(0, num - reach) // bs`。`reach = sliding_window - 1 + extra_retained_tokens`，与 `SlidingWindowManager.get_num_skipped_tokens` 的退休公式一致。producer 在最后一个 chunk 之前最多算了 N-1 个 token，退休的块不会超过 `start`，所以区间内不会读到 producer 已释放、可能被别的请求复用的块 id。
- **`_write_load_backoff`**（`:810-821`）：条件是 WRITE、非 Mamba、HMA、存在 SWA group，且 `kv_connector_extra_config["write_swa_backoff"]` 不为 `0/false/no/off`。consumer 端 `num_external_tokens -= 1`（`:1022-1025`），两端都用 `N-1` 计算区间。原因是：异步加载完全部 N 个 token 后，scheduler 会回退一位重算最后一个 token，而这个 token 的窗口 `[N-sw, N-1]` 比保留区间 `[N-reach, ...]` 多出一个位置，落在 null block 上。
- **DCP**：`_group_block_sizes` 改用 `resolve_dcp_kv_block_size(g, dcp_size)`，DCP 分片 group 的一个块覆盖 `dcp_size × block_size` 个 token。
- **payload 顺序修正**：非 Mamba clamp 现在先把按 `kv_cache_groups` 排列的 payload 映射成 transfer-group 顺序，再按 `blocks_per_sw` 和 `_group_block_sizes` 的下标处理。之前下标空间可能不一致。
- **spec guard**：SWA + spec 只对 Mamba hybrid 抛异常；producer 没设 `prefill_context_kv_only` 时只打 warning。
- **测试替身兼容**：`_write_load_backoff` 加了类属性默认值 0，`_group_window_reach` 通过 `getattr(..., None)` 读取，让不走 `__init__` 构造的 scheduler 保持旧行为。

## 4. 涉及的技术原理 (Technical Principles)

- **Sliding-window KV 退休**：HMA 下，`SlidingWindowManager` 在 `allocate_slots` / `remove_skipped_blocks` 中把 `num_computed - reach` 之前的整块替换成 null block，块表仍按绝对位置索引。所以两端的块表前端都可能是 null，而且 null 的个数取决于各自的 `num_computed`。
- **WRITE 模式配对**：consumer 分配后 notify 块列表，producer worker 把本地列表和远端列表前对齐逐块 RDMA write（`moriio_engine.py:647-652`）。本地列表比远端长时，`moriio_layout.py:453` 会抛 `ValueError`；本地列表较短时只写前缀。所以两端区间的**起点**必须一致，否则就是错位写入。
- **异步加载后重算最后一个 token**：scheduler 发现异步加载覆盖了全部 prompt 时，会回退一个 token 重算以拿到 logits。NIXL/Mooncake（#65550/#65584）和本 connector 的 Mamba 路径都通过少加载一个 token 来对齐这一行为；本 PR 把它推广到非 Mamba 的 SWA WRITE。
- **投机解码的 lookahead 块**：producer 若没设 `prefill_context_kv_only`，会为 drafter 预留 lookahead slot，列表尾部多出块；异步加载的 consumer 不预留。`end` 截断就是为了消除这一差异。

## 5. 评论区讨论亮点 (Discussion Highlights)

目前没有人工 review。仅有 github-actions 欢迎语和 Claude bot 的 “fork PR，自动 review 已禁用”。已请求 ApostaC、orozery、ivanium、wzhao18、NickLucche、xuechendi review。

PR 描述的验证做得比较扎实：
- 无投机时 A/B 预注册等价检验：GSM8K 1319 题 × 6 次冷启动交错运行，B−A = +0.32 pt，90% CI [−0.16, +0.78]，落在 ±1 pt 内。作者也主动撤回了早先 200 题单次结果的结论。
- 有投机（DSpark，5 tokens）时：GSM8K 0.909；8k/32k/64k needle 3/3；128k±1 边界 18/18；接受长度相比单机 −0.9%/−1.0%；P/D 日志无 `TransferError`。
- 这些数字来自作者本地 1P1D（8×MI355X）；本 review 未复现，视为 `[unverified]`。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 两端 `write_swa_backoff` 不一致导致错位写入 | Medium | 见 §7 ⚠️ |
| 区间公式与 `SlidingWindowManager` 退休规则耦合 | Medium | 依赖 `reach` 和退休时机；测试用手工模型的块表，manager 一变就可能静默失配，见 §7 📝 |
| 非投机的 SWA WRITE 行为也变了 | Low | backoff 默认对所有 SWA WRITE 生效（多重算 1 个 token）；已有 GSM8K 等价检验 |
| producer 未设 `prefill_context_kv_only` | Low | 只打 warning；`end` 截断保证正确性，代价是 prefill 端浪费 lookahead slot 并跑 draft |
| 生产代码为测试替身留分支 | Low | `getattr` fallback 让“无窗口信息”的路径静默退回旧行为，见 §7 📝 |
| CI 覆盖 | Low | Buildkite / AMD CI 均未运行，单测只在作者本地跑过 |

---

## 7. Review 意见 (Findings)

| 意见类型 | 🔴 | ⚠️ | 📝 |
|---|---|---|---|
| 设计 / 正确性 | 0 | 1 | 0 |
| 测试 | 0 | 0 | 2 |
| 可维护性 | 0 | 0 | 1 |
| 兼容性 / 文档 | 0 | 0 | 1 |
| **合计** | **0** | **1** | **4** |

**⚠️【设计】`write_swa_backoff` 由两端各自读取，配置不一致时会错位写入或传输失败** `[已验证]`
- **问题**：`moriio_connector.py:810-821` 中，`_write_load_backoff` 由 P、D 各自从本地 `kv_connector_extra_config` 读取，没有经过握手交换或校验，而 `_write_prompt_tokens`（`:1586-1590`）用它决定两端区间的 `num`。代码注释要求 “on both peers alike”，但没有任何机制保证这一点。两端不一致时，区间起点在 `(N - reach) % block_size == 0` 时相差一块，终点在 `N % block_size == 1` 时相差一块。以 DSv4.1-Flash 为例（SWA block 32，window 128，reach 127），N = 159：
  - P 设 `"write_swa_backoff": false`、D 保持默认：P 的 SWA 区间是 `[1, 5)`（4 块），D 是 `[0, 5)`（5 块）。本地列表更短，worker 前对齐写入，P 的第 1 块写进 D 的第 0 块，**整组 SWA KV 静默错位 32 个 token**。
  - 反过来（P 默认、D 关闭）：P 有 5 块、D 有 4 块，`moriio_layout.py:453` 抛 `ValueError`，请求传输失败。
- 另外，`false` 模式本身就是作者论证过的错误行为：重算的 token N-1 有一个窗口位置会读到 null block。只是端到端 GSM8K 区分不出来。
- **影响**：只要一端改了这个开关（例如只在 decode 节点的启动脚本里加），就会出现无报错的精度损失或间歇性传输失败，排查困难。
- **行动**：建议作者去掉这个开关，始终开启 backoff；如果需要保留，就把它放进 MoRIIO 握手元数据（与 block size / dcp_size 的校验放在一起），不一致时 fail closed。同时用统一的 bool 解析代替 `str(...).lower() not in (...)`，避免 `"Flase"` 这类拼写错误被静默当成开启。

**📝【测试】配对测试的块表是手工建模的，没有走真实的 `SlidingWindowManager`** `[已验证]`
- **问题**：`test_moriio_write_spec_swa.py` 中，`_swa_skipped_blocks`、`_prefill_tables`、`_decode_tables` 按 `max(0, c - reach) // SWA_BLOCK` 自己构造 P/D 的块表，再验证 clamp 后按位置配对。它验证的是“clamp 公式与测试里复刻的退休公式一致”，并没有验证与 KV cache manager 的实际退休时机一致（例如异步加载的首次分配用哪个 `num_computed`、`bounded_replay` 是否影响退休、chunked prefill 中途退休多少）。
- **影响**：如果 `SlidingWindowManager` 的退休规则以后有变化，这 658 个用例仍会通过，但线上会错位。
- **行动**：建议作者至少补一个用例，用真实的 `KVCacheManager` 跑一遍异步加载 consumer 和 chunked producer 的 `allocate_slots`，拿到实际块表后再喂给 `_clamp_to_prompt_blocks`。

**📝【测试】缺少“两端 backoff 不一致”和“边界长度下区间相等”的负向测试** `[已验证]`
- **问题**：现有测试中，P 和 D 的 backoff 总是取同一个参数值，没有断言“配置不一致时会被拒绝”。如果采纳上一条 ⚠️ 的握手校验，应同时补上对应测试。
- **行动**：建议作者在修复 ⚠️ 时补一个 mismatch 用例（期望 fail closed）。

**📝【可维护性】生产代码为不走 `__init__` 的测试替身保留了 fallback** `[已验证]`
- **问题**：`moriio_connector.py:658-660` 的类属性 `_write_load_backoff = 0`、`:1571-1578` 的 `has_windows = getattr(...)` 分支、`:1623-1626` 的 `getattr(self, "_group_window_reach", None)`，都只为通过 `__new__` 构造的单测 scheduler 服务。这些分支在生产中不可达，但如果哪天 `__init__` 的某个提前返回路径漏设了 `_group_window_reach`，SWA group 就会静默退回“不裁剪”的旧行为，而这正是本 PR 要修的 bug。
- **行动**：建议作者让测试替身补齐这两个属性（或用一个 fixture helper），删掉生产代码里的 `getattr` 分支。

**📝【兼容性/文档】backoff 默认对所有 SWA WRITE 生效，不止投机解码；producer 只给 warning** `[已验证]`
- **问题**：`_write_load_backoff` 的条件不含 `speculative_config`，所以无投机的 DSv4.1 WRITE 部署也会改为 decode 重算最后一个 token。这是正确性修复，作者也给出了等价检验，但标题和 Purpose 都只写了投机解码场景。另外，producer 不设 `prefill_context_kv_only` 时只在启动时打一条 warning，prefill 端仍会预留 lookahead slot 并跑 draft，属于资源浪费。
- **行动**：建议作者在 PR 描述或 MoRIIO 文档中写明“非投机 SWA WRITE 也会 backoff”，并在 MoRIIO 部署文档中把 `prefill_context_kv_only` 列为 DSv4.1 + spec 的推荐配置。

> CI：目前只有 DCO、Mergify、docs（跳过）通过；Buildkite 和 AMD CI 都没跑，PR 中的 moriio 单测结果（2071 passed）只是作者本地数据。建议维护者 `/amd-ci run`。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**：区间公式与 `SlidingWindowManager` 的退休规则一致，backoff 的理由成立，端到端验证也很扎实。但 `write_swa_backoff` 是一个两端必须一致、却没有任何校验的开关，配错就会造成 SWA KV 静默错位。建议去掉它，或放进握手元数据校验后再合入。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_connector.py:810-821` — ⚠️ comment

```text
`write_swa_backoff` is read independently on each peer, but both peers must agree on it: `_write_prompt_tokens` sets the span both sides cut. With DSv4.1-Flash (SWA block 32, reach 127) and N = 159, a producer with the flag off sends SWA blocks [1, 5) while a default decoder expects [0, 5). The worker pairs the lists front-aligned, so the producer's block 1 lands in the decoder's block 0 and the SWA KV is shifted by 32 tokens without any error. The opposite mismatch fails the transfer with a ValueError in the layout check. Since the "off" mode is also the one that reads a null block for the recomputed token, could you drop the knob? If you need to keep it, could you exchange it in the MoRIIO handshake metadata and fail closed on a mismatch, like the block-size check?
```

**C2** `tests/v1/kv_connector/unit/moriio/test_moriio_write_spec_swa.py:172-205` — ⚠️ comment

```text
These tables model the sliding-window retirement with a local copy of the formula (`max(0, c - reach) // SWA_BLOCK`), so the pairing tests check the clamp against that copy, not against `SlidingWindowManager` itself. If the manager's retirement point changes (first allocation of an async load, bounded replay, mid-chunk retirement), all 658 cases would still pass while the real lists misalign. Could you add at least one case that builds the producer and consumer tables with a real `KVCacheManager` (async-load consumer, chunked producer) and feeds them to `_clamp_to_prompt_blocks`?
```

**C3** `vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_connector.py:1571-1578` — ⚠️ comment

```text
The `getattr(self, "_group_window_reach", None)` fallbacks here and in `_prompt_block_span`, plus the class-level `_write_load_backoff = 0`, exist only for unit-test schedulers built without `__init__`. In production, a missing attribute would silently fall back to not clipping sliding-window groups, which is the bug this PR fixes. Consider setting these attributes in the test helpers and removing the fallbacks from the connector.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks, the prompt-span derivation matches SlidingWindowManager's retirement rule, the last-token backoff is well argued, and the pre-registered GSM8K equivalence check plus the DSpark boundary runs are convincing. One thing to fix before merge: write_swa_backoff must match on both peers but is never checked, and a mismatch either shifts the sliding-window KV silently or fails the transfer. Please drop the knob or validate it in the handshake. Optionally, please add a pairing test driven by a real KVCacheManager and remove the test-only getattr fallbacks from the connector.
```
