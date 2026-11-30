---
pr: 69090
repo: vllm-project/vllm
head_sha: f2dba8f01b26b1cfa05fab9e97d45b1660d3fe43
verdict: needs-work
reviewed_at: 2026-11-30T06:12:23Z
skill: vllm-rocm-pr-review
---

# PR #69090: [ROCm][Perf][DSv4] gfx942 sparse MLA decode: one workgroup per 32 heads

> **Author**: @ZhengGong-amd | **State**: OPEN | **Date**: 2026-11-21
> **Branch**: `perf/rocm-gfx942-packed-sparse-mla-decode` → `main` | **Labels**: rocm, deepseek
> **Changes**: +16 -7 lines across 2 files | **ROCm 相关性**: 完全相关（gfx942 专属 DSv4 稀疏 MLA decode 派发）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

在 gfx942（MI300X/MI325X）上，DeepSeek-V4/V4.1 稀疏 MLA decode 的 split-K partial kernel 原本每个 workgroup 只处理 16 个 head，单 rank 有 32/64/128 个 head 时，每个 KV tile 会被重复加载并反量化 2/4/8 次。本 PR 在 `num_heads % 32 == 0` 时把 gfx942 改为启动原本只在 gfx950 上使用的 `_sparse_attn_decode_gfx950_partial_kernel`（`BLOCK_H=32`、`BLOCK_K=16`、8 warps），使每个 tile 每 32 个 head 只加载一次；其他 head 数与架构保持原路径不变。测试侧把 split-K decode kernel 测试扩展到 3/32/64 head，并加长 extra 段以覆盖 paired-tile 循环。

## 2. 背景与动机 (Background & Motivation)

- DSv4/V4.1 decode 中，稀疏 MLA 每 token 需要访问 128 个 SWA 索引 + 最多 512 个压缩 KV 索引（compress-ratio-4 层），KV 以 `fp8_ds_mla` 格式存储（448 维 FP8 nope + E8M0 scale + 64 维 bf16 rope），每个 tile 的读取 + 反量化是主要成本。按 16 head 一个 workgroup 切分，意味着 64-head rank 上同一 tile 被 4 个 workgroup 各读一遍。
- gfx950 上已有一个按 `BLOCK_H` 参数化、把 nope 拆成 128 宽 chunk 精确加载的 partial kernel，本 PR 直接复用它，不新增 kernel、不新增 flag。
- PR 描述给出的收益（作者自测，MI325X ×4，DeepSeek-V4.1-Flash FP4，TP2，均为 PR 正文数字，未附原始日志）：`vllm bench serve` 总吞吐 c1 +4.2% → c32/c64 +13.1%；AgentX trace c32 +8.3%；独立 decode launch 在 97+ 行时约 2.0–2.3×。TP4（16 head/rank）走旧路径，−0.05%/−0.59% 在噪声内。GSM8K / GPQA Diamond 无显著差异（Welch p=0.68）。
- 相关 PR：#64857、#61968、#61967 改的是 16-head 路径，本 PR 与之正交。
- 作者在描述中写明了**未测**范围：V4-Flash、V4-Pro、MI300X、TP1。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` (+9 −2) | `_rocm_sparse_attn_decode_ragged_triton`：新增 `gfx942_packed = _ON_GFX942 and num_heads % 32 == 0` 门控；命中时改 `block_h=32`、`block_k=16`、重算 `heads_blocks`；kernel 选择条件改为 `_ON_GFX950 or gfx942_packed`；`num_warps` 在 gfx942 packed 路径为 8 |
| `tests/kernels/attention/test_rocm_triton_attn_dsv4.py` (+7 −5) | `test_sparse_attn_decode_split_k_kernel` 新增 `num_heads ∈ {3, 32, 64}` 参数化；extra 段第一行改为 70 个条目（`(i // 10) % 7`）以进入 paired-tile 循环；`attn_sink` 改为按 head 数生成的 `linspace` |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    nA[_rocm_sparse_attn_decode_ragged_triton] --> nB{_ON_GFX942 或 _ON_GFX950?}
    nB -- 否 --> nF[fallback: _sparse_attn_decode_ragged_kernel<br/>BLOCK_H=16]
    nB -- 是 --> nC{gfx942 且 num_heads % 32 == 0?<br/>新增 gfx942_packed}
    nC -- 是 --> nC1[block_h=32, block_k=16<br/>heads_blocks=num_heads/32]
    nC -- 否 --> nC2[block_h=16, block_k=32<br/>heads_blocks=cdiv num_heads,16]
    nC1 --> nD{选 split 数}
    nC2 --> nD
    nD -- gfx950 --> nD1[_decode_gfx950_num_splits]
    nD -- gfx942 --> nD2[_decode_num_splits<br/>heads_blocks 减半 → split 选择随之变化]
    nD1 --> nE{_ON_GFX950 或 gfx942_packed?}
    nD2 --> nE
    nE -- 是 --> nG[_sparse_attn_decode_gfx950_partial_kernel<br/>gfx950: 4 warps / gfx942 packed: 8 warps]
    nE -- 否 --> nH[_sparse_attn_decode_partial_kernel<br/>gfx942 旧路径: 16 head, 4 warps]
    nG --> nR[_sparse_attn_decode_reduce_kernel<br/>每 head 一个 program, 未改动]
    nH --> nR
```

### 3.3 关键实现细节

- **门控**：仅 `_ON_GFX942`（`"gfx942" in _GCN_ARCH`，覆盖 MI300X/MI325X/MI300A/MI308X 等所有 gfx942 SKU）且 head 数是 32 的倍数。V4/V4.1-Flash（64 head）在 TP1/TP2、V4-Pro（128 head）在 TP1/TP2/TP4 命中；V4.1-Flash TP4（16 head）不命中。
- **kernel 复用**：`_sparse_attn_decode_gfx950_partial_kernel` 内部 `num_heads % BLOCK_H == 0` 时 head mask 全真；`ADAPTIVE_SPLITS` 与 `TRUST_EXTRA_CACHE_NAN_FREE` 在 gfx942 上恒为 False（前者由 `_ON_GFX950 and ...` 门控，后者由入口 assert 保证），因此 gfx942 走的是该 kernel 的"非自适应 + 全量 NaN 清洗"子集。
- **FP8 解码**：SWA main cache 在 gfx942 上是 FNUZ（`IS_FNUZ_MAIN=is_fnuz`），compressed extra cache 是 OCP（`IS_FNUZ_EXTRA=False`），新 kernel 的 `_load_fp8_ds_mla_gfx950_*` 分别走 `float8e4b8` / `float8e4nv` bitcast，与旧 kernel 的双 dtype 处理一致。作者的"把 FNUZ SWA 当 OCP 读"负对照在 32/64 head 上 20/20 失败，说明测试对这一点敏感。
- **split 选择**：gfx942 仍用 `_decode_num_splits`，但传入的 `heads_blocks` 减半、`block_k` 从 32 变 16，split 数会随之变化；该启发式的常量注释仍写 "Tuned on gfx950"。
- **warps**：packed 路径固定 8 warps。PR 描述称无压缩 cache 且 ≥193 行时 4 warps 快 20–30%，有压缩 cache 时两者相差 3% 内，作者选择统一 8。
- **head 拆分变量**：`block_h`/`heads_blocks` 先在上方按 16 计算，再在新分支中被覆盖重算。
- PR head 上这两个文件与 upstream/main（94e09ea83c）的差异仅为本 PR 改动，无 rebase 漂移。

## 4. 涉及的技术原理 (Technical Principles)

- **Split-K flash decode**：decode 阶段每 query 只有 1 个 token，workgroup 数 = `num_queries × heads_blocks` 常常填不满 CU。把 KV 序列切成 `num_splits` 段并行计算 partial（`m`/`l`/`acc`），再由 reduce kernel 做 log-sum-exp 合并（含 attention sink）。split 数由一个"波数 × (1/s + μ)"的代价模型选取，`heads_blocks` 直接影响该模型。
- **Head packing 与 KV 复用**：MLA 的 K/V 共享同一 latent（所有 head 读同一份 KV 行），因此一个 workgroup 覆盖的 head 越多，单次加载的 KV tile 被复用的次数越多。`BLOCK_H` 从 16 增到 32 使 HBM 读取与反量化减半，代价是每个 workgroup 寄存器/LDS 占用增大，于是 `BLOCK_K` 从 32 降到 16、warps 从 4 增到 8 以平衡。
- **fp8_ds_mla 缓存格式**：每 token 576 字节 = 448 字节 FP8 nope + 64 维 bf16 rope（128 字节），每 64 维一个 E8M0 scale 存在 block 尾部。gfx942 默认 FP8 是 e4m3fnuz（max 240），OCP e4m3 max 448；同一 kernel 需要按 cache 来源分别选择 FNUZ/OCP 解码。
- **LDS 预算差异**：gfx942 每 CU 64 KB LDS，gfx950 每 CU 160 KB。一个最初在 gfx950 上调优的 Triton kernel 在 gfx942 上复用时，tile 配置需要单独满足更小的 LDS 上限，这也是本 PR 在 gfx942 上选择 `BLOCK_K=16` 的背景之一。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@okorzh-amd**：指出原测试 extra 段只有 6/3 个条目，gfx942 新路径的 paired-tile 循环（每 split 需 ≥2×BLOCK_K=32 条目）在 CI 中从未运行，而这正是生产中 compress-ratio-4 层（512 top-k）走的循环；建议加一条 70 条目的长行。
- **@ZhengGong-amd（作者）**：确认"破坏 paired loop 后旧测试仍通过"；改用 `(i // 10) % 7` 而非 `i % 7`——均匀重复时丢一个 tile 只让输出移动 0.018（低于 2e-2 容差），连续同 slot 的 run 能让偏差达到 0.09，从而真正能抓到 bug。已在 `7cfa3112e7` 落实。
- **@simondanielsson（maintainer）**：(1) 建议把 `block_h`/`block_k`/`heads_blocks` 的赋值收敛为一个 if/else，避免先算后覆盖的不一致；(2) 追问"在 gfx942 上跑这个 kernel 是否安全、什么情况下不安全"，并建议把 kernel 名中的 `gfx950` 去掉。两条评论均在最新 commit 之后提出，**作者尚未回复**。
- claude[bot] 因 fork PR 未执行自动 review；CodeRabbit/Devin 跳过。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| AMD 硬件 CI 未运行 | Medium | 见 §7 ⚠️【测试】；gfx942 新路径目前只有作者本地结果 |
| 共享 kernel 的跨架构耦合 | Medium | 见 §7 ⚠️【可维护性】；gfx950 侧未来调优会直接改变 gfx942 行为 |
| 激活范围宽于实测范围 | Medium | 见 §7 ⚠️【性能】；V4-Pro 128 head、MI300X、其他 gfx942 SKU 未测 |
| 数值正确性 | Low | 复用已在 gfx950 生产使用的 kernel，FNUZ/OCP 分别处理，负对照证明测试敏感；输出差异 ≤2.4e-4 |
| CUDA graph / torch.compile | Low | 改动全在 host 侧 launch 参数，按 `num_heads` 静态决定，无新 tensor 分配或数据相关分支 |
| SWA-only 层 warps 选择次优 | Low | 见 §7 📝【性能】 |
| 性能数字溯源 | Low | 给出了 commit、构建、配置与 min..max，但没有原始日志/脚本；microbench 数字视为 `[unverified]` |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 测试 | — | 1 | 1 |
| 可维护性 | — | 1 | — |
| 性能 | — | 1 | 1 |
| 设计 | — | — | 1 |

---

**⚠️【测试】gfx942 新路径没有任何 AMD 硬件 CI 结果** `[已验证]`

- **问题**: 该 PR 的 checks 只有 pre-commit、DCO、mergify、readthedocs 等，没有任何 Buildkite job（PR 无 `ready` label）。在 `.buildkite/test-amd.yaml` 中，唯一会在 gfx942 上执行 `kernels/attention`（含 `test_rocm_triton_attn_dsv4.py::test_sparse_attn_decode_split_k_kernel`）的是 `:amd: (MI300) Attention Kernels Shard %N`（`agent_pool: mi300_1`，`optional: true`）；MI355 shard 只能覆盖 gfx950，在那里 32/64 head 走的是早已存在的 gfx950 路径，不会触达本 PR 的新分支。
- **影响**: 本 PR 的全部收益和风险都在 gfx942 上，而 vLLM 主 CI 以 CUDA 为主。如果 MI300 shard 不跑，新 32/64-head 参数化在 CI 中实际上从未执行，合入后 gfx942 上的数值问题只能由用户发现；之后对共享 kernel 的改动也同样没有 gfx942 兜底。
- **行动**: 建议作者请 maintainer 加 `ready` label，并确保 `(MI300) Attention Kernels` shard 运行；把 `test_sparse_attn_decode_split_k_kernel` 在该 shard 上的结果贴到 PR 中。

**⚠️【可维护性】`_sparse_attn_decode_gfx950_partial_kernel` 现在也是 gfx942 的生产路径，但命名和调优注释仍只提 gfx950** `[已验证]`（LDS 后果 `[推测]`）

- **问题**: `rocm_aiter_mla_sparse.py:4685-4686` 把 gfx942 派发到 `_sparse_attn_decode_gfx950_partial_kernel`，该 kernel 及其 helper（`_load_fp8_ds_mla_gfx950_nope_exact_chunk`、`_load_fp8_ds_mla_gfx950_tail128`、`_sparse_attn_decode_gfx950_partial_loaded_tile`）都带 gfx950 前缀；`block_k = 32` 和 `_decode_num_splits` 的常量注释写的是 "Tuned on gfx950"。kernel 定义处没有任何说明提到它会以 `BLOCK_H=32`/`BLOCK_K=16`/8 warps 在 gfx942 上运行。@simondanielsson 已经问过"在 gfx942 上是否安全、何时不安全"并建议重命名，作者尚未回复。
- **影响**: 这个文件近两个月有 23 个 commit，改动频繁。后续以"gfx950 专属"为前提的修改（加大 tile、加 gfx950 才有的指令或 dtype、依赖 160 KB LDS 的配置）会悄悄改变 gfx942 行为，甚至让 gfx942 编译失败（64 KB LDS）；作者和 reviewer 都难以从名字上察觉。
- **行动**: 建议作者回复 maintainer 的问题，并至少在 kernel 定义处加注释说明 gfx942 的启动配置以及 gfx942 依赖的不变式（非自适应 split、extra cache 必须做 NaN 清洗、FNUZ main + OCP extra）；更好的做法是把 kernel 改成架构中立的名字（可以单独开 PR）。

**⚠️【性能】门控只看 head 数，激活范围超出了实测范围** `[已验证]`

- **问题**: `rocm_aiter_mla_sparse.py:4639` 的 `_ON_GFX942 and num_heads % 32 == 0` 会让 V4-Flash（64 head，TP1/TP2）、V4-Pro（128 head，TP1/TP2/TP4）以及所有 gfx942 SKU（MI300X、MI300A、CU 数更少的 MI308X）都切到新 kernel。但 serving 实测只有 V4.1-Flash TP2 + MI325X；kernel 单测和 microbench 也只覆盖 32/64 head。PR 描述自己也把 V4-Flash、V4-Pro、MI300X 列为未测。
- **影响**: 数值层面各 gfx942 SKU 用的是同一份 ISA，正确性风险低。但 V4-Pro TP1 每 rank 128 head 时，`heads_blocks` 从 8 降到 4，`_decode_num_splits` 的代价模型会给出不同的 split 数，再叠加 8 warps 的占用变化，吞吐是否仍然为正没有任何数据支撑。CU 数不同的 SKU（`_decode_cu_count()` 不同）同理。如果出现退化，由于没有 kill-switch，用户只能改代码回退。
- **行动**: 建议作者至少补一组 128 head 的 decode launch microbench（复用现有 harness，行数 1–384），最好再补一个 V4-Pro TP4（32 head/rank）的 serving 点；如果拿不到数据，建议把门控收窄到已测的 head 数，或在描述中明确说明这个风险。

**📝【性能】SWA-only 层（无压缩 cache）固定用 8 warps，PR 自己的数据显示 4 warps 更快** `[已验证]`（数字 `[unverified]`）

- **问题**: `rocm_aiter_mla_sparse.py:4721` 的 `num_warps=8 if gfx942_packed else 4` 不区分 `has_extra`。PR 描述称无压缩 cache 且 ≥193 行时 4 warps 比 8 warps 快 20–30%，有压缩 cache 时两者相差 3% 内。
- **行动**: 建议作者评估 `num_warps = 8 if has_extra else 4`（仅对 gfx942 packed 路径），或在代码注释中说明为什么统一用 8（例如 serving 级别测不出差异）；也可以作为后续 PR。

**📝【设计】`block_h`/`heads_blocks` 先算一遍再在分支内覆盖** `[已验证]`

- **问题**: `block_h = 16` 和 `heads_blocks = triton.cdiv(num_heads, block_h)` 在函数前部计算，fallback 路径使用这两个值；新分支（`rocm_aiter_mla_sparse.py:4639-4643`）再覆盖 `block_h`/`block_k`/`heads_blocks`。以后如果有人在两处之间插入依赖 `heads_blocks` 的逻辑，就会拿到过期值。
- **行动**: 建议作者采纳 @simondanielsson 的建议，把 `block_h`/`block_k`/`heads_blocks` 收敛为一个 if/else，统一在一处计算。

**📝【测试】main 段从不跨越多个 tile** `[已验证]`

- **问题**: 测试的 `main_rows`（`test_rocm_triton_attn_dsv4.py:1338`）只有 8 和 5 个条目，新路径 `BLOCK_K=16` 下每个 split 的 main 循环最多执行一次，所以 main 段连续 tile 之间的 online-softmax 重缩放（`alpha`）没有被覆盖。extra 段的 70 条目长行用的是同一个 tile helper，实际风险较低。
- **行动**: 建议作者把一条 main 行加长到 >2×16 个条目（同样用连续同 slot 的 run），让 SWA 段的多 tile 路径也有测试覆盖。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

改动小而聚焦：门控窄，不命中的形状完全走原路径，复用的 kernel 已在 gfx950 生产使用，FNUZ/OCP 处理正确，负对照证明测试确实敏感，性能与精度证据也很充分。合入前还需要三件事：拿到 gfx942（MI300）上的 AMD 硬件 CI 结果；回应 maintainer 关于共享 gfx950 命名 kernel 的问题，并补上跨架构不变式的说明；补充 128 head（V4-Pro）的性能数据，或者收窄门控。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/kernels/attention/test_rocm_triton_attn_dsv4.py:1318` — ⚠️ comment

```text
The new 32/64-head cases are the only CI coverage of the gfx942 packed launch, but no Buildkite job has run on this PR yet. In test-amd.yaml, the only job that executes this test on gfx942 is the optional "(MI300) Attention Kernels" shard; the MI355 shard exercises the pre-existing gfx950 path, not the new branch. Could you get the `ready` label and make sure the MI300 attention shard runs, then post the result for test_sparse_attn_decode_split_k_kernel here?
```

**C2** `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py:4685-4686` — ⚠️ comment

```text
With this change `_sparse_attn_decode_gfx950_partial_kernel` (and its `_load_fp8_ds_mla_gfx950_*` helpers) becomes a gfx942 production path, but the name and the "Tuned on gfx950" notes still suggest it is gfx950-only. A future gfx950-specific tweak to this kernel (larger tiles relying on 160 KB LDS, gfx950-only ops) would silently change or break gfx942, which has 64 KB LDS. Could you answer the earlier question about when this is safe on gfx942, and at least add a comment at the kernel definition listing the gfx942 launch config (BLOCK_H=32, BLOCK_K=16, 8 warps) and the invariants it relies on (non-adaptive splits, NaN scrubbing on the extra cache, FNUZ main / OCP extra)? A neutral rename could be a follow-up.
```

**C3** `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py:4639` — ⚠️ comment

```text
The gate only checks the head count, so it also turns on for V4-Pro (128 heads at TP1/TP2/TP4), V4-Flash, MI300X and other gfx942 SKUs with different CU counts, none of which were measured (the PR lists them as not measured). At 128 heads the halved heads_blocks also changes what `_decode_num_splits` picks, so the win there is not obvious. Could you add a 128-head row to the decode-launch microbenchmark (and ideally a V4-Pro TP4 serving point), or narrow the gate to the measured head counts until that data exists?
```

**C4** `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py:4721` — ⚠️ comment

```text
Optional: the PR description says that without a compressed cache and at 193+ rows, 4 warps were 20-30% faster than 8 in isolation, while with the compressed cache the two are within 3%. Consider `num_warps = 8 if has_extra else 4` on the gfx942 packed path, or a short comment explaining why 8 is used for SWA-only layers too (e.g. no serving-level difference). Fine as a follow-up.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
This PR routes gfx942 sparse MLA decode to the existing 32-head split-K kernel when heads per rank are a multiple of 32, so each KV tile is dequantized once per 32 heads. The gate is narrow, other shapes keep the old launch, FNUZ/OCP decoding is handled correctly, and the benchmark and accuracy evidence is thorough. Before merge: please run the MI300 attention kernel shard so the new 32/64-head tests execute in CI, document the gfx942 dependency on the gfx950-named kernel, and add 128-head data for V4-Pro or narrow the gate. Approve after these.
```
