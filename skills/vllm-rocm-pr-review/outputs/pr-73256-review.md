---
pr: 73256
repo: vllm-project/vllm
head_sha: 1c6cebd061b6ab8a76e57023df88bc41367ffffa
verdict: needs-work
reviewed_at: 2026-12-10T06:27:29Z
skill: vllm-rocm-pr-review
---

# PR #73256: [ROCm][Perf] Keep skinny GEMM for large gfx90a weights at n=2..3

> **Author**: @LiRunGuo | **State**: OPEN | **Date**: 2026-12-10
> **Branch**: `fix/gfx90a-lmhead-skinny-gemm` → `main` | **Labels**: rocm, verified
> **Changes**: +29 -5 lines across 3 files | **ROCm 相关性**: 完全相关（只改 ROCm 非量化 GEMM 分派中的 skinny GEMM 权重上限 guard，仅 gfx90a 行为变化）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

#63179 在 ROCm 非量化 GEMM 分派（`rocm_unquantized_gemm_impl`）中加了一个 guard：权重大于自动上限（硬件 L3 / memory-side cache 大小，读不到时退回 256 MiB）时，`2 ≤ n ≤ 5` 不走 `wvSplitK` skinny kernel，改走通用 GEMM。这个上限是在 MI355X 上测出来的。本 PR 发现在 gfx90a（MI210）上，n=2、3 时即使权重超过上限，`wvSplitK` 仍然更快，于是在 guard 中加了一个例外：gfx90a、n ≤ 3、且没有显式设置 `VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES` 时，保留 `wvSplitK`。作者在 MI210 上给出 4 个模型端到端吞吐 +2.5% 到 +11%。

## 2. 背景与动机 (Background & Motivation)

- **原 guard 的依据**（#63179）：`wvSplitK` 在 n 行激活时大约要扫 n 遍权重；权重能留在 L3（MI355X 256 MiB、MI300X 系列 128 MiB）里时后几遍命中 cache，超过 L3 后每遍都要读 HBM，有效带宽骤降，所以大权重在 n=2..5 时改走通用 GEMM。n=1 始终保留 skinny 路径。
- **本 PR 的观察**：MI210 上的 microbenchmark 显示，n=2、3 时 `wvSplitK` 对超过上限的权重仍然更快；Qwen2.5-7B 的 profile 中 GEMM 占主导，`wvSplitK_hf_big_` 共 1764 次调用、228.37 ms。PR 描述中没有附 microbenchmark 的原始数据。
- **作者给出的结果**（有 sbatch 命令、benchmark 调用和每次运行的原始 `RESULT` 行，`[已核对]`：表中均值与原始行一致）：MI210，BF16，3 个请求 × 2048 prompt + 128 输出，贪心，compile + CUDA graph，AITER 关闭；1 次 warmup + 3 次测量，吞吐为整个 `LLM.generate()`（含 prefill）的输出 token/s。

| 模型 | 基线 tok/s | PR tok/s | 提升 |
|---|---:|---:|---:|
| Qwen2.5-7B-Instruct | 127.54 | 140.15 | +9.88% |
| Qwen3.8-27B | 33.05 | 36.74 | +11.15% |
| Gemma-4-E2B-it | 275.04 | 293.69 | +6.78% |
| Ministral-3-3B-Instruct-2512-BF16 | 257.43 | 263.91 | +2.52% |

- **正确性**：三个模型的 1152 个输出 token 与基线完全一致；Qwen3.8-27B 3 个请求中有 1 个在第 30 个 token 处分叉（GEMM 累加顺序不同，预期内）。没有跑任务精度评测。
- **相关工作**：草稿 PR #71172（@mpashkovskii）在 gfx942/MI300X 上发现 gate_up 和 lm_head 在 n=2..5 时同样被这个上限挡掉，方案是调高 `VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES`。两个 PR 改同一个 guard，作者也建议协调。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/model_executor/layers/utils.py` (+9 -3) | `lmhead_skinny_guard_permits()`：在 `n <= 1` 之后、读上限之前，加入 `n <= 3 and on_gfx90a() and envs.VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES <= 0` 时直接返回 True；更新 docstring |
| `vllm/envs.py` (+2) | `VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES` 的注释中说明 gfx90a 的例外 |
| `tests/model_executor/layers/test_lmhead_skinny_gemm_guard.py` (+18 -1) | autouse fixture 把 `on_gfx90a` 固定为 False，让原有决策表测试在 MI210 上也确定；新增 `test_gfx90a_large_weight_guard_window`：n=1..3 保留 skinny、n=4..5 被拦，显式上限时 n=2、3 也被拦 |

### 3.2 架构 / 流程图

`rocm_unquantized_gemm_impl` 中 `wvSplitK` 的决策（本 PR 新增部分为 gfx90a 例外）：

```mermaid
flowchart TD
    A[BF16/FP16 非量化 GEMM<br/>n 行激活, 权重 m×k] --> B{skinny 可用<br/>gfx9/gfx1x, k%8==0, m==1 或 m>8<br/>0 < n ≤ 5}
    B -- 否 --> G[通用 GEMM<br/>tgemm / F.linear]
    B -- 是 --> C{n ≤ 1}
    C -- 是 --> S[wvSplitK]
    C -- 否 --> D{本 PR: gfx90a 且 n ≤ 3<br/>且未显式设置上限}
    D -- 是 --> S
    D -- 否 --> E{权重字节数 ≤ 上限<br/>显式 env 或 L3 大小<br/>读不到 L3 时 256 MiB}
    E -- 是 --> S
    E -- 否 --> W[告警一次] --> G
```

gfx90a 上上限的实际来源：

```mermaid
graph LR
    H["MI210 / MI250（gfx90a）<br/>没有 L3 / Infinity Cache"] --> R["_amd_l3_cache_bytes() 返回 None"]
    R --> F["退回 256 MiB<br/>（MI355X 的数值）"]
    F --> X["与 gfx90a 的 cache 结构无关"]
```

### 3.3 关键实现细节

- **例外条件**：`n <= 3`、`on_gfx90a()`、`VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES <= 0`（即自动上限）。显式设置上限时行为不变；n=4、5 仍受上限约束。
- **作用范围**：虽然函数名带 lm_head，guard 实际作用在 `rocm_unquantized_gemm_impl` 的所有非量化 GEMM 上。例如 Qwen2.5-7B 的 lm_head（约 1.09 GB）和 gate_up（37888×3584 BF16，约 271 MB）都超过 256 MiB，都会受影响。
- **例外放在读上限之前**：gfx90a 的 n=2、3 不再调用 `_skinny_gemm_max_weight_bytes()`，也不会打印 guard 告警。
- **测试**：新测试通过 monkeypatch `vllm.platforms.rocm.on_gfx90a` 驱动；guard 在函数内 `from vllm.platforms.rocm import on_gfx90a`，每次调用都会重新取模块属性，所以 patch 能生效。

## 4. 涉及的技术原理 (Technical Principles)

- **skinny GEMM（wvSplitK）**：针对 n 很小（decode，1–5 行激活）的 GEMM，按 K 维切分、在 CU 之间分摊权重读取，主要受权重读取带宽限制。n>1 时 kernel 大约对权重做 n 遍扫描，第二遍以后能否命中 cache 决定了它与通用 GEMM 的胜负。
- **AMD GPU 的 cache 层级**：CDNA3/CDNA4（MI300X、MI355X）在 HBM 前有 Infinity Cache / MALL（memory-side L3，128 / 256 MiB）；CDNA2（MI210/MI250，gfx90a）没有这一级，只有每个 GCD 8 MB 的 L2。原 guard 的“权重是否能留在 L3”在 gfx90a 上没有对应的硬件基础，自动上限只能退回 256 MiB。
- **为什么 n=2、3 仍然更快**：作者没有给出机理分析。可能的解释是 gfx90a 上通用 GEMM（hipBLASLt / rocBLAS）对小 n 的效率也较低，`wvSplitK` 即使多扫一两遍 HBM 也仍然占优；n 继续增大后多扫的代价占主导，交叉点随形状变化（作者也说 n=4、5 的交叉点依赖形状）。
- **数值**：换 kernel 会改变累加顺序，结果不是逐位一致；贪心解码可能在若干 token 后分叉，这是 #63179 就已经存在的性质。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有人工 review 或评论；claude bot 因 fork PR 跳过。当前 head 上只能看到 GitHub 的轻量检查，没有 Buildkite 结果。
- PR 描述列出了重复检索（无重复 PR / issue）、与 #71172 的关系、局限性（仅 gfx90a/MI210、仅测量过的 BF16 形状；n=4、5 不变）。描述声明使用了 AI 辅助（OpenAI Codex 共同署名），并解释了动机，但没有解释“为什么 gfx90a 上 n=2、3 不受 cache 上限影响”。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 例外没有对权重大小设上界，依据只有端到端数据 | Medium | 见 §7 ⚠️【测试】 |
| 按架构 + n 打补丁，没有修正 gfx90a 上上限本身的推导；与 #71172 改同一处 | Medium | 见 §7 ⚠️【设计】 |
| 正确性 | Low | 只改变 kernel 选择，两条路径此前都在用；输出差异属累加顺序差异 |
| 兼容性：其他架构 | Low | 条件中有 `on_gfx90a()`；gfx942/gfx950/gfx1x 行为不变 |
| MI250/MI250X 没有测 | Low | 同为 gfx90a，见 §7 📝 |
| 测试不在 CI 中 | Low | 见 §7 📝【测试】 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 设计 | — | 1 | — |
| 测试 | — | 1 | 2 |

---

**⚠️【设计】gfx90a 没有 L3，自动上限退回了 MI355X 的 256 MiB；PR 是在决策函数里加“架构 + n”的特例，而不是修正上限的推导** `[已验证]`

- **问题**: `utils.py:463-466` 的例外加在 `lmhead_skinny_guard_permits()` 里。但 guard 的前提是“权重能否留在 memory-side L3”，而 gfx90a（CDNA2）没有这一级 cache：`_amd_l3_cache_bytes()` 找不到 L3 条目，返回 None，自动上限退回 `_SKINNY_GEMM_FALLBACK_WEIGHT_BYTES = 256 MiB`（`utils.py:386`），这是 MI355X 的数值。PR 描述中的测试日志也显示，315.5 MiB 的权重是被“256 MiB automatic cap”挡掉的。也就是说，gfx90a 上的问题出在上限的推导本身，而不仅仅是 n=2、3。另外，草稿 PR #71172 在 gfx942（MI300X）上也遇到了 n=2..5 被同一个上限挡掉的问题，两个 PR 用不同的方式改同一个 guard。
- **影响**: 每发现一个架构不符合 MI355X 的假设，就在函数里再加一个特例，guard 会越来越难理解和维护；gfx90a 上 n=4、5 仍然使用一个没有硬件依据的 256 MiB 上限。
- **行动**: 建议作者把“读不到 L3 时怎么办”变成按架构确定的行为，例如在 `_skinny_gemm_max_weight_bytes()` 的推导中处理没有 memory-side cache 的架构，或者引入一个小的“架构 → 允许的最大 n”表，并在注释中说明 gfx90a 为什么不适用 cache 上限的推理；同时与 #71172 的作者对齐，最好统一成一种机制。

**⚠️【测试】例外对任意大小的权重都生效，但只有端到端数据，没有给出按形状的 microbenchmark** `[已验证]`

- **问题**: 例外条件里没有权重大小的上界，gfx90a 上所有超过上限的权重在 n=2、3 时都会走 `wvSplitK`。PR 描述说“microbenchmarks show that wvSplitK remains faster at n=2 and n=3, including weights above the automatic cap”，但没有附上这些数据（测了哪些 m×k、各 n 下两条路径的耗时）。端到端 benchmark 设置为 3 个请求、`max_num_seqs=3`，decode 时 n 最多为 3，正好只覆盖修改的窗口；最大的测试权重是 Qwen 系列约 1 GB 的 lm_head。更大的 lm_head（例如 128K 词表 × 8192 hidden，约 2 GB）没有覆盖。
- **影响**: 如果某些形状（更大的权重或特定的 m/k 比例）在 n=3 时实际上通用 GEMM 更快，这个例外会让它们变慢，而且这种情况不会有任何告警。
- **行动**: 建议作者在描述中补上 microbenchmark 的表格（覆盖主要的 m×k，包括 2 GB 量级的 lm_head，n=2..5 两条路径的耗时），说明 n=2、3 在所有测过的形状上都占优，以及 n=4 的交叉点在哪里。

**📝【测试】guard 的测试文件不在任何 CI step 中** `[已验证]`

- **问题**: `.buildkite/` 中没有引用 `tests/model_executor/layers/test_lmhead_skinny_gemm_guard.py`（这个问题在 main 上就存在），而文件本身又要求 ROCm skinny-GEMM custom op。新增的 gfx90a 决策测试只在作者本地的 MI210 上跑过。
- **行动**: 建议作者（或在后续 PR 中）把这个测试文件加入 AMD CI 的某个 kernel step，至少让决策表测试（不依赖真实硬件的部分）在 MI300/MI355 上运行。

**📝【测试】MI250/MI250X 没有测，`on_gfx90a()` 也覆盖它们** `[已验证]`

- **问题**: 数据只来自单卡 MI210（104 CU）。MI250/MI250X 同为 gfx90a（每 GCD 110 CU、更高带宽），也会走这个例外。
- **行动**: 建议作者说明是否在 MI250 上验证过；如果没有，在描述中写明，或者至少在一种 MI250 配置上跑一次 Qwen2.5-7B 的对比。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

改动很小，只影响 gfx90a 上 n=2、3 的 kernel 选择，显式上限的覆盖语义保持不变，测试设计合理（修复前失败、修复后通过），端到端数据有原始输出支持，没有正确性风险。但根因是 gfx90a 没有 L3、上限退回了 MI355X 的数值，目前的修法是在决策函数里加特例，而且没有给出按形状的数据来支持“对任意大小的权重都生效”。建议补上 microbenchmark 数据，并与 #71172 协调，把上限的推导统一处理。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/layers/utils.py:463-466` — ⚠️ comment

```text
I think the root cause here is the cap derivation rather than n=2..3 specifically: gfx90a has no memory-side L3, so `_amd_l3_cache_bytes()` returns None and the automatic cap falls back to 256 MiB, the MI355X value (your log shows the 315.5 MiB weight being redirected by exactly that). The guard's premise, whether the weight stays resident in L3, doesn't apply on gfx90a at all, and n=4..5 keep a cap with no hardware basis. Could you handle "no memory-side cache" in the cap derivation (or a small per-arch max-n table) instead of a special case in the decision function? #71172 hits the same cap on gfx942, so it would be good to agree on one mechanism with that author.
```

**C2** `vllm/model_executor/layers/utils.py:465` — ⚠️ comment

```text
This exception applies to any weight size on gfx90a, but the only data in the description is end-to-end (3 requests, so decode only exercises n<=3), with the largest weight around 1 GB. The microbenchmarks you mention aren't included. Could you add the per-shape table (main m x k shapes, including a ~2 GB lm_head such as 128K vocab x 8192 hidden, wvSplitK vs the generic GEMM at n=2..5)? That would show n=2..3 wins across the board and where the n=4 crossover is.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for this. The change is small, preserves explicit cap overrides, only touches gfx90a at n=2..3, and the new test fails before and passes after the fix, with raw end-to-end numbers. Before merging, I'd like two things: address the root cause, which is that gfx90a has no memory-side L3 so the automatic cap falls back to the MI355X 256 MiB, ideally in the cap derivation and aligned with #71172; and include the per-shape microbenchmark data that supports applying the exception to every weight size. Changes requested for now.
```
