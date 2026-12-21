---
pr: 67368
repo: vllm-project/vllm
head_sha: a67c567067310ab79678b1b3921a3d1f9286adf4
verdict: lgtm
reviewed_at: 2026-12-20T03:05:00Z
skill: vllm-rocm-pr-review
---

# PR #67368: [ROCm][Perf][DSv4.1] Compute the indexer head weights inside the MXFP4 Q quant launch

> **Author**: @okorzh-amd | **State**: OPEN | **Date**: 2026-11（最新提交 2026-12-18）
> **Branch**: `okorzh/dsv41-idx-q-fuse` → `main` | **Labels**: rocm, ready, deepseek, quantization
> **Changes**: +583 -47 lines across 8 files | **ROCm 相关性**: 部分相关（主体是 ROCm/gfx950 路径；共享文件 `deepseek_v41/attention.py` 和 NVIDIA `ampere/indexer.py` 各改了一个签名）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
> **复审**：上一轮 review 基于 `fcc3b847`（2026-12-18，结论 needs-work）。作者之后 force-push：rebase 到 `63ccf8103b`（已确认在 upstream/main 上），并新增提交 `a67c567067`（"Keep aiter's Q quant when the weights are given"）。`git range-diff` 显示前三个提交内容未变，"Remove comments" 提交多删了两处注释，新增提交是本轮的主要改动。净改动按 `git diff 63ccf8103b a67c567067` 读取；与 upstream/main（`632a43f680`）三方合并无冲突。静态审查，未运行 PR 代码。

---

## 1. 总结 (Summary)

DeepSeek-V4.1 在 ROCm（gfx950，MXFP4 indexer cache）上，每个 indexer 层要先单独跑一次 `weights_proj`（`[T, 5120] x [5120, 32]` bf16 GEMM），再调用 aiter 的 `q_rope_mxfp4_quant` 做 query 的 RoPE + MXFP4 量化。本 PR 新增一个 vLLM 内的 Triton kernel（`rocm_mxfp4_indexer_q.py`，移植自 aiter v0.1.28.post1 并加上投影），在同一个 launch 里算出 per-head weights（每个 program 2 个 head、1 个 wave、K 按 1024 展开 5 次）。行数 ≤ 128 时，三个 ROCm 调用点（`_forward_csa2_full`、`_forward_csa2_reindex`、`--monokernel` 的 `index_select.select`）都跳过单独的 `weights_proj`。本轮更新后，**只有投影时才走移植版**；已给出 weights 的调用（DSv4、> 128 行、gate 拒绝、akr 已算好 weights）重新调用 aiter 的 op，与 main 完全相同。作者给出的微基准：7 行时每 step（8 层）省 12.8 µs（冷权重）；与 #67366/#67367 叠加的 e2e 中，TP8 C1 ITL p50 −61.6 µs（−1.24%）。

## 2. 背景与动机 (Background & Motivation)

- 低并发 decode（TP8 C1 + DSpark k=6，每 step 7 行）主要受 launch 数量限制。每层的 `weights_proj` 只有 32 个输出列，单独 launch 很不划算。作者实测 main 上这个 GEMM 在 6–9 行时走 split-K，结果既不是正确舍入，也不可复现。
- aiter 侧 ROCm/aiter#8244 已给 `q_rope_mxfp4_quant` 加了同样的投影参数，main 当前 pin 的 aiter v0.1.32 也已带上。作者此前的实测是：aiter 的投影 launch（每个 program 4 个 head、K 循环不展开）在冷权重下比 main 还慢，所以保留 vLLM 内的投影 kernel；改成 1 head/program + `tl.static_range` 后 aiter 可追平。这些数字来自作者本地运行，标为 `[unverified]`。
- 上一轮 review 指出 "main 仍 pin v0.1.29.post1" 的理由已过时，并建议不投影时继续用 aiter 的 op。作者在新提交的 commit message 中确认 main pin v0.1.32，并把移植版收窄为只投影。
- 精度：作者把本 PR 单独和它的 main base 做了 A/B（TP8 `--monokernel` C1 和 DP8 C128），GSM8K-1319 和 RULER NIAH 32K/64K/128K 都没有下降，McNemar p ≥ 0.125。这是在收窄之前测的；收窄后投影路径的 kernel 数学与 launch 参数未变，不投影路径回到 main 的 op，因此结论仍然适用。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 文件 | 改动 |
|------|------|------|
| 新 kernel | `vllm/v1/attention/ops/rocm_mxfp4_indexer_q.py`（+262，新文件） | 只保留投影路径：fp32 累加 `hidden @ weights_proj.T`，舍入到 hidden 的 dtype 后乘 scale，同一 launch 做 RoPE + ceil-scale MXFP4 量化（gfx950 `v_cvt_scalef32_pk_fp4_f32`）。入口改名为 `q_rope_mxfp4_quant_project`；`HAS_WEIGHTS`/`PROJECT` 分支与 `_launch_config` 已删除；`can_project_weights()` 检查 dtype/stride/shape/K % 1024 |
| op 封装 | `vllm/v1/attention/ops/rocm_paged_mxfp4_indexer.py`（+40/−9） | 新增 `ROCM_MXFP4_Q_PROJECT_MAX_ROWS = 128` 和 `rocm_mxfp4_indexer_q_projects_weights()`（排除 `VLLM_BATCH_INVARIANT`）；`rocm_mxfp4_indexer_q_quant` 新增关键字参数 `hidden_states` / `weights_proj`：weights 为 None 时调用移植版，否则调用 aiter 的 `q_rope_mxfp4_quant`（与 main 相同） |
| ROCm indexer | `vllm/models/deepseek_v41/amd/rocm.py`（+40/−8） | `DeepseekV41RocmMxfp4Indexer.projects_weights()`（LoRA 包装时为 False）；`forward_q` 在没有 weights 且不投影时自己跑 `weights_proj`；`_forward_csa2_full` 投影时 aux stream 1 不跑任何东西；`_forward_csa2_reindex` 投影时只跑 `_fused_wqa_wkv_gemm` |
| mono decode | `vllm/models/deepseek_v41/amd/index_select.py`（+1/−2） | `queries()` 不再先算 weights，改为把 `normed` 传给 `forward_q` |
| 共享基类 | `vllm/models/deepseek_v41/attention.py`（+8/−1） | `DeepseekV4Indexer.projects_weights()` 返回 False；`forward_q` 增加可选参数 `hidden_states`，weights 为 None 时自己跑 `weights_proj` |
| NVIDIA | `.../nvidia/specialized_decode/ampere/indexer.py`（+5/−1） | `AmpereIndexer.forward_q` 签名和 fallback 与基类保持一致 |
| 测试 | `tests/kernels/test_compressor_kv_cache.py`（+108/−15）、`tests/models/test_dsv41_mono_decode.py`（+119/−11） | 投影 kernel 与 aiter op 的逐位比较 + 误差界 + 行独立性（从 `tests/kernels/attention/` 搬到这里，只测 128 行）；stream 顺序测试加 `projects` 参数；gate 与 "每次调用到达哪个 op" 的 mock 测试 |

与上一轮相比：`vllm/models/deepseek_v4/amd/rocm.py` 和 `tests/kernels/attention/test_rocm_paged_mxfp4_indexer.py` 已不在 PR 的净改动中（DSv4 回到 main 的路径）。

### 3.2 架构 / 流程图

gate、调用点与 op 选择：

```mermaid
flowchart TD
    A["indexer.projects_weights(hidden)"] --> B{"DeepseekV41RocmMxfp4Indexer?"}
    B -- "否（基类 / Gfx942Indexer / CPU / NVIDIA）" --> N["False：与 main 相同"]
    B -- 是 --> C{"weights_proj 是 LoRA 包装?"}
    C -- 是 --> N
    C -- 否 --> D{"非 BATCH_INVARIANT 且 T ≤ 128 且 can_project_weights"}
    D -- 否 --> N
    D -- 是 --> P["True"]
    P --> Q["forward_q(weights=None, hidden)"]
    N --> R["forward_q(weights=GEMM 结果)"]
    Q --> S{"forward_q 内部再次判断 projects_weights"}
    S -- True --> K["rocm_mxfp4_indexer_q_quant(weights=None)：移植版 q_rope_mxfp4_quant_project，一次 launch 输出 q/scale/weights"]
    S -- False --> G["forward_q 自己跑 weights_proj"]
    G --> AI
    R --> AI["rocm_mxfp4_indexer_q_quant(weights 已给出)：aiter q_rope_mxfp4_quant（与 main 相同，DSv4 也走这里）"]
```

`_forward_csa2_full` 的 stream 编排（投影时）：

```mermaid
sequenceDiagram
    participant D as 默认 stream
    participant AuxA as aux stream 0
    participant AuxB as aux stream 1
    D->>D: start_event.record()
    D->>D: wqa_wkv → split/norm → wq_b → qnorm_rope_kv_insert
    AuxA->>AuxA: wait(start) → kv_score mm → compressor → done[0].record()
    Note over AuxB: aux_fns[1] = None：不切换 stream，也不记录事件
    D->>D: wait(done[0])
    D->>D: _produce_k → forward_q（wq_b + 投影/RoPE/量化，单次 launch）
```

### 3.3 关键实现细节

- **op 选择只看 weights 是否为 None**：`rocm_mxfp4_indexer_q_quant`（`rocm_paged_mxfp4_indexer.py:194-233`）在 weights 为 None 时 assert `hidden_states`/`weights_proj` 非空并调用移植版；否则通过 `_aiter_indexer_cache_ops()`（main 已有的 `functools.cache` 懒加载）调用 aiter 的 op，参数与 main 完全相同。调用方只有在 gate 为 True 时才传 None，所以 "传 None 但 gate 拒绝" 的组合不会出现：`forward_q` 在 gate 为 False 时先自己算出 weights。
- **移植 kernel 只剩一条路径**：`_q_rope_mxfp4_quant_kernel` 去掉了 `HAS_WEIGHTS`/`PROJECT` constexpr，总是投影并写 weights；launch 固定 `PROJECT_BLOCK_H=2`、`PROJECT_NUM_WARPS=1`、`PROJECT_BLOCK_K=1024`，grid 为 `(T, cdiv(H, 2))`。入口 `q_rope_mxfp4_quant_project` 在 `can_project_weights` 不通过或 `hidden.shape[0] != T` 时抛 `ValueError`。
- **数值顺序与 main 一致**：main 是 bf16 GEMM 输出，然后 aiter op 内 `w.to(fp32) * scale`；移植版是 fp32 累加 → `.to(hidden dtype)` → `.to(fp32) * weights_scale`。差别只在 GEMM 内部的累加顺序和 split-K。
- **CUDA 路径**：基类与 `AmpereIndexer` 的新分支只在 weights 为 None 时执行，CUDA 上的调用都传 weights；`projects_weights` 只在 ROCm 文件里被调用。
- **测试**：`test_q_quant_matches_aiter_and_projects_weights`（`test_compressor_kv_cache.py:3661-3710`）在 gfx950 上用 128 行比较 query 字节/scale 与 aiter op、weights 与 fp64 精确点积的误差界、逐行单独 launch 与整批一致；`test_q_quant_gate_and_given_weights`（`test_dsv41_mono_decode.py`）mock 两个 op，断言给出 weights 时走 aiter、为 None 时走移植版。

## 4. 涉及的技术原理 (Technical Principles)

- **DeepSeek sparse indexer**：每层用一个轻量的 MQA（32 个 head，head_dim 128）给已压缩的 KV 打分，选出 top-k。每个 head 的 logit 乘以 per-token 的 head weight（`weights_proj(hidden)`，再乘 `softmax_scale * n_head^-0.5`）后求和。gfx950 上 Q 量化为 MXFP4（e2m1 + 每 32 个值一个 E8M0 scale），由 aiter 的 paged MXFP4 MQA-logits kernel 读取。
- **小 GEMM 融合进逐元素 kernel**：`[T, 5120] x [5120, 32]` 在 T ≤ 128 时是带宽受限的 GEMV。把它放进已经按 (token, head 组) 切分的量化 kernel，可以省一次 launch 和一次 weights 的写回/读回，代价是每个 token 都要重读 320 KiB 的权重，所以只在行数小的时候划算。
- **E8M0 ceil scale**：`scale = 2^ceil(log2(amax / 6))`，保证不会饱和；`v_cvt_scalef32_pk_fp4_f32` 是 gfx950 指令。ROCm 上 MXFP4 indexer cache 由 `dsa_indexer_uses_fp4` 限定为 CDNA4，所以这条 inline asm 不会在 gfx942 上编译。
- **多 stream 与 HIP graph**：`execute_in_parallel` 中值为 None 的 aux 槽既不切换 stream，也不记录 done 事件。这个行为在 main 的 akr 分支里已经在用（`[akr_compressor_chain, None]`）。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@tuukkjs**：能否用 aiter 0.1.30 的 `q_rope_mxfp4_quant`（ROCm/aiter#8244）替代 vLLM 内的副本？**@okorzh-amd** 回复：数学一致，但 aiter 的 launch 在冷权重下比 main 还慢，先保留移植版，等 vLLM pin 到带投影的 release 后再切换。该回复中 "main 仍 pin v0.1.29.post1" 的说法已过时，作者没有在讨论区更正，只在新提交的 commit message 中写明 main pin v0.1.32。
- **@dllehr-amd**：要求说明 launch 尺寸是否随 batch/ISL 变化。作者补充了 "Launch sizes" 一节：每个 program 的形状固定，只有 grid 随 T 增长，与 ISL 无关。
- **@shen-shanshan（2026-12-18，上一轮 review）**：两条 inline 意见——① 新 kernel 的测试只在 MI300 的 attention 步骤中且会被跳过，请加到 MI355 步骤；② 不投影时继续用 aiter 的 op 并更新描述。作者没有在 inline 回复，但提交 `a67c567067` 处理了①和②的代码部分（见 §7 复审表）；PR 描述没有更新。
- **CI**：新 head `a67c5670` 只有 GitHub Actions 检查（pre-commit、DCO 等，全部通过），还没有 Buildkite 构建。上一个 head 的 build #111664 中 `(MI355) Miscellaneous Kernels` 3 个分片都已调度并通过，说明这个步骤对本 PR 是 per-PR 运行的；新测试要等下一次 `/ci run` 才会真正执行。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 新 kernel 尚未在新 head 的 CI 中执行 | Low | 测试已放进 per-PR 运行的 MI355 步骤，但新 head 还没有 Buildkite 构建；合入前需要一次 `/ci run` |
| 保留副本的理由与切换条件只写在 commit message 里 | Low | 见 §7 📝【注释/文档】 |
| gate 不限定 shape，launch 参数只在 32 head × K=5120 上调过 | Low | 见 §7 📝【设计】（上一轮未处理） |
| CUDA / gfx942 / DSv4 / 大 T 路径回归 | Low | 已逐项核对，行为与 main 相同 |
| 性能数字无法复现；e2e 只在叠加栈上测过 | Low | 见 §7 📝【性能】 |
| weights 与 main 有舍入差异（6–9 行时约 59% 的值变化） | Low | main 的 split-K 结果本身不可复现；作者单独 A/B 的 GSM8K 与 NIAH 未下降 |

---

## 7. Review 意见 (Findings)

### 复审：上一轮意见处理情况

| 旧意见 | 状态 | 证据 |
|--------|------|------|
| ⚠️【测试】新 kernel 在 CI 中没有被执行 | ✅已解决（待新 head 的 CI 确认） | 测试搬到 `tests/kernels/test_compressor_kv_cache.py:3661-3710`（`skipif(not _on_gfx950())`）。upstream/main 的 `.buildkite/test_areas/kernels.yaml` 中 `(MI355) Miscellaneous Kernels`（`mi355_1`）显式列出该文件，source deps 含 `vllm/` 与 `tests/kernels/`；build #111664 中该步骤 3 个分片均已运行并通过。新 head 尚无 Buildkite 构建 |
| ⚠️【可维护性】移植理由过时；不投影路径（含 DSv4）没必要换成副本 | ⚠️部分 | 代码已改：`rocm_paged_mxfp4_indexer.py:213-232` 给出 weights 时调用 aiter 的 `q_rope_mxfp4_quant`，`deepseek_v4/amd/rocm.py` 不再在净 diff 中，移植版删掉了 `HAS_WEIGHTS`/`_launch_config`。未改：PR 描述与 `rocm_mxfp4_indexer_q.py:4-9` 文件头都没写明 "aiter 已有投影、保留副本只因 launch 性能" 以及切换条件，也没有 aiter 侧 launch 改动 PR 的链接 |
| 📝【设计】gate 不限定 shape | ❌未解决 | `rocm_mxfp4_indexer_q.py:249-262` 的 `can_project_weights` 与 `rocm_paged_mxfp4_indexer.py:181` 的 128 行上限未变，旁边也没有测量范围注释 |
| 📝【性能】数字不可追溯，描述有过时信息 | ❌未解决 | 描述仍写 "#67366 and #67367 (both open)"，两者已于 12-16、12-17 合入；微基准仍无脚本 |
| 📝【可维护性】两个 CSA 调用点对 akr `kv_score` 的优先级相反，建议加注释 | ❌未解决 | `rocm.py:1103` 的 reindex 分支没有注释；另外 "Remove comments" 提交删掉了 `_forward_csa2_full` docstring 中 "(unless the Q quant computes the weights)"，见下方新 📝 |

### 本轮意见汇总

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 注释/文档 | — | — | 2 |
| 设计 | — | — | 1 |
| 性能 | — | — | 1 |

另外核对过、**没有问题**的点（不单列 finding）：

- **给出 weights 的路径与 main 逐字一致**：`git diff 63ccf8103b a67c5670 -- vllm/v1/attention/ops/rocm_paged_mxfp4_indexer.py` 中 else 分支的调用参数、`_aiter_indexer_cache_ops()` 的使用与 main 完全相同；DSv4 的 `_q_rope_quant`（`deepseek_v4/amd/rocm.py:2072`）总是传 weights，`tests/kernels/attention/test_rocm_paged_mxfp4_indexer.py:686` 也传 weights，两者都回到 aiter op。
- **不会出现 "weights 为 None 但 gate 拒绝"**：三个调用点只在 `projects_weights` 为 True 时传 None；`forward_q` 再判断一次，为 False 就先自己算 weights。条件只依赖 shape/dtype/stride/env，同一个 `hidden_states` 两次判断结论一致；移植版入口还会对不满足条件的输入抛 `ValueError`，不会静默算错。
- **移植 kernel 的收窄是纯删除**：投影分支的循环、舍入、scale 乘法与上一轮逐行相同，只是去掉了 `if PROJECT` / `if HAS_WEIGHTS` 包裹；`weights_out` 现在总会分配，`num_tokens == 0` 时提前返回。
- **新测试**：mock 测试把 `_aiter_indexer_cache_ops` 替换为返回 `(None, aiter_quant)` 的 lambda，只影响 Q quant；断言 `calls == ["aiter", "project"]` 覆盖了两条分支。kernel 测试只在 128 行上跑，但逐行单独 launch（T=1）也覆盖了单行的 grid；grid 只沿 T 切分、每个 program 不依赖 T，所以 7 行等中间尺寸不需要单独的数值用例。
- **CUDA / gfx942 / LoRA / akr / stream**：相关代码自上一轮未变，结论同上一轮（基类与 `AmpereIndexer` 的新分支在 CUDA 上执行不到；gfx942 mono 走基类 `forward_q`；LoRA 包装被排除；akr `kv_score` 路由在 `_forward_csa2_full` 中优先；aux 槽为 None 时不记录也不等待事件）。`hidden_states` 在 mHC seam 下是附带 MXFP8 属性的 bf16 张量，gate 读取的 shape/dtype/stride 仍是 bf16 张量本身。
- **rebase**：与 upstream/main 三方合并无冲突；base 之后 main 对 `deepseek_v41/` 只改了 `amd/model.py` 的 lm_head，与本 PR 无关。

---

**📝【注释/文档】保留副本的理由与切换条件只在 commit message 中，PR 描述和文件头仍未说明** `[已验证]`

- **问题**: 代码已按上一轮意见收窄，但 `rocm_mxfp4_indexer_q.py:4-9` 的文件头只写了 "Portions adapted from ROCm/aiter v0.1.28.post1"，没有说明 aiter v0.1.32 已经有投影、保留这份投影 kernel 只是因为 launch 性能，也没有写何时删除。PR 描述同样没有提到这一点，讨论区里 "main 仍 pin v0.1.29.post1" 的回复也没有更正。`rocm_mxfp4_indexer_q_quant` 的 docstring（`rocm_paged_mxfp4_indexer.py:207`）仍写 "on aiter's op"，而投影时实际走的是 vLLM 内的 kernel。另外移植来源是 v0.1.28.post1，`_mxfp4_ceil_scale_from_amax`（`rocm_mxfp4_indexer_q.py:41-45`）与 aiter 当前实现已有差异；现在 CI 测试会在 128 行随机输入上逐位对比 aiter，有限值输入下的分叉可以被发现。
- **影响**: 不影响正确性。但以后的维护者只读代码和 PR 描述，看不出这份 kernel 是临时的，也不知道切回 aiter 的条件。
- **行动**: 建议作者在文件头加两三句说明（aiter 已有投影；保留原因是 2 head/program + `static_range` 的 launch；aiter 合入对应 launch 改动并被 vLLM pin 后删除本文件），附上 aiter 侧 PR 链接；同时更新 PR 描述和 `rocm_mxfp4_indexer_q_quant` 的 docstring。

**📝【设计】gate 不限定 shape，而 launch 参数和 128 行上限只在 32 head × K=5120 上测过（上一轮未处理）** `[已验证]`（其他 shape 的性能影响为 `[推测]`）

- **问题**: `can_project_weights`（`rocm_mxfp4_indexer_q.py:249-262`）接受任意 `n_head` 和任意 1024 倍数的 K，`ROCM_MXFP4_Q_PROJECT_MAX_ROWS = 128`（`rocm_paged_mxfp4_indexer.py:181`）也与 shape 无关。作者在讨论中说明只在 gfx950、32 head、K = 5120、1–128 行上测过。
- **影响**: 正确性没有问题。若有 64 head 或 K = 7168 的变体，每行重读的权重变大，128 行上限下可能比两次 launch 更慢。
- **行动**: 建议作者把 gate 限定为测过的 `(n_head, K)`，或者在常量旁注释它的测量范围。

**📝【注释/文档】`_forward_csa2_full` 的 docstring 与投影时的行为不符；reindex 分支的 akr 优先级仍没有注释** `[已验证]`

- **问题**: "Remove comments" 提交删掉了 `_forward_csa2_full` docstring（`rocm.py:1006-1011`）中的 "(unless the Q quant computes the weights)"，现在它写的是 "the indexer weights projection run fully in parallel"，但 `rocm.py:1064-1067` 在投影时让 aux 槽 1 什么也不跑。上一轮建议的说明也没有加上：`_forward_csa2_reindex`（`rocm.py:1103`）投影时绕过 `_run_parallel_input_projections` 中的 akr `kv_score` 分支，而 `_forward_csa2_full` 是 akr 优先。
- **影响**: 不影响行为，但读者会误以为投影时 aux stream 1 仍在跑 `weights_proj`，也可能把两个调用点的优先级 "统一" 掉。
- **行动**: 建议作者在 `rocm.py:1064` 和 `rocm.py:1103` 各加一行注释：投影时 Q quant launch 会算 weights；reindex 层没有 compressor，投影可以省掉 akr 的 kv_score+weights launch，所以这里投影优先。

**📝【性能】性能数字无法追溯，描述中仍有过时信息（上一轮未处理）** `[已验证]`

- **问题**: 微基准来自 "internal harness"，没有脚本；aiter 0.1.27 两列在旧 base 上测，rebase 后没有重跑；e2e 的 −61.6 µs 是 #67366 + #67367 + 本 PR 的叠加结果。描述仍写 #67366 和 #67367 "both open"，两者已分别在 12-16 和 12-17 合入。本 review 视这些数字为 `[unverified]`。收窄后投影路径的 launch 未变，所以 ≤ 128 行的数字仍然适用；> 128 行现在就是 main 的路径。
- **影响**: 按作者的表格，7 行冷权重每 step 省 12.8 µs，约为 4.9 ms ITL 的 0.26%（我的换算）。读者容易把叠加栈的 −1.24% 当成本 PR 的收益。
- **行动**: 建议作者更新描述（#67366/#67367 已合入），注明 e2e 数字属于叠加栈。

## 8. 结论 (Verdict)

**✅ LGTM**（附 4 条 📝 建议）

上一轮的两条 ⚠️ 在代码上都已处理：投影 kernel 的测试进入了 per-PR 运行的 `(MI355) Miscellaneous Kernels`，给出 weights 的调用（含 DSv4、> 128 行）回到 aiter 的 op，与 main 逐字一致，移植版只剩投影路径。剩下的都是文档和注释：文件头与 PR 描述应写明保留副本的原因和删除条件、更新过时的 PR 编号状态、修正 `_forward_csa2_full` 的 docstring；gate 的 shape 范围可以顺手加注释。合入前请跑一次 `/ci run`，确认新测试在 MI355 上通过。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/v1/attention/ops/rocm_mxfp4_indexer_q.py:4-9` — 📝 nit

```text
Thanks for narrowing the port to the projecting launch; the given-weights path now matches main. Could you note here (and in the PR description) that aiter v0.1.32 already projects, that this copy stays only for the 2-head / static_range launch, and that it goes away once aiter ships that launch, with a link to the aiter PR?
```

**C2** `vllm/v1/attention/ops/rocm_paged_mxfp4_indexer.py:181-191` — 📝 nit

```text
The 128-row cap and the 2-head/1-wave launch were measured for 32 heads x K=5120 only, but the gate accepts any head count and any K that is a multiple of 1024. Consider restricting it to the measured shape, or noting the measured range next to the constant.
```

**C3** `vllm/models/deepseek_v41/amd/rocm.py:1103` — 📝 nit

```text
The "Remove comments" commit dropped "(unless the Q quant computes the weights)" from the _forward_csa2_full docstring, so it now says the weights projection always runs on aux stream 1. Could you restore that note, and add one line here on why projecting takes priority over the akr kv_score route in the reindex layers?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the update. The port now runs only when projecting, so DSv4, steps above 128 rows and given weights use aiter's op exactly as main does, and the kernel test moved into the MI355 Miscellaneous Kernels step. The projection matches main's rounding and scaling, and CUDA/gfx942 paths are unchanged. Remaining notes are documentation only: say in the file header and description why the copy stays and when it goes, and refresh the stale docstring and PR references. Approve once a /ci run shows the new test passing on MI355.
```
