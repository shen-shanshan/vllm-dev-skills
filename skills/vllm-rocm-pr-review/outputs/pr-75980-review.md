---
pr: 75980
repo: vllm-project/vllm
head_sha: dbedc9f52a3dad7e6d0156240954f4c5660aa7ce
verdict: needs-work
reviewed_at: 2026-12-28T03:01:51Z
skill: vllm-rocm-pr-review
---

# PR #75980: [ROCm][Perf][DSv4.1] Mono: faster decode steps of one to three requests on gfx942 (MI300X)

> **Author**: @amd-Wang-TianLe | **State**: OPEN | **Date**: 2026-12-20
> **Branch**: PR head `dbedc9f52a`（单 commit，基于 main `96f243f7f5`）→ `main` | **Labels**: rocm, ci/build, deepseek（无 `ready`）
> **Changes**: +1909 -487 lines across 26 files | **ROCm 相关性**: 完全相关（DeepSeek-V4.1 AMD mono decode 路径，gfx942 / gfx950）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

本 PR 是 DeepSeek-V4.1-Flash 在 8x MI300X（gfx942，TP8，`--monokernel`，DSpark 5 draft token）上的 decode 半边优化（首 token 半边是 #75800），目标是 1–3 个请求同时 decode 的小 batch 步。核心做法分两层：一是把 gfx950 已有的 Python/Triton「step glue」（合并 SWA metadata、DSpark draft 输入准备、Engram mask、aux-layer mean、embedding gather 等小 launch）在 gfx942 `--monokernel` 下也打开；二是只在 gfx942 TP8 的 fast build（K2 一个 CU 一个 CTA）里改 FlyDSL mono kernel：MoE up/gate 任务改为 1 个 FP4 group、7–18 行用宽 token tile、6 行步把本层 K2 和下一层 K1 合成一次 launch、index source 的 K2 自己列 key。作者声称所有 kernel 输出与 main 逐位一致，AgentX P90 interactivity 在并发 1 / 2 下 +13.6% / +9.4%。

## 2. 背景与动机 (Background & Motivation)

`mi300x_agentx` preset 下，1 / 2 / 3 个请求的 decode 步分别约 5 / 6.6 / 7.7 ms。作者把时间拆成五块：

1. **Host 时间**：`execute_model` 在 graph 启动前花 2.1 ms，主要是每步约 35 个 Python 逐个发的小 Triton launch；gfx950 已经由 #72023 / #71505 的 step glue 合并，gfx942 从未打开。
2. **MoE up/gate GEMV**：fast build 中一个 ug 任务取 2 个 FP4 group，1 个请求时 K2 的 304 个 CTA 大多没活干。
3. **DSpark draft 层的 FFN launch**：在 fast K2 旁边走的是通用 seam，而非 tuned seam。
4. **2–3 个请求（7–18 行）**：K1 的 wqkv、K2 的 wo_b 和 MoE down 阶段按 6 token 一个 tile 走 2–3 趟；超过 6 行时 K2 离开 sq FFN seam，且 route 的 6 个 chunk 只在一个 wave 上打分。
5. **1 个请求时的 launch 数**：K2 与下一层 K1 是两次 launch（gfx950 已合并），且 index source 的 key 由一个额外的 Triton launch（`keylist.launch`）在 vLLM indexer 与 K2 之间列出。

本 PR 逐项消掉这五块。作者强调：除 step glue 外，kernel 改动只影响 gfx942 TP8、全部 GPU 为 MI300X、且无 `VLLM_BATCH_INVARIANT` 的 fast build；gfx950（324/324）、gfx942 TP4（196/196）和 batch-invariant TP8（196/196）的机器码与 main 相同。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 文件 | 改动 |
|------|------|------|
| Step glue 开关 | `mono/glue.py`, `model_state.py`, `dspark.py` | `step_glue_on()` 由「`--monokernel` 且 CDNA4」改为「`--monokernel` 且 CDNA3/4」；fused LM head + sampler 仍只在 gfx950（新增 CDNA4 检查）；DSpark draft 的 `sampled_rows` 切片改由 `step_glue_on()` 控制 |
| SWA metadata | `rocm.py`, `ops/swa_decode_meta.py`, `mono/swa_group_meta.py` | `supports_draft_decode_metadata_update` 从类属性改为实例属性，gfx942 + `--monokernel` 也为 True；两个 SWA metadata kernel 注册 JIT warmup（ROWS 变体）；抽出 `_meta_spec` / `_launch_opts` 共享 launch 参数 |
| `mean_hc` | `mono/glue.py` | 仅 hc ∈ {1,2,4} 走融合 launch，其他回退 torch；文档注明全 -0.0 时符号与 torch 不同 |
| MoE（fast build） | `stages/moe.py`, `stages/moe_shape.py`, `runner.py`, `layer.py` | ≤18 行时 ug 任务 1 个 FP4 group（每 expert 9 任务代替 5）；新增 `RouteShape.ug_wave_tiles` / `MoeBuild.k2`；draft FFN launch 在 fast K2 旁取 tuned seam |
| Attention front/back（fast build） | `attention/front.py`, `attention/back.py`, `common/plan.py` | `plan.wide_tiles`：7–12 行一趟、13–18 行两趟（12 token tile，K1 LDS 34,816 → 52,032 B）；K2 新增 `kt_loads` / `kt_count` / `kt_word` 自行列 key；`kernarg_prefetch` 改为 early-clobber `=&s` |
| K2+K1 合并 | `layer.py`, `runner.py`, `stages/seam.py`, `common/sync.py` | gfx942 fast build 在 6 行步把 K2 与下一层 K1 合成一次 launch（对齐 gfx950 的 `build_mono_k2k1`）；`Mailbox.load` 新增单轮不等待的 poll；延迟 K2 的 `_pending` 新增 `hold` 保持调用方 tensor 存活 |
| Docs | `mono/README.md`, `draft_prepare.py`, `draft_swa_meta.py`, `keylist.py`, `mono_decode.py` | 说明文字与测试计数更新 |
| CI | `.buildkite/test_areas/monokernels.yaml` | MI355 numerics 步与 MI300 kernels 步增加源文件依赖（含整个 `vllm/model_executor/warmup/`）；MI300 kernels 步加入 `test_dsv41_mono_step_glue.py` |
| Tests | `tests/kernels/models/amd/test_dsv41_mono_gfx942.py`, `tests/models/test_dsv41_mono_*.py` | step glue 测试可在 CDNA3 上跑并新增 5 个用例；`test_mono_fast_build_matches_main_942` 覆盖新宽度与合并链；新增两个单 GPU kernel 测试 |

### 3.2 架构 / 流程图

gfx942 `--monokernel` decode 步，改动前后（6 行步）：

```mermaid
flowchart TD
    A[execute_model] --> B{step_glue_on?}
    B -- 改前: 仅 gfx950 --> C[约 35 个小 Triton launch<br/>逐组 SWA metadata / draft 输入 / mean / embed]
    B -- 改后: gfx942 也开 --> D[合并 launch<br/>prelaunch_swa / draft_prepare / mean_hc / embed_ids]
    C --> E[CUDA graph replay]
    D --> E
    E --> F[层 L: K1]
    F --> G[vLLM indexer 写 top-k]
    G --> H{fast build?}
    H -- 否 --> I[keylist.launch 列 key] --> J[层 L: K2]
    H -- 是 --> J2[层 L: K2 自行 kt_word 列 key<br/>6 行步时延迟发射]
    J2 --> K[合并 launch: K2_L + K1_L+1]
    J --> L[层 L+1: K1]
```

fast build 的启用条件（决定哪些机器码变化）：

```mermaid
flowchart LR
    T[tp == 8] --> X{one_cta_a_cu}
    BI[无 VLLM_BATCH_INVARIANT] --> X
    CU[所有 GPU 为 MI300X<br/>304 CU] --> X
    X -- True --> FB[fast build: K2 304 CTA<br/>ug 1 group / 宽 tile / K2K1 合并 / kt_word]
    X -- False --> GB[256-CTA 通用 build<br/>机器码与 main 相同]
    G[--monokernel + CDNA3/4] --> SG[step glue 开启<br/>TP4 / batch-invariant / MI325X 也开]
```

### 3.3 关键实现细节

- **`step_glue_on()`** 直接返回 `ops.monokernel_cdna3_or_4()`，因此 gfx942 上 TP4、TP8 非 fast build、`VLLM_BATCH_INVARIANT`、MI325X 都会走 step glue；`_mono_head_unsupported` 新增 `get_cdna_version() != 4` 分支，fused LM head 仍只在 gfx950。
- **`supports_draft_decode_metadata_update`** 改为在 `__init__` 中按实例设置：`_ON_GFX950 or monokernel_cdna3_or_4()`。speculator 通过 `attn_group.get_metadata_builder()` 的实例读取，所以实例属性能生效。gfx942 上 draft 超过 32 行（≥7 个请求 × 5 draft）时改为在 graph 内调用 `swa_decode_meta.update` 的两次 launch 刷新，而不是每步重建。
- **JIT warmup**：`launch_groups_warmup`（`num_tokens` ∈ {1,2,4,8,16,32}）与 `swa_decode_meta.launch_warmup`（同样 6 档 × block table 列数 {16,17}，只覆盖 causal）在每个 `--monokernel` builder 构造时注册，gfx950 也会注册。
- **`ug_groups_at`**：gfx942 上 `k2_ctas(tp) == FAST_CTAS and rows <= 18` 时返回 1；`RouteShape.ug_k_slices` 随 `ug_wave_tiles` 调整，保证每个 (tile, K half) 的 block chain 与 2 group 时相同，从而求和顺序不变。
- **`dense_seam`** 新增 `self.k2 != FAST_CTAS`，与 #73759 把 dense seam 扩到 TP8 的改动互斥。
- **`kt_word`**：用 `stage_kt` / `keylist._keylist_kernel` 同一公式在 K2 的 split unit 内算 key word（top-k 部分带 bit 31，窗口部分取 `swa_idx`），`test_fast_k2_key_words_match_keylist` 对照 Triton 版本。
- **延迟 K2 的 `hold`**：`_pending` 现在额外持有 `positions` / `slot_mapping` / `swa_*` / `token_to_req` / `comp` / `topk` / `bt` / `outs`，直到合并 launch 入队；gfx950 也受影响（纯 Python 改动）。
- **`kernarg_prefetch`** 的 inline asm 约束由 `=s` 改为 `=&s`，防止 LLVM 把目的寄存器分到 kernarg 指针对上；作者说明 main 的 fast K2 有相同 asm，新 build 改变了寄存器分配才暴露。

## 4. 涉及的技术原理 (Technical Principles)

- **Mono kernel（单 kernel 一层）**：DSv4.1 AMD 路径把一层 decode 拆成 K1（norm + qkv + attention front）和 K2（attention back + MoE + all-reduce seam）两个持久化 FlyDSL kernel，CTA 之间、rank 之间通过 mailbox（value, tag）对同步。所有 rank 必须走相同路径，否则会互相等待。
- **Host-bound 小 batch decode**：1–3 个请求时 GPU 计算量很小，graph 外的 Python launch 开销与 graph 内 kernel 的空闲 CTA 都会直接体现在 TPOT 上。step glue 把多个小 launch 合成一个，K2+K1 合并则减少 graph 内 launch 和 kernel 边界的同步。
- **Bit-exact 重排**：作者的所有 kernel 改动都只改「哪个 CTA / 哪个 tile 处理哪些 token」，不改 MFMA block、K 步和求和顺序。这是它敢宣称逐位一致的前提，也是 `test_mono_fast_build_matches_main_942` 用输出 digest 对照 main 的原因。
- **Triton 特化与 JIT warmup**：Triton 按 constexpr（ROWS、BLOCK 等）和指针 16 字节对齐分别编译。step glue 打开后，graph capture 走单 launch 形式，原先由 capture 触发编译的逐组变体在启动时不再被编译，必须靠 warmup 注册来避免服务中编译。
- **DSpark 草稿 metadata 刷新**：`supports_draft_decode_metadata_update` 为 True 时，draft 的 SWA metadata 在 FULL graph 内原地刷新，而不是每步 rebuild。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有任何 reviewer 的 review 或行内评论。
- mergify 曾提示冲突，当前 `mergeable: MERGEABLE`（作者已把分支重建在 main `96f243f7f5` 上）。
- 作者请 @khluu 看 `.buildkite` 部分：新增 11 行源文件依赖并把 `test_dsv41_mono_step_glue.py` 加进 MI300 kernels 步。作者说明红色的 `pre-run-check` 只是在等 `ready` label。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| AMD CI 尚未跑过 | Medium | 无 `ready` label，Buildkite AMD 步未运行，证据全部来自作者本地；见 §7「CI 未运行」 |
| step glue 扩到 gfx942 所有 `--monokernel` 部署 | Medium | TP4 / batch-invariant / MI325X 未做服务级验证；见 §7 |
| CI 触发范围变大 | Medium | 整个 `vllm/model_executor/warmup/` 进依赖；见 §7 |
| fast build 无 CI 覆盖 | Low | CI 没有 8x MI300X 池，bit-exact 证据只来自本地 |
| 启动编译时间 | Low | gfx950 也多注册约 18 个 Triton 变体，冷缓存启动时间未量化 |
| Key 列表公式三处实现 | Low | `keylist` Triton、`front.stage_kt`、`back.kt_word` 需同步维护 |
| 性能数字 | Low | 作者给了同树重复跑的散布（最多 4.8%），interactivity 收益超出散布，TTFT 与吞吐在散布内；数字可追溯到描述中的命令与镜像 |

---

## 7. Review 意见 (Findings)

| 意见类型 | 🔴 | ⚠️ | 📝 |
|---------|----|----|----|
| 测试 | 0 | 1 | 1 |
| 兼容性 | 0 | 1 | 0 |
| 可维护性 | 0 | 1 | 1 |
| 正确性 | 0 | 0 | 1 |
| 性能 | 0 | 0 | 1 |

**⚠️【测试】AMD CI 尚未运行，YAML 与新测试接入未经 CI 验证** `[已验证]`
- **问题**: PR 没有 `ready` label，`gh pr checks` 只有 9 项 GitHub Actions（2 个 `pre-run-check` 失败、pre-commit 跳过），Buildkite 的 AMD 步一个都没跑。本 PR 改了 `.buildkite/test_areas/monokernels.yaml`，并把 `tests/models/test_dsv41_mono_step_glue.py` 加进 `(MI300) DeepSeek-V4.1 gfx942 Mono Decode Kernels` 步。
- **影响**: 描述中的 MI300 / MI355 CI 结果是作者在本地按 YAML 命令复现的，CI 镜像、runner 和缓存状态与真实 CI 可能不同；YAML 改动本身（依赖路径、pytest 参数）也没有经过 pipeline 解析。
- **行动**: 建议作者请 maintainer 加 `ready` label，并在 MI300 kernels / layers 与 MI355 numerics 步全绿后再合入。

**⚠️【兼容性】step glue 对 gfx942 所有 `--monokernel` 部署默认打开，只有 TP8 MI300X 做了服务级验证** `[已验证]`
- **问题**: `mono/glue.py:21-26` 的 `step_glue_on()` 现在等于 `monokernel_cdna3_or_4()`，不区分 TP、`VLLM_BATCH_INVARIANT` 和 GPU 型号；`rocm.py:536-545` 同时让 gfx942 打开 `supports_draft_decode_metadata_update` 并注册 warmup。因此 gfx942 TP4、TP8 batch-invariant、MI325X 部署的 Python launch 序列、draft metadata 刷新方式和 DSpark `sampled_rows` 都改变了。
- **影响**: 作者的服务级对照（32 prompt 文本一致、8 并发接受率 48.8%）只在 8x MI300X TP8 上做；TP4 只有 CI 4-GPU 的 `test_mono_decode_matches_the_model` 一项模型级测试，描述的 Coverage 明确写了「Not run: MI325X, TP2, adaptive verification, serving at TP4」。若 glue 在这些配置下有差异，会表现为输出变化或 graph 内 metadata 错误，而不是报错。
- **行动**: 建议作者补一次 gfx942 TP4 `--monokernel` 的服务对照（与 main 同 seed 文本一致 + 接受率），或者把 gfx942 的 step glue 限制在已验证的 TP8 MI300X 配置，其他配置作为后续 PR 打开。

**⚠️【可维护性】CI 依赖加入整个 `vllm/model_executor/warmup/` 目录，会让无关 PR 触发昂贵的 DSv4.1 mono AMD 步** `[已验证]`
- **问题**: `.buildkite/test_areas/monokernels.yaml:39` 与 `:168` 分别给 `(MI355) DeepSeek-V4.1 Mono Decode Numerics`（mi355_4，40 min 超时）和 `(MI300) ... Mono Decode Kernels` 加了 `vllm/model_executor/warmup/`。该目录有 25 个文件，大部分是 CUDA / 其他模型的 warmup（`deep_gemm_warmup.py`、`flashinfer_*`、`kimi_k3_triton_warmup.py`、`qwen4_exp_qsa_warmup.py` 等），近期提交频繁。
- **影响**: 任何改动这些文件的 PR 都会额外排队跑 DSv4.1 mono 的 MI355 4-GPU 和 MI300 步，占用稀缺的 AMD runner。本 PR 实际只依赖 `jit_warmup.py` 和 `jit_warmup_triton_helper.py`。
- **行动**: 建议作者把依赖收窄为 `vllm/model_executor/warmup/jit_warmup.py` 和 `vllm/model_executor/warmup/jit_warmup_triton_helper.py`。

**📝【正确性】延迟 K2 新增 `hold` 修的生命周期问题在 main 的 gfx950 上同样存在** `[推测]`
- **问题**: `runner.py:921` 起的 `hold` 让延迟发射的 K2 持有调用方 tensor（含每层的 `topk`、`comp`），直到合并 launch 入队。main 的 `_pending` 只存 `data_ptr()`，gfx950 在 merge 宽度下已经走延迟发射。
- **影响**: 如果 main 上这些 tensor 在合并 launch 入队前被释放并被下一层复用，K2 可能读到被覆盖的数据。是否真的发生取决于调用方是否另有引用，本次静态 review 无法确认。
- **行动**: 建议 review 时追问作者：main 的 gfx950 是否真的会出现提前释放；如果会，应在描述中作为 bugfix 单独说明（或拆成独立 PR，便于回溯）。

**📝【可维护性】Key word 公式现在有三份实现** `[已验证]`
- **问题**: 同一套「top-k 压缩 slot | bit 31 + 窗口 slot」规则分别存在于 `keylist._keylist_kernel`（Triton）、K1 的 `front.stage_kt` 和新增的 `back.kt_word`（`attention/back.py:261`）。
- **影响**: 以后改 key 格式（例如压缩比、窗口宽度或 TOPK）时需要同步三处。`test_fast_k2_key_words_match_keylist` 只对照了 Triton 版与 `kt_word`。
- **行动**: 建议作者在三处 docstring 互相引用，并让测试同时覆盖 `stage_kt`，或说明为何 `stage_kt` 已被其他测试覆盖。

**📝【性能】新增 warmup 注册在 gfx950 上也生效，冷启动编译时间未量化** `[已验证]`
- **问题**: `rocm.py:541-545` 对每个 `--monokernel` builder 注册两个 kernel 的 warmup，共约 6 + 12 个 Triton 变体，gfx950 也包括在内。在 gfx950 上 `ONE_PROGRAM_ROWS = 8`，`num_tokens` 16 / 32 两档都会落到相同的 `TILE_ROWS` 变体，有重复。
- **影响**: 冷缓存（新容器）下每个 rank 启动时间增加，增量未知。
- **行动**: 建议作者给出 gfx950 / gfx942 冷缓存下的启动时间变化，并考虑按架构裁剪 `WarmupChoices`。

**📝【测试】gfx942 fast build 没有 CI 覆盖** `[已验证]`
- **问题**: 390 个变化的 build 全部属于 8x MI300X fast build，而 `.buildkite` 中没有 `mi300_8` 设备，TP8 用例在 MI300 runner 上被 skip。合并 launch 在整模型层面只靠作者本地的服务文本对照验证。
- **影响**: 后续 PR 改动 mono kernel 时，fast build 的逐位一致性回归不会被 CI 发现。作者已在描述中说明这一限制。
- **行动**: 建议作者在 README 或 tracker 中记录 fast build 需要的手工验证命令（`test_mono_fast_build_matches_main_942`），并在有 8x MI300X CI 资源后加入。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**：kernel 改动设计严谨，逐位一致的证据和性能散布分析都很充分，但 AMD CI 尚未运行，step glue 对 gfx942 TP4 / batch-invariant / MI325X 的默认开启缺少服务级验证，CI 依赖范围也需要收窄。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/models/deepseek_v41/amd/mono/glue.py:21-26` — ⚠️ comment

```text
This turns the step glue on for every gfx942 --monokernel deployment, including TP4, VLLM_BATCH_INVARIANT and MI325X, and rocm.py also enables the in-graph draft metadata update there. The serving checks in the description (identical texts, acceptance rate) are all on 8x MI300X TP8, and the Coverage section lists TP4 serving and MI325X as not run. Could you add a short TP4 --monokernel serving comparison against main (same seed, texts and acceptance rate), or limit the gfx942 glue to the validated TP8 MI300X configuration for now?
```

**C2** `.buildkite/test_areas/monokernels.yaml:39-40` — ⚠️ comment

```text
Adding the whole vllm/model_executor/warmup/ directory as a source dependency means any change to unrelated warmup files (deep_gemm, flashinfer, kimi_k3, qwen4_exp, ...) will trigger the DSv4.1 mono MI355 4-GPU step and the MI300 kernels step. This PR only uses jit_warmup.py and jit_warmup_triton_helper.py. Could you narrow both entries (here and in the MI300 kernels step) to those two files?
```

**C3** `vllm/models/deepseek_v41/amd/rocm.py:536-545` — ⚠️ comment

```text
These warmup registrations also run on gfx950, where num_tokens 16 and 32 fall into the same TILE_ROWS variant. Could you share how much cold-cache startup time the extra variants add on gfx942 and gfx950, and consider trimming the WarmupChoices per architecture?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Nice work: the kernel changes only reorder which CTA or tile handles each token, and the bit-exact digests against main plus the leg-to-leg scatter analysis make the interactivity gain convincing. Before merge, I'd like to see the AMD Buildkite steps run (the PR has no ready label yet), a short TP4 --monokernel serving check or a narrower gate for the gfx942 step glue, and the warmup CI dependency narrowed to jit_warmup.py and jit_warmup_triton_helper.py. Changes needed before merge, but the direction looks good.
```
