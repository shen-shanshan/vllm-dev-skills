---
pr: 75800
repo: vllm-project/vllm
head_sha: 68f93a3e4dc27fe20931dd7eb922548f0989024f
verdict: needs-work
reviewed_at: 2026-12-28T03:00:57Z
skill: vllm-rocm-pr-review
---

# PR #75800: [ROCm][Perf][DSv4.1] Mono: faster first token on gfx942 (MI300X)

> **Author**: @amd-Wang-TianLe | **State**: OPEN（已获 @dllehr-amd APPROVE，等待 `.buildkite` 维护者审批） | **Date**: 2026-12-19
> **Branch**: `perf/dsv41-mono-gfx942-replay-parts` → `main` | **Labels**: rocm, ready, ci/build, deepseek
> **Changes**: +1821 -94 lines across 20 files | **ROCm 相关性**: 部分相关（主体是 gfx942 专属路径；`nvidia/model_state.py`、`decoder_replay_layers.py`、`jit_warmup_triton_helper.py` 为 CUDA/ROCm 共享文件，W4A16 MoE warmup 作用于所有选中该 experts 的 ROCm 模型）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

本 PR 针对 DeepSeek-V4.1-Flash 在 8×MI300X（gfx942，TP8，`--monokernel`，`mi300x_agentx` preset）上的首 token 延迟（TTFT）做两件事：(1) 让"结束 prompt 的那个 prefill step"中 decoder 侧 SWA bounded replay 的 128 行 replay batch，改为切成 4 个 32 行的 decode-only step，走已经加载好的 mono decode layers（每层 2 次 launch），替代 eager 路径上每层约 33 次 launch；(2) 在启动时的 kernel warmup 中预编译 aiter W4A16 routed experts、mHC pre-mix 和 top-k packing 共 5 个 Triton kernel 的所有 token-count 变体，消除服务过程中 1–2.5 s 的 JIT 编译卡顿。第 1 项不保证 bit-exact（replay 行由 decode kernel 计算），第 2 项不改变任何数值。

## 2. 背景与动机 (Background & Motivation)

- MI300X preset 使用 `FULL_DECODE_ONLY` + `VLLM_USE_BREAKABLE_CUDAGRAPH=0`（gfx942 上 piecewise capture 会 segfault），因此 prefill step 全部 eager 运行，host launch 是瓶颈：一个 prefill step 无论 130 还是 8191 个新 token 都约 135 ms，其中接近一半是 #62384 引入的 SWA bounded replay（layer 20–39 对每个请求的最后 128 行再跑一遍）。
- 远离 prompt 末尾的 chunk 只 replay 1 行/请求，已经走 mono decode layers（<1 ms）；只有结束 prompt 的 chunk replay 128 行，走 eager 路径（约 60 ms host 时间）。
- 冷启动容器上，一小时 AgentX 流量里每个 rank 会在服务中编译 54–60 个 Triton 变体（`_combined_routing` 28/35、`_mhc_pre_mix_kernel` 11/10 等），约 1/10 的请求首 token 等待超过 1 s。
- PR 是 MI300X DSv4.1 工作的"首 token"半边；decode 半边是 #75980。PR 正文逐一说明了与 #71704、#65512、#73161、#70447、#65013、#72986、#71594、#71572、#72269、#69592、#73618 的关系，不重复。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 文件 | 改动 |
|------|------|------|
| Replay 框架（共享） | `vllm/models/deepseek_v41/decoder_replay_layers.py` | `ReplayBatch` 新增 `parts` 字段；新增 `run_parts()`（逐 part 在各自 forward context 下跑完全部 replay 层）和 `aligned()`（非 16B 对齐的 view 复制一份） |
| Model state（CUDA/ROCm 共享） | `vllm/models/deepseek_v41/nvidia/model_state.py` | 把 replay batch 的 forward context 构建抽成 `_replay_forward_context()`；新增 hook `_replay_parts()`（基类返回 None）；有 parts 时不再构建整批 attention metadata |
| ROCm model state | `vllm/models/deepseek_v41/amd/model_state.py` | `split_replay_rows()` 切分算法；`_replay_part_rows` gate；`_replay_parts()` / `_iter_replay_parts()` 按 part 切 `InputBatch` 并临时改 builders 的 `decode_threshold`；`capture_inner_cudagraphs()` 之后用 dummy prefill 跑一次 parts 来 JIT 预热 |
| Warmup 基础设施（共享） | `vllm/model_executor/warmup/jit_warmup_triton_helper.py` | 新增 `triton_compile_only()` 上下文：临时替换 `JITFunction.run`，让 launch 变成 compile-only |
| W4A16 MoE warmup（ROCm 全模型） | `warmup/rocm_aiter_mxfp4_w4a16_moe_warmup.py`（新）、`warmup/kernel_warmup.py` | 对每个 `AiterW4A16ExpertsMonolithic`（非 DP/EP）层几何，token 数从 `max_num_batched_tokens` 扫到 1，compile-only 调用 aiter wrapper |
| mHC pre-mix warmup | `warmup/rocm_mhc_pre_mix_warmup.py`（新）、`vllm/_aiter_ops.py`、`amd/model.py` | `MHCPreMixKernel` owner；`rocm_aiter_ops.mhc_pre_delayed_config()` 抽出 aiter split-k/tile 选择，运行时与 warmup 共用 |
| top-k packing | `amd/ops/topk_pack.py`、`amd/rocm.py` | `TopkPackKernel` owner，预热 1–16 行的 row block；`block_size` 加入 `do_not_specialize` |
| CI | `.buildkite/test_areas/monokernels.yaml` | MI300 4-GPU step 增加 2 个 source dependency，MI355 kernel step 增加 1 个并 deselect `test_topk_pack_warmup` |
| 测试 | 8 个测试文件 | 真实路径端到端测试 `test_mono_replay_batch_runs_by_parts`、stand-in 测试、decode-meta 测试、warmup 覆盖测试、`triton_compile_only` launcher 测试 |
| 文档 | `amd/mono/README.md` | 说明 gfx942 replay by parts 的适用条件 |

### 3.2 架构 / 流程图

**Replay batch 的分派（prompt 结束的 eager prefill step）**

```mermaid
flowchart TD
    A[_prepare_replay_batch<br/>eager prefill step] --> B{需要 replay batch?}
    B -- 否 --> Z[无 replay]
    B -- 是 --> C{有 replay CUDA graph<br/>或 cudagraph_mode != NONE?}
    C -- 是 --> W[整批: _replay_forward_context<br/>run_layers 或 run_graph]
    C -- 否 --> D[_replay_parts hook]
    D --> E{ROCm 子类<br/>_replay_parts_warm?}
    E -- 否 / CUDA 基类 --> W
    E -- 是 --> F{split_replay_rows<br/>只有最后一个请求超过 decode 行数<br/>32 ≤ last ≤ window?}
    F -- 否 --> W
    F -- 是 --> G[parts: 4 × 32 行<br/>第一个 part 带上同 step 的 decode 请求<br/>最后一个 part 往前重叠]
    G --> H[run_parts: 逐 part<br/>override_forward_context<br/>跑完 layer 20-39 再下一个]
    H --> I[mono decode layers<br/>每层 2 次 launch]
```

**Gate 条件（`_replay_part_rows` 返回 32 的前提）**

```mermaid
graph LR
    G1[--monokernel + gfx942<br/>ops.enabled] --> OK[part_rows = 32]
    G2[非多模态输入] --> OK
    G3[未开 adaptive verification] --> OK
    G4[max_num_seqs × decode 行数 ≥ 32] --> OK
    G5[layer 20-39 都有完整 mono 层<br/>非 ffn_only / 非 SP / TP4 或 TP8<br/>无 DP/EP] --> OK
    G6[JIT warmup 开启 + 有 graph capture<br/>dummy prefill 已跑过 parts] --> OK
```

**启动 warmup 时序**

```mermaid
sequenceDiagram
    participant W as Worker
    participant KW as kernel_warmup
    participant JIT as JIT registry
    participant MoE as W4A16 MoE sweep
    participant MS as RocmModelState
    W->>KW: kernel_warmup()
    KW->>JIT: warmup()（含 MHC_PRE_MIX / TOPK_PACK 新注册）
    KW->>MoE: triton_compile_only(): n = max_tokens..1<br/>每个层几何 × routing 类型
    Note over MoE: 只编译不运行，冷缓存 ~100 s/rank @8192
    W->>MS: capture_inner_cudagraphs()（profiling + 正式各一次）
    MS->>MS: dummy prefill 的 replay batch 按 parts 跑一次<br/>_replay_parts_warm = True
```

### 3.3 关键实现细节

- **切分算法** `split_replay_rows(kept_lens, part_rows, decode_rows, window)`：要求除最后一个请求外其他请求都 ≤ decode 行数且总数 < 32，最后一个请求行数在 `[max(32, decode_rows+1), window]`；第一个 part = 其他请求全部 + 最后请求的前 `32 - whole` 行，之后每 32 行一个 part，最后一个 part 往前重叠以保持固定宽度。
- **重叠行的正确性**：重叠行用相同输入重算，SWA KV / compressed records / index keys 都是原位写入，`run_parts` 用后一个 part 的输出覆盖 `buf[lo:hi]`。
- **Part 的 metadata**：从 replay batch 的 device tensor 切片（无 CPU/GPU 同步），`seq_lens[-1] -= later` 把最后请求的序列截到本 part 末尾；构建期间把带 `decode_threshold` 属性的 builders 临时改成 32，`finally` 中恢复。
- **CUDA 侧等价性**：`_replay_forward_context` 中 `BatchDescriptor(num_tokens=batch.num_tokens_after_padding)` 与原来的 `num_padded` 一致（`_kept_input_batch` 设置 `num_tokens_after_padding=num_padded`）；`dp_metadata`、`cudagraph_runtime_mode` 原样传入；基类 `_replay_parts` 返回 None，CUDA 行为不变。
- **DP 安全**：mono 层在 `data_parallel_size > 1`、EP、EPLB 下不构建（`mono_decode.py:380`），gate 因 `layer.mono is None` 返回 0，所以不会出现不同 DP rank 走不同数量 collective 的情况。
- **`triton_compile_only()`**：替换类属性 `JITFunction.run`，用 ContextVar 让只有当前上下文的 launch 变成 `warmup=True`；要求被包裹代码不依赖输出值、不调用 autotuned kernel。
- **`mhc_pre_delayed_config`**：`get_mhc_pre_splitk(num_tokens, hc_mult * hidden_size)` 与原来的 `hc_hidden_size` 相同，运行时取值不变。
- 无新环境变量、flag 或 config 字段。

## 4. 涉及的技术原理 (Technical Principles)

- **SWA bounded replay（#62384）**：DSv4.1 后半部分层（20–39）只需要最近 window（128）行的 KV。长 prompt 分块 prefill 时，前半部分层对全部行计算，后半部分层只对每个请求末尾的若干行"replay"。prompt 结束的 chunk 需要 replay 128 行，其他 chunk 只需 1 行。
- **Mono decode layers**：DSv4.1 在 gfx942 上的 FlyDSL 融合 decode 层，把整层压成 2 次 launch，支持最多 42 行的 decode-only step（DSpark 下一个请求最多 6 行）。本 PR 把 prefill 的 replay 行当作"decode token"喂给它，数值上等同于这些 token 被 decode 时会得到的结果（MoE 激活量化为 MXFP8，而 eager 路径保持 bf16），因此不 bit-exact。
- **Host-bound eager step**：小 batch 的 eager 执行时间由 Python 和 kernel launch 开销决定，而不是 GPU 计算量；减少 launch 次数（33 → 2/层）直接缩短 TTFT。
- **Triton 特化与 JIT warmup**：Triton 对整数参数（==1、%16）、指针对齐等做特化，aiter 会按 token 数选 tile size / split-k，导致同一 kernel 在服务时遇到新 token 数就重新编译（1–2.5 s）。vLLM 的 `VllmTritonJitKernel` 机制在启动时按 compile key 预编译；对 vLLM 不掌控 launch 参数的 aiter wrapper，本 PR 用 compile-only 方式直接调用 wrapper。

## 5. 评论区讨论亮点 (Discussion Highlights)

- @dllehr-amd 已 APPROVE（"Thanks for addressing my concerns"）；PR 正文提到第 4 个 commit 来自 review：把 mHC pre-mix kernel 的 warmup owner 从共享的 `kernels/mhc/triton.py` 移到 `warmup/rocm_mhc_pre_mix_warmup.py`，共享 kernel 文件零改动。
- CI 历史：唯一红色 step `(B200) Distributed Preload with Mooncake Store` 被作者证明在 main 上同样失败（#76857，后由 #76859/#76874 修复）。当前 head `68f93a3e4d` 的 323 个 check 中 322 pass、1 skip。
- 12-24 merge main 时与 #76311 冲突（`DeepseekV41AttnMetadata` 重命名），作者在 8×MI300X 上重新跑了 `runs_by_parts`、stand-in、mHC、warmup 测试；未重跑整个 8-GPU `test_dsv41_mono_numerics.py` / `test_dsv41_mono_layers.py`。
- 12-27 作者请 @khluu 审批 `.buildkite` 的 5 行改动，目前只差 vllm-ci-maintainers 的批准。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 数值非 bit-exact | Medium | replay 行改由 mono decode kernel 计算（MXFP8 MoE 激活）；GSM8K、RULER、GPQA-Diamond 32 seeds（-0.19 pt，95% CI -0.60..+0.21）均未见损失，论证充分 |
| 其他 ROCm 模型启动变慢 | Medium | 见 §7「W4A16 MoE 预编译作用于所有 ROCm W4A16 模型」 |
| 依赖 Triton 内部接口 | Low | 见 §7「`triton_compile_only` 依赖 `JITFunction.run` 内部签名」 |
| 共享 builder 状态被临时修改 | Low | `decode_threshold` 在 `try/finally` 中改回；单线程 metadata 构建下安全 |
| CUDA 回归 | Low | `nvidia/model_state.py` 为纯重构，已核对等价；B200 等 CUDA CI 通过 |
| 测试覆盖 | Low | TP8 用例不在 CI（无 8 卡 MI300 池），作者本地跑过；DSpark draft 真实路径和"多行 decode + prompt 结束"混合 step 只在服务器上验证 |
| 性能数字可追溯性 | Low | 所有 AgentX / TTFT 数字来自作者本地运行，没有 CI artifact；首表 c1 P90 Interactivity -10.3% 需要结合正文的同请求配对分析才能理解 |
| 可维护性 | Low | `amd/model_state.py` 新增约 250 行切片逻辑，手工 `replace(InputBatch, ...)` 的字段列表在 `InputBatch` 新增字段时可能漏改 |

---

## 7. Review 意见 (Findings)

| 意见类型 | 🔴 | ⚠️ | 📝 |
|---------|----|----|----|
| 性能 | 0 | 1 | 1 |
| 可维护性 | 0 | 0 | 2 |
| 正确性 | 0 | 0 | 1 |
| 注释/文档 | 0 | 0 | 1 |

**⚠️【性能】W4A16 MoE 预编译作用于所有 ROCm W4A16 模型，冷启动增加约 100 s/rank 且无单独开关** `[已验证]`
- **问题**: `kernel_warmup.py:355-357` 在 ROCm 上对所有模型调用 `rocm_aiter_mxfp4_w4a16_moe_warmup`，只要 routed experts 是 `AiterW4A16ExpertsMonolithic`（oracle 中 `AITER_TRITON_MXFP4_BF16` 后端，DeepseekV4 / DeepSeekV3 / MiniMax2 等 routing 及默认 softmax routing 都会走到）且非 DP/EP 就会触发。`rocm_aiter_mxfp4_w4a16_moe_warmup.py:83` 对每个层几何把 token 数从 `max_num_batched_tokens` 扫到 1。PR 自测数据：8192 tokens 冷缓存 99–110 s/rank（108 个变体），DSv4.1 worker 冷启动 557/563 s → 644 s；host 时间与 `max_num_batched_tokens` 线性相关。唯一的关闭方式是关掉整个 JIT warmup。
- **影响**: 使用该后端的其他 ROCm 模型（例如走 aiter Triton W4A16 的 GPT-OSS / MiMo / MiniMax 部署）会无感知地多出约 1.5 分钟冷启动；`max_num_batched_tokens` 设得更大时（16k/32k）编译变体和扫描时间进一步增加。PR 只在 DSv4.1 上测量了收益和代价，其他模型的启动代价和收益都没有数据。
- **行动**: 建议作者 (a) 在 PR 描述中明确列出受影响的模型/后端，并至少测一个非 DSv4.1 的 W4A16 模型（如 GPT-OSS on MI300X）的冷启动时间变化；或 (b) 把 sweep 限定在 DSv4.1（或 monokernel 部署）上，或提供一个独立开关，让其他模型自己选择是否承担这部分启动开销。

**📝【可维护性】`triton_compile_only()` 依赖 Triton `JITFunction.run(grid=, warmup=)` 的内部签名，并替换进程级类属性** `[已验证]`
- **问题**: `jit_warmup_triton_helper.py:261-284` 临时把 `triton.runtime.jit.JITFunction.run` 替换为 `compile_or_run`，依赖 `kernel[grid](...)` 走 `self.run(grid=..., warmup=False, ...)`。ContextVar 保证其他线程照常 launch，但如果两个线程同时进入该上下文，后退出的那个会把类属性还原成前者的 wrapper（退出顺序不是 LIFO 时）。
- **影响**: 若未来 Triton 改了 launch 入口（例如绕过 `run` 的快速路径），compile-only 会退化成在 `torch.empty` 的未初始化输入上真实运行 aiter routing/GEMM，可能在启动时出现非法访存；不过 `test_jit_warmup_triton_launcher.py` 和 `test_rocm_aiter_mxfp4_w4a16_moe_warmup.py`（warmup 后真实跑 1–264 个 token 不再编译）会在 Triton 升级时报出来。
- **行动**: 建议作者在 docstring 中注明这是单线程启动期专用、不可并发嵌套，并在 Triton 版本升级的检查清单里提到这个 patch 点。

**📝【性能】`_topk_pack_kernel` 把 `block_size` 加入 `do_not_specialize`，改变了生成代码** `[已验证]`
- **问题**: `topk_pack.py:43` 新增 `block_size` 到 `do_not_specialize`。PR 描述称"kernel bodies and the values passed at launch are unchanged"，数值确实不变，但 Triton 不再按 `block_size % 16 == 0` 特化，生成的 ISA 会不同（失去对 `/ block_size`、`% block_size` 的整除优化）。
- **影响**: 该 kernel 在 gfx942 mono decode 路径的每个 decode step 都会跑；影响大概率可以忽略，但 #75980 等后续 PR 的 decode step 时间对比会受其影响。
- **行动**: 建议作者在描述中说明这一点（为了让 warmup key 与 `block_size` 无关），并给出 decode step 中该 kernel 前后的耗时，证明没有回归。

**📝【正确性】临时修改共享 metadata builder 的 `decode_threshold` 只覆盖有该属性的 builder** `[推测]`
- **问题**: `amd/model_state.py` 的 `_iter_replay_parts` 只把带 `decode_threshold` 属性的 builders（indexer、sparse SWA）临时改成 32；用 `reorder_batch_threshold` 判定 decode 的 builders（如 `sparse_mla_attention.py:577` 一类）不会被改，32 行的 part 在这些 builder 中会被当作 prefill。
- **影响**: 如果 mono 层完全不读这些 builder 的 metadata 则无影响（端到端测试和精度结果支持这一点）；但这种隐式依赖会让以后的 builder 改动很难排查。
- **行动**: 建议 review 时追问：replay 层用到的每个 metadata builder 在 32 行 part 下各自走 decode 还是 prefill 分支，并在 `_replay_split_builders` 旁加一句注释说明为什么其他 builder 不需要切换。

**📝【可维护性】`_iter_replay_parts` 手工列出 `InputBatch` 字段做 `dataclasses.replace`** `[已验证]`
- **问题**: `amd/model_state.py` 中 `part_batch = replace(kept_batch, ...)` 手工切了 14 个字段（`req_ids`、`idx_mapping_np`、`query_start_loc`、`seq_lens`、`positions`、`prompt_lens` 等），其余字段（如 `is_padding`、`pcp`、各类 per-token 张量）沿用整批的值。
- **影响**: 以后 `InputBatch` 新增按请求或按 token 的字段时，这里不会报错，但会给 part 带上错误长度的数据。目前 stand-in 测试覆盖了已有字段。
- **行动**: 建议作者加一个测试，断言 `InputBatch` 的字段集合与本函数处理过的字段集合一致（新增字段时强制更新），或把切片逻辑放到 `InputBatch` 自身的方法里。

**📝【注释/文档】首表 c1 的 P90 Interactivity -10.3% 容易被误读** `[已验证]`
- **问题**: PR 描述顶部的 leaderboard 表中 concurrency 1 的 P90 Interactivity 为 651.5 → 584.2（-10.3%），解释（两个 leg 服务的请求集合不同，同请求配对为 -1.0%）在表格下方一大段文字里；描述整体约 480 行。
- **影响**: 下游维护者或 #75980 的读者可能把它当成 decode 回归。
- **行动**: 建议作者把同请求配对的结果直接放进首表（或作为额外一行），并把较长的实验细节收进 `<details>`。

> 已检查未发现问题：CUDA 侧 `nvidia/model_state.py` 重构等价（`num_tokens_after_padding == num_padded`、`dp_metadata` / `cg_mode` 原样传递）；DP/EP/EPLB 下 mono 层不构建，gate 关闭，不会出现跨 DP rank collective 数量不一致；`mhc_pre_delayed_config` 与原 split-k / tile 选择逐值等价；parts 切片不引入 CPU/GPU 同步；CI 当前 head 322 pass / 1 skip。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**（较轻）。replay-by-parts 的设计和数值论证非常扎实，CUDA 共享路径为等价重构。唯一需要处理的是 W4A16 MoE 预编译的作用范围：它让所有使用 aiter Triton W4A16 experts 的 ROCm 模型都多出约 100 s/rank 的冷启动，但没有其他模型的测量数据，也没有单独开关。补上数据或收窄范围后即可合入。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/warmup/kernel_warmup.py:355-357` — ⚠️ comment

```text
This sweep runs for every ROCm model whose routed experts are AiterW4A16ExpertsMonolithic (the AITER_TRITON_MXFP4_BF16 backend), not only DeepSeek-V4.1. By your own numbers it adds about 100 s per rank on a cold Triton cache at 8192 tokens, grows linearly with max_num_batched_tokens, and can only be turned off together with the whole JIT warmup. Could you either measure the cold-start change on one non-DSv4.1 W4A16 model (e.g. GPT-OSS on MI300X) and list the affected backends in the description, or scope the sweep to the deployments that need it (DSv4.1 / --monokernel) or behind a separate switch?
```

**C2** `vllm/models/deepseek_v41/amd/ops/topk_pack.py:43` — ⚠️ comment

```text
Adding block_size to do_not_specialize keeps the values the same, but Triton no longer specializes it as a multiple of 16, so the generated code for this per-decode-step kernel changes. Could you mention this in the description and include the kernel's time in a decode step before and after, so it is clear the warmup key change does not cost decode time?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the careful work. Running the prompt-ending replay batch as 32-row decode-only steps through the mono layers is well argued, and the GPQA run over 32 seeds shows no accuracy loss. The shared model_state refactor is equivalent on CUDA, and DP/EP setups keep the old path. One change is needed before merge: the W4A16 MoE warmup sweep runs for every ROCm model using AiterW4A16ExpertsMonolithic and adds about 100 s per rank on a cold cache. Please either measure it on another model or scope it to the deployments that need it.
```
