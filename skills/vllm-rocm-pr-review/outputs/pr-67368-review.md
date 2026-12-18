---
pr: 67368
repo: vllm-project/vllm
head_sha: fcc3b847099b820d42430526d080a5601828fc4b
verdict: needs-work
reviewed_at: 2026-12-18T04:13:46Z
skill: vllm-rocm-pr-review
---

# PR #67368: [ROCm][Perf][DSv4.1] Compute the indexer head weights inside the MXFP4 Q quant launch

> **Author**: @okorzh-amd | **State**: OPEN | **Date**: 2026-11（最后一次 CI 2026-12-17）
> **Branch**: `okorzh/dsv41-idx-q-fuse` → `main` | **Labels**: rocm, ready, deepseek, quantization
> **Changes**: +615 -53 lines across 10 files | **ROCm 相关性**: 部分相关（主体是 ROCm/gfx950 路径；共享文件 `deepseek_v41/attention.py` 和 NVIDIA `ampere/indexer.py` 各改了一个签名）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
> Review 基于 head `fcc3b847`，它是 CI bot 把 main（`c3ebe41157`，第二个父提交，已确认在 upstream/main 上）合入作者提交 `7da73facd6`（第一个父提交）得到的 merge commit。PR 的净改动按 `git diff fcc3b847^2 fcc3b847` 读取。静态审查，未运行 PR 代码。

---

## 1. 总结 (Summary)

DeepSeek-V4.1 在 ROCm（gfx950，MXFP4 indexer cache）上，每个 indexer 层要先单独跑一次 `weights_proj`（`[T, 5120] x [5120, 32]` bf16 GEMM），再调用 aiter 的 `q_rope_mxfp4_quant` 做 query 的 RoPE + MXFP4 量化。本 PR 把 aiter 的这个 Triton op 移植到 vLLM（新文件 `rocm_mxfp4_indexer_q.py`），并让它在同一个 launch 里顺带算出 per-head weights（每个 program 2 个 head、1 个 wave、K 按 1024 展开 5 次）。行数 ≤ 128 时，三个 ROCm 调用点（`_forward_csa2_full`、`_forward_csa2_reindex`、`--monokernel` 的 `index_select.select`）都跳过单独的 `weights_proj`。作者给出的微基准：7 行时每 step（8 层）省 12.8 µs（冷权重）；与 #67366/#67367 叠加的 e2e 中，TP8 C1 ITL p50 −61.6 µs（−1.24%）；单独 A/B 的 GSM8K 和 RULER NIAH 没有精度变化。

## 2. 背景与动机 (Background & Motivation)

- 低并发 decode（TP8 C1 + DSpark k=6，每 step 7 行）主要受 launch 数量限制。每层的 `weights_proj` 只有 32 个输出列，单独 launch 很不划算。作者实测 main 上这个 GEMM 在 6–9 行时走 split-K，结果既不是正确舍入，也不可复现。
- aiter 侧有对应 PR ROCm/aiter#8244，它给 `q_rope_mxfp4_quant` 加了同样的投影（`hidden`、`weights_proj`、`proj_block_k` 参数）。@tuukkjs 问能不能直接用 aiter 的版本。作者实测后认为 aiter 的 launch（每个 program 4 个 head、K 循环不展开）在冷权重下比 main 还慢，所以先保留移植版，把 launch 改动提给 aiter，等 vLLM pin 到包含投影的 aiter 版本后再切换。作者当时说 "vLLM main also still pins v0.1.29.post1, which has no projection"。这一点已经过时，见 §7。
- 精度：作者把本 PR 单独和它的 main base 做了 A/B（TP8 `--monokernel` C1 和 DP8 C128），GSM8K-1319 和 RULER NIAH 32K/64K/128K 都没有下降，McNemar p ≥ 0.125。
- @dllehr-amd 要求列出 launch 尺寸。作者补充了 "Launch sizes" 一节：program 形状是编译期常量，grid 为 T × 16，与 ISL 无关；超过 128 行时退回 main 的两次 launch。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 文件 | 改动 |
|------|------|------|
| 新 kernel | `vllm/v1/attention/ops/rocm_mxfp4_indexer_q.py`（+305，新文件） | aiter v0.1.28.post1 `q_rope_mxfp4_quant` 的移植（RoPE、ceil-scale MXFP4 量化、gfx950 `v_cvt_scalef32_pk_fp4_f32` 打包），新增 `PROJECT` 分支：fp32 累加 `hidden @ weights_proj.T`，舍入到 hidden 的 dtype 后乘 scale；`can_project_weights()` 检查 dtype/stride/shape/K % 1024 |
| op 封装 | `vllm/v1/attention/ops/rocm_paged_mxfp4_indexer.py`（+31/−9） | 去掉 aiter `q_rope_mxfp4_quant` 的导入（K store 仍用 aiter）；新增 `ROCM_MXFP4_Q_PROJECT_MAX_ROWS = 128` 和 `rocm_mxfp4_indexer_q_projects_weights()`（排除 `VLLM_BATCH_INVARIANT`）；`rocm_mxfp4_indexer_q_quant` 增加关键字参数 `hidden_states` / `weights_proj`，传了 weights 时忽略这两个参数 |
| ROCm indexer | `vllm/models/deepseek_v41/amd/rocm.py`（+45/−13） | `DeepseekV41RocmMxfp4Indexer.projects_weights()`（LoRA 包装时为 False）；`forward_q` 在没有 weights 且不投影时自己跑 `weights_proj`；`_forward_csa2_full` 投影时 aux stream 1 不跑任何东西；`_forward_csa2_reindex` 投影时只跑 `_fused_wqa_wkv_gemm` |
| mono decode | `vllm/models/deepseek_v41/amd/index_select.py`（+1/−2） | `queries()` 不再先算 weights，改为把 `normed` 传给 `forward_q` |
| 共享基类 | `vllm/models/deepseek_v41/attention.py`（+8/−1） | `DeepseekV4Indexer.projects_weights()` 返回 False；`forward_q` 增加可选参数 `hidden_states`，weights 为 None 时自己跑 `weights_proj` |
| NVIDIA | `.../nvidia/specialized_decode/ampere/indexer.py`（+5/−1） | `AmpereIndexer.forward_q` 签名和 fallback 与基类保持一致 |
| DSv4 | `vllm/models/deepseek_v4/amd/rocm.py`（+1/−1） | 只改注释；但它调用的 `rocm_mxfp4_indexer_q_quant` 现在走移植版 |
| 测试 | `tests/kernels/attention/test_rocm_paged_mxfp4_indexer.py`（+52）、`tests/kernels/test_compressor_kv_cache.py`（+56/−15）、`tests/models/test_dsv41_mono_decode.py`（+111/−11） | 与 aiter op 的逐位比较 + 投影误差界 + 行独立性；stream 顺序测试加 `projects` 参数；gate 与调用点的 mock 测试 |

### 3.2 架构 / 流程图

gate 与三个调用点：

```mermaid
flowchart TD
    A["indexer.projects_weights(hidden)"] --> B{"DeepseekV41RocmMxfp4Indexer?"}
    B -- "否（基类 / Gfx942Indexer / CPU / NVIDIA）" --> N["False：与 main 相同"]
    B -- 是 --> C{"weights_proj 是 LoRA 包装?"}
    C -- 是 --> N
    C -- 否 --> D{"非 BATCH_INVARIANT 且 T ≤ 128 且 can_project_weights"}
    D -- 否 --> N
    D -- 是 --> P["True"]
    subgraph 调用点
      csaFull["_forward_csa2_full：akr kv_score 优先；否则 projects → aux1 = None"]
      csaReindex["_forward_csa2_reindex：projects → 只跑 _fused_wqa_wkv_gemm"]
      monoSelect["index_select.select（monokernel）：weights 恒传 None"]
    end
    P --> Q["forward_q(weights=None, hidden)"]
    N --> R["forward_q(weights=GEMM 结果)"]
    Q --> S{"forward_q 内部再次判断 projects_weights"}
    S -- True --> K["移植版 kernel：PROJECT=True，一次 launch 输出 q/scale/weights"]
    S -- False --> G["forward_q 自己跑 weights_proj，再量化"]
    R --> quantPlain["移植版 kernel：PROJECT=False（DSv4 也走这里）"]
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

- **gate 在一次调用里自洽**：调用点和 `forward_q` 对同一个 `hidden_states` 各判断一次 `projects_weights`，条件只依赖 shape/dtype/stride/env，不会出现两边结论不同的情况。即使不同，也只会退回 `forward_q` 内部的 `weights_proj`，不会漏算或重复算 weights。
- **数值顺序与 main 一致**：main 是 bf16 GEMM 输出，然后 aiter op 内 `w.to(fp32) * (softmax_scale * n_head**-0.5)`。移植版是 fp32 累加 → `.to(hidden dtype)` → `.to(fp32) * weights_scale`，scale 的乘积也相同（`rocm_mxfp4_indexer_q_quant` 未改）。差别只在 GEMM 内部的累加顺序和 split-K。
- **launch 形状**：投影时固定 `BLOCK_H=2`、`num_warps=1`、`BLOCK_K=1024`，用 `tl.static_range` 展开 K；不投影时用与 aiter 相同的 `_launch_config`。grid 为 `(T, cdiv(H, BLOCK_H))`，按 token 切分，不需要行掩码；head 掩码覆盖 H 不是 2 的倍数的情况。
- **输入约束**：`can_project_weights` 要求 2D、`stride(1)==1`（行 stride 任意）、bf16/fp16、两者同 dtype、`weights_proj.shape == (H, K)`、`K % 1024 == 0`；`q_rope_mxfp4_quant` 在投影时还会检查 `hidden.shape[0] == T`，不满足就抛 `ValueError`。
- **CUDA 路径**：基类 `forward_q` 的新分支只在 weights 为 None 时执行。CUDA 上唯一的调用点 `DeepseekV4Indexer.forward`（`attention.py:1734`）总是传 weights；`AmpereIndexer.forward_q` 同理；`HopperIndexer` 不覆盖 `forward_q`。`projects_weights` 只在 ROCm 文件里被调用。

## 4. 涉及的技术原理 (Technical Principles)

- **DeepSeek sparse indexer**：每层用一个轻量的 MQA（32 个 head，head_dim 128）给已压缩的 KV 打分，选出 top-k。每个 head 的 logit 乘以 per-token 的 head weight（`weights_proj(hidden)`，再乘 `softmax_scale * n_head^-0.5`）后求和。gfx950 上 Q 量化为 MXFP4（e2m1 + 每 32 个值一个 E8M0 scale），由 aiter 的 paged MXFP4 MQA-logits kernel 读取。
- **小 GEMM 融合进逐元素 kernel**：`[T, 5120] x [5120, 32]` 在 T ≤ 128 时是带宽受限的 GEMV，每行要读一次 320 KiB 的权重。把它放进已经按 (token, head 组) 切分的量化 kernel，可以省一次 launch 和一次 weights 的写回/读回，代价是每个 token 都要重读权重。所以只在行数小的时候划算，作者据此设了 128 行上限。
- **E8M0 ceil scale**：`scale = 2^ceil(log2(amax / 6))`，保证不会饱和；`v_cvt_scalef32_pk_fp4_f32` 是 gfx950 指令，一次转换两个 FP4 值。ROCm 上 MXFP4 indexer cache 由 `dsa_indexer_uses_fp4` 限定为 CDNA4，所以这条 inline asm 不会在 gfx942 上编译。
- **多 stream 与 HIP graph**：`execute_in_parallel` 中值为 None 的 aux 槽既不切换 stream，也不记录 done 事件，join 只等待实际启动的 stream。这个行为在 main 的 akr 分支里已经在用（`[akr_compressor_chain, None]`）。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@tuukkjs**：能否用 aiter 0.1.30 的 `q_rope_mxfp4_quant`（ROCm/aiter#8244）替代 vLLM 内的副本？
- **@okorzh-amd** 回复：aiter 的 op 写出的 query 字节相同，weights 只有 bf16 最后一位的舍入差异（每个 launch 4096 个值里最多 3 个）。但冷权重下它在 C1 比 main 还慢（7 行：50.3 vs main 45.9 vs 本 PR 33.1 µs），原因是每个 program 4 个 head、K 循环不展开；改为 1 个 head/program + `tl.static_range` 后可追平。结论是先保留移植版，把 launch 改动提给 aiter，等 vLLM pin 到包含投影的 release 后再切换。数字来自作者本地运行，标为 `[unverified]`。
- **@dllehr-amd**：要求说明 launch 尺寸是否随 batch/ISL 变化，并触发了 `/ci run`。作者补充 "Launch sizes" 一节：每个 program 的形状固定，只有 grid 随 T 增长，与 ISL 无关。
- **CI**：Buildkite #111664（head `fcc3b847`）。`gh pr checks` 显示所有检查通过（仅 "Check format" 为 skipping），build 状态为 blocked（有一个等待手动输入的步骤）。但新 kernel 实际上没有在任何 CI 步骤中执行，见 §7 第一条。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 新 Triton kernel 和 DSv4 量化路径的替换没有 CI 执行 | Medium | 见 §7 ⚠️【测试】 |
| 与 aiter 的重复实现，替换理由已过时，且 DSv4 被顺带改了路径 | Medium | 见 §7 ⚠️【可维护性】 |
| CUDA / gfx942 / 非 MXFP4 路径回归 | Low | 已逐项核对，行为与 main 相同（见 §7 "已核对"） |
| gate 不限定 shape，launch 参数只在 32 head × K=5120 上调过 | Low | 见 §7 📝【设计】 |
| 性能数字无法复现；e2e 只在叠加栈上测过 | Low | 见 §7 📝【性能】 |
| weights 与 main 有舍入差异（6–9 行时约 59% 的值变化） | Low | main 的 split-K 结果本身不可复现；作者单独 A/B 的 GSM8K 与 NIAH 未下降 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 测试 | — | 1 | — |
| 可维护性 | — | 1 | 1 |
| 设计 | — | — | 1 |
| 性能 | — | — | 1 |

另外核对过、**没有问题**的点（不单列 finding）：

- **CUDA 路径不变**：`git grep "def forward_q"` 在 PR head 上只有基类、ROCm MXFP4 indexer 和 `AmpereIndexer` 三处定义；`HopperIndexer`、`DeepseekV41Gfx942Indexer`、`DeepseekV4CPUIndexer`、DSv4 的 `DeepseekV4RocmMxfp4Indexer` 都不覆盖 `forward_q`，签名不会失配。CUDA 上的调用都传入 weights，新分支执行不到。`projects_weights` 只在 `deepseek_v41/amd/rocm.py` 中被调用。
- **gfx942 / monokernel**：gfx942 mono 使用基类 `DeepseekV4Indexer`（`mono_decode.py:611`），`index_select` 传 None 后由基类 `forward_q` 自己算 `weights_proj`，执行顺序和 stream 与 main 相同（gfx942 不 fork，`_side_streams` 只对 `rocm_mxfp4` 返回 stream）。
- **gate 与调用点一致**：同一个 `hidden_states` 判断两次，条件只依赖 shape/dtype/stride/env；DSv4.1 AMD 模型没有 `@support_torch_compile`，不存在 dynamo 对 `shape[0] <= 128` 做特化的问题；CUDA graph 捕获时 T 是固定的 padded 尺寸，回放时 gate 结论不变。
- **weights_proj 的权重**：`ReplicatedLinear(bias=False, quant_config=None)`，因此总是未量化的 bf16 `[n_head, hidden]`，不会被 TP 切分。ROCm 上 `process_weights_after_loading` 只在 gfx11 上做行 padding（`maybe_pad_weight_avoid_cache_aliasing`），这种情况下 `stride(0)` 变大，kernel 用 `proj_stride` 处理；dtype 或 stride 不满足时回退。LoRA 包装被显式排除。
- **scale 一致**：`softmax_scale * n_head**-0.5` 的传递未改；投影值先舍入到 hidden dtype 再乘 scale，与 main 的 "bf16 GEMM 输出 → op 内乘 scale" 顺序相同。
- **stream**：`_forward_csa2_full` 投影时 aux 槽 1 为 None，`execute_in_parallel` 跳过该槽，不记录也不等待 `done[1]`；`hidden_states` 在 start_event 之前已在默认 stream 上就绪，reindex 路径中 aux stream 0 上的 `forward_q` 读取它是安全的。
- **akr 路由**：开启 `kv_score` 路由时，`_forward_csa2_full` 仍优先使用 akr 的 kv_score+weights 单次 launch（weights 非 None，量化封装会丢弃 `hidden_states`），不会重复计算。
- **inline asm**：`v_cvt_scalef32_pk_fp4_f32` 只在 gfx950 上存在，而 ROCm 的 MXFP4 indexer cache 在 `dsa_indexer_uses_fp4` 中要求 CDNA4，否则直接报错。

---

**⚠️【测试】新 Triton kernel（以及 DSv4 换到移植版的路径）在 CI 中没有被执行过** `[已验证]`

- **问题**: 唯一会运行真实 kernel 的测试是 `tests/kernels/attention/test_rocm_paged_mxfp4_indexer.py:918-966` 的 `test_q_quant_matches_aiter_and_projects_weights`，但这个文件在模块级做了 `if get_cdna_version() != 4: pytest.skip("CDNA4-only")`（第 49–50 行）。`.buildkite` 中收集 `tests/kernels/attention` 的 AMD 步骤是 `(MI300) Attention Kernels`（`mi300_1`，gfx942）；MI355 DPX 的同名步骤只存在于 `test-amd.yaml`，本次 build 没有调度。我下载了 build #111664 中 7 个 MI300 Attention Kernels 分片的日志，里面没有出现这个文件的任何用例。`(MI355) DeepSeek-V4.1 Mono Decode Numerics` 中真正启用 MXFP4 indexer 的 `test_dsv41_mono_layers.py` 用例全部 SKIPPED（"not a case of cdna4" / "needs 8 GPUs"）。其余新增测试（`test_select_skips_weights_proj_*`、`test_q_quant_gate_and_given_weights`、csa2 stream 测试）都对量化函数做了 monkeypatch。
- **影响**: 新 kernel 的投影分支、`static_range` 展开、`num_warps=1` 的 launch，以及 DSv4（`deepseek_v4/amd/rocm.py` 的 `_q_rope_quant`）和所有 prefill 调用从 aiter op 换到移植版这件事，都只经过作者本地验证。以后 aiter 升级、Triton 升级或有人修改这个文件，CI 全绿也发现不了 query 字节或 weights 的变化。这个测试与 aiter op 逐位比较、用 fp64 误差界检查投影，本身设计得不错，可惜没有在 MI355 上跑。
- **行动**: 建议作者把 `tests/kernels/attention/test_rocm_paged_mxfp4_indexer.py`（至少 `-k test_q_quant_matches_aiter_and_projects_weights`）加入一个 MI355 步骤，例如 `(MI355) Miscellaneous Kernels` 的显式列表（它已经包含 `test_compressor_kv_cache.py`），并在 PR 中附上一次 MI355 上的运行结果。

**⚠️【可维护性】移植 aiter op 的理由已经过时：main 已 pin 到带投影的 aiter，且非投影路径（含 DSv4）没有必要换成副本** `[已验证]`

- **问题**: 作者在讨论中说 "vLLM main also still pins v0.1.29.post1, which has no projection"。实际上 main 在 #69442（12-04）升级到 v0.1.30.post2，之后是 v0.1.31.post1（PR head 上的 `docker/Dockerfile.rocm_base:12`），upstream/main 现在是 v0.1.32（#74328）。我读了本机安装的 aiter 0.1.31.post1，并从 GitHub 取了 v0.1.32 tag 的 `aiter/ops/triton/rope/q_rope_mxfp4_quant.py` 和对应的 kernel 文件，两者完全相同，都已经有 `hidden` / `weights_proj` / `proj_block_k` 参数，launch 仍是 `_launch_config`（≤ 8192 行时 4 个 head）加不展开的 `range` 循环。因此剩下的理由只有 launch 性能。但 `rocm_paged_mxfp4_indexer.py:211-221` 让**所有**调用都走移植版，包括不投影的情况（DSv4 indexer、> 128 行、akr 已给出 weights），而这些情况下移植版与 aiter 的 kernel 没有性能差别。PR 描述里也没有提到 DSv4 被改到新路径。移植版来自 v0.1.28.post1，已经和 aiter 当前代码不同：例如 `_mxfp4_ceil_scale_from_amax`（`rocm_mxfp4_indexer_q.py:41-45`）没有 aiter 现在的 `MAX_SCALE_E8M0` 参数和 Inf/NaN 分支，打包时也没有 aiter 的非 CDNA4 fallback。
- **影响**: 两份实现会继续分叉，以后 aiter 修复的问题（scale 边界、新架构）不会自动进入 vLLM；DSv4 的用户在没有任何收益的情况下换了量化实现。对后续 "切回 aiter" 的跟踪也失去了条件：条件 "vLLM pin 到有投影的 release" 其实已经满足。
- **行动**: 建议作者 ① 只在投影时调用移植版，不投影时继续用 aiter 的 `q_rope_mxfp4_quant`（这样 DSv4 和大 T 路径与 main 完全一致）；② 更新 PR 描述和文件头注释：写明当前 pin 的 aiter 已有投影，保留副本只是因为 launch 性能，并附上提给 aiter 的 launch 改动 PR 链接和切换条件（例如 "aiter 合入 1 head/program + static_range 后删除本文件"）。

**📝【设计】gate 不限定 shape，而 launch 参数和 128 行上限只在 32 head × K=5120 上测过** `[已验证]`（其他 shape 的性能影响为 `[推测]`）

- **问题**: `can_project_weights`（`rocm_mxfp4_indexer_q.py:292-305`）接受任意 `n_head` 和任意 1024 倍数的 K，`ROCM_MXFP4_Q_PROJECT_MAX_ROWS = 128`（`rocm_paged_mxfp4_indexer.py:179`）也与 shape 无关。作者在讨论中说明只在 gfx950、32 head、K = 5120、1–128 行上测过。
- **影响**: 正确性没有问题（误差界测试与 shape 无关）。但如果有 64 head 或 K = 7168 的 DSv4.1 变体，每行要重读的权重是现在的 2.8 倍，128 行上限下可能比两次 launch 更慢。
- **行动**: 建议作者把 gate 限定为测过的 `(n_head, K)`，或者在常量旁注释它的测量范围。

**📝【性能】性能数字无法追溯，e2e 只在叠加栈上测过，描述中有过时信息** `[已验证]`

- **问题**: 微基准来自 "internal harness"，没有脚本；aiter 0.1.27 两列是在旧 base（`9b173af5a9` + #67364）上测的，rebase 后没有重跑；e2e 的 −61.6 µs 是 #67366 + #67367 + 本 PR 的叠加结果，本 PR 单独的 e2e 没有测。描述说 #67366 和 #67367 "both open"，实际两者已分别在 12-16 和 12-17 合入。本 review 视这些数字为 `[unverified]`。
- **影响**: 按作者自己的表格，7 行冷权重每 step 省 12.8 µs，大约是 4.9 ms ITL 的 0.26%（我的换算）。收益真实但很小，读者容易把叠加栈的 −1.24% 当成本 PR 的收益。
- **行动**: 建议作者更新描述（#67366/#67367 已合入），注明 e2e 数字属于叠加栈；如果方便，附上微基准脚本或以 nightly 镜像重跑的一列完整数据。

**📝【可维护性】两个 CSA 调用点对 akr `kv_score` 路由的优先级相反，建议加一句注释** `[已验证]`

- **问题**: `_forward_csa2_full` 先判断 `akr_attn.kv_score_serves`，再判断 `projects_weights`（`rocm.py:1053-1069`）；`_forward_csa2_reindex` 先判断 `projects_weights`（`rocm.py:1103`），投影时绕过 `_run_parallel_input_projections` 中的 akr `kv_score` 分支。两种顺序都对：前者 akr 的 launch 本来就同时算 kv_score，后者 indexer-only 层只剩 weights，投影能省一次 launch。
- **行动**: 建议作者在 reindex 分支加一句注释，说明为什么这里投影优先于 akr 的 `kv_score` 路由，避免以后有人把两边 "统一"。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

数值设计是可靠的：投影值的舍入与 scale 顺序与 main 一致，query 字节与 aiter op 逐位相同（按作者的测试），gate 在每个调用点内自洽，CUDA、gfx942 和非 MXFP4 路径的行为与 main 相同，stream 编排也正确。合入前建议处理两点：新 kernel 目前在 CI 中一次都没有执行（测试只在会跳过它的 MI300 步骤里），需要加到 MI355 步骤；"aiter 还没有投影" 的理由已经过时，至少应让不投影的调用（包括 DSv4）继续使用 aiter 的 op，并更新描述，写明保留副本的真实原因和切换条件。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/kernels/attention/test_rocm_paged_mxfp4_indexer.py:918-920` — ⚠️ comment

```text
This is the only test that runs the new kernel, but the module skips off CDNA4 and tests/kernels/attention is only scheduled on MI300, so it never ran in build #111664 (the MXFP4 cases of test_dsv41_mono_layers.py were all skipped too). Could you add this test to an MI355 step, e.g. the explicit list of "(MI355) Miscellaneous Kernels"?
```

**C2** `vllm/v1/attention/ops/rocm_paged_mxfp4_indexer.py:211-221` — ⚠️ comment

```text
Main no longer pins v0.1.29.post1: the head has v0.1.31.post1 and main has v0.1.32, and both already ship the projecting q_rope_mxfp4_quant, so only the launch speed is left as a reason for the copy. Could you call the port only when projecting and keep aiter's op otherwise (DSv4, >128 rows, given weights), and update the description with the aiter PR for the launch change?
```

**C3** `vllm/v1/attention/ops/rocm_paged_mxfp4_indexer.py:179-189` — 📝 nit

```text
The 128-row cap and the 2-head/1-wave launch were measured for 32 heads x K=5120 only, but the gate accepts any head count and any K that is a multiple of 1024. Consider restricting it to the measured shape, or noting the measured range next to the constant.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
The fused projection matches main's rounding and scaling, the gate is consistent at every call site, and CUDA/gfx942 paths are unchanged. Two asks: the new kernel never runs in CI, so please add its test to an MI355 step; and since main's aiter already projects, use aiter's op when not projecting. Changes requested.
```
