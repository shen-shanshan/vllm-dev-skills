---
pr: 73759
repo: vllm-project/vllm
head_sha: 7385eccb21488cbc2c80021647598047d1ec9c85
verdict: block
reviewed_at: 2026-12-18T03:35:17Z
skill: vllm-rocm-pr-review
---

# PR #73759: [ROCm][Perf][DSv4.1] Mono: index projections in K1, TP-sharded Markov sampling, TP8 tag-free seam

> **Author**: @menghongtao（co-author @chao-xu-spec） | **State**: OPEN | **Date**: 2026-12-12
> **Branch**: `hongtaom/dsv41-mono-stack71505` → `main` | **Labels**: rocm, speculative-decoding, ci/build, deepseek, nvidia, mrv2, verified, dflash
> **Changes**: +1975 -41 lines across 17 files | **ROCm 相关性**: 完全相关（只改 `vllm/models/deepseek_v41/amd/`、对应测试和 `.buildkite/test_areas/monokernels.yaml`；新路径只在 gfx950 + `--monokernel` 上启用）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
> Review 基于 head `7385eccb21`（base `56fd4fe27b`，3 个提交：`3ed93d3b72` K1 内的 index projections；`9845b0e16e` 按词表切分的 probabilistic Markov head；`7385eccb21` TP8 tag-free seam/MoE）。upstream/main 取 `9c57e68c97`。静态审查，未运行 PR 代码。

---

## 1. 总结 (Summary)

DeepSeek-V4.1-Flash 在 `--monokernel` + DSpark 下，TP8 decode 的每个 step 仍有三类开销在 mono 层的 launch 之外。本 PR 分三个提交处理：① 8 个 index source 层的 `kv_score`（compressor 的 `fused_wkv_wgate`）和 indexer 的 `weights_proj` 两个 GEMM 改为在 K1 里用 GEMV 计算（新增 `stages/ixp.py`），只在 TP8 + plain fp8 KV（`fp8_e4m3`）上启用；② `draft_sample_method=probabilistic` 时，5 步 Markov 采样改为一个 Triton launch（新增 `mono/draft_head_sampled.py`，641 行）：每个 rank 只算自己的 lm_head logits 分片，Gumbel-max 结果打包成带 tag 的 64 位字通过 peer mailbox 交换，完整的 draft logits cache 由各 peer 写入的 staging 区补齐，不再做 all-gather；③ 把 #71505 在 TP4 上的 tag-free peer word（FFN seam 和 MoE all-gather）扩展到 TP8，并给所有 tag-free 等待加上 2^31−1 次的上限和 sticky error word。作者称 TP8 c1/c4/c8 decode 每 token −4.6%/−5.8%/−6.5%，P90 交互性 +6.5%/+10.0%/+10.3%。

## 2. 背景与动机 (Background & Motivation)

- 前置：#72023（mono decode 路径）与 #71505（tag-free peer words、LM-head tail mailbox，`ba1a4f28d5`）已在 main。#71505 的 tag-free 字只在 TP4 启用。
- 作者 profile（TP8 c1，MI355X）给出三处开销：index source 层 K1 之后的 `fused_wkv_wgate`（11–14 µs ×4）和 `weights_proj`（~5 µs），层间 graph gap 36–82 µs；probabilistic Markov 采样的 all-gather + copy + 6 个 launch，约 92 µs/step，且每个 rank 读全部 `markov_w2`（66 MB）；TP8 的 FFN seam 和 MoE all-gather 每个 pair 都带 tag 字。
- PR 描述的立场：三个部分"都与被替换的路径 bit-exact"，只在 gfx950 + `--monokernel` 上启用，其他情况回退到原路径，不加新环境变量。
- 合并状态：mergify 在 12-12、12-15 报告 merge conflict。我用 `git merge-tree 56fd4fe27b upstream/main refs/pr-review/73759` 对当前 main（`9c57e68c97`）做三方合并：`monokernels.yaml`、`mono/README.md`、`mono_decode.py` 三个文件两边都改过，但没有冲突标记，可自动合并。
- `checks` 为空：PR 没有触发过任何 CI（包括 `/amd-ci run`）。作者本地的 TP8 模型级测试（`test_mono_decode_matches_the_model[fp8_e4m3-8-8]`）因镜像里的 `model.py` 与 main 不一致而失败，作者写明"留给 CI"。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 文件 | 改动 |
|------|------|------|
| index projections | `mono/stages/ixp.py`（新增 186 行） | `stage_ixp`：16 行一个 tile、K 分 4 个 part，每个 part 一个任务；part 0 的 CTA 通过本地 mailbox（带 tag 的 pair）收齐其余 3 个 part 的部分和，按 part 顺序 fp32 相加后写出；`_poll_bounded` 最多 2^22 次，超时写 sticky error word |
| | `mono/layer.py`（+79/−11） | `MonoBuild.ixp_kv` / `ixp_w`（进入 symbol 和 JIT 键）；`_k1_body` 在 qkv 之后、wq_b 之前插入 `ixp()`，wqkv 之后预取权重；`build_mono_k1` 和 `K2K1_ARGS` 多一个 `ixp` 参数（合并的 K2+K1 launch 也带上） |
| | `mono/attention/front.py`（+16/−1） | `run_front` 新增 `before_wqb`、`after_wqkv_stage` 两个钩子 |
| | `mono/runner.py`（+78/−4） | `ixp_kv_out`/`ixp_w_out`/`ixp_mbox`/`ixp_err` 缓冲；`_ixp_block`（6 个指针，首次 eager step 分配）；`ixp_outs(M, kv_rows, w_rows)`；`kernels()` 键加入 `ixp` |
| | `mono_decode.py`（+57/−4） | `IXP_TP = 8`；`_ixp_weights(layer)` 检查 dtype/contiguous/shape；`plain_fp8_kv and tp == 8` 时把 K1 的输出作为 `proj` 传给 `_select` |
| | `index_select.py`（+13/−5） | `select(..., proj=None)`：有 `proj` 时跳过 `torch.mm` 和 `weights_proj` |
| Markov head | `mono/draft_head_sampled.py`（新增 641 行） | `_sampled_head_kernel`、`ShardedSampledMarkovHead`（PeerBuffer：mailbox + staging；`state` = epoch/done/err）、`_why_not` 门控、`sample_sequential` 钩子 |
| | `dspark.py`（+8/−3） | 顺序：greedy 分片 head → probabilistic 分片 head → fused_markov |
| tag-free TP8 | `mono/stages/moe_shape.py`（+7/−2） | `TAG_FREE_TPS = (4, 8)` |
| | `mono/layer.py` | `tp4_tuned` / `dense_seam` 由 `tp == 4` 改为 `tp in TAG_FREE_TPS`；`peer_alloc_bytes` 在 TP4/TP8 加 `4 * dense_bytes + 256`；`dense_err_offset`；`run_ffn` 设置 `dense_err` |
| | `mono/common/sync.py`（+35/−3） | `DENSE_SPIN_LIMIT = 2^31 − 1`、`_spin_bounded`、`_flag_if`；`dense_poll(..., err=)` |
| | `mono/stages/seam.py`、`moe.py` | 把 `dense_err` 传给 `dense_poll` |
| | `mono/runner.py` | `layer_id == 0` 时 `torch._assert_async(sticky word == 0)` |
| 文档 | `mono/README.md`（+14/−6） | 三部分的说明 |
| 测试 | `tests/models/test_dsv41_mono_k1_extras.py`（新增 447 行）、`test_dsv41_mono_numerics.py`（+204）、`test_dsv41_mono_decode.py`（+168） | ixp 与不带 ixp 逐位比较（TP4/TP8）、TP8 tag-free 与 generic 逐位比较、Markov head 与 fused_markov 逐位比较（TP2/4/8，含 rank 不到场的超时用例）、门控单测 |
| CI | `.buildkite/test_areas/monokernels.yaml`（+10） | `mi355_4` 步骤加 `test_k1_index_projections_match[4]`；`mi355_8` 步骤加 Markov `[8]`、ixp `[8]` 和 tag-free TP8 |

### 3.2 架构 / 流程图

index source 层在 TP8 + plain fp8 KV 上的 step（提交 1）：

```mermaid
flowchart TD
    A["MonoDecodeLayer.__call__（index source）"] --> B{"plain_fp8_kv 且 tp == 8?"}
    B -- 否 --> S0["select = _select(layer, ..., qx)：torch.mm + weights_proj"]
    B -- 是 --> C{"_ixp_weights(layer)：非 gfx942、bf16、连续、[rows, 5120]、rows % 16 == 0"}
    C -- 否 --> S0
    C -- 是 --> D["runner.forward(..., ixp=(w_kv, w_w))"]
    D --> E["K1（或合并的 K2(l-1)+K1(l)）：seam → norm → 存 normed → qkv"]
    E --> F["ixp()：等全部 X8 → stage_ixp（所有 CTA，part 任务）"]
    F --> G["part 0 收齐 4 个 part → kv_score f32 / weights bf16 写入 ixp_*_out"]
    G --> H["wq_b → K1 结束"]
    H --> I["_select(..., proj=runner.ixp_outs(M, kv_rows, w_rows))"]
    I --> J["compressor(kv_score) / indexer.forward_q(weights) → top-k"]
    J --> K["K2"]
```

probabilistic Markov head 的一个 draft step（提交 2）：

```mermaid
sequenceDiagram
    participant R as rank r 的 CTA t
    participant MB as 各 rank 的 mailbox
    participant ST as 各 peer 的 staging
    participant C as draft logits cache
    loop j = 0..STEPS-1
        R->>R: tile logits = bf16(base + bf16(W2·W1[prev]))（与 fused_markov 同序）
        R->>C: 写本 rank 分片（温度之前）
        R->>ST: 两个 bf16 + 32 位 tag32 一个字，写入每个 peer
        R->>R: gumbel_noised_argmax（同一 seed/pos/token id 键）
        R->>MB: tag15 | key32(value) | (0x1FFFF − id) 写入每个 rank
        R->>C: 复制第 j−1 步 peer 分片（从本 rank staging，按 tag32 轮询）
        R->>MB: 轮询 TP×T 个字（tag15），取最大 → 下一步的 prev
    end
    R->>C: 复制最后一步
    R->>R: 最后一个 CTA：state.epoch += 1
    Note over R: 任何等待超时 → state[ERR] 置位、cap=0、token 置 0；launch 后 _assert_async(state[ERR]==0)
```

### 3.3 关键实现细节

- **ixp 的位置与 tag**：`ixp()` 先等全部 token 的 X8 标志（normed 已在其之前以 device scope 写出），再在所有 CTA 上执行 part 任务（kv 1024 行 + w 64 行时共 272 个任务，`assert n <= 2 * BLOCKS`）。mailbox `ixp_mbox` 每个 runner 一份，所有 index source 层共用；tag 用 K1 的 `2e + 1`，合并 launch 内的 K1 用 `2(e+1) + 1`，每个 K1 的 tag 唯一。
- **ixp 的数值**：GEMV 按 "16 行 tile、4 个 K part、part 内 8 个 wave 依次相加、part 间按序相加" 求和，与 `torch.mm` 的顺序不同。`ixp.py` 的 docstring 明确写了 "the outputs are not bitwise vLLM's"；测试对 kv_score 用 `KV_RTOL = 1e-5`、weights 用 `W_RTOL = 4e-3`。
- **ixp 的门控**：`_ixp_weights` 只检查 dtype、连续、列数 5120、行数是 16 的倍数；行数上限（kv ≤ 1024、w ≤ 64）在 `_ixp_block` 里用 assert 检查，超过时会直接报错而不是回退（DSv4.1 的实际形状在范围内）。
- **Markov 打包字**：`[63:49] tag15 | [48:17] key32(value) | [16:0] 0x1FFFF − token_id`。`_key32` 是保序映射，−0 当作 +0；取最大 = 值最大、同值时 id 最小，与 fused_markov 跨 block 的 `tl.argmax(tie_break_left=True)` 一致。超出 `nvalid` 的 tile 候选置 0；`ids >= vocab` 置 0。
- **Markov 门控**（`_why_not`）：gfx950 + `--monokernel`、有 Markov head、非 greedy（`draft_logits` 非空）、非 batch-sharded cache、bf16 cache、非 fp64 Gumbel、TP == 8、无 watermarker、无精简词表、无 confidence head、无 acceptance estimator、1–8 行、3–8 步、Markov 权重 bf16 且非量化、lm_head 非量化且 TP 切分、无 soft cap/scale、词表 ≤ 2^17。各条件只依赖各 rank 一致的元数据。
- **Markov 的 mailbox 复用论证**（docstring）：每个 launch 重写每个 mailbox 字，相邻两次 launch 的 tag15 相差 STEPS（mod 32767），不会相等；peer 只有在拿到本 rank 最后一步的字之后才能覆盖 staging 第 0 步，而本 rank 在推送这些字之前已经复制完第 0 步（STEPS ≥ 3）。同一 rank 上下一次 launch 按 stream 顺序在上一次全部 CTA 结束后才开始。我逐步核对过这个顺序论证，成立。
- **Markov 的构建时机**：首次满足门控的 eager draft step 上集体构建（`all_gather_object` + PeerBuffer 握手 + `tp_agree`）；首次到达时若在 CUDA graph capture 内，打 warning 并让该 graph 继续用 fused_markov。
- **tag-free TP8**：`tp4_tuned` 和 `dense_seam` 现在对 TP8 也成立；`dense_poll` 超时（2^31−1 次轮询，每次 `s_sleep 1`）后写 peer buffer 内的 sticky word，并照常把读到的字清零；runner 在 `layer_id == 0` 的 forward 开头对 sticky word 做 `_assert_async`。TP4 也换成有界等待 + 每 step 检查（作者测得 TP4 微基准差异在噪声内）。
- **peer buffer 增量**：`dense_bytes(8) = attn_peer_bytes(48, 8) / 2 = 3.75 MiB`，TP8 每个 runner 多 `4 × 3.75 MiB + 256 B ≈ 15 MiB`（target 和 draft runner 各一份）；Markov staging 每 rank `5 × 8 × 64640 × 8 B ≈ 19.7 MiB`；ixp mailbox 约 1.6 MiB。

## 4. 涉及的技术原理 (Technical Principles)

- **持久化 kernel 与 mailbox**：mono kernel 的 CTA 之间、rank 之间通过 global memory 上的 "(值, tag) pair" 交接；消费者轮询直到 tag 等于本次 launch 的 epoch tag，一次往返即可完成交接。tag-free 字则利用 "区域在 launch 开始时全为 0" 的不变式，把值取反存放（0 表示未到），消费者读完后写回 0，省掉 tag 字，带宽减半。
- **Gumbel-max 的分片等价性**：从 softmax(logits/T) 采样等价于 argmax(logits/T + Gumbel 噪声)。只要每个 token 的噪声只由 (seed、step、position、token id) 决定、与切分方式无关，那么把词表分成任意块、先在块内取最大再跨块取最大，结果与整表 argmax 相同；这要求跨块比较规则（同值取最小 id）与原实现一致。
- **DSpark 的 Markov head**：draft 的每一步 logits = base logits（lm_head）+ bf16(W2 · W1[prev])，prev 是上一步采样的 token，因此 5 步必须串行；rejection sampler 需要每步完整词表的 draft logits，所以分片后必须把各 rank 的分片拼回来。
- **为什么 draft 的数值差异不影响输出**：probabilistic rejection sampling 用 target 的分布校验 draft token，draft 分布的细微差异只影响接受率，不影响最终输出分布。index projections 则不同：kv_score 进入压缩 KV cache，weights 进入 indexer 打分和 top-k，属于 target 模型本身的数值。
- **`torch._assert_async` 在 ROCm 上的行为**：它在 GPU 上发一个检查 kernel，不做 host 同步，可以被 CUDA graph 捕获。容器里 torch 2.14+rocm 的 `torch/headeronly/macros/Macros.h` 在未定义 `C10_USE_ROCM_KERNEL_ASSERT` 时把 `CUDA_KERNEL_ASSERT` 定义为 `abort()`（`cmake_macros.h` 中该宏未定义），即断言失败时直接终止进程，不打印消息。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有人工 review。`claude` bot 因 PR 来自 fork 未运行；`github-actions` 只有欢迎语；mergify 两次提示 merge conflict。
- PR 描述末尾有 "🤖 Generated with Claude Code" 署名，checklist 勾选了 AI 辅助，因此本 review 对门控、测试是否真正覆盖所声称的性质做了更细的核对（见 §7）。
- 作者在描述里主动列出：TP4 路径也被提交 3 改动（有界等待 + 每 step 检查）；e2e 数据是在 2^22 上限下测的，最终改为 2^31−1，并给了同节点对比；`test_dsv41_mono_layers.py` 本地无法加载模型，留给 CI。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| TP8 模型级 CI 用例必然失败 | High | 见 §7 🔴【测试】 |
| ixp 的 sticky error word 没有任何检查 | Medium | 见 §7 ⚠️【正确性】 |
| draft runner 的 tag-free sticky word 从不检查 | Medium | 见 §7 ⚠️【正确性】 |
| "bit-exact" 说法对提交 1 不成立，测试未覆盖消费端 | Medium | 见 §7 ⚠️【测试】 |
| 没有任何 CI 结果 | Medium | 见 §7 ⚠️【测试】 |
| 性能数字无原始结果，c4 warm-legs P90 区间跨 0 | Low | 见 §7 📝【性能】 |
| peer memory 增加约 50 MiB/rank，gfx942 TP8 也多分配 | Low | 见 §7 📝【资源】 |
| 超时后的诊断信息在 ROCm 上不可见 | Low | 见 §7 📝【可维护性】 |
| 与 #73132（TP2 合并 K2+K1）的语义交互 | Low | ixp 只在 TP8、tag-free 只在 TP4/TP8，TP2 的合并 launch 中 `nkey.ixp_*` 恒为 0、不设 `dense_err`；合并 launch 的 symbol 和 `K2K1_ARGS` 已包含 ixp，TP4/TP8 合并路径一致 |
| gfx942 / fp8_ds_mla / 其他 TP 回归 | Low | 门控逐条核对，见 §7 开头 |
| 可维护性：+1.9k 行 FlyDSL/Triton，大量协议性不变式 | Medium | 注释质量高，但协议正确性依赖多处文字论证 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 测试 | 1 | 2 | — |
| 正确性 | — | 2 | — |
| 性能 | — | — | 1 |
| 资源 | — | — | 1 |
| 可维护性 | — | — | 1 |

另外核对过、**没有问题**的点（不单列 finding）：

- **门控**：gfx942 上 `_ixp_weights` 返回 None、Markov `_why_not` 要求 `get_cdna_version() == 4`、`dense_seam` 依赖的 `tuned_front` 在 gfx942 上为 False；fp8_ds_mla 时 `plain_fp8_kv` 为 False，ixp 不启用；ixp 只在 `runner.tp == 8`，Markov 只在 `TPS = (8,)`；greedy、fp64 Gumbel、watermarker、精简词表、confidence head、acceptance estimator、batch-sharded cache 均回退到 fused_markov（`test_sampled_markov_head_gate` 覆盖了其中多数）。我在 upstream/main 的 `spec_decode/dspark/speculator.py` 中确认门控读取的属性（`use_confidence_head`、`acceptance_estimator`、`_d2t_scatter_index`、`use_fp64_gumbel`、`row_mapping`、`_anchor_idx` 等）都存在。
- **Gumbel 噪声键与比较规则**：sharded kernel 调用同一个 `gumbel_noised_argmax`，`seed = spec_step_seed(seeds[req], j)`、`pos = sample_pos − 1`、token id 用全局 `gid`，与 `fused_markov._markov_step_kernel` 一致；块内 logits 的计算（`BLOCK=256`、`K_CHUNK=64`、bf16 舍入两次）逐行相同；跨块"同值取最小 id"与 `tie_break_left=True` 一致。测试与 fused_markov 的 kernel 本身比较，不是结构孪生的参考实现。
- **分片边界**：DSv4.1 词表 129280 = 8 × 16160，分片起点和长度都是偶数；奇数分片时 `tp_agree` 统一回退。最后一个分片的 padding 由 `vmask = v < nvalid` 屏蔽。
- **CUDA graph**：Markov 的 epoch 从 device 上的 `state` 读取，graph replay 时正确递增；`_ixp_block` 首次分配断言不在 capture 内，与 main 上 `_arg_block` 的约定相同；合并 launch 的参数块包含 `ixblk`。
- **`VLLM_BATCH_INVARIANT`**：main 上 mono 路径本身就不检查该变量（只有 `largestep/gate.py` 检查），ixp 的 GEMV 每个 token 一列、与 batch 中其他 token 无关；PR 没有让情况变差。
- **文本合并**：对 `9c57e68c97` 的三方合并没有冲突标记。

---

**🔴【测试】PR 自己加入的 TP8 CI 步骤中，`test_mono_decode_matches_the_model[fp8_e4m3-8-8]` 会因 `_select` 参数个数不符抛出 TypeError** `[已验证]`

- **问题**: `tests/models/test_dsv41_mono_layers.py`（PR 未改动）在设置了 `DSV41_MONO_MERGE_AB` 时，于 worker 导入模块的时刻把 `mono_decode._select` 替换为 `reproducible_select(layer, positions, normed, qr, qx=None)`（upstream/main 第 506、543 行），只接受 5 个参数。本 PR 在 `mono_decode.py:999-1001` 为 ixp 路径调用 `_select(layer, positions, normed, qr, qx, runner.ixp_outs(n, *rows))`，传入 6 个位置参数；`_select` 在调用时按模块全局名解析，拿到的是替换后的函数。
- **触发**: `test_mono_decode_matches_the_model` 在 `(tp, rows) == (8, 8)`、CDNA4、`kv == "fp8_e4m3"` 时会调用 `_merged_matches_two_launches(..., drafts=5)`，它设置 `DSV41_MONO_MERGE_AB=1` 并以 spawn 方式启动 worker（`worker_extension_cls` 导入本测试模块，触发 `_patch_merge_ab()`）。该模型的 index source（层 1、3、4）满足 `plain_fp8_kv and tp == 8`，`weights_proj`（`ReplicatedLinear`，`quant_config=None`）和 `fused_wkv_wgate`（未量化）都是 bf16 `[rows, 5120]`，因此 ixp 打开，第一个 decode step 就会在 worker 内抛出 `TypeError: reproducible_select() takes from 4 to 5 positional arguments but 6 were given`。这个用例就在 PR 修改过的 `(MI355) DeepSeek-V4.1 Mono Decode Numerics TP8`（`mi355_8`）步骤里。作者本地运行该用例时因镜像中的 `build_runner` 签名先失败，没能暴露此问题。
- **影响**: 该 AMD TP8 步骤会变红；修复前这个用例对 merged K2+K1 的回归保护也随之失效。生产代码不受影响。
- **行动**: 作者应当在 `test_dsv41_mono_layers.py` 的 `reproducible_select` 中加上 `proj=None` 参数并转发给原 `select`（注意 ixp 打开时 `weights_proj.forward` 的替换不再生效，A/B 两边都用 K1 的输出，仍然可复现），然后在 rebase 后用 `/amd-ci run` 跑一次 `mi355_8` 步骤确认。

**⚠️【正确性】ixp 等待超时后写入的 sticky error word（`runner.ixp_err`）没有任何地方检查，超时会静默产出错误的 kv_score / indexer weights** `[已验证]`

- **问题**: `stages/ixp.py:78-108` 的 `_poll_bounded` 在 2^22 次轮询后写 `err` 并"返回旧值"，随后 part 0 把这些旧部分和加进结果并写出。`err` 指向 `runner.py:320` 分配的 `self.ixp_err`。我在 PR head 上 grep `ixp_err`：除分配和写入 `_ixp_block` 外，只有测试 `test_dsv41_mono_k1_extras.py:319` 读取它；runner 的 `_assert_async` 只检查 tag-free 的 `dense_err`。另外 docstring 说 sticky word 是 "the block's fifth word"，而 `_ptrs` 的顺序是 kv weight、w weight、kv out、w out、mailbox、err，即第 6 个字（下标 5）。
- **影响**: 只要同一 launch 内某个 part 的生产者没有到达（例如 CTA 未全部常驻、或以后的改动让某个 CTA 提前返回），index source 的 kv_score 会进入压缩 KV cache、weights 会进入 indexer 打分，错误不会报告，并且会通过 KV cache 影响之后所有 step。这与 PR 对另外两部分"超时让 step 失败而不是悄悄继续"的设计不一致。具体触发条件依赖于运行时故障，因此定为 ⚠️。
- **行动**: 建议作者把 `ixp_err` 纳入 `layer_id == 0` 的检查（或直接让 ixp 的超时写入 peer buffer 里同一个 sticky word），并修正 docstring 中字的序号。

**⚠️【正确性】draft runner 的 tag-free 等待超时后从不被检查：TP4/TP8 下 draft 层的丢字会静默继续，与 README 和描述不符** `[已验证]`

- **问题**: sticky word 的检查放在 `runner.py:607-612`，条件是 `a.layer_id == 0`。DSpark draft 层由独立的 `_draft_runner`（独立的 `DSV41MonoLayer`、独立的 peer buffer）执行，而 draft 层的 `layer_id >= config.num_hidden_layers`（`mono_decode.py` 中 `draft = attn.layer_id >= config.num_hidden_layers`），所以 draft runner 永远不会执行这条检查。另一方面，gfx950 TP4/TP8 上 draft 层的 `tuned_front`（因而 `tuned_seam`）为真，≤ 24 行时 `dense_seam` 为真，`run_ffn` 会给 draft 的 FFN seam 设置 `dense_err`（`layer.py` 中 `ca["dense_err"] = cb["dense_err"] = ...`）。
- **影响**: README 新增的 "sets a sticky error word that the runner asserts is 0 once a step" 和描述中 "a lost word fails the step instead of hanging the GPU" 对 draft runner 不成立：在 TP4/TP8 c1–c4（5–20 行）的 draft 层上，丢失的字会在约 2^31 次轮询后被当作 0 读走（解码为全 1 的 bf16 NaN 对），draft 继续运行且没有任何报错；之后若迟到的字落入已清零的区域，下一次同奇偶的 launch 会读到过期值。由于 probabilistic rejection sampling 会校验 draft，target 输出不受影响，但故障会被掩盖成 "接受率下降"。另外 TP4 的 draft 层在 #71505 中是无界等待（会 hang、可见），本 PR 把它变成了静默。
- **行动**: 建议作者对 draft runner 也做同样的检查（例如按 "runner 的第一个层" 而不是 `layer_id == 0` 判断，或在 `_draft_runner` 的第一个 draft 层检查），并补一条测试断言 draft runner 的 sticky word。

**⚠️【测试】提交 1 的 "bit-exact / layer outputs bit-identical" 只在不运行 compressor 和 indexer 的情况下成立，测试没有覆盖消费端** `[已验证]`

- **问题**: 描述写 "All are bit-exact against the path they replace"，ixp 部分写 "The layer outputs are bit-identical"。但 `test_dsv41_mono_k1_extras.py:310-313` 的逐位比较使用 `select=_none_select`，即 compressor 和 indexer 根本不运行，K1 算出的 kv_score / weights 没有被消费；它证明的是 "插入 ixp 阶段不扰动 K1/K2 的其他输出"。真正的消费端用的是不同求和顺序的结果：`ixp.py` 的 docstring 自己写了 "the outputs are not bitwise vLLM's"，测试也用 `KV_RTOL = 1e-5`、`W_RTOL = 4e-3`（bf16 一个 ulp）比较。weights 的末位差异会改变 indexer 分数，接近并列时会改变 top-k；kv_score 的差异会进入压缩 KV cache。描述中 "index source with / without K1 projections 0/112 differ" 的设置未说明是否运行了 select。另外，Markov head 在 gfx950 上 6–8 行时替换的是 vLLM 自己的循环（fused_markov 在 gfx950 上 `MAX_ROWS_GFX950 = 5`），而不是 fused_markov，因此 "与 fused_markov bit-identical" 在这些行数上并不等于 "与被替换路径 bit-identical"（只影响 draft，不影响输出）。
- **影响**: 读者会以为 index projections 不改变模型数值；实际上 target 模型的压缩 KV 和 top-k 选择会变化（GSM8K 结果说明影响很小）。消费端的正确性目前只由 GSM8K 和尚未在 CI 中跑通的模型级测试间接覆盖。
- **行动**: 建议作者把描述和 README 改为 "K1/K2 outputs unchanged; kv_score and weights differ from torch.mm by summation order (tolerance X), so compressed KV and top-k may differ"，并补一个运行真实 `select` 的检查（ixp 与 `torch.mm` 两条路径的 top-k 重合率或 attention 输出误差，以容差断言）。

**⚠️【测试】PR 没有任何 CI 结果，且作者本地未能运行 TP8 模型级测试** `[已验证]`

- **问题**: `checks` 为空，PR 未触发 upstream CI 或 `/amd-ci run`；mergify 两次报告冲突（对当前 main 我未发现文本冲突，见 §2）。作者的 TP8 模型级用例本地失败（镜像原因），新增测试只在作者本地 8×MI355X 上通过。新增 CI 用例本身是有效的：TP8 用例放在 `mi355_8` 池（main 上已有多个步骤使用该池），TP4/TP2 用例由 `mi355_4` 步骤的 `pytest tests/models/test_dsv41_mono_numerics.py` 整文件运行带上。
- **影响**: 上面的 🔴 问题正是这种情况下没被发现的；另外 `mi355_4` 步骤的 40 分钟超时现在要额外容纳 Markov `[2]`/`[4]`（各 900 s 上限）和 ixp `[4]`（1800 s 上限），可能逼近步骤超时。
- **行动**: 建议作者 rebase 到当前 main，修复 🔴 后执行 `/amd-ci run`，并在描述中贴出两个 Monokernels 步骤的结果和耗时；建议 review 时确认 `mi355_4` 步骤的总时长仍在 40 分钟以内。

**📝【性能】性能数字无法追溯，部分区间跨 0，吞吐未声明** `[已验证]`

- **问题**: AgentX、层微基准、单 kernel 耗时都来自作者本地运行，PR 只附了测试日志和 GSM8K 输出，没有 benchmark 原始结果，本 review 视为 `[unverified]`。main 上的复测每腿 1500 s（较早的对比是 3600 s）；c4 warm-legs 的 P90 为 +4.60%（区间 −2.29..+14.98，跨 0），c1 P90 区间 +1.97..+11.36 也较宽；decode 每 token 的区间较窄（−4.6%/−5.8%/−6.5%）。总吞吐未声明（+2.1%/+1.9%/−0.2%）。Markov head 单独的耗时（替换前约 92 µs/step）没有给出，只有 "提交 1+2 合计 decode −1.47%"。
- **影响**: headline 的 P90 提升在 c4 上统计上不显著；c8 上吞吐持平。
- **行动**: 建议作者以 decode 每 token 和 P90 为主、注明 c4 warm-legs 区间跨 0，补充 sharded Markov head 本身的 kernel 时间，并附上原始结果（或 gist）以便复现。

**📝【资源】peer memory 每 rank 约增加 50 MiB，未在描述中说明；gfx942 TP8 也会多分配且每 step 多一次检查** `[已验证]`

- **问题**: 按代码中的公式：TP8 每个 runner 多 `4 × dense_bytes(8) + 256 ≈ 15 MiB`（target 和 draft runner 各一份，共约 30 MiB）；Markov staging 约 19.7 MiB（且在首个满足门控的 draft step 才懒加载，晚于 KV cache 容量的确定）；ixp mailbox 和输出约 1.9 MB。`peer_alloc_bytes` 和 `layer_id == 0` 的 `_assert_async` 只看 `tp in TAG_FREE_TPS`，不看架构，所以 gfx942 TP4/TP8 也会分配 tag-free 区域、每 step 多一个比较 kernel 和一个 assert kernel，尽管 gfx942 从不使用 tag-free 字（gfx942 TP4 的区域分配在 main 上已存在，TP8 是新增）。
- **影响**: 规模上可以接受；但 "gfx942 keeps the stock path" 严格来说不完全成立，并且与正在进行的 gfx942 TP8 改动（同样在 peer buffer 末尾追加区域）合入时需要注意偏移。
- **行动**: 建议作者在描述中列出各部分的内存增量；并考虑让 `peer_alloc_bytes`/sticky 检查只在 `not GFX942` 时生效。

**📝【可维护性】超时后的错误在 ROCm 上不可见，检查也晚一个 step** `[已验证]`（等待时长为 `[推测]`）

- **问题**: 容器中 torch 2.14+rocm 的头文件在未定义 `C10_USE_ROCM_KERNEL_ASSERT` 时把 `CUDA_KERNEL_ASSERT` 实现为 `abort()`，所以 `draft_head_sampled.py:473-479` 里 `_assert_async` 的消息 "DSpark sharded probabilistic Markov head: a cross-rank wait timed out" 不会打印，进程直接异常终止。tag-free 的检查放在下一个 step 的第一层，出错 step 的 token 已经交给 scheduler。`DENSE_SPIN_LIMIT = 2^31 − 1` 次轮询，每次包含一组 system-scope 加载和 `s_sleep 1`，若每次约 1 µs，总计约 36 分钟，而不是描述中的 "minutes"（这一估算未实测）。
- **影响**: 线上出现丢字时，用户看到的是很长时间无响应之后的一次无消息的 GPU abort，难以定位是哪一个等待超时。
- **行动**: 建议作者在 README 中写明 ROCm 上断言的表现和大致等待时长；可考虑在非热路径（例如 engine 出错处理或调试开关）中从 host 读取 sticky word 并记录日志。

## 8. 结论 (Verdict)

**🔴 BLOCK**

门控整体严谨：新路径只在 gfx950 + `--monokernel` 上启用，gfx942、fp8_ds_mla、其他 TP 和各种 Markov 回退条件都核对过；sharded Markov head 与 fused_markov 的 Gumbel 噪声、比较规则和 mailbox 复用论证都成立，测试直接与 fused_markov 的 kernel 逐位比较。阻塞项是一个具体的 CI 失败：PR 加入的 `mi355_8` 步骤中 `test_mono_decode_matches_the_model[fp8_e4m3-8-8]` 的 merge A/B 补丁只接受 5 个参数，ixp 路径传 6 个，必然 TypeError（修复只需一行）。合入前还建议：检查 `ixp_err` 和 draft runner 的 sticky word；修正提交 1 的 "bit-exact" 描述并补消费端测试；rebase 后跑 AMD CI。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/models/deepseek_v41/amd/mono_decode.py:999-1001` — 🔴 blocking

```text
This call passes six positional arguments to _select, but tests/models/test_dsv41_mono_layers.py replaces mono_decode._select with reproducible_select(layer, positions, normed, qr, qx=None) when DSV41_MONO_MERGE_AB is set (_patch_merge_ab, run at import in the spawned workers). test_mono_decode_matches_the_model[fp8_e4m3-8-8] runs _merged_matches_two_launches at TP8 with fp8_e4m3 KV on CDNA4, where the index sources take this ixp branch, so the first decode step raises a TypeError in the worker. That test is in the mi355_8 step this PR edits; it failed locally for an image reason, which hid this. Could you add a proj=None parameter to reproducible_select, forward it to select, and run /amd-ci on the TP8 step?
```

**C2** `vllm/models/deepseek_v41/amd/mono/runner.py:320` — ⚠️ comment

```text
ixp_err is written by stages/ixp.py when a part wait gives up (after 2^22 polls), but nothing ever checks it outside the new test: the once-a-step _assert_async only reads the tag-free sticky word. On a timeout, part 0 sums stale partials and the result goes into the compressed KV cache and the indexer scores silently, and it persists through the KV cache. The other two parts of this PR fail the step instead. Could you include ixp_err in the once-a-step check (or let ixp flag the same sticky word)? Also, the ixp.py docstring calls the error word the block's fifth word; in _ptrs it is the sixth (index 5).
```

**C3** `vllm/models/deepseek_v41/amd/mono/runner.py:607-612` — ⚠️ comment

```text
This check only runs when a.layer_id == 0, which never happens on the DSpark draft runner: it is a separate DSV41MonoLayer with its own peer buffer, and draft layers have layer_id >= num_hidden_layers. But on gfx950 at TP4/TP8 the draft layers' K2 FFN seam uses tag-free words with dense_err for steps of up to 24 rows (tuned_front, then dense_seam). So a lost draft word times out, the stale words are taken, and nothing ever fails. At TP4 this used to be a visible hang, and now it is silent, which contradicts the README sentence added here. Could you run the check on each runner's first layer rather than on layer_id 0, and assert the draft runner's sticky word in a test?
```

**C4** `tests/models/test_dsv41_mono_k1_extras.py:310-313` — ⚠️ comment

```text
The bit-for-bit comparison here runs with select=_none_select, so the compressor and indexer never consume K1's kv_score and weights. It shows that the ixp stage does not disturb the other K1/K2 outputs, but not that the index source behaves as before. The projections themselves differ from torch.mm by summation order (KV_RTOL 1e-5, W_RTOL one bf16 ulp, and ixp.py's docstring says so), so the compressed KV and the top-k near ties can change. Could you reword "bit-exact against the path they replace" for this part in the description and README, and add a check that runs the real select and compares top-k overlap or attention output within a tolerance?
```

**C5** `vllm/models/deepseek_v41/amd/mono/draft_head_sampled.py:473-479` — 📝 nit

```text
On the ROCm torch builds, CUDA_KERNEL_ASSERT is abort() unless C10_USE_ROCM_KERNEL_ASSERT is defined, so this message never reaches the user: a timeout ends in a GPU abort without text. The same goes for the tag-free check in the runner, which also fires one step late, after a wait of up to 2^31 - 1 polls (likely tens of minutes, not minutes). Consider documenting this in the README and logging the sticky words from the host on the engine's error path, so a timeout can be attributed.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks, this is carefully gated: the new paths only engage on gfx950 with --monokernel, and the sharded Markov head matches fused_markov's noise keying and tie-breaking, tested bit for bit. One blocker: the TP8 model test's merge A/B patch replaces mono_decode._select with a five-argument function, so test_mono_decode_matches_the_model[fp8_e4m3-8-8] will hit a TypeError once ixp passes proj. Please also check ixp_err and the draft runner's tag-free sticky word, reword the bit-exact claim for the index projections, rebase, and run the AMD CI. Changes requested.
```
