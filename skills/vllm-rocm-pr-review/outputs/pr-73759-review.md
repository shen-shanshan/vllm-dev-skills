---
pr: 73759
repo: vllm-project/vllm
head_sha: 5fca7828d775c6cd49f90a004f399b93d0dbf1cc
verdict: needs-work
reviewed_at: 2026-12-20T03:01:46Z
skill: vllm-rocm-pr-review
---

# PR #73759: [ROCm][Perf][DSv4.1] Mono: index projections in K1, TP-sharded Markov sampling, TP8 tag-free seam

> **Author**: @menghongtao（co-author @chao-xu-spec） | **State**: OPEN | **Date**: 2026-12-12
> **Branch**: `hongtaom/dsv41-mono-stack71505` → `main` | **Labels**: rocm, speculative-decoding, ready, ci/build, deepseek, nvidia, mrv2, verified, dflash
> **Changes**: +2106 -49 lines across 18 files | **ROCm 相关性**: 完全相关（只改 `vllm/models/deepseek_v41/amd/`、对应测试和 `.buildkite/test_areas/monokernels.yaml`；新路径只在 gfx950 + `--monokernel` 上启用）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
> **复审**：上一轮 review 基于 `7385eccb21`（base `56fd4fe27b`，verdict block，2026-12-18）。作者已 rebase 到 main `63c71efccd`（4 个提交，`92fa506bde` 为 review 修复），之后 `/amd-ci run` 由 bot 合入 main `632a43f680`，得到当前 head `5fca7828d7`（merge commit）。`git diff 632a43f680 5fca7828d7` 与 `git diff 63c71efccd 92fa506bde` 内容和 hunk 行号完全相同，因此本报告的行号对两个 head 都适用。用 `git range-diff` 对比新旧提交：提交 1 只有 rebase 带来的上下文变化，提交 2 未变，提交 3 新增 gfx942 fast build 的兼容处理，提交 4 为新增的 review 修复。upstream/main 取 `632a43f680`。静态审查，未运行 PR 代码。

---

## 1. 总结 (Summary)

DeepSeek-V4.1-Flash 在 `--monokernel` + DSpark 下，TP8 decode 的每个 step 仍有三类开销在 mono 层的 launch 之外。本 PR 分三个功能提交处理：① 8 个 index source 层的 `kv_score`（compressor 的 `fused_wkv_wgate`）和 indexer 的 `weights_proj` 两个 GEMM 改为在 K1 里用 GEMV 计算（新增 `stages/ixp.py`），只在 TP8 + plain fp8 KV（`fp8_e4m3`）上启用；② `draft_sample_method=probabilistic` 时，5 步 Markov 采样改为一个 Triton launch（新增 `mono/draft_head_sampled.py`，641 行）：每个 rank 只算自己的 lm_head logits 分片，Gumbel-max 结果打包成带 tag 的 64 位字通过 peer mailbox 交换，完整的 draft logits cache 由各 peer 写入的 staging 区补齐，不再做 all-gather；③ 把 #71505 在 TP4 上的 tag-free peer word（FFN seam 和 MoE all-gather）扩展到 TP8，并给所有 tag-free 等待加上 2^31−1 次的上限和 sticky error word。第 4 个提交是上一轮 review 的修复：ixp 的超时改写同一个 sticky word，每个 runner（target 和 DSpark draft）在自己的第一个层检查它。作者在新 base 上测得 TP8 c1/c4/c8 decode 每 token −4.51%/−4.90%/−6.09%，P90 交互性 +4.91%/+5.83%/+9.41%。

## 2. 背景与动机 (Background & Motivation)

- 前置：#72023（mono decode 路径）与 #71505（tag-free peer words、LM-head tail mailbox，`ba1a4f28d5`）已在 main。#71505 的 tag-free 字只在 TP4 启用。
- 作者 profile（TP8 c1，MI355X）给出三处开销：index source 层 K1 之后的 `fused_wkv_wgate`（11–14 µs ×4）和 `weights_proj`（~5 µs），层间 graph gap 36–82 µs；probabilistic Markov 采样的 all-gather + copy + 6 个 launch，约 92 µs/step，且每个 rank 读全部 `markov_w2`（66 MB）；TP8 的 FFN seam 和 MoE all-gather 每个 pair 都带 tag 字。
- PR 描述的立场：三个部分"都与被替换的路径 bit-exact"，只在 gfx950 + `--monokernel` 上启用，其他情况回退到原路径，不加新环境变量。
- 自上一轮以来的变化：
  - rebase 到 `63c71efccd` 时与 #74922（gfx942 fast TP8 build，已合入）冲突：两者都改了 `MonoBuild`、peer buffer 布局和 FFN seam。作者让 TP8 tag-free 字不进入 gfx942 fast build（`dense_seam` 加 `not self.fast`），sticky word 放在 tag-free 区和 RS/AG 区之后；gfx950 的布局不变。#75666（merge A/B 检查里可复现的 top-k）也在同一位置，两边都保留。
  - 作者在新 base 上重跑了测试与 AgentX（见 §5），并在描述里加了 "Review follow-up" 一节。
  - `ready` 标签已加，作者在 12-20 触发了 `/amd-ci run`，AMD CI build #16031 已启动（我查看时 346 个 job 中 343 个仍在 blocked，在等 image build；两个 Monokernels 步骤还没开始）。GitHub 显示 `mergeable: MERGEABLE`。
- 本轮 main 新增的 #73133（opt-in FP8 target LM head 与 DSpark 共享）只在 target TP2 时允许开启；它让 draft 的 `lm_head` 变成量化的 copy，此时 `_why_not` 的 "a quantized lm_head" 条件会让 Markov head 回退。两者没有冲突。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 文件 | 改动 |
|------|------|------|
| index projections | `mono/stages/ixp.py`（新增 188 行） | `stage_ixp`：16 行一个 tile、K 分 4 个 part，每个 part 一个任务；part 0 的 CTA 通过本地 mailbox（带 tag 的 pair）收齐其余 3 个 part 的部分和，按 part 顺序 fp32 相加后写出；`_poll_bounded` 最多 2^22 次，超时写 sticky error word（block 的第 6 个字） |
| | `mono/layer.py`（+92/−?） | `MonoBuild.ixp_kv` / `ixp_w`（进入 symbol 和 JIT 键）；`_k1_body` 在 qkv 之后、wq_b 之前插入 `ixp()`，wqkv 之后预取权重；`build_mono_k1` 和 `K2K1_ARGS` 多一个 `ixp` 参数 |
| | `mono/attention/front.py`（+17/−1） | `run_front` 新增 `before_wqb`、`after_wqkv_stage` 两个钩子 |
| | `mono/runner.py`（+99/−4） | `ixp_kv_out`/`ixp_w_out`/`ixp_mbox` 缓冲；`_ixp_block`（6 个指针，第 6 个指向 `err_word()`）；`ixp_outs`；新增 `err_word()`、`_check_waits()`，在 `forward` 和 `ffn` 开头调用 |
| | `mono_decode.py`（+61/−4） | `IXP_TP = 8`；`_ixp_weights(layer)` 检查 dtype/contiguous/shape；`plain_fp8_kv and tp == 8` 时把 K1 的输出作为 `proj` 传给 `_select` |
| | `index_select.py`（+18/−5） | `select(..., proj=None)`：有 `proj` 时跳过 `torch.mm` 和 `weights_proj` |
| Markov head | `mono/draft_head_sampled.py`（新增 641 行） | `_sampled_head_kernel`、`ShardedSampledMarkovHead`、`_why_not` 门控、`sample_sequential` 钩子（与上一轮相同） |
| | `dspark.py`（+11/−3） | 顺序：greedy 分片 head → probabilistic 分片 head → fused_markov |
| tag-free TP8 | `mono/stages/moe_shape.py`（+9/−2） | `TAG_FREE_TPS = (4, 8)` |
| | `mono/layer.py` | `tp4_tuned` / `dense_seam` 由 `tp == 4` 改为 `tp in TAG_FREE_TPS`，`dense_seam` 另加 `not self.fast`；`peer_alloc_bytes` = `dense_err_offset + 256`；`dense_err_offset` 在 tag-free 区和 gfx942 RS/AG 区之后；`run_ffn` 设置 `dense_err` |
| | `mono/common/sync.py`（+38/−3） | `DENSE_SPIN_LIMIT = 2^31 − 1`、`_spin_bounded`、`_flag_if`；`dense_poll(..., err=)` |
| | `mono/stages/seam.py`、`moe.py` | 把 `dense_err` 传给 `dense_poll` |
| 文档 | `mono/README.md`（+25/−6） | 三部分说明；sticky word 由 ixp 和 tag-free 等待共用、每个 runner 检查一次 |
| 测试 | `tests/models/test_dsv41_mono_k1_extras.py`（新增 542 行）、`test_dsv41_mono_numerics.py`（+204）、`test_dsv41_mono_decode.py`（+168）、`test_dsv41_mono_layers.py`（+13/−6） | 上一轮的用例；新增 `test_each_runner_asserts_its_sticky_word[4/8]`；merge A/B 的 `reproducible_select` 转发 `proj` |
| CI | `.buildkite/test_areas/monokernels.yaml`（+15） | `mi355_4` 步骤加 ixp `[4]` 和 sticky word `[4]`；`mi355_8` 步骤加 Markov `[8]`、ixp `[8]`、tag-free TP8、sticky word `[8]` |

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

每个 runner 的 sticky error word（提交 3 + 提交 4）：

```mermaid
flowchart LR
    subgraph PB["rank 的 peer buffer（每个 runner 一份）"]
        T["两个 parity 的 tagged 区"] --> D["TP4/TP8：tag-free ATTN/FFN 区"]
        D --> R["gfx942 fast build：RS/AG 区"]
        R --> E["sticky word（dense_err_offset）"]
    end
    W1["dense_poll 超时（2^31−1 次）"] -->|"写 1（system scope）"| E
    W2["ixp part 0 等待超时（2^22 次）"] -->|"写 1（device scope）"| E
    E --> C["_check_waits(w)：w 是本 runner 第一次 launch 的层时 torch._assert_async(word == 0)"]
    C --> T1["target runner：层 0（forward 或 FFN launch）"]
    C --> T2["draft runner：第一个 draft 层"]
```

probabilistic Markov head 的一个 draft step（提交 2，未变）：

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
    Note over R: 任何等待超时 → state[ERR] 置位、token 置 0；launch 后 _assert_async(state[ERR]==0)
```

### 3.3 关键实现细节

- **ixp 的位置与 tag**：`ixp()` 先等全部 token 的 X8 标志（normed 已在其之前以 device scope 写出），再在所有 CTA 上执行 part 任务。mailbox `ixp_mbox` 每个 runner 一份，所有 index source 层共用；tag 用 K1 的 `2e + 1`，合并 launch 内的 K1 用 `2(e+1) + 1`。
- **ixp 的数值**：GEMV 的求和顺序与 `torch.mm` 不同。`ixp.py` 的 docstring 写明 "the outputs are not bitwise vLLM's"；测试对 kv_score 用 `KV_RTOL = 1e-5`、weights 用 `W_RTOL = 4e-3`（bf16 一个 ulp）。
- **sticky word 的统一（提交 4）**：`runner.py:505` 让 `_ixp_block` 的第 6 个字指向 `err_word()`，即 peer buffer 内 `dense_err_offset(tp)` 处的 int32；`runner.py:513-530` 的 `_check_waits` 在 `self._first_layer`（本 runner 第一次 launch 的 `MonoLayerWeights`）再次出现时发 `torch._assert_async`。`forward`（`runner.py:666`）和 `ffn`（`runner.py:909`）都调用它。`MonoDecodeLayer.weights()` 在 gfx950 和 gfx942 上都缓存 `self._weights`，所以每个 step 传入的是同一个对象，身份比较成立。
- **gfx942 fast build 的兼容（rebase 引入）**：main 上 #74922 之后 gfx942 TP8 fast build 的 `tuned_front` 为 True（`self.fast and not self.plain_fp8_kv`），`tuned_seam` 随之为 True；如果不加 `not self.fast`，`dense_seam` 会在 gfx942 TP8 上打开，tag-free 区会与 RS/AG 区（都从 `2 * peer_half_bytes` 开始）重叠。PR 在 `layer.py:239` 加了这个条件，`tp4_tuned` 需要 `tuned`（`not GFX942`），也不会打开。sticky word 放在两个区域之后（`layer.py:471-476`）。
- **Markov 打包字、门控、mailbox 复用论证、构建时机**：与上一轮相同（提交 2 在 range-diff 中无变化），上一轮已逐条核对。
- **peer buffer 增量**：gfx950 TP8 每个 runner 多 `4 × dense_bytes(8) + 256 ≈ 15 MiB`（target 和 draft 各一份）；Markov staging 约 19.7 MiB；ixp mailbox 和输出约 1.9 MB。gfx942 TP8 fast build 现在是 `2 × half + 4 × dense_bytes(8) + 2 × rsag_bytes + 256`，比 main 多出约 15 MiB 不会用到的 tag-free 区（见 §7 📝【资源】）。

## 4. 涉及的技术原理 (Technical Principles)

- **持久化 kernel 与 mailbox**：mono kernel 的 CTA 之间、rank 之间通过 global memory 上的 "(值, tag) pair" 交接；消费者轮询直到 tag 等于本次 launch 的 epoch tag。tag-free 字利用 "区域在 launch 开始时全为 0" 的不变式，把值取反存放（0 表示未到），消费者读完后写回 0，省掉 tag 字，带宽减半。
- **有界等待与 sticky word**：持久化 kernel 里一个永远到不了的字会让 GPU 永久 hang。改成有界等待后，超时的一方写一个只增不减的错误字，并照常继续，由 host 侧在之后某个点用不需要同步的设备断言检查。检查放在 "每个 runner 的第一个层"，相当于每个 step 一次、在下一次 launch 之前，代价是一个很小的比较 kernel。
- **Gumbel-max 的分片等价性**：从 softmax(logits/T) 采样等价于 argmax(logits/T + Gumbel 噪声)。只要每个 token 的噪声只由 (seed、step、position、token id) 决定、跨块比较规则（同值取最小 id）与原实现一致，分块取最大再跨块取最大就与整表 argmax 相同。
- **为什么 draft 的数值差异不影响输出、而 ixp 的会**：probabilistic rejection sampling 用 target 的分布校验 draft token，draft 分布的细微差异只影响接受率。index projections 的 kv_score 进入压缩 KV cache，weights 进入 indexer 打分和 top-k，属于 target 模型本身的数值。
- **`torch._assert_async` 在 ROCm 上的行为**：它在 GPU 上发一个检查 kernel，不做 host 同步，可以被 CUDA graph 捕获。容器里 torch+rocm 的头文件在未定义 `C10_USE_ROCM_KERNEL_ASSERT` 时把 `CUDA_KERNEL_ASSERT` 定义为 `abort()`，即断言失败时直接终止进程，不打印消息。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **上一轮 review（shen-shanshan，12-18，基于 `7385eccb21`）**：发了 3 条 inline 评论（`_select` 参数个数导致的 TypeError、`ixp_err` 无人检查、draft runner 的 sticky word 从不检查）和一条总评。
- **作者回复（12-18、12-19）**：三条都已修复并说明做法（`reproducible_select` 转发 `proj`；ixp 改写 runner 的 sticky word，docstring 改为第 6 个字；检查改到每个 runner 的第一个层，并新增 `test_each_runner_asserts_its_sticky_word`），之后 rebase 到 `63c71efccd`。作者报告新 base 上：decode/numerics/head/glue/k1-extras 197 passed，2 个失败与 main 相同（离线模型缓存）；`test_dsv41_mono_layers.py` 全部 8 passed、16 skipped（与 main 相同，CDNA4 上的 8 个用例包括 `fp8_e4m3-8-8`）；TP8 merge A/B 检查 5/6 drafts 各 5 次，10/10 通过。作者还在描述中说明了重新验证期间 `test_mono_decode_matches_the_model[auto-8-8]` 出现过 3 次失败，原因与 #75666 在 main 上修复的 top-k 并列抖动一致，该修复已包含在本分支。
- **okorzh-amd（12-18）** 列出相关 PR：#73472（gfx942 kernels，`run_front` 签名和 `seam.py` 冲突）、#64794（同样给 `kernels()` 加参数）、#71753 / #65007（speculator 里的通用 Markov 采样，属于替代方案，本 PR 的模型钩子先于它们执行）、#69022（被作者关闭的先例）。合入顺序需要协调，但不影响本 PR 的正确性。
- PR 描述末尾有 "🤖 Generated with Claude Code" 署名，checklist 勾选了 AI 辅助；本轮仍对新测试是否真正覆盖所声称的性质做了核对（见 §7）。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| AMD CI 尚无结果 | Medium | 见 §7 ⚠️【测试】 |
| "bit-exact" 说法对提交 1 仍不准确 | Low | 见 §7 📝【注释/文档】；消费端已由模型级用例按容差覆盖 |
| gfx942 TP8 fast build 多分配约 15 MiB 不用的 tag-free 区，并每 step 多一次检查 | Low | 见 §7 📝【资源】 |
| 超时后的错误在 ROCm 上无消息、等待时长描述为 "minutes" | Low | 见 §7 📝【可维护性】 |
| 性能数字无原始结果 | Low | 见 §7 📝【性能】 |
| 与 #73472、#64794 的合入顺序冲突 | Low | 文本冲突，需要后合入的一方 rebase |
| 与 #73132（TP2 合并 K2+K1）、#73133（TP2 FP8 LM head）的交互 | Low | ixp 只在 TP8、tag-free 只在 TP4/TP8、Markov head 只在 TP8；#73133 让 draft `lm_head` 量化时 Markov head 回退 |
| gfx942 / fp8_ds_mla / 其他 TP 回归 | Low | 门控逐条核对，见 §7 开头 |
| 可维护性：+2.1k 行 FlyDSL/Triton，大量协议性不变式 | Medium | 注释质量高，但协议正确性依赖多处文字论证 |

---

## 7. Review 意见 (Findings)

### 复审：上一轮意见处理情况

| 旧意见 | 状态 | 证据 |
|--------|------|------|
| 🔴 TP8 merge A/B 用例中 `reproducible_select` 只接受 5 个参数，ixp 路径传 6 个，`test_mono_decode_matches_the_model[fp8_e4m3-8-8]` 会 TypeError | ✅已解决 | `tests/models/test_dsv41_mono_layers.py:524` 签名加 `proj=None`，`:533` 调用 `select(layer, positions, normed, qr, qx, proj)`；`mono_decode.py:1004-1006` 仍传 6 个参数，现在匹配。作者报告该文件在 CDNA4 上 8 个用例全部通过 |
| ⚠️ ixp 超时写入的 `ixp_err` 无人检查，docstring 字序号错误 | ✅已解决 | `runner.py:505` 第 6 个字改为 `self.err_word().data_ptr()`，`ixp_err` 缓冲已删除；`stages/ixp.py:19-22` docstring 改为 "sixth word, index 5" 并说明由 runner 检查；测试 `test_dsv41_mono_k1_extras.py:501` 断言该指针等于 `err_word()` |
| ⚠️ draft runner 的 tag-free sticky word 从不检查（检查条件是 `layer_id == 0`） | ✅已解决 | `runner.py:521-530` 的 `_check_waits` 按 "本 runner 第一次 launch 的层" 判断，`forward`（`:666`）和 `ffn`（`:909`）都调用；新测试 `test_dsv41_mono_k1_extras.py:457-542` 对 target（层 0）和 draft（层 64 起）各检查一次每 step 的断言及注入错误后失败，并已加入两个 CI 步骤 |
| ⚠️ 提交 1 的 "bit-exact" 说法不成立，测试未覆盖消费端 | ⚠️部分 | 描述增加了 "`kv_score` is an fp32 sum in another order (relative error <= 5e-7)"，消费端由 `test_mono_decode_matches_the_model[fp8_e4m3-8-8]`（按容差与模型对比、ixp 打开）覆盖，作者报告通过；但描述开头仍写 "All are bit-exact against the path they replace"，且没有提到 `weights_proj` 输出也有 1 个 bf16 ulp 的差异。降为 📝 |
| ⚠️ PR 没有任何 CI 结果 | ⚠️部分 | 已 rebase、加 `ready` 标签，AMD CI build #16031 已在 `5fca7828d7` 上启动，但两个 Monokernels 步骤尚未执行；作者在新 base 上的本地结果已贴出 |
| 📝 性能数字无法追溯，部分区间跨 0 | ⚠️部分 | 新 base 的 c1/c4/c8 headline 区间都不跨 0（c4 P90 +2.64..+8.96），并写明两个 PR leg 都低于两个 main leg；仍没有原始结果，也没有 sharded Markov head 自身的 kernel 时间 |
| 📝 peer memory 增加约 50 MiB/rank，gfx942 TP8 也多分配、每 step 多一次检查 | ❌未解决 | `layer.py:463-476`：`TAG_FREE_TPS` 判断不看架构；rebase 后 gfx942 TP8 fast build 在 RS/AG 区之外又多了从不使用的 tag-free 区（`dense_seam` 在 fast build 上关闭） |
| 📝 超时后的错误在 ROCm 上不可见，等待时长写作 "minutes" | ❌未解决 | `mono/README.md:117-118` 仍写 "2^31 - 1 back-to-back re-polls, minutes"；`sync.py:248-253` 每次轮询间隔 `s_sleep 1`；未说明 ROCm 上断言为无消息的 abort |

### 本轮意见汇总

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 测试 | — | 1 | — |
| 注释/文档 | — | — | 1 |
| 资源 | — | — | 1 |
| 可维护性 | — | — | 1 |
| 性能 | — | — | 1 |

另外核对过、**没有问题**的点（不单列 finding）：

- **提交 4 的检查逻辑**：`_check_waits` 用 `MonoLayerWeights` 对象身份认定 "第一个层"。`MonoDecodeLayer.weights()` 在 gfx950（`self._weights = MonoLayerWeights(...)`）和 gfx942（`self._weights = self._weights_942(layer)`）上都缓存，因此每个 step 传入同一对象。第一次调用发生在 eager step（两个 runner 在 capture 内首次到达都会直接报错），所以 `_first_layer` 不会在 capture 中才确定。即使某个 step 因逐层条件（例如非连续输入）跳过了第一个层的 mono 路径，sticky word 是累积的，错误只会晚一个 step 被发现，不会漏掉。
- **ixp 写入共享 sticky word**：ixp 只在 `runner.tp == IXP_TP == 8` 时启用，8 属于 `TAG_FREE_TPS`，`err_word()` 的断言成立；ixp 以 device scope 写本 rank 自己的字，检查 kernel 在 stream 上排在该 launch 之后，能看到这个写入。ixp 的 2^22 次上限针对的是同一 launch 内常驻 CTA 之间的交接（等待方和生产方都先等过同一组 X8 标志），不会因各 rank 首次编译时间不同而误触发。
- **gfx942 fast build 兼容**：rebase 后 gfx942 TP8 fast 的 `tuned_seam` 为 True，`dense_seam` 新增的 `not self.fast`（`layer.py:239`）是必须的，否则 tag-free 区会与 `rsag_shift` 的 RS/AG 区重叠；`tp4_tuned` 依赖 `tuned`（`not GFX942`），在 gfx942 上不会打开；`run_ffn` 只在 `key.dense_seam` 时设置 `dense_err`。gfx950 上 `k2_ctas` 为 `BLOCKS`，`dense_err_offset` 与上一轮相同，布局不变。
- **merge A/B 补丁**：`reproducible_select` 转发 `proj` 后，ixp 打开时 `weights_proj.forward` 的替换不再生效，A/B 两边都用 K1 的输出；ixp 的求和顺序固定，两次 replay 结果相同，检查仍然有意义。
- **门控、Gumbel 噪声键、分片边界、CUDA graph、`VLLM_BATCH_INVARIANT`**：提交 2 未变，提交 1 只有上下文变化，上一轮的核对结论仍成立。
- **与 #73133 的交互**：见 §2，没有问题。
- **文本合并**：GitHub 显示可合并，当前 head 本身就是对 main `632a43f680` 的合并。

---

**⚠️【测试】AMD CI 已启动但还没有结果；新增的 TP4 用例进入 `mi355_4` 步骤** `[已验证]`

- **问题**: 上一轮唯一的阻塞问题正是一个只有 CI 才会暴露的失败。作者本轮在新 base 上本地跑通了全部相关用例，`/amd-ci run` 生成的 build #16031 也已在 `5fca7828d7` 上启动，但我查看时 346 个 job 中 343 个处于 blocked（等待 image build），`(MI355) DeepSeek-V4.1 Mono Decode Numerics` 和 `... TP8` 两个步骤还没开始。`mi355_4` 步骤（40 分钟上限）现在要额外容纳 Markov `[2]`/`[4]`、ixp `[4]` 和新增的 `test_each_runner_asserts_its_sticky_word[4]`（600 s 上限）。
- **影响**: 本地环境与 CI 镜像不同（作者用 `nightly-bbeefbde4d` 加上本分支的 `vllm/models/deepseek_v41/`），CI 结果是唯一的独立验证。
- **行动**: 建议 review 时等 build #16031 的两个 Monokernels 步骤通过后再批准，并确认 `mi355_4` 步骤的总时长仍在 40 分钟以内；若有失败，按与 main 同窗口对比的方式归因。

**📝【注释/文档】描述开头仍写 "All are bit-exact against the path they replace"，与 index projections 的实际情况不符** `[已验证]`

- **问题**: 描述的 ixp 条目已补上 "`kv_score` is an fp32 sum in another order (relative error <= 5e-7 against `torch.mm`)"，但 Modifications 开头的 "All are bit-exact against the path they replace" 和 "The layer outputs are bit-identical" 没有改。后者只在 `_none_select`（compressor 和 indexer 不运行）的比较中成立；`weights_proj` 的 bf16 输出与 `torch.mm` 也有最多一个 ulp 的差异（`W_RTOL = 4e-3`），描述没有提到。消费端现在由 `test_mono_decode_matches_the_model[fp8_e4m3-8-8]` 按容差覆盖，测试方面已经足够。
- **影响**: 只影响读者对数值行为的理解：target 模型的压缩 KV 和 top-k 在并列附近可能变化（GSM8K 结果说明影响很小）。
- **行动**: 建议作者把开头一句改为 "the Markov head and the tag-free words are bit-exact; the index projections change kv_score and weights by summation order"，并在 ixp 条目中补上 weights 的差异。

**📝【资源】gfx942 TP4/TP8 仍分配并检查从不使用的 tag-free 区和 sticky word；rebase 后 gfx942 TP8 fast build 比 main 多约 15 MiB** `[已验证]`

- **问题**: `layer.py:463-476` 中 `peer_alloc_bytes` 与 `dense_err_offset` 只看 `tp in TAG_FREE_TPS`，不看架构。gfx942 上 `tp4_tuned` 和 `dense_seam` 恒为 False，从不写 tag-free 字或 sticky word，但 TP8 fast build 现在的布局是 `2 × half + 4 × dense_bytes(8) + 2 × rsag_bytes + 256`，比 main（`2 × half + 2 × rsag_bytes`）多出约 15 MiB（每个 runner 一份）；`_check_waits`（`runner.py:521-530`）在 gfx942 上也每 step 发一次比较和断言 kernel。描述只写了 "on gfx950 the layout is unchanged"。
- **影响**: 规模不大，但 MI300X 上没有收益的显存和 launch 开销，并且以后改 gfx942 peer 布局的 PR（如 #73472）需要知道这段空洞的存在。
- **行动**: 建议作者让 tag-free 区、sticky word 和 `_check_waits` 只在 gfx950 生效（例如条件改为 `tp in TAG_FREE_TPS and not GFX942`），或在描述和 README 中说明 gfx942 的这部分增量。

**📝【可维护性】超时后的错误在 ROCm 上没有消息，README 的 "minutes" 也偏乐观** `[已验证]`（等待时长为 `[推测]`）

- **问题**: ROCm 的 torch 构建中 `CUDA_KERNEL_ASSERT` 在未定义 `C10_USE_ROCM_KERNEL_ASSERT` 时实现为 `abort()`，所以 `_check_waits` 和 `draft_head_sampled.py:475` 的断言消息都不会打印；tag-free 和 ixp 的检查都在下一个 step 的第一个层，出错 step 的 token 已经交给 scheduler。`mono/README.md:117-118` 写 "2^31 - 1 back-to-back re-polls, minutes"，而 `sync.py:248-261` 每次轮询包含一组 system scope 加载和 `s_sleep 1`；若每次约 1 µs，总计约 36 分钟（未实测）。
- **影响**: 线上出现丢字时，用户看到的是很长时间无响应之后的一次无消息的 GPU abort，难以定位是哪一个等待超时。
- **行动**: 建议作者在 README 中写明 ROCm 上断言的表现，并给出实测或保守的等待时长（例如 "up to tens of minutes"）。

**📝【性能】仍没有原始结果；sharded Markov head 自身的耗时未给出** `[已验证]`

- **问题**: 新 base 的 c1/c4/c8 数字（decode 每 token −4.51%/−4.90%/−6.09%，P90 +4.91%/+5.83%/+9.41%）给了 95% 区间且都不跨 0，并写明两个 PR leg 都低于两个 main leg，比上一轮更可信。但这些都来自作者本地运行，PR 没有附原始结果，本 review 视为 `[unverified]`；c8 P90 区间 +1.94..+15.59 较宽；新 base 上的总吞吐未写；Markov head 替换前约 92 µs/step，替换后的 kernel 时间仍没有给出。
- **影响**: 不影响合入判断，但复现和后续回归对比缺少依据。
- **行动**: 建议作者附上 AgentX 原始结果（或 gist），并补一行 sharded Markov head 的单 kernel 时间。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

上一轮的阻塞问题和两个正确性问题都已正确修复：merge A/B 补丁转发 `proj`，ixp 超时改写 runner 的 sticky word，检查改到每个 runner 的第一个层，并有新测试和 CI 覆盖；rebase 时对 gfx942 fast build 的处理（`dense_seam` 排除 fast、sticky word 放在 RS/AG 区之后）也是对的。代码上没有剩余的阻塞点，剩下的条件是 AMD CI 的两个 Monokernels 步骤通过；描述中的 "bit-exact" 措辞、gfx942 上不用的分配和 README 的超时说明为可选的改进。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/models/deepseek_v41/amd/mono/layer.py:463-475` — 📝 nit

```text
peer_alloc_bytes and dense_err_offset key on tp in TAG_FREE_TPS only, so gfx942's TP8 fast build now also allocates the four tag-free regions (about 15 MiB per runner) on top of its RS/AG regions, although dense_seam and tp4_tuned are never on there. _check_waits also adds an assert per step on gfx942. Consider gating these on not GFX942, or noting the gfx942 increase in the description.
```

**C2** `vllm/models/deepseek_v41/amd/mono/README.md:115-122` — 📝 nit

```text
Each re-poll is a set of system-scope loads plus s_sleep 1, so 2^31 - 1 of them is likely tens of minutes rather than minutes. On ROCm torch builds the _assert_async failure is a bare abort() with no message. Could you state both here, so a timeout can be recognized when it happens?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the quick follow-up. All three earlier issues are fixed: reproducible_select forwards proj, the index projections flag the runner's sticky word, and each runner, including the DSpark draft's, checks its word at its first layer, with a new test in both CI steps. Keeping the tag-free words off gfx942's fast build after the rebase is also right. Before merging, I'd like to see the two Monokernels steps of the running AMD CI build pass. Optional: reword "all bit-exact" for the index projections, and skip the unused tag-free allocation on gfx942. Approve once CI is green.
```
