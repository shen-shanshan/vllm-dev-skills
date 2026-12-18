---
pr: 73133
repo: vllm-project/vllm
head_sha: cdd6910e5f211d9da0e93d02dbc2e85710b50657
verdict: needs-work
reviewed_at: 2026-12-18T04:31:11Z
skill: vllm-rocm-pr-review
---

# PR #73133: [ROCm][Perf][DSv4.1] Opt-in FP8 target LM head shared with the DSpark

> **Author**: @okorzh-amd | **State**: OPEN | **Date**: 2026-12-09（最近更新 2026-12-17）
> **Branch**: `okorzh/dsv41-fp8-target-head` → `main` | **Labels**: rocm, speculative-decoding, ready, qwen, deepseek, mrv2, dflash
> **Changes**: +140 -11 lines across 7 files | **ROCm 相关性**: 完全相关（新 key 只在 ROCm gfx950 上被接受；共享的 config / DSpark 加载代码默认行为不变）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见（对照 vllm main `33d70b8759`）。

---

## 1. 总结 (Summary)

DeepSeek-V4.1 + DSpark 在设置 `"draft_lm_head_quantization": "fp8"` 时，drafter 已经持有一份 target LM head 的 FP8 per-channel 副本，但 target 每次 verify 仍读 BF16 head。本 PR 新增一个默认关闭的 `--speculative-config` key `"target_lm_head_quantization": "fp8"`，让 ROCm 上的 DSv4.1 target 也用这份 FP8 副本计算 logits，不增加任何权重。启动检查只在 ROCm gfx950、`DSparkV41DraftModel`、drafter 副本为 `fp8_per_channel`、head dtype 等于模型 dtype、target TP=2、未开 Elastic EP 时接受这个 key。实现很小，且正确：副本不注册为 target 的子模块，权重重载时原地刷新，`--monokernel` 的 fused LM head 也经由 `compute_logits_local` 读到它。主要问题不在代码，而在收益与证据：decode step 只快约 0.4–0.8%，在 c16 recipe 的工作点（4 个请求）没有被统计确认；两组 12-16 的精度结果都低约 0.6 分且无法排除；描述引用的原始结果评论在 PR 上并不存在。

## 2. 背景与动机 (Background & Motivation)

- LM head 为 129,280 × 5,120。TP2 时每个 rank 每步读 64,640 × 5,120 的 BF16 权重（631 MiB）。作者在 MI355X 上测得这个 GEMM 用 BF16 需 99.1–102.2 µs，用 FP8 副本需 60.5–61.5 µs；TP4 / TP8 上 FP8 副本反而更慢（TP4：60.1–62.7 vs 53.3–56.2 µs；TP8：60.5–61.3 vs 26.5–27.4 µs），所以只在 TP2 接受。
- #69574（已合入）提供 drafter 侧的 `draft_lm_head` 字段与 `"fp8"` 别名，本 PR 在其基础上让 target 共用那份副本。
- 作者在描述中给出两种形态：A（本 PR，在 `--speculative-config` 里再加一个 key，限定在测过的配置上）与 B（使用上游的 `--quantization-config.lm_head fp8_per_channel`，只需在 `DeepseekV41LLMForCausalLM` 构建 head 时传入 `quant_config`，不需要新 key，也不保留 BF16 权重，但只在 GPU 上跑过一次）。fxmarty-amd 在 RFC #68711 中（12-03）说过 `draft_lm_head_quantization` "should probably not be extended further"，作者表示 maintainer 若倾向 B 可以切换。
- 时间线：12-15 @frida-andersson 要求补全 Details（与 #69574 / #70215 的比较）、贴原始 `vllm bench serve` / `lm_eval` 输出、GPQA 与接受长度，并要求只在 TP2 + CDNA4 接受；作者 12-17 以第三个提交 `0e4dac39dd` 改为拒绝。12-17 @dllehr-amd 指出 Elastic EP 新加入的 rank 会用 dummy 权重生成 FP8 副本、之后不再刷新，开启 key 后会用错误的 logits 采样；作者确认并在 `313d99f070` 中把 Elastic EP 加入拒绝条件。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/config/speculative.py` (+9) | 新字段 `target_lm_head_quantization: Literal["fp8"] \| None = None`；加入 speculator 选项白名单与 `compile_factors` 的忽略列表 |
| `vllm/v1/worker/gpu/spec_decode/dspark/config.py` (+23) | `_on_gfx950()` 辅助函数；`apply_options` 中的启动检查（六个条件，任一不满足即 `ValueError`） |
| `vllm/v1/worker/gpu/spec_decode/dspark/utils.py` (+7 -1) | `load_dspark_model` 取回 `share_target_lm_head` 返回的副本，key 开启时调用 `target_language_model.use_quantized_lm_head(copy)` 并打日志 |
| `vllm/models/deepseek_v41/amd/model.py` (+10 -5) | 类属性 `quantized_lm_head = None`；`use_quantized_lm_head` 用 `object.__setattr__` 存引用（不注册为子模块）；`compute_logits` / `compute_logits_local` 使用 `self.quantized_lm_head or self.lm_head` |
| `tests/test_config.py` (+44) | 启动检查的 5 个参数化用例（TP1/TP4/非 gfx950/Elastic EP 拒绝，TP2+gfx950 接受）；MuseSpark 拒绝列表加一行 |
| `tests/model_executor/test_qwen3_omni.py` (+21 -5) | `load_dspark_model` 在 key 开启时把副本交给 target |
| `tests/v1/worker/test_gpu_draft_lm_head.py` (+26) | ROCm GPU 用例：交给 target 后，`compute_logits` / `compute_logits_local` 与 FP8 副本逐位一致，副本不在 `target.modules()` 中 |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[启动: SpeculativeConfig] --> B{target_lm_head_quantization 设置?}
    B -- 否 --> Z[与 main 相同]
    B -- 是 --> C{gfx950 且 DSparkV41 且 draft 副本 fp8_per_channel<br/>且 head_dtype==dtype 且 TP==2 且无 Elastic EP?}
    C -- 否 --> E[ValueError]
    C -- 是 --> D[load_dspark_model]
    D --> F[share_target_lm_head:<br/>quantized_lm_head_copy target.lm_head → FP8 副本<br/>装到 drafter.lm_head]
    F --> G[target.use_quantized_lm_head 副本<br/>object.__setattr__，不注册子模块]
    G --> H[compute_logits / compute_logits_local<br/>head = quantized_lm_head or lm_head]
    H --> I[verify 与采样都基于 FP8 logits]
    J[权重重载 / weight transfer] --> K[on_target_weights_replaced<br/>refresh_quantized_lm_heads drafter<br/>原地 copy_ 到同一个副本] --> H
```

### 3.3 关键实现细节

- **副本只有一份**：`quantized_lm_head_copy` 从 BF16 head 的存储量化出 FP8 权重，drafter 与 target 引用同一个 module。`refresh_quantized_lm_heads` 遍历 drafter 的模块并原地 `copy_`，target 的引用随之更新；CUDA graph 中的指针也保持有效。
- **不注册子模块**：`object.__setattr__` 绕过 `nn.Module.__setattr__`，所以 target 的 `state_dict`、权重加载和层级 reload 都与 main 相同；BF16 head 仍是副本的来源。
- **`--monokernel` 路径**：`model_state.py` 的 `MonoLmHead.serve` 调用 `self.model.compute_logits_local(hidden_states)`，VL 包装模型也把 `compute_logits(_local)` 转发给 language model，所以 fused LM head + 采样也会用 FP8 副本。shard 几何（`vocab_start`、`num_embeddings_per_partition`）取自 BF16 head，副本由同样参数构建，二者一致。
- **amd_kernels 路由**：`akr_draft.lm_head_logits` 要求 `lm_head.tp_size == 1`，在只接受 TP2 的配置下不会走到，FP8 head 不会被当作 BF16 GEMM 调用。
- **默认路径**：key 为 `None` 时 `quantized_lm_head` 是类属性 `None`，`compute_logits` 行为与 main 相同；`share_target_lm_head` 的返回值在 main 上本就存在（此前被丢弃）。

## 4. 涉及的技术原理 (Technical Principles)

**投机解码中 target head 的角色**：drafter 的 head 只影响候选 token 和接受长度；target head 的 logits 决定 verify 时接受哪些 token、并在拒绝处重新采样，所以改变 target head 精度会直接改变输出分布。这也是作者把它设为默认关闭的原因。

**FP8 per-channel 权重量化**：每个输出通道（词表行）一个 scale，GEMM 读 1 字节权重而非 2 字节。TP2 时 LM head 的单 rank GEMM 是带宽受限的大矩阵，读量减半能把 ~100 µs 降到 ~61 µs；TP4 / TP8 时每 rank 的 shard 变小，FP8 GEMM 的固定开销反而占主导，所以更慢。

**数值影响**：作者在线上 replica 中统计到 34,063 行里有 521 行（1.53%）FP8 与 BF16 的 top-1 不同。greedy 下这会改变后续整条路径，所以精度评估需要成对、足够大的样本才能区分噪声与真实下降。

## 5. 评论区讨论亮点 (Discussion Highlights)

- @frida-andersson：Details 章节缺失；要求贴出原始 `vllm bench serve` 与 `lm_eval` 输出、GPQA-Diamond 与接受长度；inline 要求把测量数字移出 docstring，并且只在 TP2 + CDNA4 接受。作者已补全描述、移走数字、改为拒绝。
- @dllehr-amd：Elastic EP 新 rank 的 FP8 副本来自 dummy 权重且不会刷新，开启 key 后会静默用错误 logits 采样。作者确认并在 `313d99f070` 中拒绝该组合，加了测试用例。
- 设计取舍（A 新 key vs B 上游字段）留给 maintainer，作者引用了 fxmarty-amd 在 RFC #68711 中反对继续扩展 `draft_lm_head_quantization` 的意见。
- CI：Buildkite #111685 在 `/ci retry` 后通过（"passed and blocked"，blocked 为待手动触发的步骤）。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性（数值） | Medium | 开启后 target logits 改变，精度下降未被排除；见「收益小且未被确认，精度损失未被排除」 |
| 正确性（副本失效） | Low | 重载 / weight transfer 原地刷新；Elastic EP 已拒绝 |
| 默认路径回归 | Low | key 默认关闭，`compute_logits` 与 main 等价 |
| 兼容性 | Low | 只在 ROCm gfx950 + TP2 + DSv4.1 DSpark 接受，其余平台不可达 |
| 证据可追溯性 | Medium | 见「描述引用的原始结果评论不存在」 |
| 可维护性 | Low | 新增一个 speculative-config key；与 B 方案二选一，需要 maintainer 决定 |

---

## 7. Review 意见 (Findings)

对照 vllm main `33d70b8759`。PR 合入 main 后的 head 落后 main 51 个提交，三方合并无冲突。我读了 `share_target_lm_head`、`quantized_lm_head_copy` / `refresh_quantized_lm_heads` / `share_source_lm_heads`、`on_target_weights_replaced`、`MonoLmHead`、VL 包装模型与 `akr_draft.lm_head_logits`，没有发现正确性问题：副本在重载时原地刷新，target 的引用始终有效；`--monokernel` 的 fused LM head 同样读到 FP8 副本；默认路径与 main 等价。新的 ROCm GPU 单测位于 `tests/v1/worker`，main 上由 "(MI355 DPX) V1 Executor + Worker" 镜像步骤运行。

| 意见类型 | 数量 |
|---------|------|
| 【注释/文档】 | 1 |
| 【设计】 | 1 |
| 【可维护性】 | 1 |

### ⚠️ 建议修复

**⚠️【注释/文档】描述引用的原始结果评论不存在** `[已验证]`
- **问题**：描述 Results 一节写 "The commands and the raw `vllm bench serve` and `lm_eval` output of the second run are in the results comment on this PR."，但 PR 上作者只有两条长评论（回复 frida 的补全说明、回复 dllehr 的 Elastic EP 确认），都不含原始输出。@frida-andersson 12-15 的 review 明确要求贴出这些原始输出。
- **影响**：decode step 与 `lm_eval` / GPQA 的数字目前都无法追溯到原始输出，reviewer 的要求也就还没有满足。
- **行动**：建议作者把第二次运行（2026-12-16，main `62ff14d720`）的命令和原始 `vllm bench serve` / `lm_eval` 输出贴成 PR 评论，或改写描述中的这句话。

**⚠️【设计】收益小且未被确认，精度损失未被排除，同时新增了一个改变 target 数值的公开 key** `[已验证]`
- **问题**：
  - 按作者自己的数据，decode step 只快 0.20–0.85%；在 c16 recipe 的工作点（4 个请求）两次测量分别为 −18 µs ± 50 与 −22 µs ± 46，没有被确认；第二次运行的输出 token/s 也没有可确认的提升（−2.15% 到 +6.06%）。
  - 精度上，12-16 的两组都低约 0.6 分（`lm_eval` gsm8k −0.61，GPQA-Diamond −0.57，GPQA seed 1 单独 −3.28），RULER NIAH 64k/128k 两对都更低；作者自己写的是 "No loss is resolved, and none is excluded"。
  - 这个 key 改变的是 target 的 logits（每个 token 的 verify 和采样），而 RFC #68711 中 maintainer 已表示不宜继续扩展 `draft_lm_head_quantization`，本 PR 又新增一个并列的 key。
- **影响**：合入后会多一个需要长期维护的公开配置项，用户开启它换来的是未被确认的 <1% 收益和无法排除的精度下降。
- **行动**：建议 review 时请 maintainer 先在 A（新 key）与 B（上游 `--quantization-config.lm_head`）之间做决定；如果保留 A，建议作者在 4 个请求这一工作点用更多 server pair 把收益测到可以确认，并在 docstring 中明确说明这个 key 会改变输出、精度下降尚未排除。

### 📝 建议 / 备注

**📝【可维护性】`self.quantized_lm_head or self.lm_head` 依赖 Module 的真值** `[已验证]`
- **问题**：`model.py:1777` 与 `:1788` 用 `or` 在两个 `nn.Module` 之间选择。`nn.Module` 没有定义 `__bool__` / `__len__`，所以结果正确；但若以后 head 类型定义了 `__len__`（例如容器类模块），这里会静默选错。
- **行动**：建议改为 `self.quantized_lm_head if self.quantized_lm_head is not None else self.lm_head`。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**：代码小而正确，两位 reviewer 提出的问题（只在 TP2 + gfx950 接受、Elastic EP）都已修复，默认路径与 main 等价，`--monokernel` 路径也会使用 FP8 副本。合入前还需要：补上描述中引用的原始结果；并由 maintainer 在 A / B 两种形态之间做出决定——当前收益未被确认、精度下降未被排除，是否值得新增一个改变 target 数值的公开 key 需要明确结论。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/config/speculative.py:547-553` — ⚠️ comment

```text
This key changes the target's logits, but by the description the gain is 0.2-0.85% of a decode step, unresolved at 4 requests (the c16 recipe's operating point), and both 2026-12-16 accuracy sets are about 0.6 points lower with no loss excluded. Since RFC #68711 already argued against extending `draft_lm_head_quantization`, could a maintainer pick between this key and option B before merge?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
The change is small and correct: the copy is refreshed in place on reload, the mono LM head path uses it, and the TP2/gfx950/Elastic EP refusals look right. Two asks: the description points to a results comment with the raw bench and lm_eval output that is not on the PR, and a maintainer should decide between this key and option B given the unresolved gain.
```
