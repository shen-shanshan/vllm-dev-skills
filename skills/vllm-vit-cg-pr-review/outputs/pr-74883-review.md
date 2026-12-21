---
pr: 74883
repo: vllm-project/vllm
head_sha: fc83f6aba2c2e7449303fbf72c9dc1582ccd2138
verdict: needs-work
reviewed_at: 2026-12-21T09:00:45Z
skill: vllm-vit-cg-pr-review
main_sha: 82a2e12f89
---

# PR #74883: [MM][CG] Support audio encoder CUDA graph for Qwen2-Audio

> **Author**: @Lei9Yang | **State**: OPEN（非 draft） | **Date**: 2026-12-16（复审 2026-12-21，第二次）
> **Branch**: `feat/qwen2-audio-encoder-cudagraph` → `main` | **Labels**: documentation, qwen, nvidia, verified
> **Changes**: +518 -44 lines across 3 files | **ViT CG 相关性**: 完全相关（音频 encoder，复用同一 manager/协议） | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 encoder CUDA graph review 意见（对照 vllm main `82a2e12f89`）。

---

## 复审说明（第二次，2026-12-21）

上次审查的 head 为 `233d078737`（main `c87c644b40`），本次 head 为 `fc83f6aba2`（main `82a2e12f89`）。

**自上次审查以来的变化**

- **代码**：只新增一个提交 `fc83f6aba2`（没有变基），回应 @shen-shanshan 12-21 的 nit：删除 `get_input_modality()` 和 `get_max_frames_per_video()` 两个覆盖方法；在 `qwen2_audio.py:123` 给 `_MIN_AUDIO_CUDAGRAPH_BUDGET` 加注释（"At 25 output tokens per second, 64 tokens cover about 2.56 s of audio."）；测试 host 补一个调用即 `AssertionError` 的 `get_max_frames_per_video()` 桩，因为 `ty` 把协议里的声明当作抽象方法。
- **核对**：main 上 manager 用 `config.modalities` 和 `supports_batch(modality, ...)` 分派模态，只有 `encoder_cudagraph_utils.py` 的 mixin 和 GLM/Gemma 自己会调 `get_input_modality()`，Qwen2-Audio 两者都不用，删除后行为不变。capture / replay / eager 三条路径没有改动。
- **main 变化**：PR 现落后 main 25 个提交，与 `82a2e12f89` 可干净合并。
- **评论与 CI**：作者已回复 nit，FA2 / Triton 下 14 个单测仍然全部通过（`VLLM_GPU_SYNC_CHECK=error`）。pre-commit、DCO 通过，readthedocs 运行中。

**上次意见的状态**

| # | 上次意见 | 状态 | 依据（新 head） |
|---|---------|------|----------------|
| 1 | ⚠️ 短音频与多 clip batch 开启 graph 后变慢 | ❌ 未解决（未发评论） | `qwen2_audio.py:1173-1174` 容量公式和描述中的数据都没有变化 |
| 2 | ⚠️ CI 仍缺少端到端 eager-vs-graph 测试 | ❌ 未解决（未发评论） | `test_audio_encoder_cudagraph.py` 未改动 |
| 3 | 📝 Audio encoders 段落的描述对 Qwen2-Audio 不成立 | ❌ 未解决（未发评论） | `docs/design/cuda_graphs_multimodal.md:53` 不变 |
| 4 | 📝 冗余协议方法与无推导的 min budget | ✅ 已解决 | 两个方法已删除，常量已加注释；`max_budget < 64` 时的钳位仍无注释，影响很小，不再单列 |
| 5 | 📝 单测缺少极短 clip（0 输出 token）用例 | ❌ 未解决 | `test_encoder_cudagraph.py:2588-2591` 参数化最短仍为 7 帧 |
| 6 | 📝 FA/Triton 分支绕过 `maybe_recompute_cu_seqlens` 的 OOT 覆盖 | ❌ 未解决 | `qwen2_audio.py:500-504` 不变 |

<details>
<summary>第一次复审说明（head <code>233d078737</code>）</summary>

上次审查的 head 为 `58dbe6d3ca`（main `4ad0b8659f`），本次 head 为 `233d078737`（main `c87c644b40`）。

**自上次审查以来的变化**

- **代码**：作者把 PR 变基到 `36a0cca313`（main 上的 #69236 改了 `qwen2_audio.py` 的 processor 部分，造成过冲突），并新增一个 pre-commit 修复提交：测试 host 补上 `get_mm_lora_token_counts()`（调用即 `AssertionError`，manager 不会调用它），删除一个多余空行。用 `git range-diff` 对比，模型代码、单测逻辑和文档行与上次审查的内容完全一致，只是行号整体后移（`qwen2_audio.py` 约 +155 行）。
- **main 变化**：base 之后 main 上的 #74909 删除了 ViT 注意力 wrapper 的 custom op 包装，但 FA/Triton wrapper 仍在 capture 时对 `max_seqlen` 做 `.item()`，PR 的 `max_seqlen` 上界推导依然成立；PR 没有引用被删除的 op 名。PR 与 main `c87c644b40` 可干净合并，三个改动文件在 base 之后没有被 main 修改。
- **PR 描述**：大幅更新。新增 `FLASH_ATTN`（FA2）与 `TRITON_ATTN` 下各 14 个单测通过的记录及后端审计脚本；用真实权重的整条音频路径微基准替换了原先的合成数据；新增 `vllm serve` 流式 TTFT 端到端对比（三组、两张 RTX PRO 5000）和首 token 一致性统计；给出全部复现脚本。
- **评论**：@shen-shanshan 12-20 提了两条行内评论（`FLASH_ATTN` 验证、benchmark 证据），作者已逐条回复并更新描述。CI：pre-commit、DCO、readthedocs 全部通过。

**上次意见的状态**

| # | 上次意见 | 状态 | 依据（新 head） |
|---|---------|------|----------------|
| 1 | ⚠️ 缺少端到端 eager-vs-graph 测试与精度证据 | 🟡 部分解决 | 描述中补了真实 checkpoint 的 graph on/off 首 token 对比（378/384、254/256、381/384 一致）和 padding 对照实验；但 CI 中仍无端到端测试，`tests/models/multimodal/generation/test_audio_encoder_cudagraph.py` 未改动，单测仍只有 `test_encoder_cudagraph.py:2436-2624` 的 2 层随机塔 |
| 2 | ⚠️ 文档声明支持 `FLASH_ATTN`，但只验证了 `TRITON_ATTN` | ✅ 已解决 | 描述给出 FA2 下 14 passed，审计脚本确认每个 GPU 用例两层都走 FA2；真实模型微基准断言 32 层均为 FA2。`docs/design/cuda_graphs_multimodal.md:49` 保留 `FLASH_ATTN` 是合理的 |
| 3 | ⚠️ 性能数据只有塔级微基准，无命令/脚本，无端到端数字 | ✅ 已解决（引出新问题） | 描述贴出 `encoder.py` / `measure.py` 与服务命令，计时范围写清楚了（含 conv 前端、池化、projector），`max_abs_diff=0` 的说法已撤回、改为如实报告数值差异。新数据显示 5 s 与 2×5 s 变慢，见新意见「短音频与多 clip batch 开启 graph 后变慢」 |
| 4 | 📝 Audio encoders 段落的描述对 Qwen2-Audio 不成立 | ❌ 未解决 | `docs/design/cuda_graphs_multimodal.md:53` 仍写 "the smallest budget is one attention window (104 tokens, 8 s of audio)" |
| 5 | 📝 冗余协议方法与无推导的 min budget | ❌ 未解决 | `qwen2_audio.py:1079-1083` 两个不会被调用的方法仍在；`:123` 的 `_MIN_AUDIO_CUDAGRAPH_BUDGET = 64` 仍无注释 |
| 6 | 📝 单测缺少极短 clip（0 输出 token）用例 | ❌ 未解决 | `test_encoder_cudagraph.py:2585-2588` 参数化最短仍为 7 帧 |
| 7 | 📝 FA/Triton 分支绕过 `maybe_recompute_cu_seqlens` 的 OOT 覆盖 | ❌ 未解决（作者未回应） | `qwen2_audio.py:500-504` 不变 |

</details>

---

## 1. 总结 (Summary)

本 PR 让 `Qwen2AudioForConditionalGeneration` 的音频塔（32 层 packed-varlen Whisper 式 transformer）接入 `SupportsEncoderCudaGraph`。做法参照 main 上 Qwen3-Omni / Qwen3-ASR 的音频 CG（#68831）：把 `Qwen2AudioEncoder.forward` 拆成 `embed_audio_features()`（conv 前端 + 帧打包 + 位置编码，eager）、`prepare_encoder_metadata()`（eager、capture、replay 三处共用）和 `forward_transformer()`（只有它进 graph）；stride-2 池化、`layer_norm` 和 `multi_modal_projector` 在 `postprocess_encoder_output()` 中 eager 执行。capture buffer 按 `2 * token_budget + min(max_batch_size, token_budget)` 行分配，覆盖奇数长度 clip 的最坏情况；只在 `FLASH_ATTN` / `TRITON_ATTN` 下开启。作者补齐了 FA2 验证、可复现脚本和真实模型的端到端 TTFT，第二次复审时又删除了冗余方法、给最小 budget 加了注释，正确性仍没有发现问题。新数据显示收益只出现在 30 s 音频（TTFT -1.3%～-4.4%），5 s 和 2×5 s 输入反而变慢（微基准 2×5 s 慢 20%），CI 也仍然没有端到端测试，所以结论维持需要修改。

## 2. 背景与动机 (Background & Motivation)

本 PR 属于 encoder CUDA graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175)。音频 encoder 接入同一套 manager 的先例是 #68831（Qwen3-Omni / Qwen3-ASR 音频塔）。那个 PR 在 `docs/design/cuda_graphs_multimodal.md` 中新增了 "Audio encoders" 表，并加了端到端测试 `tests/models/multimodal/generation/test_audio_encoder_cudagraph.py`（Qwen3-ASR-0.6B，`FLASH_ATTN` / `TRITON_ATTN` 两个后端下 eager 与 graph 的 logprobs 对比）。

作者的动机是：Qwen2-Audio 每次音频 prefill 都要 eager 发射 32 层 transformer 的全部 kernel。更新后的描述中的验证（RTX PRO 5000 72 GB，SM120）：
- 单测：`VLLM_GPU_SYNC_CHECK=error` 下，FA2 与 `TRITON_ATTN` 各 14 passed（6 个 host 侧、8 个 GPU），审计脚本确认后端选择。
- 整条音频路径微基准（真实权重、FA2，含 conv、池化、projector）：2 s 4.853→4.118 ms，5 s 4.499→4.704 ms，30 s 18.468→16.255 ms，2×5 s 6.200→7.467 ms。
- 流式 TTFT（`vllm serve`，TP=1，c=1，三组）：30 s 在三组中都下降 1.3%～4.4%；2 s 有升有降；5 s 和 2×5 s 在 8 对中有 6 对变慢。
- 数值：graph on/off 首 token 在 378/384、254/256、381/384 对请求中一致，差异只出现在 2 s / 5 s；作者用 "eager 输入 pad 到 replay 行数后可复现 replay 输出" 的对照实验，说明差异来自 padding 改变了 GEMM 的 M 维。作者也承认对任务精度的影响尚未评估。
- 描述勾选了 "AI assistance was used"，pre-commit 修复提交注明与 Codex 共同完成。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/qwen2_audio.py` (+344 -44) | 删除 `_prepare_attn_metadata`，`Qwen2AudioEncoder` 拆为 `embed_audio_features` / `prepare_encoder_metadata` / `forward_transformer`，新增 `device` property；`forward` 改为组合调用这三个方法，语义不变。`Qwen2AudioForConditionalGeneration` 实现协议的 11 个方法（:1060-1262） |
| `tests/v1/cudagraph/test_encoder_cudagraph.py` (+193) | `TestQwen2AudioEncoderCudaGraph`（host 侧）+ `TestQwen2AudioEncoderCudaGraphReplay`（2 层随机权重小塔，GPU）；复审新增测试 host 的 `get_mm_lora_token_counts()` 桩 |
| `docs/design/cuda_graphs_multimodal.md` (+1) | Audio encoders 表新增 `Qwen2AudioForConditionalGeneration` 行（:49） |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[音频 batch: input_features N×128×3000<br/>feature_attention_mask 在 host] --> S{supports_batch<br/>audio 且无 audio_embeds}
    S -- 否 --> EM[embed_multimodal 原 eager 路径]
    S -- 是 --> B{item 数 ≤ max_batch_size 且<br/>Σ输出 token ≤ 最大 budget?}
    B -- 否 --> FF[eager 快速回退<br/>encoder_eager_forward<br/>conv + 打包 + 32 层 transformer]
    B -- 是 --> R[prepare_encoder_cudagraph_replay_buffers<br/>embed_audio_features eager conv 前端<br/>prepare_encoder_metadata cu_seqlens]
    R --> C[拷入共享前缀 buffer<br/>hidden_states 补零 / cu_seqlens 重复末值]
    C --> G[graph.replay<br/>forward_transformer 32 层]
    G --> P[postprocess_encoder_output<br/>截取有效行 → stride-2 池化 → layer_norm → projector]
    FF --> P
    P --> O[scatter_output_slices 按 output_tokens 切分]
    subgraph 启动时捕获 largest-first
      K[budget 64..max 按网格生成] --> L[capture 输入: hidden_states 2B+min bs,B 行<br/>dummy clip 按 1500 切分<br/>max_seqlen_override = 单 clip 上界]
      L --> M[录制 forward_transformer]
    end
```

```mermaid
graph LR
    subgraph 共用元数据
      PM[Qwen2AudioEncoder.prepare_encoder_metadata]
    end
    PM --> E1[eager forward / encoder_eager_forward]
    PM --> E2[capture: max_num_seqs 补空序列 + max_seqlen_override]
    PM --> E3[replay: max_seqlen_override=1500，graph 内使用捕获时烘焙的值]
```

### 3.3 关键实现细节

- **token 计数口径**：budget 与 `EncoderItemSpec.output_tokens` 都按池化后的输出 token 计，graph 里跑的是池化前的 transformer token。每个 clip 满足 `T ≤ 2o+1`，所以 `Σ T ≤ 2·budget + 条目数`，capture 行数 `2B + min(max_batch_size, B)`（`qwen2_audio.py:1169-1174`）足够；越界时 `_replay_exceeds_capture` 回退 eager。
- **固定附加行**：`min(max_batch_size, B)` 这一项对每个 budget 都存在。自动推导时 `max_batch_size = min(max_budget // 64, 64)`，常见配置下就是 64。以作者的 `max_num_batched_tokens=4096` 为例：5 s clip（o=125）落在 budget 128，graph 跑 320 行、实际 250 行；2×5 s（Σo=250）落在 budget 256，跑 576 行、实际 500 行，`cu_seqlens` 还要补到 64 条空序列。
- **`max_seqlen`**：capture 时取 `min(2B+items, 1500)`，FA/Triton wrapper 在捕获时 `.item()` 烘焙（#74909 之后仍是如此）；replay 时单 clip 的 `T` 不会超过该值。
- **后处理**：`postprocess_encoder_output` 从 `batch_mm_kwargs` 重新计算 `token_lengths`，截取有效行后池化、`layer_norm`、projector；池化的 `mean` 产生新张量，不会别名 graph 输出 buffer。
- **eager 等价**：`forward()` 仍按原顺序组合三段；唯一差异是 FA/Triton 下 `cu_seqlens` 直接 `async_tensor_h2d`（`:499-503`），不再经过 `maybe_recompute_cu_seqlens`，in-tree 平台上两者等价。
- **配置**：`modalities=["audio"]` 只在 audio_tower/projector 存在且后端为 FA/Triton 时开启（`:1066-1077`）；`out_hidden_size = text_config.hidden_size`；`eager_fallback_fast_path=True`；`cudagraph_mm_encoder` 在 main 上默认关闭，属于 opt-in。

## 4. 涉及的技术原理 (Technical Principles)

**Qwen2-Audio 音频塔**：Whisper-large 式 encoder。128 维 log-mel 特征（30 s 填充到 3000 帧，`feature_attention_mask` 标记有效帧）经 `conv1`（k=3）和 `conv2`（k=3, stride 2）得到每 20 ms 一个 token（最多 1500），加上可学习的绝对位置编码后进入 32 层 transformer（d_model=1280，20 头），再做 stride-2 平均池化（每 40 ms 一个 token）、LayerNorm，最后由线性 projector 映射到 LLM hidden size。vLLM 把整个 batch 的有效帧打包成一条 varlen 序列，由 `cu_seqlens` 隔开。

**按 token budget 捕获和回放**：manager 启动时按 budget 网格（1024 以下四分之一倍频程，1024–2560 每 128 一档，再往上按 1/8 倍频程，默认上限 5120）从大到小逐个捕获，所有 budget 共享最大一档 buffer 的前缀视图。运行时一个 batch 只回放能装下它的最小 budget，超出时整体 eager。

**收益与代价**：CUDA graph 省的是 host launch 时间，代价是把行数 pad 到 budget 的容量（这里还要再加 `max_batch_size` 行）以及把 `cu_seqlens` pad 到 `max_batch_size` 条序列。30 s 音频单 clip 的 padding 比例小，launch 合并的收益占上风；5 s 单 clip 和多 clip 短音频 padding 比例高（28% / 15% 的额外行，外加 62～63 条空序列），描述中的数据也正是在这两类输入上变慢。padding 也解释了数值差异：GEMM 的 M 维改变会改变 BF16 累加顺序，作者的对照实验已证实这一点。

## 5. 评论区讨论亮点 (Discussion Highlights)

- @shen-shanshan（12-20）问 `FLASH_ATTN` 是否测过、要求贴微基准脚本并说明计时范围、补端到端 TTFT。作者（12-20）回复：FA2 下 14 个单测全过并做了后端审计；用真实权重微基准替换了合成数据并贴出脚本；在 `cudagraph_mm_encoder` 开/关下测了流式 TTFT，30 s 下降 1.3%～4.4%，短音频结果不稳定，两段 5 s 在 8 对中有 6 对变慢，并记录了短输入上偶发的首 token 变化。作者的回应坦诚、数据完整，但还没有处理短音频的变慢问题。
- @shen-shanshan（12-21）nit：删除两个不会被调用的协议方法，并给 `_MIN_AUDIO_CUDAGRAPH_BUDGET` 加注释。作者在 `fc83f6aba2` 中照做并回复，已解决。
- mergify 在 12-20 提示 pre-commit 失败和合并冲突，作者已通过变基和 `233d078737` 修复。claude[bot] 因 fork PR 未运行。
- 目前没有 approve。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 性能：短音频与多 clip batch 变慢 | 中 | 见「短音频与多 clip batch 开启 graph 后变慢」 |
| 测试覆盖：CI 无真实 checkpoint 的端到端对比 | 中 | 见「CI 仍缺少端到端 eager-vs-graph 测试」 |
| 正确性：graph 与 eager 数值 | 低 | 容量、`max_seqlen` 上界、padding、不别名均已对照 main 核实；首 token 1%～2% 不一致来自 padding 改变 GEMM 形状，作者已用对照实验证实 |
| 文档准确性 | 低 | 见「Audio encoders 段落的描述对 Qwen2-Audio 不成立」 |
| 兼容性：OOT 平台 | 低 | 见「FA/Triton 分支绕过 `maybe_recompute_cu_seqlens` 的 OOT 覆盖」 |

---

## 7. Review 意见 (Findings)

对照 vllm main `82a2e12f89`（PR base `36a0cca313`，落后 25 个提交，可干净合并；其间 #74909 改了 ViT 注意力 wrapper，但对本 PR 的行为没有影响）。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（签名与 main 一致） | ✅ |
| eager / capture / replay 共用元数据 | ✅ |
| capture 容量 / `max_seqlen` / padding / 输出不别名 | ✅（已逐项核对） |
| 文档支持表 | ⚠️ 已加行，后端已验证，但表下段落对本模型不成立 |
| example 注册 | — 音频 example 没有 encoder CG 开关，不需要（同 #68831） |
| 端到端测试（`test_audio_encoder_cudagraph.py`） | ❌ 未加 |
| 单测（`test_encoder_cudagraph.py`） | ✅ host 侧 + GPU replay，FA2 / Triton 均通过；缺极短 clip |
| benchmark | ✅ 脚本齐全；⚠️ 短音频与多 clip 变慢 |
| 精度 | ⚠️ 首 token 对比已做，任务精度未评估 |

| 意见类型 | 数量 |
|---------|------|
| 【性能】 | 1 |
| 【测试】 | 2 |
| 【注释/文档】 | 1 |
| 【设计】 | 1 |

### ⚠️ 建议修复

**⚠️【性能】短音频与多 clip batch 开启 graph 后变慢** `[已验证]`（上次意见，❌ 未解决）
- **问题**：作者自己的数据显示，整条音频路径微基准中 5 s 由 4.499 变为 4.704 ms（+4.6%），2×5 s 由 6.200 变为 7.467 ms（+20%）；流式 TTFT 中 2×5 s 在三组里有两组变慢（44.11→46.90、44.62→46.23 ms），5 s 在 8 对中有 6 对变慢。只有 30 s 稳定受益（TTFT -1.3%～-4.4%）。从代码看，`qwen2_audio.py:1173-1174` 的 `max_items = min(max_batch_size, token_budget)` 让每个 budget 都多出 `max_batch_size`（常见配置为 64）行，同时 `cu_seqlens` 要补到 64 条序列：5 s clip 在 budget 128 下跑 320 行（实际 250），2×5 s 在 budget 256 下跑 576 行（实际 500）。变慢是否完全由这部分 padding 造成，还需要作者用 profile 确认 `[推测]`。
- **影响**：语音助手、ASR 等常见负载以几秒的短音频为主，用户打开 `cudagraph_mm_encoder` 后，最常见的输入反而变慢；目前文档也没有说明适用场景。
- **行动**：建议作者先确认短输入变慢的来源（例如把 `encoder_cudagraph_max_vision_items_per_batch` 调小，或按池化前的 transformer token 计 budget，看 5 s / 2×5 s 是否回到持平），再选择收紧容量上界、调整最小 budget，或在文档中写明该模型的 graph 主要对长音频有收益、给出推荐配置。

**⚠️【测试】CI 仍缺少端到端 eager-vs-graph 测试** `[已验证]`（上次意见，🟡 部分解决）
- **问题**：描述中已补真实 checkpoint 的 graph on/off 首 token 对比和 padding 对照实验，这部分证据足够说明数值差异的来源。但 CI 中仍只有 `tests/v1/cudagraph/test_encoder_cudagraph.py:2436-2624` 的 2 层、d_model=128 随机塔，manager 也只用了 `[64, 512, 1024]` 三档 budget 和 `max_batch_size=8`，与真实部署的网格和 64 条序列不同；`tests/models/multimodal/generation/test_audio_encoder_cudagraph.py` 没有加入 Qwen2-Audio。
- **影响**：真实配置（32 层、自动网格、`max_batch_size=64`、processor 实际产出的 mask）下的 graph 路径不受 CI 保护，后续 manager 或音频塔的改动可能悄悄破坏它。
- **行动**：建议作者在 `test_audio_encoder_cudagraph.py` 中参数化加入 Qwen2-Audio（两个后端，开/关 `cudagraph_mm_encoder` 对比 logprobs，用 `check_logprobs_close` 容忍 padding 带来的 top-1 翻转），可用 `hf_overrides` 缩减 text 层数以适配 L4。

### 📝 建议 / 备注

**📝【注释/文档】Audio encoders 段落的描述对 Qwen2-Audio 不成立** `[已验证]`（上次意见，❌ 未解决）
- **问题**：`docs/design/cuda_graphs_multimodal.md:53`（未改动）仍写 "the smallest budget is one attention window (104 tokens, 8 s of audio)"。Qwen2-Audio 没有窗口注意力，最小 budget 是 64 个输出 token（约 2.56 s），池化、`layer_norm` 和 projector 都在 graph 外。
- **影响**：会误导用户估算 budget 和音频时长。
- **行动**：建议作者把这句话限定到 Qwen3-Omni / Qwen3-ASR，并补一句 Qwen2-Audio 的最小 budget 和 graph 范围；若采纳上一条性能意见，也可在此写明适用场景。

**📝【测试】单测缺少极短 clip（0 输出 token）用例** `[已验证]`（上次意见，❌ 未解决）
- **问题**：`test_replay_matches_eager`（`test_encoder_cudagraph.py:2588-2600`）最短仍为 7 帧（`T=4`、`o=2`），没有覆盖 `T=1`、`o=0` 的 clip（transformer 中占 1 行、输出中占 0 个 token）。
- **影响**：容量推导里的 `+ max_items` 项和池化丢弃奇数尾 token 的边界没有测试保护。
- **行动**：建议在参数化中加入含 `[1, 2, 3]` 帧的混合 batch。

**📝【设计】FA/Triton 分支绕过了 `maybe_recompute_cu_seqlens` 的 OOT 覆盖** `[已验证]`（上次意见，❌ 未解决）
- **问题**：`prepare_encoder_metadata` 在 `qwen2_audio.py:500-504` 对 FA/Triton 直接 `async_tensor_h2d`，eager 路径也走这里；main 原实现对所有后端都调用可被 OOT 平台覆盖的 `maybe_recompute_cu_seqlens` / `maybe_compute_seq_lens`。in-tree 平台上等价，Qwen3-Omni 也是同样写法。
- **影响**：如果某个 OOT 平台对 FA/Triton 覆盖了这两个方法，它的 eager 音频路径会悄悄改变行为。
- **行动**：建议 review 时追问作者这是否有意为之；如果只为 graph，可以只在 capture/replay 时走直传分支。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**。实现仍然正确，作者对每条评论都回应得很快，这次的 nit 也已处理。合入前仍需处理两点（这两条上次没有发到 PR 上）：一是解释并缓解 5 s / 2×5 s 输入开启 graph 后的变慢（至少在文档中写明适用场景），二是在 CI 中加入真实 checkpoint 的端到端 eager-vs-graph 测试。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/models/qwen2_audio.py:1169-1174` — ⚠️ comment

```text
Thanks for the detailed numbers. They show 5 s and 2x5 s getting slower with graphs (encoder 6.20 -> 7.47 ms for 2x5 s), and I suppose part of it is the extra `min(max_batch_size, budget)` rows plus 64 padded sequences on every budget. Could you check whether lowering `encoder_cudagraph_max_vision_items_per_batch` or a tighter capacity bound fixes this, or at least document that graphs mainly help long clips?
```

**C2** `tests/v1/cudagraph/test_encoder_cudagraph.py:2588-2600` — ⚠️ comment

```text
These unit tests only use a 2-layer random tower with 3 budgets and max_batch_size=8, so the real Qwen2-Audio path is not covered in CI. Can we add Qwen2-Audio to `tests/models/multimodal/generation/test_audio_encoder_cudagraph.py` (FLASH_ATTN and TRITON_ATTN, `check_logprobs_close` with graphs on/off, `hf_overrides` to fit L4)? Adding a `[1, 2, 3]`-frame case here would also cover zero-output clips.
```

**C3** `docs/design/cuda_graphs_multimodal.md:49` — 📝 comment

```text
The paragraph below this table (unchanged line 53) says the smallest budget is one 104-token attention window, which only holds for Qwen3-Omni/Qwen3-ASR. Could you scope that sentence and add a note for Qwen2-Audio (64 output tokens, about 2.56 s, pooling and projector outside the graph)?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for addressing the nit so quickly. The FA2 validation, reproducible scripts and honest end-to-end numbers answer the earlier questions, and the capture sizing and shared metadata still look correct against current main. Two things remain before merge: the data shows 5 s and 2x5 s inputs getting slower with graphs, so please find the cause (likely padding rows and sequences) and fix it or document where graphs help; and please add Qwen2-Audio to the end-to-end audio encoder graph test in CI.
```
