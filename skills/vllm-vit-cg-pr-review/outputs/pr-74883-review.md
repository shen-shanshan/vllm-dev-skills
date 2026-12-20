---
pr: 74883
repo: vllm-project/vllm
head_sha: 58dbe6d3ca42c5c71f347d549cd047a04a70a90e
verdict: needs-work
reviewed_at: 2026-12-20T02:10:10Z
skill: vllm-vit-cg-pr-review
main_sha: 4ad0b8659f
---

# PR #74883: [MM][CG] Support audio encoder CUDA graph for Qwen2-Audio

> **Author**: @Lei9Yang | **State**: OPEN（非 draft，未触发上游 CI） | **Date**: 2026-12-16
> **Branch**: `feat/qwen2-audio-encoder-cudagraph` → `main` | **Labels**: documentation, qwen, nvidia
> **Changes**: +516 -44 lines across 3 files | **ViT CG 相关性**: 完全相关（音频 encoder，复用同一 manager/协议） | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 encoder CUDA graph review 意见（对照 vllm main `4ad0b8659f`）。

---

## 1. 总结 (Summary)

本 PR 让 `Qwen2AudioForConditionalGeneration` 的音频塔（32 层 packed-varlen Whisper 式 transformer）接入 `SupportsEncoderCudaGraph`。做法参照 main 上 Qwen3-Omni / Qwen3-ASR 的音频 CG（#68831）：把 `Qwen2AudioEncoder.forward` 拆成 `embed_audio_features()`（conv 前端 + 帧打包 + 位置编码，eager）、`prepare_encoder_metadata()`（eager、capture、replay 三处共用）和 `forward_transformer()`（只有它进 graph）；stride-2 池化、`layer_norm` 和 `multi_modal_projector` 放在 `postprocess_encoder_output()` 里 eager 执行。capture buffer 按 `2 * token_budget + min(max_batch_size, token_budget)` 行分配，覆盖奇数长度 clip 的最坏情况；只在 `FLASH_ATTN` / `TRITON_ATTN` 下开启。我对照 main 逐条核对了 capture、replay、eager 三条路径，没有发现会导致错误输出的问题。不过 PR 缺少真实 checkpoint 上的 eager-vs-graph 端到端测试，`FLASH_ATTN` 也没有经过作者验证，性能数据无法复现，所以结论是需要修改。

## 2. 背景与动机 (Background & Motivation)

本 PR 属于 encoder CUDA graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175)。音频 encoder 接入同一套 manager 的先例是 #68831（Qwen3-Omni / Qwen3-ASR 音频塔，11-20 合入 main）。那个 PR 在 `docs/design/cuda_graphs_multimodal.md` 中新增了 "Audio encoders" 表，并加了端到端测试 `tests/models/multimodal/generation/test_audio_encoder_cudagraph.py`（Qwen3-ASR-0.6B，`FLASH_ATTN` / `TRITON_ATTN` 两个后端下 eager 与 graph 的 logprobs 对比）。

作者的动机是：Qwen2-Audio 每次音频 prefill 都要 eager 发射 32 层 transformer 的全部 kernel，短中长度音频的 host launch 开销明显。描述中的验证：
- 单测：RTX PRO 5000、`TRITON_ATTN`、`VLLM_GPU_SYNC_CHECK=error`，Qwen2Audio 相关 14 个用例通过（6 个 host 侧、8 个 GPU capture/replay）。
- 32 层真实维度 `Qwen2AudioEncoder` 微基准（BF16，`TRITON_ATTN`）：2 s 音频 4.77→3.85 ms（1.24×），5 s 音频 4.85→4.44 ms（1.09×），30 s 音频 19.84→16.71 ms（1.19×），并称 `max_abs_diff=0`。
- 描述勾选了 "AI assistance was used"。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/qwen2_audio.py` (+325 -44) | 删除 `_prepare_attn_metadata`，`Qwen2AudioEncoder` 拆为 `embed_audio_features` / `prepare_encoder_metadata` / `forward_transformer`，新增 `device` property；`forward` 改为组合调用这三个方法，语义不变。`Qwen2AudioForConditionalGeneration` 实现协议的 11 个方法（含 `get_input_modality`、`get_max_frames_per_video`、自定义 budget range 和 `postprocess_encoder_output`） |
| `tests/v1/cudagraph/test_encoder_cudagraph.py` (+190) | `TestQwen2AudioEncoderCudaGraph`（host 侧：metadata 补齐、item specs、选择、capture 容量上界）+ `TestQwen2AudioEncoderCudaGraphReplay`（2 层随机权重小塔，GPU：replay 与 `_process_audio_input` 对比、共享 buffer 残值隔离、超出容量时 eager 回退） |
| `docs/design/cuda_graphs_multimodal.md` (+1) | Audio encoders 表新增 `Qwen2AudioForConditionalGeneration` 行（Graph scope: Transformer layers；后端 `FLASH_ATTN`, `TRITON_ATTN`），字母序正确 |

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
      K[budget 64..5120 共 36 档] --> L[capture 输入: hidden_states 2B+min bs,B 行<br/>dummy clip 按 1500 切分<br/>max_seqlen_override = 单 clip 上界]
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

- **token 计数口径**：budget 与 `EncoderItemSpec.output_tokens` 都按池化后的输出 token 计（`_get_feat_extract_output_lengths` 的第二项），但 graph 里跑的是池化前的 transformer token。每个 clip 的 transformer token 数 `T` 与输出 `o = (T-2)//2+1` 满足 `T ≤ 2o+1`，所以 `Σ T ≤ 2·budget + 条目数`，capture 行数 `2B + min(max_batch_size, B)` 足够。我在 main 的 manager 上复核过：replay 选择的 budget 满足 `Σo ≤ B`，条目数 ≤ `max_batch_size`；即使越界，`_replay_exceeds_capture` 也会回退到 eager。
- **`max_seqlen`**：capture 时取 `min(2B+items, max_source_positions=1500)`，FA/Triton wrapper 在捕获时 `.item()` 烘焙；replay 时单 clip 的 `T ≤ 2B+1` 且 `≤ 1500`，烘焙值总是上界。replay 传入的 1500 只写进 0-dim CPU buffer，不影响 graph。
- **padding**：`hidden_states` 尾部补零，`cu_seqlens` 属于 cumulative key，manager 用末值补齐，padded 序列长度为 0；`TRITON_ATTN` 在 CUDA 上的 `sequence_lengths` 在 `forward_transformer` 内由 `cu_seqlens` 差分得到，属于 graph 内的设备运算，不会 host 同步。
- **后处理**：`postprocess_encoder_output` 从 `batch_mm_kwargs` 重新计算 `token_lengths`，截取 `outputs["default"][:Σ T]`，然后池化、`layer_norm`、projector。池化里的 `mean` 产生新张量，所以 `clone=True` 时不会别名 graph 输出 buffer。eager 快速回退时 `clone=False`，manager 会把仍挂在整批 storage 上的切片再 clone 一次。
- **eager 等价**：`forward()` 仍调用 `embed_audio_features → prepare_encoder_metadata → forward_transformer → pool → layer_norm`，与改动前一致。唯一差异是 `FLASH_ATTN` / `TRITON_ATTN` 下 `cu_seqlens` 直接 `async_tensor_h2d`，不再经过 `MMEncoderAttention.maybe_recompute_cu_seqlens`；对 in-tree 平台这两者等价（非 FLASHINFER 时该函数只做 H2D）。
- **配置**：`modalities=["audio"]` 只在 audio_tower/projector 不是 `StageMissingLayer` 且后端为 FA/Triton 时开启；`out_hidden_size = text_config.hidden_size`，与 projector 输出一致；`eager_fallback_fast_path=True`。Qwen2-Audio 不声明 `supports_encoder_tp_data`，`--mm-encoder-tp-mode data` 会被 `ModelConfig` 降级为 weights，manager 的 DP 分片路径不会触发。

## 4. 涉及的技术原理 (Technical Principles)

**Qwen2-Audio 音频塔**：Whisper-large 式 encoder。128 维 log-mel 特征（30 s 填充到 3000 帧，`feature_attention_mask` 标记有效帧）经过 `conv1`（k=3）和 `conv2`（k=3, stride 2）得到每 20 ms 一个 token（最多 1500），加上可学习的绝对位置编码后进入 32 层 transformer（d_model=1280，20 头，FFN 5120），再做 stride-2 平均池化（每 40 ms 一个 token）、LayerNorm，最后由线性 projector 映射到 LLM hidden size。vLLM 的实现把整个 batch 的有效帧打包成一条 varlen 序列，每个 clip 一段，由 `cu_seqlens` 隔开，因此 attention 不会跨 clip。

**按 token budget 捕获和回放**：manager 启动时按 budget 网格（1024 以下四分之一倍频程，1024–2560 每 128 一档，再往上按 1/8 倍频程，默认上限 `encoder_cudagraph_max_token_budget=5120`）从大到小逐个捕获，同一 path 的所有 budget 共享最大一档的输入/输出 buffer 前缀视图。运行时一个 batch 只回放能装下它的最小 budget，超出时整体 eager。对 Qwen2-Audio，默认 range 为 `(64, min(max_num_batched_tokens, max_model_len))`，共 36 档 graph，`max_batch_size = min(max_budget // 64, 64)`。64 个输出 token 约等于 2.56 s 音频。

**为什么只捕获 transformer**：conv 前端只有几个大 kernel，激活随 mel 长度增长；池化阶段要按 clip 丢掉奇数尾 token，索引依赖数据。把这两部分留在 graph 外，graph 的输入就只有 `hidden_states`、`cu_seqlens` 和 `max_seqlen` 三个定形 buffer，与 Qwen3-Omni 的做法一致（那边因为有 output projection，所以 projection 也在 graph 内）。CUDA graph 节省的只是 host launch 时间：短音频（launch-bound）收益最大；30 s 长音频时 GPU 计算占主导，收益主要来自 32 层 × 多个小 kernel 的 launch 合并。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有 maintainer review。claude[bot] 因为是 fork PR 没有运行；mergify 只贴了文档预览链接。已请求 @vadiklyutiy review。
- CI：`pre-run-check` 失败（缺少 ready 标签的门禁，与代码无关）；readthedocs 构建失败，原因未查到。本 PR 的文档改动只有一行表格，大概率与本 PR 无关 `[推测]`。
- PR 与 main `4ad0b8659f` 可以干净合并。基线 `d1fcf9bb7c`（12-16）之后，main 上的 #57379 也改了同一个文档和单测文件，但不冲突。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 数值 | 低 | 三条路径共用 `prepare_encoder_metadata()`；容量数学、`max_seqlen` 上界、padding 语义均已对照 main 核实；单测用 `_process_audio_input` 作参考（不是自校准） |
| 测试覆盖：无真实 checkpoint 的端到端对比 | 中 | 见「缺少端到端 eager-vs-graph 测试与精度证据」 |
| 兼容性：`FLASH_ATTN` 未经作者验证 | 中 | 见「文档声明支持 `FLASH_ATTN`，但作者只验证了 `TRITON_ATTN`」 |
| 性能证据可复现性 | 中 | 见「性能数据只有塔级微基准，无命令/脚本」 |
| 文档准确性 | 低 | 见「Audio encoders 段落的描述对 Qwen2-Audio 不成立」 |
| 可维护性：冗余方法、魔法常量 | 低 | 见「冗余协议方法与无推导的 min budget」 |
| 兼容性：OOT 平台 | 低 | FA/Triton 分支绕过 `maybe_recompute_cu_seqlens` 的 OOT 覆盖（与 Qwen3-Omni 同样） |

---

## 7. Review 意见 (Findings)

对照 vllm main `4ad0b8659f`（PR 基线 `d1fcf9bb7c`，落后 320 个提交，可干净合并；其间没有 encoder CG 协议或 manager 的改动）。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（签名与 main 一致：`path` / `axis_keys` / `values` / `batch_mm_kwargs`） | ✅ |
| eager / capture / replay 共用元数据 | ✅ |
| capture 容量 / `max_seqlen` / padding / 输出不别名 | ✅（已逐项核对） |
| 文档支持表（Audio encoders 表、字母序） | ⚠️ 已加行，但表下段落对本模型不成立 |
| example 注册 | — 音频 example 没有 encoder CG 开关，不需要（同 #68831） |
| 端到端测试（`test_audio_encoder_cudagraph.py`） | ❌ 未加 |
| 单测（`test_encoder_cudagraph.py`） | ✅ host 侧 + GPU replay，缺极短 clip |
| benchmark | ⚠️ 只有塔级微基准，无命令 |
| 精度 | ❌ 无真实 checkpoint 的 eager vs graph 输出对比 |

| 意见类型 | 数量 |
|---------|------|
| 【测试】 | 2 |
| 【兼容性】 | 1 |
| 【性能】 | 1 |
| 【注释/文档】 | 1 |
| 【可维护性】 | 1 |
| 【设计】 | 1 |

### ⚠️ 建议修复

**⚠️【测试】缺少端到端 eager-vs-graph 测试与精度证据** `[已验证]`
- **问题**：PR 只在 `tests/v1/cudagraph/test_encoder_cudagraph.py:2436-2618` 用 2 层、d_model=128 的随机权重小塔做 replay 对比，从未在真实 `Qwen/Qwen2-Audio-7B-Instruct` 上走过 runner → manager → LLM 的完整路径。同类先例 #68831 在 main 上有 `tests/models/multimodal/generation/test_audio_encoder_cudagraph.py`，在 `FLASH_ATTN` / `TRITON_ATTN` 两个后端下对比 `cudagraph_mm_encoder` 开关前后的 greedy logprobs；main 上也没有任何 Qwen2-Audio 的 generation 测试。描述里同样没有真实模型的文本输出或 ASR 精度对比。
- **影响**：真实配置下的问题（32 层 + 真实 `max_num_batched_tokens` 生成的 36 档 budget、`max_batch_size=64`、TP>1 时 graph 内的 all-reduce、processor 实际产出的 mask/padding 形态）在 CI 中没有覆盖。以后 manager 或音频塔的改动可能悄悄破坏 Qwen2-Audio 的 graph 路径，CI 发现不了。
- **行动**：建议作者在 `test_audio_encoder_cudagraph.py` 中参数化加入 Qwen2-Audio（两段 `AudioAsset`，两个后端，开/关 `cudagraph_mm_encoder` 对比 logprobs）。7B 对 L4 偏大，可以用 `hf_overrides` 缩减 text 层数，并配合 `limit_mm_per_prompt={"audio": 1}`、较小的 `max_model_len`。同时在描述中贴一次真实 checkpoint 上 graph on/off 的输出对比（或一个小规模 ASR WER 对比）。

**⚠️【兼容性】文档声明支持 `FLASH_ATTN`，但作者只验证了 `TRITON_ATTN`** `[已验证]`
- **问题**：`docs/design/cuda_graphs_multimodal.md:46` 和 `_AUDIO_CUDAGRAPH_BACKENDS`（`qwen2_audio.py:109-112`）都把 `FLASH_ATTN` 列为支持的后端，但描述中的单测与微基准全部注明是 `TRITON_ATTN`（RTX PRO 5000）。`FLASH_ATTN` 在 CUDA（Hopper/Ampere）上通常是 encoder 的默认后端，按设计文档说明在 ROCm 上也是默认；它的 `max_seqlen` 烘焙方式和 `cu_seqlens` 用法与 Triton 路径不同。
- **影响**：大多数用户实际会用 `FLASH_ATTN` 开启 graph，而这条路径没有任何作者侧证据。如果有差异（例如 FA kernel 对 `max_seqlen` 或空序列的处理不同），会在默认配置下直接出现。
- **行动**：建议作者补充 `FLASH_ATTN` 下的单测/对比结果（上一条中的端到端测试按后端参数化即可同时覆盖），并在描述中写明测过的 GPU 和后端。未验证的平台/后端组合要么从表中去掉，要么在文档中注明。

**⚠️【性能】性能数据只有塔级微基准，无命令/脚本，无端到端数字** `[已验证]`
- **问题**：描述中的 1.09–1.24× 是自写的 "32 层真实维度 `Qwen2AudioEncoder`" 微基准，没有贴出脚本，也没有说明计时范围是否包含 eager conv 前端、池化和 projector（graph 只覆盖 transformer），更没有 `vllm bench serve` 一类送入真实音频的 TTFT 或 encoder 时间对照。另外描述称 graph 与 eager `max_abs_diff=0`，而 PR 自己的 GPU 单测 replay 对比需要 `atol=2e-3, rtol=1.6e-2`（`test_encoder_cudagraph.py:2594`）；graph 路径会把 M 维 pad 到 budget，GEMM 结果一般不会逐位相同，这一说法和测试结果对不上 `[推测]`。
- **影响**：收益无法复现，也不能判断真实服务中的效果（多 clip batch、padding 到下一档 budget 的开销）。
- **行动**：建议作者贴出微基准脚本，或改用 `vllm bench serve` / `vllm bench mm-processor` 配合音频数据集，在 `cudagraph_mm_encoder` 开/关下报告 TTFT 和 encoder 时间，覆盖短音频、30 s 音频和多 clip batch 三档，并写明 GPU、后端和 budget 配置。同时建议说明 `max_abs_diff=0` 比较的是什么（是否为同一 padded 输入的 graph 与非 graph 执行）。

### 📝 建议 / 备注

**📝【注释/文档】Audio encoders 段落的描述对 Qwen2-Audio 不成立** `[已验证]`
- **问题**：新增行下方的段落（`docs/design/cuda_graphs_multimodal.md:50`，未改动）写着 "the smallest budget is one attention window (104 tokens, 8 s of audio)"。这是 Qwen3-Omni/ASR 窗口注意力的参数；Qwen2-Audio 没有窗口注意力，最小 budget 是 64 个输出 token（约 2.56 s），而且池化、`layer_norm` 和 projector 都在 graph 外。
- **影响**：加入本模型后这段文字会误导用户估算 budget 和音频时长。
- **行动**：建议作者把这句话限定到 Qwen3-Omni / Qwen3-ASR，或者补一句 Qwen2-Audio 的最小 budget（64 个输出 token，约 2.56 s）和 graph 范围。

**📝【可维护性】冗余协议方法与无推导的 min budget** `[已验证]`
- **问题**：① `get_max_frames_per_video()`（`qwen2_audio.py:922`）在 main 上不会被 manager 调用，帧数由 `EncoderCudaGraphConfig.max_frames_per_video`（默认 1）决定；`get_input_modality()`（:919）在 main 上也只有 `Qwen2VLEncoderCudaGraphMixin` 内部使用，manager 不调用（Qwen3-Omni 的 mixin 同样保留了这两个方法，属于沿用）。② `get_encoder_cudagraph_budget_range()`（:925-935）与协议默认实现相同，唯一差别是 `max_budget < 64` 时的钳位；`_MIN_AUDIO_CUDAGRAPH_BUDGET = 64`（:113）没有推导注释。
- **影响**：死代码会让后来者误以为 manager 依赖它们；64 的含义（多长的音频）不直观。
- **行动**：建议作者删除这两个不会被调用的方法，并在常量旁注明 "64 output tokens ≈ 2.56 s of audio (40 ms per pooled token)"，以及保留自定义 range 的原因（防止过小的 `max_model_len` 时出现 min > max）。

**📝【测试】单测缺少极短 clip（0 输出 token）用例** `[已验证]`
- **问题**：Qwen3-Omni 的 replay 测试包含长度 1、2、3 的极短输入；本 PR 的 `test_replay_matches_eager`（`test_encoder_cudagraph.py:2582-2594`）最短为 7 帧（`T=4`、`o=2`），没有覆盖 `T=1`、`o=0` 的 clip：这种 clip 在 transformer 中占 1 行，在输出中占 0 个 token，池化时被整体丢弃。
- **影响**：capture 容量推导中 `+ max_items` 这一项与池化丢弃奇数尾 token 的逻辑，在边界上没有测试保护。
- **行动**：建议在参数化中加入一个含 `[1, 2, 3]` 帧的混合 batch。

**📝【设计】FA/Triton 分支绕过了 `maybe_recompute_cu_seqlens` 的 OOT 覆盖** `[已验证]`
- **问题**：`prepare_encoder_metadata` 在 `qwen2_audio.py:489-493` 对 FA/Triton 直接 `async_tensor_h2d`，eager 路径也走这里；而 main 原来的 `_prepare_attn_metadata` 对所有后端都调用 `MMEncoderAttention.maybe_recompute_cu_seqlens` / `maybe_compute_seq_lens`，这两个方法支持 OOT 平台类覆盖。in-tree 平台上两者等价，Qwen3-Omni 的实现也是同样写法。
- **影响**：如果某个 OOT 平台对 FA/Triton 枚举覆盖了这两个方法，它的 eager 音频路径会悄悄改变行为。
- **行动**：建议作者确认这是有意为之；如果只是为了 graph，可以只在 capture/replay 调用时走直传分支，eager 保留原调用。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**。实现本身是对的：capture 容量（`2B + min(bs, B)`）、`max_seqlen` 上界、`cu_seqlens` padding、后处理不别名都已对照 main 的 manager 核实，eager 路径语义不变，也跟上了 main 的协议。合入前需要补真实 checkpoint 的端到端 eager-vs-graph 测试（同时覆盖 `FLASH_ATTN`），以及可复现的性能数据。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/v1/cudagraph/test_encoder_cudagraph.py:2557-2594` — ⚠️ comment

```text
These unit tests are a good start, but they only cover a 2-layer random tower, so the real runner -> manager -> LLM path for Qwen2-Audio is never exercised in CI. Could we add Qwen2-Audio to `tests/models/multimodal/generation/test_audio_encoder_cudagraph.py` (added in #68831), comparing greedy logprobs with `cudagraph_mm_encoder` on/off for both FLASH_ATTN and TRITON_ATTN? The 7B checkpoint is large for L4, so maybe use `hf_overrides` to shrink the text layers. It would also help to paste a real-checkpoint graph on/off output comparison in the PR description.
```

**C2** `docs/design/cuda_graphs_multimodal.md:46` — ⚠️ comment

```text
QQ: Was FLASH_ATTN tested? The description only reports TRITON_ATTN on RTX PRO 5000, but FLASH_ATTN is usually the default encoder backend on CUDA and ROCm, so most users will hit that path. Could you add FLASH_ATTN results (the e2e test above parametrized by backend would cover it), or drop it from the table until it is validated? Also, the paragraph below this table says the smallest budget is one 104-token attention window; that only holds for Qwen3-Omni/Qwen3-ASR, so please scope it or add a note for Qwen2-Audio (64 output tokens, about 2.56 s, pooling and projector outside the graph).
```

**C3** `vllm/model_executor/models/qwen2_audio.py:906-917` — ⚠️ comment

```text
Could you share the script for the encoder microbenchmark, and say whether the timing includes the eager conv frontend and the pooling/projector that stay outside the graph? It would be more convincing to report end-to-end numbers as well, e.g. `vllm bench serve` with an audio dataset, TTFT and encoder time with `cudagraph_mm_encoder` on/off, covering short clips, 30 s clips and multi-clip batches, with GPU, backend and budget config. I suppose the graph path pads the token dim to the budget, so the GEMM results are usually not bit-identical (the unit test also needs atol=2e-3); what exactly does `max_abs_diff=0` compare?
```

**C4** `vllm/model_executor/models/qwen2_audio.py:919-935` — 📝 comment

```text
nit: The manager on main never calls `get_max_frames_per_video()` (it reads `EncoderCudaGraphConfig.max_frames_per_video`) or `get_input_modality()`, so these two can be dropped. The budget range override is the same as the protocol default except for the min clamp; maybe add a short comment that 64 output tokens is about 2.56 s of audio and why the clamp is needed.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for adding encoder CUDA graph support for Qwen2-Audio. Sharing prepare_encoder_metadata() across the eager, capture and replay paths is clean, and the capture sizing (2 * budget + max items), the max_seqlen bound and the padding look correct against the current manager. Before merge, please add an end-to-end eager vs graph test on the real checkpoint in test_audio_encoder_cudagraph.py covering both FLASH_ATTN and TRITON_ATTN, since FLASH_ATTN is only claimed. Please also share reproducible benchmark commands, ideally with end-to-end TTFT. Needs these changes before merge.
```
