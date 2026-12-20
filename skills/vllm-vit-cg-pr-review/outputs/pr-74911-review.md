---
pr: 74911
repo: vllm-project/vllm
head_sha: 7a1cbd99cddc99e93d13fa36b3aa33af128fe57f
verdict: needs-work
reviewed_at: 2026-12-20T02:12:12Z
skill: vllm-vit-cg-pr-review
main_sha: 4ad0b8659f
---

# PR #74911: [MM][CG] Add encoder CUDA graph support for Isaac

> **Author**: @devinhuang2001 | **State**: OPEN（非 draft，未触发上游 CI） | **Date**: 2026-12-16
> **Branch**: `feat/isaac-encoder-cudagraph` → `main` | **Labels**: documentation, multi-modality, …
> **Changes**: +863 -71 lines across 3 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `4ad0b8659f`）。

---

## 1. 总结 (Summary)

本 PR 让 Isaac（`IsaacForConditionalGeneration`，`PerceptronAI/Isaac-0.2-2B-Preview`）实现 `SupportsEncoderCudaGraph`，仅支持图片。整个 `IsaacVisionEmbedding`（SigLIP2 变分辨率 ViT 27 层 + post-LN + pixel shuffle + 两层 SiLU MLP projector）都放进 CUDA graph；位置编码双线性插值、pixel-shuffle 的 1D gather 索引、`cu_seqlens` / `max_seqlen` / FlashInfer `sequence_lengths` 都在 host 侧预先算好，作为 buffer 传进去。实现几乎逐行照搬已合入的 Phi-4-reasoning-vision 集成（#69223）。eager 路径也改用同一套无同步的元数据，graph 与 eager 共用一份实现。TORCH_SDPA、动态 FP8 attention、PP 缺层、非 UVA CPU offload 时自动回退 eager。capture/replay/eager 三条路径对照读下来没有发现正确性问题。主要的遗留问题是：旧的 eager 实现留在文件里成了没有调用方的死代码，并且没有测试证明新 eager 路径与旧实现数值一致；另外有一些与 Phi-4 重复的代码和小的清理项。与 #54357（Isaac tower/connector LoRA）没有文本冲突。

## 2. 背景与动机 (Background & Motivation)

属于 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项。作者先在 tracker 认领 Isaac，说明会参照 LFM2-VL（#44930）和 Phi-4-reasoning-vision（#69223）实现，并明确与 tower/connector LoRA 的 #54357 分开做。

动机：main 上 Isaac 的 eager 视觉路径每次 forward 都有多处 GPU→CPU 同步（`sizes.tolist()`、按 GPU `spatial_shapes` 循环插值、`create_pixel_shuffle_index_map` 中的 `.all()` / `.tolist()`、GPU 上的 `max_seqlen`），每张图约 170 次 kernel launch，小图明显受 host launch 限制（RTX PRO 4000 Blackwell 上 256×256 约 21.5 ms）。

作者给出的结果（RTX PRO 4000 Blackwell，BF16，TP=1，FLASH_ATTN，`vllm bench mm-processor` random-mm，真实送图）：
- launch 次数 170 → 7（另加 1 次 `cudaGraphLaunch`）；
- ≤256 输出 token 的小图/少图：encoder 平均延迟降低 8.7%–46.6%，P99 降低 45.9%–75.0%；256×256 相比未修改的 main 为 21.54 → 6.15 ms；
- 576 token 以上的大图：默认 budget 网格下 graph 比 eager 慢 1.6%–14.0%（1280×960 最差 +14.0%）；
- `vllm bench serve`（2×256² 图）：conc=1 平均 TTFT -9.65%，8 RPS 平均 TTFT -19.32%；
- 真实权重下 graph 与 eager 的 greedy 输出 8/8 一致；默认 36 个 budget 的 graph pool 占用 1.21 GiB。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/isaac.py` (+613 -71) | `Siglip2VariableSequenceEmbeddings.get_packed_pos_embeds()`（host 侧形状、逐图插值写入预分配张量）及 `forward(pos_embeds=...)`；新增 `build_pixel_shuffle_gather_idx()`（numpy 生成 1D gather 索引，一次 `async_tensor_h2d`）；`sequence_lengths` 一路传到 `Siglip2VisionAttention`；`Siglip2VisionTransformer.forward` / `IsaacVisionEmbedding.forward` 新增 `pos_embeds` / `cu_seqlens` / `max_seqlen` / `sequence_lengths` / `gather_idx` 关键字，未传时走旧路径；`IsaacForConditionalGeneration` 新增 `_extract_grid_metadata` / `_get_execution_device` / `_prepare_vision_attn_metadata` / `_encode_images`，eager 的 `_process_image_input` 改走 `_encode_images`；实现协议 9 个方法 |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+249) | `MODEL_CONFIGS["isaac"]`（`load_format="dummy"` + `dummy_hf_overrides`，budget `[256, 1536]`，`core_model`）；新增 `test_isaac_encoder_cudagraph`：tiny 本地 config、直接构造 `EncoderCudaGraphManager`，覆盖单图 / 混合宽高比多图 / 连续 replay 互不污染 / 超 budget 回退 / 空输入 / TORCH_SDPA 与 CPU offload 回退，FLASH_ATTN（或 Triton）+ FLASHINFER 两种 backend，以 TORCH_SDPA eager 输出为参照 `assert_close` |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表新增 `IsaacForConditionalGeneration` 行（字母序正确，Image ✅︎ / Video ❌︎ / Multi-Path ❌︎） |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[图片 batch: pixel_values 拼接 + image_grid_thw 留在 CPU] --> B{EncoderCudaGraphManager<br/>item 数 ≤ max_batch_size<br/>且输出 token 总数 ≤ 最大 budget?}
    B -- 否 --> E[encoder_eager_forward → _encode_images]
    B -- 是 --> S[select_encoder_cudagraph_items<br/>按输出 token 降序重排]
    S --> C[prepare_encoder_cudagraph_replay_buffers<br/>_extract_grid_metadata / get_packed_pos_embeds<br/>_prepare_vision_attn_metadata / build_pixel_shuffle_gather_idx<br/>丢弃 max_seqlen，保留 capture 时的上界]
    C --> D[拷入共享前缀 buffer<br/>pixel_values_packed、pos_embeds、gather_idx 补零<br/>cu_seqlens 重复末值，FlashInfer 走分段 padding]
    D --> G[graph.replay<br/>patch_embed + pos → 27×Siglip2 层 varlen attn<br/>→ post-LN → index_select pixel shuffle → fc1/SiLU/fc2]
    G --> H[默认 postprocess: scatter_output_slices clone]
    E --> E2[同一套 host 元数据 → vision_embedding 关键字调用]
    subgraph 启动时捕获
      K[budget 按输出 token，largest-first] --> L[prepare_encoder_cudagraph_capture_inputs<br/>输入行数 = budget × r²，单序列 + 补到 max_batch_size<br/>max_seqlen = budget × r²]
      L --> M[encoder_cudagraph_forward 录制]
    end
```

```mermaid
graph LR
    subgraph host 侧共用元数据
      posA[get_packed_pos_embeds]
      attnB[_prepare_vision_attn_metadata]
      gatherC[build_pixel_shuffle_gather_idx]
    end
    posA & attnB & gatherC --> eagerX[eager: _encode_images]
    posA & attnB & gatherC --> replayY[replay buffers]
    attnB --> captureZ[capture: pad_to_num_seqs=max_batch_size]
    legacyL[旧路径: positional_embeddings / create_cumulative_seq_lengths / pixel_shuffle_varlen] -.树内已无调用方.-> X[Siglip2VisionTransformer.forward 未传关键字时]
```

### 3.3 关键实现细节

- **budget 语义**：budget 以 pixel shuffle 之后的输出 token 计；`EncoderItemSpec(input_size=h*w, output_tokens=h*w//r²)`。capture 时 `pixel_values_packed` / `pos_embeds` / `gather_idx` 的行数是 `budget*r²`，`max_seqlen` 取 `budget*r²`（单图吃满 budget 时的上界），replay 时从 values 中 `pop("max_seqlen")`，不覆盖 capture 值；`max_seqlen` 是 0-dim，manager 不共享它。
- **pixel shuffle**：`build_pixel_shuffle_gather_idx` 用 `reshape(h//r, r, w//r, r).transpose(0,2,1,3)`，与原 `create_pixel_shuffle_index_map` 的 `view(h//r, r, w//r, r).permute(0,2,1,3)` 顺序相同；`index_select` 后 `reshape(-1, D*r*r)` 等价于原来的 `x[gather_idx].reshape(M, D*r²)`。padding 部分 gather 索引补零，只影响被丢弃的尾部输出行。
- **attention 元数据**：与 Phi-4 完全相同的 `_prepare_vision_attn_metadata`：FA / Triton / ROCm AITER FA 走 `maybe_recompute_cu_seqlens`（H2D），FlashInfer 额外生成分桶的 `sequence_lengths` 和两段式 `cu_seqlens`（配合 `get_cu_seqlens_padding_logics`），TORCH_SDPA 的 `cu_seqlens` 留在 CPU。Isaac 的 q/k/v 是 `qkv.chunk(3)` 得到的非连续 view，FlashInfer wrapper 会先把 q/k 变成连续张量，v 保留 3 倍步长，与 `maybe_recompute_cu_seqlens` 的 BF16 布局一致。
- **graph 安全门**：`get_encoder_cudagraph_config()` 在 TORCH_SDPA、任一层 `_fp8_dynamic_scale`、视觉参数在 CPU（非 UVA offload）或 PP `StageMissingLayer` 时返回 `modalities=[]`。
- **budget range**：`min_budget = min_num_patches // r²`（默认 256 // 4 = 64，与协议默认值相同），max 与协议默认相同。
- **eager 路径**：`_process_image_input` → `_encode_images`，执行设备从 LLM 参数设备改为 `pixel_values` / 视觉参数设备；`image_grid_thw` 本身是 `keep_on_cpu=True`，整个路径没有 D2H。

## 4. 涉及的技术原理 (Technical Principles)

**Isaac 视觉编码器**：SigLIP2 NaFlex 式变分辨率 ViT。图片按 16×16 patch 切分、拼接成 `[num_patches, 3·16·16]`，每张图对应 `image_grid_thw=[1, h, w]`；位置编码是把 `num_patches` 方形可学习表按 `(h, w)` 做 antialias 双线性插值；27 层 encoder 使用按 `cu_seqlens` 分段的 varlen attention（head_dim 72，无 RoPE）；post-LN 之后用 `r=2` 的 pixel shuffle 把 2×2 相邻 patch 拼成一个 `4·D` 维 token，再经 `fc1 → SiLU → fc2` 投影到 LLM hidden size。因为每张图的 token 数由分辨率决定，原实现需要在 GPU 上读形状，这就是 eager 路径同步的来源。

**基于 token budget 的捕获与回放**：manager 为一组输出 token budget（main 的网格：1024 以下四分之一倍频程，1024–2560 每 128 一档，之后 1/8 倍频程，上限 `encoder_cudagraph_max_token_budget`=5120）各捕获一张 graph，largest-first，同一 path 的非标量 buffer 共享最大 budget 的前缀视图；运行时只回放能装下整个 batch 的最小 budget，item 数或 token 数超出时整体走 eager。padding 规则：像素、位置编码、gather 索引补零；`cu_seqlens` 重复末值，padded 序列长度为 0，不参与 attention；LayerNorm / MLP 逐 token 计算，padding 行只出现在被丢弃的尾部。

**何时变快、何时变慢**：replay 节省的是 host 侧 launch 时间，但 GPU 要算完整个 captured 形状。256² 这类小图 launch 占主导，收益最大；768² 以上 GPU-bound，graph 不会更快，padding（+6.7%–11.1%）直接变成额外的 GPU 时间。功能默认关闭（`cudagraph_mm_encoder=False`），作者建议高分辨率负载用 `encoder_cudagraph_max_token_budget` 限制上限，让大图走 eager。

**`max_seqlen` 烘焙**：FA / Triton wrapper 在 Python 侧读取 `max_seqlen`，capture 后该值固定在 kernel 参数中；用 `budget*r²` 作上界即可保证正确（varlen kernel 只按 `cu_seqlens` 读数据）；FlashInfer 进一步分桶到 1K/2K/4K…。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有 maintainer review；claude[bot] 因 fork PR 未运行；没有 inline 评论。
- ReadTheDocs 检查失败：build 状态为 `cancelled`，停在 `docs/pre_run_check.sh`，属于需要 `ready` 标签的门禁，与本 PR 代码无关。上游 CI 尚未触发。
- 作者在 tracker 中 @ 了 @shen-shanshan 请求 review 和 CI。
- 描述中声明使用了 AI 辅助（Copilot）。描述对设计取舍解释得比较充分（budget 语义、何时变慢、回退条件、显存），benchmark 真实送图并给了完整命令，AI 代码风险没有明显升高；但描述中的"parity"全部是新 eager 路径与 graph 的对比（见 §7）。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 数值 | 低 | 三条路径共用 host 元数据；gather 顺序、padding、`max_seqlen` 上界逐项核对无误；单测用 TORCH_SDPA eager 作参照覆盖 FA/Triton/FlashInfer |
| 正确性：默认 eager 路径被重写 | 中 | 所有 Isaac 用户（CG 默认关闭）都会走新 eager 路径，但没有测试与旧实现对照，见「旧 eager 实现成为死代码，且新 eager 路径缺少与旧实现的对照」 |
| 性能：大图变慢 | 低 | 功能默认关闭，描述中已说明；设计文档里没有写，见「高分辨率取舍只写在 PR 描述里」 |
| 显存 | 低 | 默认 36 个 budget 的 graph pool 占 1.21 GiB（2B 模型），描述已披露 |
| 可维护性：与 Phi-4 重复 | 低 | 见「与 Phi-4-reasoning-vision 集成大段重复」 |
| 兼容性：TP / DP | 低 | 只测了 TP=1；`_vision_tp_size` 与 attention 的 head 切分一致，DP 模式下 graph 路径不会二次分片，但未实测 |
| 兼容性：与 #54357 | 低 | 没有文本冲突；tower/connector LoRA 与 `cudagraph_mm_encoder` 在配置层互斥，见「与 #54357 的关系」 |

---

## 7. Review 意见 (Findings)

对照 vllm main `4ad0b8659f`（PR 基于 `f0e05adc6f`，落后 main 310 个提交；其间只改了文档表（新增 LLaVA-OneVision 行，#57379）和测试文件，用 `git merge-file` 三路合并验证三个文件都没有冲突；协议与 manager 没有变化）。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（与 main 签名一致：`path` / `axis_keys` / `values`） | ✅ |
| eager / graph 共用元数据 | ✅（但旧实现仍保留，见下） |
| capture / replay key 集合、dtype、尾维一致（共享前缀 buffer） | ✅ |
| 文档支持表（字母序、✅︎/❌︎、列数） | ✅ |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | — example 中没有 Isaac runner |
| `test_vit_cudagraph.py` case | ✅ dummy 权重 + 小 budget；另有 graph vs eager 数值单测 |
| 与旧 eager 实现的数值对照 | ❌ |
| benchmark（真实送图，多尺寸，graph on/off） | ✅ |
| 精度 | ⚠️ 只有 8 组 greedy 输出一致性，没有 MMMU 等基准 |

| 意见类型 | 数量 |
|---------|------|
| 【测试】/【可维护性】 | 1（⚠️） |
| 【可维护性】 | 2（📝） |
| 【注释/文档】/【性能】 | 1（📝） |
| 【兼容性】 | 1（📝） |

### ⚠️ 建议修复

**⚠️【测试】旧 eager 实现成为死代码，且新 eager 路径缺少与旧实现的对照** `[已验证]`
- **问题**：PR 把 `_process_image_input` 改为走 `_encode_images`（`isaac.py:1211-1253`），但保留了整条旧路径作为 "legacy direct-call compatibility"：`Siglip2VisionTransformer.forward` 中 `pos_embeds is None` / `cu_seqlens is None` / `gather_idx is None` 的分支（`isaac.py:799-841`），以及 `positional_embeddings`（:182）、`create_cumulative_seq_lengths`（:92）、`create_pixel_shuffle_index_map`（:268）、`pixel_shuffle_varlen`（:334）。在 PR head 上 grep，这些函数和分支在树内已经没有任何调用方。同时，新测试和描述里的 "8/8 parity" 都是 graph 对比**新** eager 路径（两边共用 `get_packed_pos_embeds` / `build_pixel_shuffle_gather_idx`），没有任何检查证明新 eager 路径与改动前的输出一致。我逐项读过代码，确认两者等价：插值参数相同、gather 顺序相同、`cu_seqlens` 相同。
- **影响**：`cudagraph_mm_encoder` 默认关闭，但 eager 路径的改动会影响**所有** Isaac 用户；如果以后有人改动其中一条路径，比如插值或 gather 顺序，测试发现不了。保留两套实现也会让文件里同时存在"有 GPU 同步"和"无 GPU 同步"两份逻辑，以后容易改漏。
- **行动**：建议作者二选一：① 删除树内无人调用的旧分支和 helper，让 `Siglip2VisionTransformer.forward` 只接受预计算好的元数据；② 如果要保留，就在 `test_isaac_encoder_cudagraph` 里把它当作 oracle：断言 `build_pixel_shuffle_gather_idx(...)` 等于 `create_pixel_shuffle_index_map(...).reshape(-1)`，并断言 `vision_embedding((pv, grids_on_device))`（旧路径）与 `_encode_images(pv, grid_thw)` 在非方形、多图输入下 `assert_close`。

### 📝 建议 / 备注

**📝【可维护性】与 Phi-4-reasoning-vision 集成大段重复** `[已验证]`
- **问题**：`_get_execution_device`（`isaac.py:1153`）、`_prepare_vision_attn_metadata`（:1161-1209）、`get_encoder_cudagraph_config` 中 graph_safe 的判断与注释（:1277-1323）、`get_encoder_cudagraph_budget_range`（:1328-1361）、capture/replay 骨架，都与 main 上 `phi4siglip.py:436-800`（#69223）基本逐行相同，只是属性路径不同（`vision_embedding.transformer` 对应 `vision_tower.vision_model`）。
- **影响**：manager 或 `MMEncoderAttention` 的约定再改时（例如 FlashInfer 的 padding 规则），需要在两个文件里同步修改。
- **行动**：main 上目前没有可复用的 helper，不要求本 PR 做大的重构；建议 review 时追问能否先把与模型无关的 `_prepare_vision_attn_metadata`（只依赖 backend、hidden size、tp size、fp8 padded size）抽到 `vision.py` 或 `encoder_cudagraph_utils.py`，供 Phi-4 和 Isaac 共用；也可以作为 follow-up。

**📝【注释/文档】高分辨率下的取舍只写在 PR 描述里** `[已验证]`
- **问题**：作者测得 768² 及以上的图在默认 budget 下比 eager 慢 1.6%–14.0%，并建议用 `encoder_cudagraph_max_token_budget`（如 512）让大图走 eager。这个做法是正确的：没有在模型的 budget range 中硬编码上限。但 `docs/design/cuda_graphs_multimodal.md` 只加了表格行。main 上已经有按模型写的说明小节（如 "LLaVA-OneVision capture limits"）。另外 1280×960 只有 6.7% 的 padding，却慢了 14.0%，而 768² 在 11.1% padding 下只慢 6.2%，变慢的幅度超出了 padding 比例 `[推测]`。
- **影响**：用户只看文档时，不知道 Isaac 的高分辨率负载开启 encoder graph 后会变慢，也不知道该用哪个旋钮调整。
- **行动**：建议作者在设计文档中为 Isaac 加两三句说明（收益区间、变慢区间、`encoder_cudagraph_max_token_budget` 的建议值）；建议 review 时追问 1280×960 的额外变慢是否来自 capture 时烘焙的 `max_seqlen` 或 GEMM 形状，可以附一份 profiler 对比。

**📝【可维护性】小问题汇总** `[已验证]`
- **问题**：① `get_max_frames_per_video()` 返回 0（`isaac.py:1325-1326`）。main 的框架从不调用这个方法，帧数上限取自 `EncoderCudaGraphConfig.max_frames_per_video`（默认 1），所以它是死代码。② `get_packed_pos_embeds` 中 `if length <= 0: continue` 之后，`else` 回退分支（:173-177）只有在 h、w 同为负数时才会走到，实际不可达。③ 整除检查在 `_extract_grid_metadata`（:1143）和 `build_pixel_shuffle_gather_idx`（:245）里各写了一遍。④ 每次 replay 都会为每张图重新插值位置编码（每张图若干次 kernel launch），同分辨率的图很常见，可以按 `(h, w)` 做小 LRU 缓存。⑤ 默认配置下 `get_encoder_cudagraph_budget_range` 与协议默认值相同（64），只有用户覆盖 `min_num_patches` 时才有区别；`min_patches = 256` 这个兜底值缺少推导注释。
- **影响**：可读性差；④ 是 replay 准备阶段的 host 开销，属于优化空间。
- **行动**：建议作者删除 ①②，把 ③ 合并为一处；④ 可以作为 follow-up；⑤ 加一行注释，说明 256 来自 `IsaacImageProcessor` 的默认 `vision_min_num_patches`。

**📝【兼容性】与 #54357（Isaac tower/connector LoRA）的关系** `[已验证]`
- **问题**：#54357（head `6638c22d53`，只改 `isaac.py` +11 -2）新增 `supports_tower_connector_lora = True`，把 `get_mm_mapping` 的 connector 改为 `linear_fc1` + `linear_fc2`、tower 改为 `vision_embedding.transformer`，并增加 `get_num_mm_encoder_tokens` / `get_num_mm_connector_tokens`。把 #54357 的改动三路合并进本 PR head，**没有文本冲突**：两边改的是不同的 hunk，一边是类属性和文件末尾的 `get_mm_mapping`，另一边是类基类列表和新增方法。语义上，本 PR 的 graph 覆盖了整个 `vision_embedding`（包含 #54357 要挂 LoRA 的 fc1/fc2），但 main 的 `vllm/config/lora.py:212` 已经禁止 `enable_tower_connector_lora` 与 `cudagraph_mm_encoder` 同时开启，所以两者在运行时不会共存。另外，main 的 `VllmConfig._get_model_runner_unsupported_features()` 目前把 "multimodal tower and connector LoRA" 列为 GPU runner 不支持的特性，#54357 本身在当前 main 上能否生效需要它的作者另行确认。
- **影响**：无论哪个先合入，另一个只需要做普通 rebase；graph 路径不会出现 LoRA 权重被烘焙进 graph 的问题。
- **行动**：本 PR 不需要改动；建议 review 时在两个 PR 上互相提一句，避免合入顺序导致意外。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK** — 实现质量较高：capture/replay/eager 共用 host 元数据，gather 顺序、padding、`max_seqlen` 上界、共享前缀 buffer、FlashInfer 两段式 `cu_seqlens` 都与 main 的约定一致；benchmark 真实送图、分档完整，并如实报告了变慢区间；没有发现会导致错误输出的问题。合入前建议先处理旧 eager 实现：要么删掉，要么在测试中作为对照，证明默认 eager 路径的重写不改变输出。其余几项是文档和清理类小问题。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/models/isaac.py:829-841` — ⚠️ comment

```text
After this PR the legacy branches here (and `positional_embeddings`, `create_cumulative_seq_lengths`, `create_pixel_shuffle_index_map`, `pixel_shuffle_varlen`) have no in-tree callers, since `_process_image_input` now goes through `_encode_images`. At the same time, the new eager path is used by every Isaac user (encoder CG is off by default), but the tests and the 8/8 parity only compare graph vs the new eager path, which share the same helpers. I suppose it's better to either drop the legacy path, or keep it and use it as the oracle in `test_isaac_encoder_cudagraph`, e.g. assert `build_pixel_shuffle_gather_idx(...)` equals `create_pixel_shuffle_index_map(...).reshape(-1)` and that `vision_embedding((pv, grids))` matches `_encode_images(pv, grid_thw)` for non-square multi-image inputs.
```

**C2** `vllm/model_executor/models/isaac.py:1161-1209` — 📝 comment

```text
QQ: `_get_execution_device`, `_prepare_vision_attn_metadata`, the graph-safe checks in `get_encoder_cudagraph_config` and `get_encoder_cudagraph_budget_range` are almost identical to `phi4siglip.py` (#69223). `_prepare_vision_attn_metadata` only depends on the attention backend, hidden size, TP size and FP8 padded size, so maybe we can move it to a shared helper (e.g. in `vision.py`) and use it from both models? Fine to do it in a follow-up if you prefer.
```

**C3** `docs/design/cuda_graphs_multimodal.md:24` — 📝 comment

```text
Thanks for keeping the table in alphabetical order. Since your numbers show that 768x768 and larger images are 1.6%-14% slower with the default budgets, could you add a short Isaac note to this doc (like the LLaVA-OneVision section), saying where the graph helps and suggesting `encoder_cudagraph_max_token_budget` for high-resolution workloads? Right now this trade-off is only in the PR description.
```

**C4** `vllm/model_executor/models/isaac.py:1325-1326` — 📝 comment

```text
This method is not needed: the manager never calls `get_max_frames_per_video()`, it reads `EncoderCudaGraphConfig.max_frames_per_video` instead. Also a few nits: the `else` fallback in `get_packed_pos_embeds` is unreachable after the `length <= 0` check, the divisibility check is duplicated in `_extract_grid_metadata` and `build_pixel_shuffle_gather_idx`, and the `256` fallback in `get_encoder_cudagraph_budget_range` could use a short comment explaining where it comes from.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the Isaac integration. Moving pos-embed interpolation, pixel-shuffle gather indices and attention metadata to the host and sharing them between eager, capture and replay is clean, the budget and max_seqlen handling matches the current manager, and the benchmarks really exercise the encoder and honestly report where graphs are slower. Main ask before merge: the legacy eager path is now dead code and nothing checks the rewritten default eager path against it, so please remove it or use it as the test oracle. Also consider documenting the high-resolution trade-off and sharing the helpers copied from Phi-4.
```
