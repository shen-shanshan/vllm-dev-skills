---
pr: 74911
repo: vllm-project/vllm
head_sha: 9b3bfbe78bec3732faa1fa98baaa2c33583ace70
verdict: lgtm
reviewed_at: 2026-12-21T07:41:12Z
skill: vllm-vit-cg-pr-review
main_sha: c87c644b40
---

# PR #74911: [MM][CG] Add encoder CUDA graph support for Isaac

> **Author**: @devinhuang2001 | **State**: OPEN（非 draft，`needs-rebase`，未触发上游 CI） | **Date**: 2026-12-16
> **Branch**: `feat/isaac-encoder-cudagraph` → `main` | **Labels**: documentation, multi-modality, nvidia, needs-rebase
> **Changes**: +862 -71 lines across 3 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `c87c644b40`）。本次为增量复审，上次复审的 head 为 `7a1cbd99cd`。

---

## 复审说明

**自上次 review（head `7a1cbd99cd`，main `4ad0b8659f`）以来的变化**

- `a8f78207ff`：作者把 upstream main 合并进分支，新的 merge-base 是 `7393c3df79`。合并只带进了其他 PR 的改动，PR 自身的三个文件没有因此变化。
- `9b3bfbe78b` "[MM][Test] Check Isaac eager and graph outputs against legacy pixel shuffle"：
  - 测试改用旧的逐图 `vision_embedding((pv, grids))` 路径作为参照（`test_vit_cudagraph.py:1820-1833`）。这条路径不传 `pos_embeds` / `cu_seqlens` / `gather_idx`，会走 `positional_embeddings`、`create_cumulative_seq_lengths` 和 `pixel_shuffle_varlen`；批量 eager 和 graph replay 的输出都要与它 `assert_close`（:1891-1894）。
  - 模型改用 `initialize_model(vllm_cfg)` 构造（:1783-1785）。
  - `zip` 加上了 `strict=True`。
  - `isaac.py:1353` 新增 `assert isinstance(min_patches, (int, str))`，用于类型收窄，写法与 Phi-4 相同。
- 评论：@shen-shanshan 在 `isaac.py:841` 提出了上次的主要意见（旧 eager 路径），作者回复已在 `9b3bfbe7` 中把旧路径保留为测试参照，并说明在 Tesla T4 上以 `VLLM_GPU_SYNC_CHECK=error` 跑通了这个测试（1 passed in 42.80s）。
- 状态：mergify 在 12-20 和 12-21 两次提示有合并冲突（`needs-rebase`）。以 `7393c3df79` 为 base 对 main `c87c644b40` 三路合并，只有 `isaac.py` 一处冲突（见新发现）。

**旧意见状态**

| 旧意见 | 状态 | 证据（新 head） |
|------|------|------|
| ⚠️ 旧 eager 实现成为死代码，且新 eager 路径缺少与旧实现的对照 | ✅ 已解决 | 作者选择了第 ② 种方案，把旧路径保留为测试参照：`test_vit_cudagraph.py:1820-1833` 用旧路径逐图算出 `ref0` / `ref1`，`:1891-1894` 要求 eager 和 graph 的输出都与它们一致。两张输入图都是非方形（6×8、8×10），批量输入会覆盖重排、gather 和 scatter。旧 helper 现在有了测试调用方。 |
| 📝 与 Phi-4-reasoning-vision 集成大段重复 | ❌ 未解决（可作为 follow-up） | `isaac.py:1153`、`:1161-1209`、`:1277-1323`、`:1328-1362` 没有变化 |
| 📝 高分辨率下的取舍只写在 PR 描述里 | ❌ 未解决 | `docs/design/cuda_graphs_multimodal.md` 仍然只有 `:26` 这一行表格，没有 Isaac 说明小节 |
| 📝 小问题汇总 | ❌ 未解决 | `get_max_frames_per_video` 仍在（`isaac.py:1325-1326`）；不可达的 `else` 分支仍在（`:173-177`）；整除检查仍有两处（`:1143`、`:245`）；`min_patches = 256` 仍没有注释（`:1347-1348`） |
| 📝 与 #54357 的关系 | — 不变（备注） | #54357 仍为 OPEN，head 仍是 `6638c22d53`；结论不变 |

---

## 1. 总结 (Summary)

本 PR 让 Isaac（`IsaacForConditionalGeneration`，`PerceptronAI/Isaac-0.2-2B-Preview`）实现 `SupportsEncoderCudaGraph`，目前只支持图片：

- **入图范围**：整个 `IsaacVisionEmbedding` 都放进 CUDA graph，包括 SigLIP2 变分辨率 ViT 27 层、post-LN、pixel shuffle 和两层 SiLU MLP projector。
- **host 侧元数据**：位置编码双线性插值、pixel shuffle 的 1D gather 索引、`cu_seqlens` / `max_seqlen` / FlashInfer `sequence_lengths` 都在 host 侧预先算好，作为 buffer 传进 graph。
- **与已有实现的关系**：实现几乎逐行照搬已合入的 Phi-4-reasoning-vision 集成（#69223）。eager 路径也改用同一套无同步的元数据，graph 与 eager 共用一份实现。
- **回退**：TORCH_SDPA、动态 FP8 attention、PP 缺层、非 UVA 的 CPU offload 这几种情况会自动回退 eager。

本轮复审时，作者已经把旧的逐图 eager 实现改为测试参照：批量 eager 和 graph replay 的输出都与旧实现对比，回应了上次唯一的 ⚠️ 意见。capture / replay / eager 三条路径对照读下来，没有发现正确性问题。剩下的都是 📝 级别的问题：与 Phi-4 的重复代码、高分辨率取舍没有写进文档、几个小清理项。另外，合入前需要处理两件事：

- 解决与 main 上 #74909 的一处注释级冲突；
- 新提交的作者和 `Signed-off-by` 写的是 "Codex"，不是提交 PR 的本人。

## 2. 背景与动机 (Background & Motivation)

本 PR 是 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 下的模型集成项。作者先在 tracker 中认领了 Isaac，说明会参照 LFM2-VL（#44930）和 Phi-4-reasoning-vision（#69223）实现，并明确与做 tower/connector LoRA 的 #54357 分开进行。

**动机**：main 上 Isaac 的 eager 视觉路径每次 forward 都有多处 GPU→CPU 同步：

- `sizes.tolist()`；
- 按 GPU 上的 `spatial_shapes` 循环做插值；
- `create_pixel_shuffle_index_map` 中的 `.all()` / `.tolist()`；
- 在 GPU 上计算 `max_seqlen`。

每张图大约有 170 次 kernel launch，小图明显受 host 侧 launch 开销限制。在 RTX PRO 4000 Blackwell 上，256×256 的图约需 21.5 ms。

**作者给出的结果**（RTX PRO 4000 Blackwell，BF16，TP=1，FLASH_ATTN；`vllm bench mm-processor` 使用 random-mm，确实把图片送进了 encoder）：

- launch 次数从 170 降到 7，另加 1 次 `cudaGraphLaunch`；
- 输出 ≤256 token 的小图或少量图：encoder 平均延迟降低 8.7%–46.6%，P99 降低 45.9%–75.0%；256×256 与未修改的 main 相比，从 21.54 ms 降到 6.15 ms；
- 输出 576 token 以上的大图：在默认 budget 网格下，graph 比 eager 慢 1.6%–14.0%，最差的是 1280×960（+14.0%）；
- `vllm bench serve`（每个请求 2 张 256² 图）：conc=1 时平均 TTFT -9.65%，8 RPS 时平均 TTFT -19.32%；
- 使用真实权重时，graph 与 eager 的 greedy 输出 8/8 一致；默认 36 个 budget 的 graph pool 占用 1.21 GiB。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

**`vllm/model_executor/models/isaac.py`（+614 -71）**

- 位置编码：新增 `Siglip2VariableSequenceEmbeddings.get_packed_pos_embeds()`，在 host 侧读取形状，逐图插值后写入预分配的张量；`forward` 新增 `pos_embeds=...` 参数。
- pixel shuffle：新增 `build_pixel_shuffle_gather_idx()`，用 numpy 生成 1D gather 索引，再做一次 `async_tensor_h2d`。
- attention：`sequence_lengths` 一路传到 `Siglip2VisionAttention`。
- `Siglip2VisionTransformer.forward` / `IsaacVisionEmbedding.forward` 新增 `pos_embeds` / `cu_seqlens` / `max_seqlen` / `sequence_lengths` / `gather_idx` 关键字参数；不传时走旧路径，旧路径现在用作测试参照。
- `IsaacForConditionalGeneration`：
  - 新增 `_extract_grid_metadata` / `_get_execution_device` / `_prepare_vision_attn_metadata` / `_encode_images`；
  - eager 的 `_process_image_input` 改为走 `_encode_images`；
  - 实现了协议的 9 个方法。

**`tests/models/multimodal/generation/test_vit_cudagraph.py`（+247）**

- `MODEL_CONFIGS["isaac"]`：`load_format="dummy"` 加 `dummy_hf_overrides`，budget 为 `[256, 1536]`，标记 `core_model`。
- 新增 `test_isaac_encoder_cudagraph`：
  - 使用一份本地的小 config，用 `initialize_model` 构造模型，直接构造 `EncoderCudaGraphManager`；
  - 参照输出由旧的逐图 `vision_embedding` 路径在 TORCH_SDPA 下算出；
  - 覆盖单图、混合宽高比的多图、连续 replay 互不污染、超出 budget 回退、空输入，以及 TORCH_SDPA 和 CPU offload 回退；
  - 在两种 backend 下运行：FLASH_ATTN（或 Triton）和 FLASHINFER。

**`docs/design/cuda_graphs_multimodal.md`（+1）**

- 支持表新增 `IsaacForConditionalGeneration` 一行：字母序正确，Image ✅︎ / Video ❌︎ / Multi-Path ❌︎。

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
    legacyL[旧路径: positional_embeddings / create_cumulative_seq_lengths / pixel_shuffle_varlen] -->|逐图参照| T[test_isaac_encoder_cudagraph]
    T -.assert_close.-> eagerX
    T -.assert_close.-> replayY
```

### 3.3 关键实现细节

- **budget 语义**：
  - budget 按 pixel shuffle 之后的输出 token 计数，`EncoderItemSpec(input_size=h*w, output_tokens=h*w//r²)`。
  - capture 时，`pixel_values_packed` / `pos_embeds` / `gather_idx` 的行数是 `budget*r²`；`max_seqlen` 取 `budget*r²`，即单张图占满 budget 时的上界。
  - replay 时从 values 中 `pop("max_seqlen")`，不会覆盖 capture 时的值。`max_seqlen` 是 0 维张量，manager 不会共享它。
- **pixel shuffle**：
  - `build_pixel_shuffle_gather_idx` 用的是 `reshape(h//r, r, w//r, r).transpose(0,2,1,3)`，与原来 `create_pixel_shuffle_index_map` 的 `view(h//r, r, w//r, r).permute(0,2,1,3)` 顺序相同。现在测试中旧路径作为参照，会从数值上检查这一点。
  - padding 部分的 gather 索引补零，只影响最后被丢弃的尾部输出行。
- **attention 元数据**：
  - `_prepare_vision_attn_metadata` 与 Phi-4 完全相同。
  - FA / Triton / ROCm AITER FA 走 `maybe_recompute_cu_seqlens`（一次 H2D）。
  - FlashInfer 额外生成分桶的 `sequence_lengths` 和两段式 `cu_seqlens`，配合 `get_cu_seqlens_padding_logics` 使用。
  - TORCH_SDPA 的 `cu_seqlens` 留在 CPU。
- **graph 安全门**：以下任一情况，`get_encoder_cudagraph_config()` 返回 `modalities=[]`，即关闭 graph：TORCH_SDPA；任一层带 `_fp8_dynamic_scale`；视觉参数在 CPU 上（非 UVA offload）；PP 下存在 `StageMissingLayer`。
- **budget range**：`min_budget = min_num_patches // r²`，默认是 256 // 4 = 64，与协议默认值相同；max 也与协议默认值相同。新 head 在 `:1353` 增加了类型收窄的 assert。
- **eager 路径**：`_process_image_input` → `_encode_images`。执行设备从 LLM 参数所在设备改为 `pixel_values` 或视觉参数所在设备。`image_grid_thw` 本身设置了 `keep_on_cpu=True`，整条路径没有 D2H。

## 4. 涉及的技术原理 (Technical Principles)

**Isaac 视觉编码器**：这是 SigLIP2 NaFlex 式的变分辨率 ViT，处理流程如下：

1. 图片按 16×16 切成 patch，拼接成 `[num_patches, 3·16·16]`，每张图对应一个 `image_grid_thw=[1, h, w]`。
2. 位置编码是一张 `num_patches` 大小的方形可学习表，按 `(h, w)` 做 antialias 双线性插值。
3. 27 层 encoder 使用按 `cu_seqlens` 分段的 varlen attention（head_dim 72，没有 RoPE）。
4. post-LN 之后用 `r=2` 的 pixel shuffle，把 2×2 相邻的 patch 拼成一个 `4·D` 维的 token。
5. 最后经 `fc1 → SiLU → fc2` 投影到 LLM 的 hidden size。

每张图的 token 数由分辨率决定，原实现需要在 GPU 上读取形状，eager 路径的同步就来自这里。

**基于 token budget 的捕获与回放**：

- manager 为一组输出 token budget 各捕获一张 graph。main 上的 budget 网格是：1024 以下每四分之一倍频程一档，1024–2560 每 128 一档，再往上每 1/8 倍频程一档，上限为 `encoder_cudagraph_max_token_budget`=5120。
- 捕获顺序是 largest-first；同一 path 下的非标量 buffer 共享最大 budget 的前缀视图。
- 运行时只回放能装下整个 batch 的最小 budget；item 数或 token 数超出上限时，整个 batch 走 eager。
- padding 规则：像素、位置编码、gather 索引补零；`cu_seqlens` 重复最后一个值，padded 序列的长度为 0，不参与 attention。LayerNorm 和 MLP 都是逐 token 计算的，padding 行只出现在最后被丢弃的尾部。

**何时变快、何时变慢**：replay 节省的是 host 侧的 launch 时间，但 GPU 要按完整的 captured 形状计算。

- 256² 这类小图以 launch 开销为主，收益最大。
- 768² 以上主要受 GPU 计算限制，graph 不会更快，padding 带来的 6.7%–11.1% 额外计算直接变成额外的 GPU 时间。
- 这个功能默认关闭（`cudagraph_mm_encoder=False`）。对高分辨率负载，作者建议用 `encoder_cudagraph_max_token_budget` 限制 budget 上限，让大图走 eager。

**`max_seqlen` 在 capture 时固定**：FA / Triton wrapper 在 Python 侧读取 `max_seqlen`，所以 capture 之后它的值就固定在 kernel 参数里。用 `budget*r²` 作为上界就能保证正确，因为 varlen kernel 只按 `cu_seqlens` 读取数据。FlashInfer 还会把它进一步分桶到 1K、2K、4K 等档位。

## 5. 评论区讨论亮点 (Discussion Highlights)

- @shen-shanshan（12-20）留了一条 review：整体上紧跟 Phi-4-reasoning-vision，看起来不错；inline 指出旧 eager 路径已经没有调用方，要求删掉，或者在测试中用作参照。
- 作者（12-20）回复已在 `9b3bfbe7` 中把旧路径用作参照：逐图调用 `vision_embedding`，不传 `gather_idx`，因此会走 `pixel_shuffle_varlen`；两张非方形图的批量 eager 输出和 graph replay 输出都与它对比。作者还说明测试在 Tesla T4 上以 `VLLM_GPU_SYNC_CHECK=error` 跑通（1 passed in 42.80s）。核对新 head 上的测试代码，与这段回复一致。
- mergify 两次提示合并冲突，PR 已加上 `needs-rebase` 标签。ReadTheDocs 现在是 SUCCESS，DCO 也是 SUCCESS，上游 CI 仍未触发。
- claude[bot] 因为这是 fork PR 没有运行。
- 描述中声明使用了 AI 辅助（Copilot）。第一个提交的 trailer 是 `Signed-off-by: devin huang` 加 `Co-authored-by: Copilot`，符合要求；新提交 `9b3bfbe78b` 的作者和 `Signed-off-by` 都是 `Codex <codex@openai.com>`，见 §7。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 数值 | 低 | 三条路径共用 host 元数据；单测用旧实现（TORCH_SDPA）作参照，覆盖 FA / Triton / FlashInfer |
| 正确性：默认 eager 路径被重写 | 低 | 现在有了与旧实现的数值对照（上次的 ⚠️ 已解决） |
| 性能：大图变慢 | 低 | 功能默认关闭，PR 描述中已经说明；设计文档里还没有写，见「高分辨率下的取舍只写在 PR 描述里」 |
| 显存 | 低 | 默认 36 个 budget 的 graph pool 占 1.21 GiB（2B 模型），描述中已披露 |
| 可维护性：与 Phi-4 重复 | 低 | 见「与 Phi-4-reasoning-vision 集成大段重复」 |
| 合入流程：冲突与签名 | 低 | 见「需要 rebase，且新提交的签名不是提交人本人」 |
| 兼容性：TP / DP | 低 | 只测了 TP=1；`_vision_tp_size` 与 attention 的 head 切分一致；DP 模式下 graph 路径不会二次分片，但没有实测 |
| 兼容性：与 #54357 | 低 | 没有文本冲突；tower/connector LoRA 与 `cudagraph_mm_encoder` 在配置层互斥 |

---

## 7. Review 意见 (Findings)

本次对照 vllm main `c87c644b40`：

- PR 的 merge-base 是 `7393c3df79`，落后 main 52 个提交。
- 这段时间里，`encoder_cudagraph.py`、`interfaces.py`、`encoder_cudagraph_defs.py` 都没有变化。
- `vision.py` 新增了 `run_dp_sharded_vision_items`，`compilation.py` 弃用了 `compile_mm_encoder`；Isaac 不依赖这两处。
- 与 Isaac 有关的只有 #74909 对 `isaac.py` 的两处小改动（见下）。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（与 main 签名一致：`path` / `axis_keys` / `values`） | ✅ |
| eager / graph 共用元数据 | ✅ |
| capture / replay 的 key 集合、dtype、尾维一致（共享前缀 buffer） | ✅ |
| 文档支持表（字母序、✅︎/❌︎、列数） | ✅ |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | — example 中没有 Isaac runner |
| `test_vit_cudagraph.py` case | ✅ dummy 权重 + 小 budget；另有 graph vs eager 数值单测 |
| 与旧 eager 实现的数值对照 | ✅（本轮新增） |
| benchmark（真实送图、多种尺寸、graph 开/关） | ✅ |
| 精度 | ⚠️ 只有 8 组 greedy 输出一致性，没有 MMMU 等基准 |
| 能否干净合入 main | ❌ `isaac.py` 有一处注释级冲突 |

| 意见类型 | 数量 |
|---------|------|
| 【可维护性】 | 2（📝） |
| 【注释/文档】/【性能】 | 1（📝） |
| 【兼容性】 | 1（📝） |
| 【可维护性】合入流程（新） | 1（📝） |

### ⚠️ 建议修复

无。上次的 ⚠️「旧 eager 实现成为死代码，且新 eager 路径缺少与旧实现的对照」已解决，见「复审说明」。

### 📝 建议 / 备注

**📝【可维护性】需要 rebase，且新提交的签名不是提交人本人（新）** `[已验证]`
- **问题**：
  - ① 冲突：以 `7393c3df79` 为 base，把 main `c87c644b40` 三路合并进 PR head，`isaac.py` 有一处冲突。原因是 #74909（`a77e54fa18`，弃用多模态 encoder 的 torch.compile）删除了旧 `positional_embeddings` 循环中的一行 "Guard … for torch.compile" 注释，而本 PR 改写了同一段代码（PR head `isaac.py:150-180` 附近）。#74909 的另一处改动是把 `create_pixel_shuffle_index_map` 中的 `torch.compiler.is_compiling()` 判断去掉，这一处可以自动合并。测试文件和文档都没有冲突。
  - ② 签名：新提交 `9b3bfbe78b` 的 author 和 `Signed-off-by` 都是 `Codex <codex@openai.com>`。`docs/contributing/agent-workflow.md` 要求 AI 只出现在 `Co-authored-by:` trailer 中，`Signed-off-by:` 必须是提交人本人。DCO 检查通过，只是因为 author 和 sign-off 一致。
- **影响**：① 不处理就无法合入，好在只是注释级冲突，按 main 的写法取舍即可；② 不符合 AI 辅助 PR 的署名要求，PR squash 合入后，trailer 中会出现非本人的签名。
- **行动**：建议作者 rebase 到最新 main，冲突处按 main 的写法保留；同时 amend `9b3bfbe78b`，把 author 和 `Signed-off-by` 改为本人，并加上 `Co-authored-by: Codex`。

**📝【可维护性】与 Phi-4-reasoning-vision 集成大段重复**（未变） `[已验证]`
- **问题**：下面这些代码与 main 上 `phi4siglip.py:436-800`（#69223）基本逐行相同，只是属性路径不同（Isaac 是 `vision_embedding.transformer`，Phi-4 是 `vision_tower.vision_model`）：
  - `_get_execution_device`（`isaac.py:1153`）；
  - `_prepare_vision_attn_metadata`（:1161-1209）；
  - `get_encoder_cudagraph_config` 中 graph_safe 的判断与注释（:1277-1323）；
  - `get_encoder_cudagraph_budget_range`（:1328-1362）；
  - capture / replay 的骨架。
- **影响**：以后 manager 或 `MMEncoderAttention` 的约定再改（例如 FlashInfer 的 padding 规则），需要在两个文件里同步修改。
- **行动**：main 上目前没有可复用的 helper，不要求本 PR 做大的重构。`_prepare_vision_attn_metadata` 与模型无关，只依赖 backend、hidden size、TP size 和 FP8 padded size。建议 review 时追问能否先把它抽到 `vision.py` 或 `encoder_cudagraph_utils.py`，供 Phi-4 和 Isaac 共用；也可以作为 follow-up。

**📝【注释/文档】高分辨率下的取舍只写在 PR 描述里**（未变） `[已验证]`
- **问题**：
  - 作者测得 768² 及以上的图在默认 budget 下比 eager 慢 1.6%–14.0%，并建议用 `encoder_cudagraph_max_token_budget`（例如 512）让大图走 eager。这个做法本身是对的，没有在模型的 budget range 里硬编码上限。
  - 但 `docs/design/cuda_graphs_multimodal.md` 只加了表格行（:26）。main 上已经有按模型写的说明小节，例如 "LLaVA-OneVision capture limits"（:62）。
  - 另外，1280×960 只有 6.7% 的 padding 却慢了 14.0%，而 768² 有 11.1% 的 padding 却只慢 6.2%，变慢的幅度超出了 padding 比例 `[推测]`。
- **影响**：只看文档的用户不会知道，Isaac 的高分辨率负载开启 encoder graph 后会变慢，也不知道该用哪个参数调整。
- **行动**：建议作者在设计文档中为 Isaac 加两三句说明：收益区间、变慢区间、`encoder_cudagraph_max_token_budget` 的建议值。建议 review 时追问 1280×960 额外变慢的原因，是否来自 capture 时固定的 `max_seqlen` 或 GEMM 形状，可以附一份 profiler 对比。

**📝【可维护性】小问题汇总**（未变） `[已验证]`
- **问题**：
  - ① `get_max_frames_per_video()` 返回 0（`isaac.py:1325-1326`）。main 的框架从不调用这个方法，帧数上限取自 `EncoderCudaGraphConfig.max_frames_per_video`（默认为 1），所以这是死代码。
  - ② `get_packed_pos_embeds` 中已经有 `if length <= 0: continue`，之后的 `else` 回退分支（:173-177）实际上不可达。
  - ③ 整除检查在 `_extract_grid_metadata`（:1143）和 `build_pixel_shuffle_gather_idx`（:245）中各写了一遍。
  - ④ 每次 replay 都要为每张图重新插值位置编码，每张图要 launch 若干次 kernel。同分辨率的图很常见，可以按 `(h, w)` 加一个小的 LRU 缓存。
  - ⑤ `min_patches = 256` 这个兜底值（:1347-1348）没有注释说明来源。
- **影响**：①②③ 影响可读性；④ 是 replay 准备阶段的 host 开销，属于优化空间。
- **行动**：建议作者删除 ①②，把 ③ 合并为一处；④ 可以作为 follow-up；⑤ 加一行注释，说明 256 来自 `IsaacImageProcessor` 默认的 `vision_min_num_patches`。

**📝【兼容性】与 #54357（Isaac tower/connector LoRA）的关系**（未变） `[已验证]`
- **问题**：#54357 仍为 OPEN，head 仍是 `6638c22d53`。上次三路合并没有文本冲突，本轮 PR 也没有改动相关 hunk。
- **语义关系**：本 PR 的 graph 覆盖了整个 `vision_embedding`，其中包括 #54357 要挂 LoRA 的 fc1/fc2。不过 main 的 `vllm/config/lora.py` 已经禁止 `enable_tower_connector_lora` 与 `cudagraph_mm_encoder` 同时开启，两者在运行时不会共存。
- **影响**：无论哪个 PR 先合入，另一个只需要做普通的 rebase。
- **行动**：本 PR 不需要改动。

## 8. 结论 (Verdict)

✅ **LGTM**：上次唯一的 ⚠️ 意见已经解决。旧的逐图 eager 实现现在是测试参照，批量 eager 和 graph replay 都与它做数值对比，证明默认 eager 路径的重写不会改变输出；capture / replay / eager 三条路径的实现没有变化，仍然与 main 的约定一致。剩下的都是 📝：合入前需要 rebase 解决一处注释级冲突，并把新提交的签名改为本人；重复代码、文档说明和小的清理项可以在本 PR 顺手处理，也可以作为 follow-up。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/models/multimodal/generation/test_vit_cudagraph.py:1820-1825`：📝 comment（可作为对原 thread 的回复）

```text
Thanks, using the legacy per-image path as the reference addresses my concern. Could you also rebase onto main (there is a small comment conflict with #74909 in isaac.py) and amend 9b3bfbe7 so it is signed off by you, with Codex as `Co-authored-by`?
```

**C2** `docs/design/cuda_graphs_multimodal.md:26`：📝 comment

```text
Since 768x768 and larger images are 1.6%-14% slower with the default budgets, could you add a short Isaac note here, like the LLaVA-OneVision section? Suggesting `encoder_cudagraph_max_token_budget` for high-resolution workloads would help users.
```

**C3** `vllm/model_executor/models/isaac.py:1161-1209`：📝 comment

```text
QQ: this and the graph-safe checks are almost identical to `phi4siglip.py` (#69223). Maybe we can move `_prepare_vision_attn_metadata` to a shared helper in a follow-up?
```

**C4** `vllm/model_executor/models/isaac.py:1325-1326`：📝 comment

```text
nit: the manager never calls `get_max_frames_per_video()` (it reads `EncoderCudaGraphConfig.max_frames_per_video`), so this can be dropped. The unreachable `else` in `get_packed_pos_embeds` and the duplicated divisibility check could also be cleaned up.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the update. Using the legacy per-image path as the test reference now checks both the rewritten eager path and graph replay against the original implementation, which resolves my main concern. The shared host-side metadata, budget handling and max_seqlen bound match the current manager, so this LGTM from the encoder CUDA graph side. Before merge, please rebase onto main (small comment conflict with #74909) and fix the sign-off of the latest commit. The doc note for high-resolution images and the shared helper with Phi-4 can be follow-ups.
```
