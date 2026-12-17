---
pr: 74223
repo: vllm-project/vllm
head_sha: b161b19c15d983896b9c666a3c49ec2b0b7676fc
verdict: needs-work
reviewed_at: 2026-12-17T13:22:19Z
skill: vllm-vit-cg-pr-review
main_sha: 8c77b78368
---

# PR #74223: [MM][Perf] Enable encoder CUDA Graphs for PaddleOCR-VL

> **Author**: @htydecode | **State**: OPEN（非 draft，未触发上游 CI） | **Date**: 2026-12-14
> **Branch**: `perf/paddleocr-vl-encoder-cudagraph` → `main` | **Labels**: documentation, multi-modality, nvidia
> **Changes**: +476 -3 lines across 5 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `8c77b78368`）。

---

## 1. 总结 (Summary)

本 PR 让 `PaddleOCRVLForConditionalGeneration` 接入 `SupportsEncoderCudaGraph`（仅图片）。item 计数和 batch 选择复用 main 上的 `Qwen2VLEncoderCudaGraphMixin`。SigLIP 视觉塔加 2×2 merge projector（`mlp_AR`）整体放进 graph。所有依赖输入形状的计算都由新增的 `SiglipVisionTransformer.prepare_encoder_metadata()` 在图外预算成 buffer，包括位置编码插值、2D RoPE、`cu_seqlens`/`max_seqlen` 和 projector 的 merge gather 索引（`merge_index`）；graph 内的 projector 改成 `forward_packed()`，按索引 gather。实现本身没有发现会导致错误输出的问题：capture、replay 与 manager 的调用约定一致，padding 语义正确，单测用真实 `EncoderCudaGraphManager` 覆盖了连续 replay 和超出 budget 回退 eager 两种情况。还需要处理的有四点：动态 FP8 ViT attention 没有被拦截；eager 路径没有复用 `prepare_encoder_metadata()`；parity 单测放在 NVIDIA CI 不运行的目录；精度和性能证据需要补充（作者自报 50 份文档里有 2 份出现新的重复循环，serving 数字不是在最终 head 上测的）。

## 2. 背景与动机 (Background & Motivation)

- 属于 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项。同一模型更早的 [#44394](https://github.com/vllm-project/vllm/pull/44394)（@harsha20032020）仍处于 open 状态，最后一次更新在 2026-10-16，当时 @shen-shanshan 指出它的 TTFT 数字用 `vllm bench latency` 测得，没有测到 encoder。本 PR 在描述中注明 vision tower 与 projector 的 capture 实现参考了 #44394，并改为复用 main 上 #66067 引入的 `Qwen2VLEncoderCudaGraphMixin`。
- 动机：降低交互式 OCR 的 TTFT。
- 作者给出的结果（单张 A10、PaddleOCR-VL-1.8、BF16，`vllm bench serve --dataset-name random-mm`，512×512 与 1024×768 各占一半，每组 3 轮）：C1 P50 TTFT 80.03 → 66.39 ms（−17%），C8 P99 ITL 252.57 → 162.49 ms；但 C8 P50 TTFT 436.58 → 479.93 ms（+10%），C8 吞吐 8.475 → 8.205 req/s（−3.2%），C32 吞吐 −1.7%。graph 显存 +1.31 GiB，KV cache 容量从 911,360 降到 833,536 token（−8.5%）。**serving 数字使用的是 `65cd933e` 的模型文件**，不是当前 head `b161b19c`；单测在 head 上运行（6 passed）。
- 作者主动披露了一个"已知输出质量问题"：50 份 OCR 文档（C1）P50 TTFT 59.94 → 39.76 ms，贪心解码 2048 token 下 48/50 文本一致，其余文档出现 2 个新的重复循环和 1 个额外截断。作者另做了 encoder 对照：在相同 padded 形状下，eager 与 graph 输出逐元素一致（2,918,400 个元素 0 差异）。作者就默认 budget 的取舍征求意见。描述声明使用了 AI 辅助。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/paddleocr_vl.py` (+244 −3) | 新增 `_CUDAGRAPH_ATTN_BACKENDS`（FA / AITER FA / Triton）；`Projector.forward_packed()`；`SiglipVisionTransformer.prepare_encoder_metadata()`；`SiglipVisionTransformer/SiglipVisionModel.forward` 增加关键字参数 `encoder_metadata`（graph 分支）；`SiglipVisionModel.spatial_merge_size`；宿主类继承 `Qwen2VLEncoderCudaGraphMixin`，覆盖 `get_encoder_cudagraph_config`、`prepare_encoder_cudagraph_capture_inputs`、`prepare_encoder_cudagraph_replay_buffers`、`encoder_cudagraph_forward`、`encoder_eager_forward`；从 `kimi_k25_vit` 导入 `build_image_merge_gather_idx` |
| `tests/model_executor/test_paddleocr_vl_cudagraph.py`（新增 209 行） | 2 层 / hidden 64 的 fp32 随机塔：① graph forward 对比 eager（3 组 batch）；② 真实 `torch.cuda.graph` capture budget 64 后 replay 两组 batch 对比 eager；③ `TORCH_SDPA` 时报错；④ 真实 `EncoderCudaGraphManager`（budget `[16]`）：连续 replay 全部命中，30 token 的 batch 回退 eager |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+21) | 新增 `paddleocr_vl` case：dummy 权重 + `dummy_hf_overrides`，budget `[4096]`，`core_model` |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表按字母序新增一行（Image ✅︎ / Video ❌︎ / Multi-Path ❌︎） |
| `examples/generate/multimodal/vision_language_offline.py` (+1) | `MODELS_SUPPORT_VIT_CUDA_GRAPH` 加入 `paddleocr_vl` |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[embed_multimodal 的图片 batch] --> B{EncoderCudaGraphManager<br/>item 数 ≤ max_batch_size<br/>且总 token ≤ 最大 budget?}
    B -- 否 --> E[encoder_eager_forward<br/>encode_image → mlp_AR.forward 逐图 rearrange]
    B -- 是 --> C[prepare_encoder_cudagraph_replay_buffers<br/>prepare_encoder_metadata grids, max_batch_size<br/>pos_embeds / rotary / cu_seqlens / max_seqlen / merge_index]
    C --> D[拷入共享前缀 buffer<br/>cu_seqlens 重复末值，其余补零]
    D --> G[graph.replay<br/>patch_embedding + pos_embeds → N×SiglipEncoderLayer varlen<br/>→ post_layernorm → pre_norm → gather merge_index → linear_1/GELU/linear_2]
    G --> H[默认 postprocess: scatter_output_slices clone]
    E --> H
    subgraph 启动时捕获 largest-first
      K[默认 budget 64..5120，约 36 档] --> L[capture inputs<br/>max_batch_size 个 1×2×2·ceil budget/B 的 dummy grid<br/>max_seqlen_override = budget×4]
      L --> M[encoder_cudagraph_forward 录制]
    end
```

```mermaid
graph LR
    subgraph eager 路径未改动
      EA[SiglipVisionEmbeddings.forward<br/>逐图 interpolate_pos_encoding]
      EB[SiglipEncoder.forward<br/>pids / rotary / max_seqlen]
      EC[Projector.forward<br/>rearrange 逐图 merge]
    end
    subgraph graph 路径新增
      GA[prepare_encoder_metadata<br/>同样的插值 / pids / rotary / cu_seqlens]
      GB[Projector.forward_packed<br/>merge_index gather]
    end
    EA -. 两份实现 .- GA
    EB -. 两份实现 .- GA
    EC -. 两份实现 .- GB
```

### 3.3 关键实现细节

- **图内 / 图外划分**：图外（host 侧加少量 GPU kernel）完成每张图的 bilinear 位置编码插值、RoPE 位置 id、`cu_seqlens`（按 `max_batch_size` 用末值补齐）、CPU 上的 `max_seqlen` 和 `merge_index`。图内只有 patch conv、所有 encoder layer、`post_layernorm` 和 packed projector。
- **4D patch 布局**：PaddleOCR 的 `pixel_values` 是 `[num_patches, 3, 14, 14]`，不是 Qwen 系的扁平 `[N, C·T·P·P]`，而且视觉塔没有 `patch_embed`/`input_norm`，所以 capture、replay、forward、eager 四个方法需要自己覆盖；mixin 只提供 `get_encoder_cudagraph_item_specs` 与 `select_encoder_cudagraph_items`（按 patch 数切片，对 4D 同样适用）。
- **merge_index**：`build_image_merge_gather_idx` 为每张图生成 `[h/2·w/2, 4]` 的全局行号，按 `(H, W, p1, p2)` 排列，与 eager 的 `rearrange("(t h p1 w p2) d -> (t h w) (p1 p2 d)")` 等价（已逐式核对）。padding 行补 0，只会 gather 第 0 行，对应的输出行会被丢弃。
- **容量**：`per_item_output = ceil(budget / max_batch_size)`，capture 的输出行数 ≥ budget，与 mixin 一致；`max_seqlen_override = budget × 4`，即单图吃满 budget 时的 patch 数上界。
- **backend 守卫**：`get_encoder_cudagraph_config()` 在 backend 不属于 FA / AITER FA / Triton 时抛 `ValueError`，与 main 上 DeepSeek-V4.1、MiniMax-M3、Kimi-K3（AMD）的做法一致。
- **budget**：没有覆盖 `get_encoder_cudagraph_budget_range()`，使用协议默认值 `(64, min(max_num_batched_tokens, max_model_len))`，再受 `encoder_cudagraph_max_token_budget=5120` 限制。

## 4. 涉及的技术原理 (Technical Principles)

**PaddleOCR-VL 视觉编码器**：NaViT 式动态分辨率 SigLIP（patch 14），处理器把图片 resize 到 28 的倍数（`min_pixels=147384`、`max_pixels=2822400`，即每图 188–3600 个输出 token），输出拼接后的 4D patch 和 `image_grid_thw=[1, h, w]`。位置编码是把 27×27 的可学习表 bilinear 插值到 `(h, w)`，再加上 2D RoPE；attention 按 `cu_seqlens` 做 varlen，图片之间互不可见。最后由 `mlp_AR` 做 LayerNorm → 2×2 空间合并 → 两层 MLP，映射到 LLM hidden。结构与 Qwen2-VL 系相近，差别在 4D patch、绝对位置编码插值和独立的 projector。

**基于 budget 的捕获与回放**：manager 为每个 token budget 捕获一张 graph（largest-first，所有 budget 共享一组最大尺寸的输入/输出 buffer 前缀视图）。运行时每个 batch 只 replay 能装下它的最小 budget；item 数超过 `max_batch_size` 或 token 超过最大 budget 时整体走 eager。`cu_seqlens` 重复末值，使 padded 序列长度为 0；其余 buffer 补零。padded 行在 attention 中不属于任何序列，逐行算子（LayerNorm、MLP）不会把它们混进有效行，merge gather 也只读有效行，所以有效输出不受 padding 影响。

**收益与代价**：replay 只省 host 侧 launch 开销，GPU 仍要算完整的 padded 形状。A10 上，低并发的小图 batch 是 launch-bound，收益明显（C1 TTFT −17%）；C8 起 batch 中的 token 多，GPU-bound 加上 padding（1024 以下最多约 25%，1024–2560 约 12%）就抵消了收益，这和作者测到的 C8 TTFT 变差一致。另一个结构性代价：默认 `min_budget=64` 低于真实最小图（188 token），所以 64–160 这 6 档 graph 永远不会命中，而且自动推导的 `max_batch_size = min(5120//64, 64) = 64`（用 188 时为 27），使 capture 的 dummy item 数和 `cu_seqlens` 长度都更大。

**数值等价与 BF16**：graph 与 eager 的数学相同（插值模式、RoPE、merge 顺序都一致），作者在相同 padded 形状下得到 0 差异。差异来自形状本身：padding 后 GEMM 的 M 维和 attention 的 `max_seqlen` 不同，BF16 kernel 的选择和累加顺序也随之改变。这在所有 ViT CG 集成里都存在，但 OCR 对逐 token 贪心解码很敏感，所以需要基准级的精度证据，而不是逐字比对。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有 maintainer review。claude[bot] 因为是 fork PR 没有运行；作者 12-15 评论 `@claude review` 未生效，12-16 @ 了 @DarkLight1337 请求 review。
- CI 只跑了轻量检查（DCO、readthedocs、Meta Internal-Only 等，全部通过），没有触发上游 `/ci run`，`test_vit_cudagraph.py` 新 case 从未在 CI 上跑过；作者也说明集成测试"已注册但未在离线 A10 环境运行"。
- 同模型的 #44394 仍 open。本 PR 吸收了上次 review 对 #44394 的大部分意见：用 `random-mm` serving 重测（确实送了图片），复用 mixin，用真实 manager 测试回退，min budget 不再硬编码。但 #44394 中"eager 也改走共享元数据"的重构没有保留，见 §7。
- 描述诚实披露了 C8 性能回退和 2/50 文档的质量问题，WHY 说明充分（例如为什么不能直接使用 mixin 的 capture）。AI 代码预过滤只命中"AI 辅助署名"一项，风险未见升高。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 数值 | 低 | 数学一致，padding 不泄漏到有效输出；作者在相同形状下 0 差异 |
| 兼容性：动态 FP8 ViT attention 被录进 graph | 中 | 见「动态 FP8 ViT attention 未拦截」 |
| 可维护性：两套元数据实现 | 中 | 见「eager 路径没有复用 `prepare_encoder_metadata()`」 |
| 测试覆盖：parity 单测不在 NVIDIA CI | 中 | 见「parity 单测放在 NVIDIA CI 不运行的目录」 |
| 精度：OCR 贪心解码出现新的重复循环 | 中 | 见「精度证据不足」 |
| 性能：C8 TTFT 变差、显存 +1.31 GiB、数字不是 head 上测的 | 中 | 见「性能数字与默认 budget」 |
| 兼容性：TP > 1 | 低 | `split_qkv` 在 TP>1 时用 `dist.all_gather`，会被录进 graph；作者只测了单卡（`[推测]` 不展开） |

---

## 7. Review 意见 (Findings)

对照 vllm main `8c77b78368`（PR 基于 `42dfe1d2f5`，落后 372 个提交；merge-base 之后 main 上本 PR 触及的 5 个文件与 `kimi_k25_vit.py` 都没有改动，三方合并无冲突）。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（与 main 签名一致：`path` / `axis_keys` / `values`） | ✅ |
| 复用 main 已有实现（mixin） | ✅ item specs / select 复用；其余因 4D 布局合理覆盖 |
| eager / graph 共用元数据 | ❌ `prepare_encoder_metadata()` 只给 graph 用 |
| 文档支持表（字母序、✅︎/❌︎、列数） | ✅ |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | ✅（runner 未写死 `enforce_eager`） |
| `test_vit_cudagraph.py` case | ✅ dummy 权重 + 小模型，但只检查输出非空 |
| graph vs eager 单测 | ⚠️ 有，且覆盖真实 manager，但放在 NVIDIA CI 不运行的目录 |
| benchmark（真正送图） | ⚠️ `random-mm` serving 有效，但不是在 head 上测的，C8 有回退 |
| 精度 | ⚠️ 48/50 文本一致，2 个新重复循环；无 OCR 基准 |

| 意见类型 | 数量 |
|---------|------|
| 【兼容性】 | 1 |
| 【设计】 | 1 |
| 【测试】 | 2 |
| 【性能】 | 1 |
| 【可维护性】 | 1 |

### ⚠️ 建议修复

**⚠️【兼容性】动态 FP8 ViT attention 未拦截，会被录进 graph** `[已验证]`
- **问题**：`paddleocr_vl.py:1314-1323` 只检查 backend，允许 `ROCM_AITER_FA`。而 `MMEncoderAttention` 在 `mm_encoder_attn_dtype="fp8"` 且没有 `mm_encoder_fp8_scale_path` 时，每次 forward 都会调用 `_record_amax_and_update_scales()`。该函数修改 Python 侧的 `_fp8_amax_pos`，docstring 明确写着"must NOT be called inside CUDA graph capture/replay"。main 上 DeepSeek-V4.1（`vllm/models/deepseek_v41/common/vl_cudagraph.py:95-106`）、MiniMax-M3、Kimi-K3（AMD）的 `get_encoder_cudagraph_config()` 都会对这种组合报错。
- **影响**：触发输入为 ROCm MI300/MI350 + `--mm-encoder-attn-backend ROCM_AITER_FA` + `--mm-encoder-attn-dtype fp8`（不提供 scale 文件）+ `cudagraph_mm_encoder=true`。每张 graph 把 capture 时的 amax 槽位固定下来，history 不再轮转，scale 只能随着 capture/warmup 时的旧 amax 增大而不会回落，scale 自动保存也不会触发，结果是静默的精度下降，不会报错。
- **行动**：建议作者参照 DeepSeek-V4.1 / MiniMax-M3，在 `get_encoder_cudagraph_config()` 中对 `mm_encoder_attn_dtype == "fp8"` 且没有 `mm_encoder_fp8_scale_path` 的情况抛出明确错误，并在 `test_unsupported_attn_backend_raises` 旁补一个用例。

**⚠️【设计】eager 路径没有复用 `prepare_encoder_metadata()`，两套实现会漂移** `[已验证]`
- **问题**：新增的 `prepare_encoder_metadata()`（`paddleocr_vl.py:890-961`）重新实现了 eager 路径已有的逻辑：位置编码插值（eager 在 `SiglipVisionEmbeddings.forward` :532）、pids 与 RoPE（`SiglipEncoder.forward` :822-838）、`cu_seqlens`/`max_seqlen`（:849 处还有一份与 `_CUDAGRAPH_ATTN_BACKENDS` 相同的 backend 集合）。eager 的 `forward` 没有调用它。graph 分支（:975-990）又单独实现了一遍 embedding 和逐层循环。projector 也有 `forward` 与 `forward_packed` 两份 merge 实现。
- **影响**：现在两边数学一致，但以后只要有人改其中一边（插值模式、RoPE、`max_seqlen` 规则），graph 就会和 eager 静默分叉，而 CI 只检查输出非空，发现不了。main 上 Qwen 系的约定是 eager 与 graph 共用 `visual.prepare_encoder_metadata()`；#44394 当时也把 eager 拆成了共用 helper。
- **行动**：建议作者让 `SiglipVisionTransformer.forward` 在 `encoder_metadata is None` 时也调用 `prepare_encoder_metadata(image_grid_thw)`，统一走同一个 embedding + layer 循环，并删除 `SiglipEncoder.forward` 和 `SiglipVisionEmbeddings.forward` 中的重复计算；eager 的 projector 也可以改用 `forward_packed()`。

**⚠️【测试】parity 单测放在 NVIDIA CI 不运行的目录，CI 中的 e2e 只检查输出非空** `[已验证]`
- **问题**：本 PR 中唯一验证"capture 后 replay 不同 batch 仍等于 eager"和"manager 回退"的测试是新文件 `tests/model_executor/test_paddleocr_vl_cudagraph.py`。main 上 `.buildkite/test_areas/model_executor.yaml` 的 NVIDIA "Model Executor" 步骤整体被注释掉，只有 `test-amd.yaml:1629` 在 MI300 上收集 `tests/model_executor`。main 上模型级的 encoder graph 单测（`TestQwen2VLEncoderCudaGraphMixin`、`TestDeepseekVL2CudaGraph`、`TestKimiVLCaptureMaxSeqlen` 等）都放在 `tests/v1/cudagraph/test_encoder_cudagraph.py`，由 `cuda.yaml:97` 运行。`test_vit_cudagraph.py` 中的新 case 只断言输出非空，graph 没有命中也会通过。
- **影响**：NVIDIA CI 上没有任何 PaddleOCR graph 与 eager 的数值对比，以后框架或模型改动造成的回归会漏检。这和 #44394 review 时指出的问题相同。
- **行动**：建议作者把这 4 个单测移到 `tests/v1/cudagraph/test_encoder_cudagraph.py`（例如一个 `TestPaddleOCRVLEncoderCudaGraph` 类），或者确认有 CUDA 步骤会收集该文件。`test_eonly_vit_cudagraph_outputs` 写死了视频 batch，不适合只支持图片的模型，因此不要求加入。

**⚠️【测试】精度证据不足：作者自报 2/50 文档出现新的重复循环** `[已验证]`
- **问题**：描述中 50 份 OCR 文档贪心解码 48/50 一致，graph 开启后新增 2 个重复循环和 1 个截断。作者证明了相同 padded 形状下 encoder 输出逐元素相等，说明差异来自 padding 改变了 BF16 kernel 的形状。但目前既没有 OCR 基准，也没有 eager 自身的波动基线（例如 eager 在不同 batch 组合下是否也会出现类似分叉）。
- **影响**：不能区分"BF16 形状噪声在贪心解码下的正常放大"和"graph 路径确实让 OCR 质量变差"。OCR 是这个模型的主要场景，质量回退比 TTFT 收益更重要。
- **行动**：建议作者补一个 OCR 基准（如 OmniDocBench 或 OCRBench 子集），对比 graph 开与关；同时给出 eager 在两种 batch 组合（或 `max_num_seqs` 不同）下的一致率作为对照。若差异在 eager 波动范围内，在描述中说明即可。

**⚠️【性能】性能数字不是在 head 上测的，C8 回退的取舍需要说明；默认 min budget 低于真实最小图** `[已验证]`
- **问题**：① 描述写明 serving 数字使用 `65cd933e` 的模型文件（该提交已被 squash，无法核对与 head 的差异）。② C1 收益明显，但 C8 P50 TTFT +10%、吞吐 −3.2%，C32 吞吐 −1.7%，显存 +1.31 GiB 并使 KV 容量 −8.5%。③ 宿主沿用协议默认 `min_budget=64`，而 hub 上 `preprocessor_config.json` 的 `min_pixels=147384`，对应每图至少 `147384 / 28² = 188` token：64、80、96、112、128、160 这 6 档 graph 永远不会命中；自动推导的 `max_batch_size = min(5120 // 64, 64) = 64`，用 188 时为 27。
- **影响**：数字无法与最终代码对应；用户不知道在什么并发或图片尺寸下应该开启这个功能；多余的 graph 增加 capture 时间和 graph pool 占用。
- **行动**：建议作者在 head 上重跑，并补一组 encoder 级别的数据（`vllm bench mm-processor --dataset-name random-mm`，小图、典型文档页、多图 batch，graph 开与关）；在设计文档或描述中写明"低并发收益、高并发可能变慢"。可以考虑覆盖 `get_encoder_cudagraph_budget_range()`，用 `min_pixels // (patch_size·merge_size)²` 推导 min budget 并写注释，再报告显存是否下降。

### 📝 建议 / 备注

**📝【可维护性】小问题汇总** `[已验证]`
- **问题**：① `paddleocr_vl.py:100` 从 `kimi_k25_vit` 导入 `build_image_merge_gather_idx`，这是模型之间的交叉依赖，更适合放到 `vllm/model_executor/models/utils.py`。② `encoder_eager_forward`（:1411-1420）同时维护 `raw_grid` 和 `grids`，只为把 tensor 传给 `Projector.forward`；直接传 `grids` 即可。③ `spatial_merge_size` 的 `getattr(..., 2)` 在 `Projector`、`SiglipVisionModel` 和 `prepare_encoder_metadata` 三处重复。④ #44394 仍然 open。
- **影响**：可读性差；两个 PR 同时 open 会让 reviewer 困惑。
- **行动**：建议作者把 helper 移到 utils，简化 eager 的 grid 处理，统一读取 `self.visual.spatial_merge_size`，并在 tracker 或 #44394 上与原作者协调关闭重复 PR。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**：实现正确，capture、replay 与 manager 约定一致，merge 索引与 eager 的 rearrange 等价，padding 不会泄漏到有效输出，测试覆盖了真实 manager 的命中和回退，没有阻塞性问题。合入前需要：拦截动态 FP8 ViT attention；让 eager 复用 `prepare_encoder_metadata()`；把 parity 单测移到 NVIDIA CI 会运行的位置；补 OCR 精度基准，并在 head 上重测性能。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/models/paddleocr_vl.py:1314-1323` — ⚠️ comment

```text
This guard should also reject dynamic FP8 ViT attention. With `--mm-encoder-attn-backend ROCM_AITER_FA --mm-encoder-attn-dtype fp8` and no `--mm-encoder-fp8-scale-path`, `MMEncoderAttention` calls `_record_amax_and_update_scales()` on every forward, which mutates a Python-side history position and is documented as not capturable. Inside the graph the amax slot is frozen, so the scales never roll and auto-save never fires. DeepSeek-V4.1, MiniMax-M3 and Kimi-K3 (AMD) already raise for this case in `get_encoder_cudagraph_config()`. Could you add the same check and a small test next to `test_unsupported_attn_backend_raises`?
```

**C2** `vllm/model_executor/models/paddleocr_vl.py:890-900` — ⚠️ comment

```text
I suppose `prepare_encoder_metadata()` should be shared by the eager path too. Right now it re-implements the pos-embed interpolation from `SiglipVisionEmbeddings.forward`, the pids/RoPE and max_seqlen logic from `SiglipEncoder.forward` (including a second copy of the backend set), while the eager `forward` keeps its own version. They match today, but any later change to one side will silently diverge graph and eager, and CI would not catch it. Can we make `SiglipVisionTransformer.forward` call `prepare_encoder_metadata(image_grid_thw)` when `encoder_metadata` is None and run the same embedding + layer loop, like the Qwen-style towers do? The eager projector could then use `forward_packed()` as well.
```

**C3** `tests/model_executor/test_paddleocr_vl_cudagraph.py:1-3` — ⚠️ comment

```text
These parity and manager tests are the only graph-vs-eager coverage for this model, but the NVIDIA "Model Executor" step in `.buildkite/test_areas/model_executor.yaml` is currently commented out, so `tests/model_executor` only runs on the AMD mirror. The e2e case in `test_vit_cudagraph.py` only checks that the output is non-empty. Could you move these tests into `tests/v1/cudagraph/test_encoder_cudagraph.py` (e.g. a `TestPaddleOCRVLEncoderCudaGraph` class next to the Qwen2-VL mixin and Kimi-VL tests), which runs in the CUDA step?
```

**C4** `vllm/model_executor/models/paddleocr_vl.py:1088-1093` — ⚠️ comment（锚定在宿主类引入 mixin 的改动行；budget range 使用的是未改动的协议默认实现）

```text
Thanks for reporting the quality issue honestly. Since OCR is the main use case, could you add an OCR accuracy benchmark (e.g. an OmniDocBench or OCRBench subset) with graph on/off, plus the eager-only agreement rate across different batch compositions as a baseline? That would tell us whether the 2/50 new repetition loops are BF16 shape noise. Also, the serving numbers were taken with the model file from 65cd933e; please re-run on the current head and add encoder-level numbers from `vllm bench mm-processor --dataset-name random-mm`. FYI, the default min budget is 64, but `min_pixels=147384` gives at least 188 tokens per image, so six budgets are never hit and `max_batch_size` is inferred as 64 instead of 27.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the PaddleOCR-VL integration. Reusing Qwen2VLEncoderCudaGraphMixin for item specs and selection, the packed merge_index projector, the backend guard and the real-manager replay/overflow test are all nice, and the known quality issue is reported honestly. Before merge: please reject dynamic FP8 ViT attention with cudagraph_mm_encoder like other integrations, let the eager forward reuse prepare_encoder_metadata(), move the parity tests to a CUDA CI step, and add an OCR accuracy benchmark with graph on/off plus perf numbers measured on the final head. Changes needed before merge.
```
