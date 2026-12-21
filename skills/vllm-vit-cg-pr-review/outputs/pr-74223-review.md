---
pr: 74223
repo: vllm-project/vllm
head_sha: bb1f3b23f91845328609fda66861504e9e249f62
verdict: lgtm
reviewed_at: 2026-12-21T08:38:39Z
skill: vllm-vit-cg-pr-review
main_sha: 82a2e12f89
---

# PR #74223: [MM][Perf] Enable encoder CUDA Graphs for PaddleOCR-VL

> **Author**: @htydecode | **State**: OPEN（非 draft，未触发上游 CI） | **Date**: 2026-12-14（最近更新 2026-12-21）
> **Branch**: `perf/paddleocr-vl-encoder-cudagraph` → `main` | **Labels**: documentation, multi-modality, nvidia
> **Changes**: +669 -185 lines across 5 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `82a2e12f89`）。

---

## 复审说明

上次 review 的 head 为 `b161b19c15`（main `8c77b78368`），结论 NEEDS WORK。@shen-shanshan 12-18 按上次报告发了 4 条 inline 评论和总结评论，作者 12-21 新增 1 个提交 `bb1f3b23f9`（"Address PaddleOCR-VL encoder CUDA graph review comments"），逐条回复了 4 条 inline 评论，并重写了 PR 描述里的结果部分。

本轮变化：
- **动态 FP8 拦截**：`get_encoder_cudagraph_config()` 遍历各层 `self_attn.attn._fp8_dynamic_scale`，命中就抛错，写法与 main 上 `lfm3_vl.py:957`、`phi4siglip.py:578` 一致；新增 `test_dynamic_fp8_attn_raises`。
- **eager 与 graph 统一**：`SiglipVisionTransformer.forward` 在 `encoder_metadata is None` 时调用 `prepare_encoder_metadata()`。`SiglipVisionEmbeddings.forward` 改为接收预先算好的 `pos_embeds`。`SiglipEncoder.forward` 删掉自己的 pids/RoPE/`max_seqlen` 计算，第二份 backend 集合也一并删除。`Projector.forward` 改为委托 `forward_packed()`。`_process_image_input` 与 `encoder_eager_forward` 共用 `_encode_and_project_packed()`。原来的 `siglip_position_ids` 分配和 H2D 本来就没用到，这次删掉了。整个模型文件净减约 185 行。
- **budget range**：覆盖 `get_encoder_cudagraph_budget_range()`，按 `mm_processor_kwargs` → `cached_image_processor_from_config` → 默认 `147384` 的顺序找 `min_pixels`，再推出 min budget。作者在 PaddleOCR-VL-1.8 上实测解析出 `shortest_edge=112896`，即 144 token；graph 数 36 → 32，`max_batch_size` 64 → 56，graph pool 显存 1.46 → 1.36 GiB。
- **测试迁移**：删除 `tests/model_executor/test_paddleocr_vl_cudagraph.py`，在 `tests/v1/cudagraph/test_encoder_cudagraph.py` 新增 `TestPaddleOCRVLEncoderCudaGraph`，共 8 个用例（含参数化），该文件由 `cuda.yaml:97` 运行。
- **证据**：作者在 head 上重测（模型文件 SHA-256 与 `bb1f3b2` 一致）。OmniDocBench `ocr` 子集 n=256：GT 1-NED 0.92289 → 0.92278 / 0.92291，四组都没有重复循环和截断；graph 与 eager_bs1 的一致率为 99.2%，高于 eager 自身跨 batch 的 98.0%。`vllm bench mm-processor` 中，小图 encoder 均值 −37% 到 −41%，512×512 为 +11%，混合 batch 为 +4.4%。serving C1 TTFT P50 −7.9%，C8 ITL P99 −42.9%，但 C8 TTFT P50 +29.5%。
- **main 变化**：PR 仍基于 `42dfe1d2f5`，落后 main 610 个提交。期间 main 上的 #74909（Deprecate torch.compile for multimodal encoder）改了 `paddleocr_vl.py`：去掉 `SiglipEncoderLayer` 的 `@support_torch_compile`，`layer_norm1/2` 改为 vLLM `LayerNorm`，`layer_norm2` 走融合 residual add。#64634（Intern-S1）、#57379（LLaVA-OneVision）、#72680、#74811 改了文档表、example 和 `test_vit_cudagraph.py`。用 `git merge-file` 对 5 个文件做三方合并，全部无冲突，合并后的模型文件能正常解析；graph 路径调用 `encoder_layer(...)` 的签名没有变。协议（`interfaces.py` 只改了注释）和 manager 没有影响本 PR 的接口变化。

**上次意见状态**

| # | 上次意见 | 状态 | 依据（head `bb1f3b23f9`） |
|---|---------|------|------|
| 1 | 动态 FP8 ViT attention 未拦截 | ✅ 已解决 | `paddleocr_vl.py:1200-1211`；`test_encoder_cudagraph.py:2614-2629` |
| 2 | eager 路径没有复用 `prepare_encoder_metadata()` | ✅ 已解决 | `paddleocr_vl.py:868-897`、`:1177-1188`、`:381-398`；`SiglipEncoder.forward` :751-768 只剩逐层循环 |
| 3 | parity 单测放在 NVIDIA CI 不运行的目录 | ✅ 已解决 | `test_encoder_cudagraph.py:2533-2724`（`cuda.yaml:97` 运行） |
| 4 | 精度证据不足 | ✅ 已解决 | PR 描述中的 OmniDocBench n=256 表，含 eager 跨 batch 基线 |
| 5 | 性能数字不在 head、C8 回退取舍、min budget | 🟡 部分解决 | 已在 head 上重测并补 encoder 级数据，budget range 已覆盖（`:1225-1268`）；但 C8 TTFT 回退扩大到 +29.5%，取舍只写在 PR 描述里，文档没有说明 |
| 6 | 可维护性小问题 | 🟡 部分解决 | eager 的 `raw_grid` 已删；`kimi_k25_vit` 交叉导入（`:98`）、三处 `getattr(..., "spatial_merge_size", 2)`（`:351`、`:851`、`:942`）仍在，#44394 仍 open |

---

## 1. 总结 (Summary)

本 PR 让 `PaddleOCRVLForConditionalGeneration` 接入 `SupportsEncoderCudaGraph`，只支持图片。item 计数和 batch 选择复用 main 上的 `Qwen2VLEncoderCudaGraphMixin`，graph 内放 SigLIP 视觉塔和 2×2 merge projector（`mlp_AR.forward_packed()`）。所有依赖输入形状的计算都由 `SiglipVisionTransformer.prepare_encoder_metadata()` 在图外完成，包括位置编码插值、2D RoPE、`cu_seqlens`/`max_seqlen` 和 merge gather 索引。最新提交让 eager 也走这套元数据和 `forward_packed()`，两条路径共用同一份实现。这一轮作者处理了上次的全部四个 ⚠️：拦截动态 FP8；统一 eager 与 graph；测试移到 CUDA CI 会运行的 `tests/v1/cudagraph/test_encoder_cudagraph.py`；补了 OmniDocBench 精度对比，n=256 下 GT 精度不变，graph 与 eager 的一致率高于 eager 自身跨 batch 的一致率。另外用 `min_pixels` 推导了 min budget。剩下的都是小问题：budget range 的查找逻辑过于复杂；统一之后 parity 单测缺少独立的参照实现；`encode_image()` 已成死代码；PR 需要 rebase 到 main 并跑一次 CI。

## 2. 背景与动机 (Background & Motivation)

- 属于 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项。同一模型更早的 [#44394](https://github.com/vllm-project/vllm/pull/44394)（@harsha20032020）仍处于 open 状态，最后一次更新在 2026-10-16。本 PR 在描述中注明参考了 #44394 的 capture 实现，并改为复用 #66067 引入的 `Qwen2VLEncoderCudaGraphMixin`。
- 动机：降低交互式 OCR 的 TTFT 和 encoder launch 开销。
- 作者给出的结果（单张 A10、PaddleOCR-VL-1.8、BF16，模型文件即 head `bb1f3b2`）：
  - `vllm bench mm-processor`：336×336（144 token）encoder 均值 29.01 → 17.11 ms（−41.0%），P99 −50.2%；448×392（224 token，无 padding）均值 −36.9%；512×512（324 → 392 token，padding +21%）均值 +11.0%；512×512 与 1024×768 混合满 batch 均值 +4.4%。PR off 与 main off 在混合 batch 上的均值为 65.63 与 65.47 ms，说明 eager 统一后没有回退。
  - `vllm bench serve`（`random-mm`，512×512 与 1024×768 各一半）：C1 TTFT P50 74.03 → 68.21 ms（相对 main −7.9%），C8 ITL P99 254.39 → 145.18 ms（−42.9%）；但 C8 TTFT P50 421.74 → 546.34 ms（+29.5%，三轮标准差 55 ms），C8/C32 吞吐分别约 −3.7% / −1.1%。graph 显存 0.15 → 1.36 GiB，KV cache 911,360 → 835,584 token。
  - 精度：OmniDocBench `ocr` 子集 n=256，`temperature=0`、`max_tokens=2048`，四组 GT 1-NED 都在 0.9228–0.9229 之间，没有重复循环和截断。cg_bs1 与 eager_bs1 完全一致的比例为 99.2%，eager_bs4 与 eager_bs1 为 98.0%。50 份整页文档的结果相同（96.0% 对 92.0%）。
- 描述声明使用了 AI 辅助。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/paddleocr_vl.py` (+350 −185) | `_CUDAGRAPH_ATTN_BACKENDS` 和 `_DEFAULT_MIN_PIXELS`；`Projector.forward` 委托给新增的 `forward_packed()`；`SiglipVisionEmbeddings.forward(pixel_values, pos_embeds)`；`SiglipEncoder.forward` 只保留逐层循环；新增 `SiglipVisionTransformer.prepare_encoder_metadata()`，`forward` 在未传入元数据时现场生成；`SiglipVisionModel.spatial_merge_size`；宿主类继承 `Qwen2VLEncoderCudaGraphMixin`，新增 `_encode_and_project_packed()`，覆盖 config（backend 和动态 FP8 守卫）、budget range、capture、replay、graph forward、eager forward |
| `tests/v1/cudagraph/test_encoder_cudagraph.py` (+296) | `TestPaddleOCRVLEncoderCudaGraph`：2 层 / hidden 64 的 fp32 随机塔。① graph forward 对比 eager（3 组 batch）；② 真实 capture budget 64 后 replay 两组 batch；③ SDPA 报错；④ 动态 FP8 报错；⑤ budget range 默认值 188 和覆盖；⑥ 真实 `EncoderCudaGraphManager`（budget `[16]`）连续 replay 全部命中，超出 budget 时回退 eager |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+21) | `paddleocr_vl` case：dummy 权重，budget `[4096]`，`core_model` |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表新增一行（Image ✅︎ / Video ❌︎ / Multi-Path ❌︎），与 main 合并后仍按字母序 |
| `examples/generate/multimodal/vision_language_offline.py` (+1) | `MODELS_SUPPORT_VIT_CUDA_GRAPH` 加入 `paddleocr_vl` |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[embed_multimodal 的图片 batch] --> B{EncoderCudaGraphManager<br/>item 数 ≤ max_batch_size<br/>且总 token ≤ 最大 budget?}
    B -- 否 --> E[encoder_eager_forward<br/>_encode_and_project_packed]
    B -- 是 --> C[prepare_encoder_cudagraph_replay_buffers<br/>prepare_encoder_metadata grids, max_batch_size]
    C --> D[拷入共享前缀 buffer<br/>cu_seqlens 重复末值，其余补零]
    D --> G[graph.replay<br/>patch_embedding + pos_embeds → N×SiglipEncoderLayer<br/>→ post_layernorm → forward_packed]
    E --> M2[prepare_encoder_metadata grids<br/>无 padding]
    M2 --> G2[同一份 visual forward + forward_packed<br/>eager 执行]
    G --> H[默认 postprocess: scatter_output_slices clone]
    G2 --> H
    subgraph 启动时捕获 largest-first
      K[budget 范围: min_pixels / 28² .. min max_num_batched_tokens, max_model_len<br/>1.8 实测 144..5120，32 档] --> L[capture inputs<br/>max_batch_size 个 1×2×2·ceil budget/B 的 dummy grid<br/>max_seqlen_override = budget×4]
      L --> M[encoder_cudagraph_forward 录制]
    end
```

```mermaid
graph LR
    subgraph 上次 head b161b19c
      A1[eager: SiglipVisionEmbeddings 逐图插值<br/>SiglipEncoder 自算 pids/RoPE/max_seqlen<br/>Projector rearrange]
      A2[graph: prepare_encoder_metadata<br/>forward_packed]
    end
    subgraph 本次 head bb1f3b23
      B1[prepare_encoder_metadata<br/>唯一的元数据来源]
      B2[SiglipVisionTransformer.forward<br/>唯一的塔 forward]
      B3[Projector.forward_packed<br/>唯一的 merge 实现]
      B1 --> B2 --> B3
    end
    A1 -. 合并 .-> B1
    A2 -. 合并 .-> B1
```

### 3.3 关键实现细节

- **图内 / 图外划分**：图外完成每张图的 bilinear 位置编码插值、RoPE 位置 id、`cu_seqlens`（capture/replay 时按 `max_batch_size` 用末值补齐，eager 不补）、CPU 上的 `max_seqlen` 和 `merge_index`（`paddleocr_vl.py:789-866`）。图内只有 patch conv、所有 encoder layer、`post_layernorm` 和 packed projector（`:1329-1336`）。
- **eager 与 graph 的差别**只剩 `max_batch_size` / `max_seqlen_override` 两个参数：eager 调用 `prepare_encoder_metadata(grids)` 时既不 pad，也使用真实 `max_seqlen`。eager 现在对所有 backend 都传 `max_seqlen`，SDPA 会忽略它，FA/Triton 与旧逻辑相同。
- **merge_index**：`build_image_merge_gather_idx`（仍从 `kimi_k25_vit` 导入）按 `(H, W, p1, p2)` 生成全局行号，与原 eager 的 `rearrange("(t h p1 w p2) d -> (t h w) (p1 p2 d)")` 等价（上次已逐式核对）。padding 行补 0，只 gather 第 0 行，对应输出会被丢弃。
- **budget range**（`:1225-1268`）：依次读 `mm_processor_kwargs["min_pixels"]`、`mm_processor_kwargs["size"]["shortest_edge"/"min_pixels"]`、`cached_image_processor_from_config(model_config)`（`trust_remote_code` 时读 `.min_pixels`，否则读 `size.shortest_edge`），任何异常都静默回落到 `_DEFAULT_MIN_PIXELS=147384`。min budget 取 `ceil(min_pixels / 28²)`。这只影响 padding 量和 graph 数量：更小的图会 pad 到最小 budget，item 数超过 `max_batch_size` 时回退 eager，都不影响正确性。
- **守卫**：backend 不在 FA / AITER FA / Triton 中时报错；任一层 `_fp8_dynamic_scale=True` 时报错（`:1190-1211`）。
- **同步**：`image_grid_thw` 是 `keep_on_cpu=True`（`:305`），eager 和 replay 读取 grid 都不会触发 D2H；replay 里的 `gpu_sync_allowed()` 多余，但没有害处。

## 4. 涉及的技术原理 (Technical Principles)

**PaddleOCR-VL 视觉编码器**：NaViT 式动态分辨率 SigLIP（patch 14）。处理器把图片 resize 到 28 的倍数，并限制在 `[min_pixels, max_pixels]` 内，输出拼接后的 4D patch `[num_patches, 3, 14, 14]` 和 `image_grid_thw=[1, h, w]`。位置编码是把 27×27 的可学习表 bilinear 插值到 `(h, w)`，再加上 2D RoPE。attention 按 `cu_seqlens` 做 varlen，图片之间互不可见。最后由 `mlp_AR` 做 LayerNorm → 2×2 空间合并 → 两层 MLP。

**基于 budget 的捕获与回放**：每个 token budget 捕获一张 graph（largest-first，共享一组最大尺寸的 buffer 前缀视图）。运行时只 replay 能装下当前 batch 的最小 budget。`cu_seqlens` 重复末值，使 padded 序列长度为 0；逐行算子不会把 padded 行混进有效行，merge gather 也只读有效行，所以有效输出不受 padding 影响。

**收益与代价**：replay 只省 host 侧 launch 开销。A10 上，小图、单序列的 encoder 调用是 launch-bound，收益约 40%；当 token 数被 pad 到下一档（512×512 的 324 → 392）或 batch 已经 GPU-bound 时，padding 和 buffer 拷贝的开销超过收益。serving 中 C8 TTFT P50 变差 29.5% 和 ITL P99 改善 42.9% 同时出现，说明 encoder 变慢后 decode 的抢占变少，这是 TTFT 与 ITL 之间的取舍，不是单纯的性能回退。功能默认关闭（`cudagraph_mm_encoder=false`）。

**数值等价**：eager 与 graph 现在走同一份代码，差别只在 padding 导致的 GEMM M 维和 `max_seqlen`，BF16 kernel 的选择和累加顺序会因此改变。OmniDocBench 上 graph 与 eager 的差异（0.8%）小于 eager 自身因 batch 组合不同产生的差异（2.0%），说明这属于正常的 BF16 形状噪声。

## 5. 评论区讨论亮点 (Discussion Highlights)

- @shen-shanshan 12-18 发了 4 条 inline 评论（动态 FP8、eager 复用元数据、测试位置、精度与性能证据）和总结评论（Changes needed）。作者 12-21 逐条回复 "Done in bb1f3b2"，并附上实测数据，本轮核对属实（见复审说明的状态表）。
- 目前没有其他 maintainer 参与；@DarkLight1337 12-16 被 @ 后没有回复。claude[bot] 因 fork PR 未运行。
- CI 仍然只跑了轻量检查（DCO、readthedocs 等，全部通过），没有触发 `/ci run`。新的 `TestPaddleOCRVLEncoderCudaGraph` 和 `test_vit_cudagraph.py` 的新 case 都还没在上游 CI 上跑过（作者本地 A10 上 8 passed）。
- 作者的回复和描述都给出了可追溯的条件（数据集版本、GT sha256、模型文件 sha256），证据质量明显比上一轮好。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 数值 | 低 | 共用同一份实现，padding 不泄漏；OmniDocBench 精度不变 |
| 正确性：eager 重构 | 低 | 与旧实现逐式等价；但单测里已经没有独立参照，见「parity 单测缺少独立参照」 |
| 兼容性：动态 FP8 | 已解决 | 已拦截并有单测 |
| 兼容性：main 变化（#74909 改了 `SiglipEncoderLayer`） | 低 | 三方合并无冲突，graph 入口签名未变；需要 rebase 后在合并结果上跑一次测试，见「需要 rebase 并跑 CI」 |
| 性能：C8 TTFT +29.5% | 低 | 默认关闭，PR 描述已如实说明；文档没有写明适用场景 |
| 可维护性：budget range 查找逻辑 | 低 | 见「budget range 查找逻辑过于复杂」 |
| 可维护性：死代码和重复读取 | 低 | 见「小问题汇总」 |
| 兼容性：TP > 1 | 低 | `split_qkv` 在 TP>1 时用 `dist.all_gather`，会被录进 graph；作者只测了单卡（`[推测]`，不展开） |

---

## 7. Review 意见 (Findings)

对照 vllm main `82a2e12f89`（PR 基于 `42dfe1d2f5`，落后 610 个提交；5 个改动文件三方合并都无冲突）。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（与 main 签名一致：`path` / `axis_keys` / `values`） | ✅ |
| 复用 main 已有实现（mixin） | ✅ item specs / select 复用；其余因 4D 布局合理覆盖 |
| eager / graph 共用元数据 | ✅ 本轮已统一 |
| backend 与动态 FP8 守卫 | ✅ |
| budget range | ✅ 已按 `min_pixels` 推导；查找逻辑可简化 |
| 文档支持表（字母序、✅︎/❌︎、列数） | ✅ |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | ✅ |
| `test_vit_cudagraph.py` case | ✅ dummy 权重，只检查输出非空（与其他模型一致） |
| graph vs eager 单测 | ✅ 已在 CUDA CI 会运行的文件中；⚠️ 缺少独立参照 |
| benchmark（真正送图） | ✅ `mm-processor` + `random-mm` serving，在 head 上测 |
| 精度 | ✅ OmniDocBench n=256，带 eager 跨 batch 基线 |
| 上游 CI | ❌ 尚未 `/ci run` |

| 意见类型 | 数量 |
|---------|------|
| 【测试】 | 2 |
| 【可维护性】 | 2 |
| 【性能】 | 1 |

### 📝 建议 / 备注

**📝【测试】parity 单测缺少独立参照：eager 与 graph 现在共用同一份代码** `[已验证]`
- **问题**：统一之后，`test_cudagraph_forward_matches_eager`（`test_encoder_cudagraph.py:2541-2568`）中的三方 `eager`、`direct_proj`、`graph` 都经过 `prepare_encoder_metadata()` + `SiglipVisionTransformer.forward` + `Projector.forward_packed()`。`direct_proj` 调用的 `mlp_AR.forward` 也委托给 `forward_packed()`（`paddleocr_vl.py:381-398`）。原来 rearrange 形式的 merge 实现已经删除，所以如果 `merge_index` 的顺序或插值写错，graph 和 eager 会一起错，这个测试照样通过。只有 `test_padded_capture_replay_matches_eager` 还在检验 padding 相关的差异。
- **影响**：对 eager 重构本身的独立检验只剩 `test_common.py` 中与 HF 对比的 `paddleocr_vl` case（需要下载真实权重，不在 `core_model` 中）和作者本地的 OmniDocBench 结果。以后改动 merge 或插值逻辑时，单测层面发现不了。
- **行动**：建议作者在该测试里加一个独立参照，例如对塔输出按 `(t h p1 w p2) d -> (t h w) (p1 p2 d)` 做 einops rearrange，再走 `pre_norm/linear_1/act/linear_2`，与 `forward_packed()` 的结果对比。几行代码就能锁住 merge 顺序。

**📝【测试】需要 rebase 到 main 并跑一次上游 CI** `[已验证]`
- **问题**：PR 落后 main 610 个提交。main 上的 #74909 去掉了 `SiglipEncoderLayer` 的 `@support_torch_compile`，把 `layer_norm1/2` 换成 vLLM `LayerNorm`，`layer_norm2` 改为融合 residual add。三方合并无冲突，graph 路径的调用签名也没变，但作者的 8 个单测和 A10 数据都是在 #74909 之前的代码上得到的。新单测和 `test_vit_cudagraph.py` 的新 case 都没有在上游 CI 上跑过。
- **影响**：合并后的代码（融合 LayerNorm 被录进 graph）还没有经过实际验证。从静态分析看风险很低，但合入前应该确认。
- **行动**：建议作者 rebase 到最新 main，重跑 `TestPaddleOCRVLEncoderCudaGraph`。建议 reviewer 在 rebase 后执行 `/ci run`，重点看 `cuda.yaml` 的 encoder cudagraph 步骤和 `test_vit_cudagraph.py[paddleocr_vl]`。

**📝【可维护性】budget range 查找逻辑过于复杂，与处理器的 key 选择不一致** `[已验证]`
- **问题**：`get_encoder_cudagraph_budget_range()`（`paddleocr_vl.py:1225-1268`）有 44 行，在 model 代码里加载 image processor，并用裸 `except Exception` 静默回落到 `_DEFAULT_MIN_PIXELS`。处理器的 `get_num_image_tokens()`（`:185-201`）根据 `trust_remote_code` 选择 `min_pixels` 或 `shortest_edge` 作为 key；而这里对 `mm_processor_kwargs["size"]` 总是先读 `shortest_edge`，两边不一致。单测（`:2631-2677`）用 `model=None`，处理器加载这条分支没有被覆盖。`_DEFAULT_MIN_PIXELS` 的注释和测试 docstring 写的是 188 token，作者实测 1.8 checkpoint 解析出的是 144。main 上同类覆盖（`phi4siglip.py:617`、`nemotron_vl.py:128`）都只读 `mm_processor_kwargs` 或 config。
- **影响**：min budget 只影响 padding 和 graph 数量，不影响正确性。但查找失败时没有任何日志，用户不知道实际用的是哪个值；以后改处理器的 key 逻辑时也容易漏改这里。
- **行动**：建议作者简化为 `mm_processor_kwargs` + 默认值（与 `phi4siglip` 一致）；如果保留处理器查找，至少复用 `get_num_image_tokens()` 的 key 选择，在回落时打 debug 日志，并把注释改为"不同 checkpoint 的默认值可能不同"。

**📝【性能】C8 TTFT 回退扩大，文档没有写明适用场景** `[已验证]`
- **问题**：head 上 C8 TTFT P50 相对 main +29.5%（546.34 ± 54.99 对 421.74 ± 14.36 ms），上一轮是 +10%；512×512 单序列 encoder +11.0%，混合 batch +4.4%。收益集中在小图和 launch-bound 的场景（encoder −37% 到 −41%，C1 TTFT −7.9%），C8 ITL P99 −42.9%。这些取舍只写在 PR 描述里，`docs/design/cuda_graphs_multimodal.md` 只加了一行支持表。
- **影响**：功能默认关闭，不影响默认用户；但打开它的用户不知道在高并发或中等尺寸图片下 TTFT 可能变差。
- **行动**：建议作者在 PR 描述的结论里说明"适合小图或低并发场景"（已有），可选地在设计文档中补一句说明；不作为合入前提。

**📝【可维护性】小问题汇总** `[已验证]`
- **问题**：① `encode_image()`（`paddleocr_vl.py:1166-1175`）已经没有调用方，`Projector.forward()`（`:381-398`）只剩测试在用。② `build_image_merge_gather_idx` 仍从 `kimi_k25_vit` 导入（`:98`），是模型之间的交叉依赖。③ `getattr(..., "spatial_merge_size", 2)` 仍在 `:351`、`:851`、`:942` 三处重复。④ replay 中的 `gpu_sync_allowed()`（`:1316`）是多余的，因为 `image_grid_thw` 是 `keep_on_cpu`。⑤ #44394 仍 open。
- **影响**：可读性差；两个同功能 PR 同时 open 会让 reviewer 困惑。
- **行动**：建议作者删除 `encode_image()`，把 helper 移到 `utils.py`，统一读取 `self.visual.spatial_merge_size`，并在 #44394 上与原作者协调关闭。

## 8. 结论 (Verdict)

✅ **LGTM**：上次的四个 ⚠️ 全部解决，并有代码和测试作为依据：动态 FP8 已拦截，eager 与 graph 共用一份元数据和 projector 实现，parity 与 manager 测试已移到 CUDA CI 会运行的文件，OmniDocBench 证明 graph 不影响 OCR 精度。剩下的都是 📝 级别：建议 rebase 后跑一次上游 CI，给 parity 单测加独立参照，简化 budget range 查找，删除死代码。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/v1/cudagraph/test_encoder_cudagraph.py:2553-2568` — 📝 comment

```text
Now that eager, `mlp_AR.forward` and the graph path all go through `prepare_encoder_metadata()` and `forward_packed()`, this test compares the shared implementation with itself, so a wrong merge_index order would pass. Could you add a small independent reference here, e.g. the old einops rearrange `(t h p1 w p2) d -> (t h w) (p1 p2 d)` on the tower output followed by `pre_norm/linear_1/act/linear_2`?
```

**C2** `vllm/model_executor/models/paddleocr_vl.py:1225-1268` — 📝 comment

```text
Since the budget range only changes padding and capture count, I suppose this could be reduced to `mm_processor_kwargs` plus the default, like `phi4siglip`, instead of loading the image processor with a bare `except Exception`. If you keep the processor lookup, please reuse the `trust_remote_code` key selection from `get_num_image_tokens()` (the `size` override always reads `shortest_edge` first here) and log when it falls back to `_DEFAULT_MIN_PIXELS`.
```

**C3** `vllm/model_executor/models/paddleocr_vl.py:1166-1175` — 📝 comment

```text
`encode_image()` has no callers anymore after the eager path moved to `_encode_and_project_packed()`, and `Projector.forward()` is only used by the test. Can we drop `encode_image()` so there is a single eager entry point?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the quick and thorough update. The dynamic FP8 guard, the eager path now sharing prepare_encoder_metadata() and forward_packed(), the min_pixels-based budget range, the tests moved into the CUDA encoder cudagraph suite, and the OmniDocBench run with an eager cross-batch baseline address all my earlier points. Remaining comments are minor: add an independent merge-order reference to the parity test, simplify the budget-range lookup, and drop the unused encode_image(). Please rebase onto main after #74909 so CI can run on the merged code. LGTM from the ViT CUDA graph side.
```
