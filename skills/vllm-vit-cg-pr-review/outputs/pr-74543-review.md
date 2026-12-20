---
pr: 74543
repo: vllm-project/vllm
head_sha: 4b1df221056b0a0d8901f16f2cc01272ec8c644b
verdict: needs-work
reviewed_at: 2026-12-20T02:11:40Z
skill: vllm-vit-cg-pr-review
main_sha: 4ad0b8659f
---

# PR #74543: [MM][CG] Support ViT encoder CUDA Graph for LLaVA-NeXT

> **Author**: @yaodong-shen | **State**: OPEN（非 draft，未触发上游 CI，无 maintainer review） | **Date**: 2026-12-15（最近 push 2026-12-18）
> **Branch**: fork → `main` | **Labels**: 无
> **Changes**: +464 -4 lines across 4 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `4ad0b8659f`）。

---

## 1. 总结 (Summary)

本 PR 让 `LlavaNextForConditionalGeneration` 实现 `SupportsEncoderCudaGraph`（仅图片）：把 AnyRes 切出的所有 tile 堆成 `[N_tiles, 3, H, W]`，`input_norm → vision_tower（CLIP/SigLIP）→ multi_modal_projector` 整段进入 CUDA graph；`spatial_unpad` 与 `image_newline` 拼接留在 graph 外的 `postprocess_encoder_output` 里逐图执行。budget 通过 `EncoderCudaGraphPathConfig(min_token_budget=tokens_per_tile)` 落在 tile 整数倍上，`path_output_tokens`（tile 数 × 576）与 unpad 后的 `output_tokens` 分开声明。实现与 main 上已合入的 LLaVA-OneVision（#57379）基本同构，capture/replay/eager 三条路径一致，未发现会产生错误输出的问题；需要改进的是：未裁掉 HF 处理器补出的零 tile（LLaVA-OneVision 有裁剪）、未像其他 MMEncoderAttention 模型那样在动态 FP8 encoder attention 下禁用 graph，以及 PR 描述中 benchmark 的 tile 数标注有误。

## 2. 背景与动机 (Background & Motivation)

属于 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项。LLaVA-NeXT 是固定尺寸 tile 的 AnyRes 结构：一张图 = 1 个缩放到 336×336 的 base tile + 按 `image_grid_pinpoints` 选出的 1×2 / 2×1 / 2×2 / 1×3 / 3×1 网格 tile，每个 tile 独立走 CLIP-L/14（576 token，去掉 CLS），因此与 LLaVA-OneVision（#57379）、DeepSeek-OCR 的固定尺寸 path（#65227 引入 `min_token_budget`）属于同一类问题：输入形状只由 tile 数决定。

作者的动机是：典型单图请求只有 3–5 个 tile，H100 上 eager ViT 受 host kernel launch 限制。描述给出的结果（`vllm bench mm-processor`，random-mm 单图，H100，BF16，100 prompts）：encoder forward 平均延迟降低 12.34%–41.14%，P99 降低 34.60%–43.16%；`vision_language_offline.py -m llava-next` eager 与 `--enable-vit-cuda-graph` 文本一致；新单测、`test_encoder_cudagraph.py`（164 个）与 `VLLM_GPU_SYNC_CHECK=error` 下的单测都通过。PR 勾选了 AI 辅助。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/llava_next.py` (+260 -4) | 类继承 `SupportsEncoderCudaGraph`；`LlavaNextProcessingInfo._get_num_unpadded_features` 改为 `@staticmethod` 以便模型侧复用；新增 `_tokens_per_tile`（property）、`_get_num_tiles_per_image`、`_stack_pixel_values`、`_resolve_image_sizes`、`_get_output_tokens_for_image`、`_encode_stacked_tiles`，以及协议 9 个方法（config / budget range / item specs / select / capture / replay / graph forward / eager forward / postprocess） |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+202) | `MODEL_CONFIGS` 新增 `llava_next`（真实 model id + `load_format="dummy"` + 视觉塔裁到 2 层，显式 budget `[2880]`、每批最多 2 张图，`core_model`）；新增 `test_llava_next_encoder_cudagraph`：tiny 配置直接构造模型和 manager，覆盖 list 输入的 1/3/5 tile 混合批（含极端宽高比 unpad 与重排回填）、5D 堆叠输入、跨 replay 输出不被覆盖、超 budget eager 回退、CPU offload 时禁用 |
| `examples/generate/multimodal/vision_language_offline.py` (+1) | `MODELS_SUPPORT_VIT_CUDA_GRAPH` 末尾加 `"llava-next"` |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表新增 `LlavaNextForConditionalGeneration` 行（字母序正确，Image ✅︎ / Video ❌︎ / Multi-Path ❌︎） |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[embed_multimodal 图片 batch<br/>pixel_values: 5D 张量或 list N_i×3×336×336<br/>image_sizes 在 CPU] --> B[get_encoder_cudagraph_item_specs<br/>input_size = tile 数<br/>path_output_tokens = tile 数×576<br/>output_tokens = 576 + unpad + newline]
    B --> C{item 数 ≤ max_batch_size<br/>且 总 tile×576 ≤ 最大 budget?}
    C -- 否 --> E[encoder_eager_forward<br/>堆叠所有 tile 一次 eager]
    C -- 是 --> S[按 output_tokens 降序 select_encoder_cudagraph_items]
    S --> R[prepare_encoder_cudagraph_replay_buffers<br/>torch.cat 所有 tile]
    R --> P[拷进共享前缀 buffer<br/>尾部补零 tile]
    P --> G[graph.replay<br/>input_norm → CLIP/SigLIP → projector<br/>输出 N_budget×576×hidden]
    G --> Q[postprocess_encoder_output<br/>按 tile 偏移切片 → spatial_unpad<br/>+ image_newline，graph 外逐图执行]
    E --> Q
    subgraph 启动时捕获
      K[path budgets = 576×1..8<br/>默认 cap 5120, largest-first] --> L[capture 输入: budget//576 个零 tile]
      L --> M[encoder_cudagraph_forward 录制]
    end
```

```mermaid
graph LR
    subgraph 不进 graph 的情况
      X1[PP 下 vision_tower / projector 为 StageMissingLayer] --> Z[modalities=空, 跳过 capture]
      X2[视觉塔或 projector 参数在 CPU<br/>非 UVA CPU offload] --> Z
      X3[image_embeds 输入] --> Y[manager.supports_batch 为 False<br/>走原 embed_multimodal]
    end
```

### 3.3 关键实现细节

- **graph 内容**：`_encode_stacked_tiles` = `_image_pixels_to_features`（含 `input_norm`、`select_layers`、`feature_select_strategy`）+ `multi_modal_projector`，与 eager `_process_image_pixels` 用的是同一组函数，只是 eager 不再 `view` 回 5D / `split`。输出保持 3D `[N_tiles, 576, hidden]`（LLaVA-OneVision 是 `flatten(0, 1)` 成 2D）；manager 的共享输出 buffer 按第 0 维取前缀，3D 也成立。
- **budget**：`get_encoder_cudagraph_budget_range` 返回 `(576, min(max_num_batched_tokens, max_model_len))`，与 LLaVA-OneVision 相同。由于 path 声明了 `min_token_budget=576`，manager 用 `_item_multiple_budgets` 生成 576 的整数倍；默认 `encoder_cudagraph_max_token_budget=5120` 时为 576×1…8，即一次 replay 最多 8 个 tile。
- **capture / replay**：capture 输入为 `budget // 576` 个零 tile，dtype 取 `input_norm.input_dtype or dtype`（兼容设备侧归一化的 uint8 输入）；replay 只提供 `pixel_values` 一个 key，由 manager 默认的补零逻辑写满共享 buffer。CLIP/SigLIP 的 attention 是逐 tile 的 batched attention，补出的零 tile 不会影响有效 tile。
- **token 计数**：`_get_output_tokens_for_image` 复用改成静态方法的 `_get_num_unpadded_features`，得到与 placeholder 一致的 unpad 后 token 数；`path_output_tokens` 用 tile 数 × 576，避免极端宽高比时 unpad 后 token 少于原始 tile token 而导致 buffer 容量计算偏小。
- **postprocess**：`batch_mm_kwargs` 是 manager 选择并重排后的子集，按 `(indices, tiles_per_image, image_sizes[rank])` 逐图切片后调用 eager 同一个 `_merge_image_patch_embeddings(strategy="spatial_unpad")`；该函数总是 `torch.cat` 出新张量，后面的 storage 指针比较只是保险，结果不会别名 graph 输出 buffer。
- **安全门控**：PP（`StageMissingLayer`）与非 UVA CPU offload 时返回空 `modalities`，与 `phi4siglip.py` 的写法一致；tower LoRA 由 `vllm/config/lora.py` 统一拦截；LLaVA-NeXT 不支持 `mm_encoder_tp_mode="data"`（会回退到 weights），所以不涉及 manager 的 DP 分片。

## 4. 涉及的技术原理 (Technical Principles)

**LLaVA-NeXT 视觉编码器**：AnyRes 预处理先用 `select_best_resolution` 从 `image_grid_pinpoints`（llava-v1.6-mistral 为 336×672、672×336、672×672、1008×336、336×1008）中选出一个分辨率，把图片缩放 + pad 到该分辨率后切成 336×336 的网格 tile，再加一个整图缩放的 base tile。所有 tile 独立过 CLIP ViT-L/14（24×24=576 个 patch token，`vision_feature_layer=-2`，`default` 策略丢掉 CLS），再过两层 MLP projector 映射到 LLM hidden size。之后在 LLM 侧把网格 tile 的特征拼回大特征图，按原图宽高比裁掉 pad 区域（`spatial_unpad`），每行末尾插入一个 `image_newline`，最后与 base tile 的 576 个 token 拼接。

**为什么 tile 型模型适合 encoder graph**：每个 tile 形状固定，输入的动态性只剩 tile 数，所以只需按 tile 数捕获一组 graph（`min_token_budget` 让 budget 正好是 576 的倍数，零浪费）。ViT 部分是纯 batched 计算，没有 varlen 元数据，也没有 host 同步；而 unpad 的输出长度依赖原图尺寸，所以必须放在 graph 外。

**收益区间**：replay 只省 host launch 时间。eager 的 encoder 时间在 3–5 tile 时几乎不变（7.7–8.7 ms，launch bound），graph 后随 tile 数线性增长（4.5→7.6 ms），所以 tile 越少收益越大，5 tile 时平均只快 12%。多图大 batch 会更接近 GPU bound，收益会继续缩小。

**HF 的 tile 补齐**：`LlavaNextImageProcessor` 默认 `do_pad=True`，同一次调用中多张图的 tile 数不同时，会用全零 tile 把每张图补到最大 tile 数（`_pad_for_batching`）。vLLM 的 `MultiModalFieldConfig.batched("image")` 直接按图切片，补出的零 tile 会留在每张图的 `pixel_values` 里；eager 路径在 `_merge_image_patch_embeddings` 中用 `[:num_patches]` 丢掉它们的输出，但这些零 tile 照样会过一遍 ViT。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有 maintainer 的 review；claude[bot] 因 fork PR 未运行；mergify 在 12-18 04:25 提示冲突，作者 05:59 rebase 后 GitHub 显示 MERGEABLE（本地对 `4ad0b8659f` 做三方合并也无冲突；其间 main 对相关文件只有 #72680、#75703 两个无关提交）。
- CI 只跑了 DCO / readthedocs 等门禁检查，`test_vit_cudagraph.py` 尚未在上游 CI 跑过。
- 描述勾选了 AI 辅助。描述对 `path_output_tokens` 与 `output_tokens` 分开声明、`min_token_budget` 的原因有解释（有 WHY），但 benchmark 表的 tile 数标注有误（见 §7），属于未经核对的生成内容的典型特征。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 数值 | 低 | graph 与 eager 共用 `_image_pixels_to_features` + projector + `_merge_image_patch_embeddings`；补零 tile 与有效 tile 在 attention 中互不相干；单测对 list / 5D / 极端宽高比做了 eager 对比 |
| 性能：HF 补零 tile 计入 budget | 中 | 见「未裁剪 HF 补出的零 tile」 |
| 兼容性：动态 FP8 encoder attention | 中 | 见「动态 FP8 encoder attention 下未禁用 graph」 |
| 证据：benchmark 标注 | 中 | 见「benchmark 表的 tile 数标注有误」 |
| 可维护性：与 LLaVA-OneVision 重复 | 低 | 见「与 LLaVA-OneVision 的实现重复」 |
| 测试覆盖 | 低 | 单测较完整；缺带补零 tile 的 5D 输入、多图同 prompt 的 e2e |
| 兼容性：TP / PP / LoRA / offload | 低 | PP、CPU offload 有门控；DP 模式不适用；tower LoRA 由 config 统一拦截 |

---

## 7. Review 意见 (Findings)

对照 vllm main `4ad0b8659f`（PR 基于 `bbeefbde4d`，落后 71 个提交，无冲突，期间 manager / defs / interfaces / 本模型文件没有变化）。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（与 main 签名一致：`path` / `axis_keys` / `values` / `batch_mm_kwargs`） | ✅ |
| 无已废弃接口（`get_input_modality` / `get_max_frames_per_video` 等） | ✅ |
| capture / replay / eager 共用同一套 ViT + projector + merge | ✅ |
| 与 sibling（LLaVA-OneVision）一致 | ⚠️ 少了补零 tile 裁剪、输出长度校验 |
| 文档支持表（字母序、✅︎/❌︎、列数） | ✅ |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | ✅（位置不在同族条目旁） |
| `test_vit_cudagraph.py` case（dummy 权重、小 ViT） | ✅ |
| 模型级单测（hit/miss、eager 对比、回退、输出所有权） | ✅ |
| benchmark（真正测到 encoder） | ⚠️ `mm-processor` 测法正确，但 tile 数标注有误，只有单图 |
| 精度 | ⚠️ 仅示例文本一致，无 MMMU 等基准 |

| 意见类型 | 数量 |
|---------|------|
| 【性能】 | 1 |
| 【兼容性】 | 1 |
| 【注释/文档】 | 2 |
| 【可维护性】 | 1 |
| 【测试】 | 1 |

### ⚠️ 建议修复

**⚠️【性能】未裁剪 HF 补出的零 tile，与 LLaVA-OneVision 的处理不一致** `[已验证]`
- **问题**：`llava_next.py:668-674` 的 `_get_num_tiles_per_image` 直接用 `pixel_values.shape[1]` / `v.shape[0]` 作为 tile 数，`get_encoder_cudagraph_item_specs`（:770-788）据此声明 `input_size` 与 `path_output_tokens`，`select_encoder_cudagraph_items`（:790-814）和 replay 也原样带上所有 tile。HF `LlavaNextImageProcessor` 默认 `do_pad=True`，一个 prompt 中多张图的 tile 数不同时，会用全零 tile 补到最大 tile 数（`_pad_for_batching`），`MultiModalFieldConfig.batched("image")` 会把这些零 tile 保留在每张图的切片里（eager 的 `_merge_image_patch_embeddings` 中 `other_patch_embeds[:num_patches]` 就是为此存在）。main 上同构的 LLaVA-OneVision（`llava_onevision.py` 的 `_get_image_tile_counts`）会用 `1 + grid_h * grid_w` 算出真实 tile 数，并在 `select_encoder_cudagraph_items` 里用 `pixel_items[i][: tile_counts[i]]` 裁掉补零部分。
- **影响**：不会产生错误输出（unpad 时会截掉），但零 tile 会占用 budget 并进入 graph 计算。具体触发：同一个 prompt 带一张 672×672 图（5 tile）和一张 336×336 图（3 tile，被补到 5），默认 cap 5120 下最大 path budget 是 576×8=4608；本 PR 按 10 个 tile（5760 token）计，整批走 eager，裁剪后是 8 个 tile，正好能放进最大的 graph。
- **行动**：建议作者参照 LLaVA-OneVision，用 `get_anyres_image_grid_shape` 由 `image_sizes` 算出真实 tile 数（`1 + grid_h * grid_w`），在 item specs、select、postprocess 中统一使用，并在 `test_llava_next_encoder_cudagraph` 中加一个带补零 tile 的 5D 输入用例（例如 5 tile + 3 tile 补到 5）。

**⚠️【兼容性】动态 FP8 encoder attention 下未禁用 graph** `[已验证]`
- **问题**：`get_encoder_cudagraph_config`（:725-757）只对 PP 与 CPU offload 做了门控。CLIP / SigLIP 视觉塔的 attention 都是 `MMEncoderAttention`，开启 `--mm-encoder-attn-dtype fp8` 且未提供 `--mm-encoder-fp8-scale-path` 时 `_fp8_dynamic_scale=True`，每次 forward 会调用 `_record_amax_and_update_scales`。该方法的 docstring 明确写着它会修改 Python 侧的 `_fp8_amax_pos`，"must NOT be called inside CUDA graph capture/replay"。main 上的 `phi4siglip.py`、`lfm3_vl.py`、`pixtral.py` 都在 `_fp8_dynamic_scale` 为真时返回空 `modalities`。
- **影响**：触发条件为 MI300/MI355（`ROCM_AITER_FA`）或 Blackwell（FlashInfer cuDNN）上同时开启 `--mm-encoder-attn-dtype fp8`（不提供 scale 文件）与 `cudagraph_mm_encoder`。此时每个 budget graph 的 amax 写入位置在 capture 时就固定了，capture 用的零 tile 输入以及 replay 时尾部补零 tile 的 amax 也会进入 scale 计算，graph 路径的 FP8 scale 与 eager 不同。精度影响没有实测，所以不列为必须修复。main 上的 LLaVA-OneVision 也缺这条门控。
- **行动**：建议作者在 config 中加上与 sibling 相同的判断，例如 `any(getattr(m, "_fp8_dynamic_scale", False) for m in self.vision_tower.modules())` 时返回空 `modalities`，并在单测中断言该情况下 `modalities == []`；可顺手对 LLaVA-OneVision 做同样修复，或单独开一个 follow-up。

**⚠️【注释/文档】benchmark 表的 tile 数标注有误，且只覆盖单图** `[已验证]`
- **问题**：描述的结果表把 `(336, 336)` 标成 2 tile，Motivation 中也写"2–5 tiles"。用 llava-v1.6-mistral 的 `image_grid_pinpoints` 和 HF `select_best_resolution` 计算，336×336 选中 336×672 → 1×2 网格 → 3 tile，与 `(336, 672)` 完全相同（两行的 eager 7.67 / 7.69 ms、graph 4.52 / 4.73 ms 也基本一样）。LLaVA-NeXT 真实图片至少有 2 个网格 tile 加 1 个 base tile，因此不存在 2 tile 的输入。另外描述称"1–16 tiles 零浪费"，但默认 `encoder_cudagraph_max_token_budget=5120` 时最大 path budget 只有 8 个 tile。所有数据都是 `max_vision_items_per_batch=1` 的单图。
- **影响**：读者会以为测了 4 档 tile 数，实际只有 3/4/5 三档；没有多图 batch 的数据，看不出 graph 收益在什么规模下消失。
- **行动**：建议作者更正表格与描述（3/3/4/5 tile，或把 336×336 换成真正不同的形状），说明默认配置下的最大 tile 数，并补一组同 prompt 多图或多请求并发（`max_vision_items_per_batch` > 1）的 graph on/off 数据。

### 📝 建议 / 备注

**📝【可维护性】与 LLaVA-OneVision 的实现重复，常量未缓存** `[已验证]`
- **问题**：`_tokens_per_tile`、`get_encoder_cudagraph_budget_range`、`prepare_encoder_cudagraph_capture_inputs`、replay、graph forward、postprocess 的结构与 `llava_onevision.py` 中 #57379 的实现几乎一致。`_tokens_per_tile`（:657-666）是普通 `@property`，每次调用都会重新构造 `get_vision_encoder_info`；它在 `get_encoder_cudagraph_item_specs` 中被调用，而 manager 每个 batch 至少调用两次 item specs（`_execute_local` 和 `_run_budget_graph`）。LLaVA-OneVision 用的是 `cached_property`。此外 `LlavaNextProcessingInfo._get_num_unpadded_features` 改成了 `@staticmethod`，但 `BeeProcessingInfo` 和 `LlavaOnevisionProcessingInfo` 仍以实例方法覆盖它，模型侧通过类名直接调用基类版本，以后子类化时容易出现分歧。
- **影响**：两份同构实现以后要分别跟进接口变化（本次的补零 tile 裁剪就已经出现分歧）；热路径上有少量重复计算。
- **行动**：建议作者把 `_tokens_per_tile` 改成 `functools.cached_property`；是否把两个模型的 AnyRes tile 逻辑抽成共享 helper 可放到 follow-up，建议 review 时听取 maintainer 意见。

**📝【测试】postprocess 缺少输出长度校验，精度证据较弱** `[已验证]`
- **问题**：`postprocess_encoder_output`（:867-896）没有像 LLaVA-OneVision 那样检查 `merged.shape[0] == per_item_out_tokens[orig_idx]`；单测虽然断言了长度，但运行时如果 `_get_output_tokens_for_image` 与 `unpad_image` 出现偏差，不会在这里报错。精度方面只有 `vision_language_offline.py` 的文本对比，没有 MMMU 等基准。e2e case 使用 dummy 权重，只能验证流程能跑通，不能验证精度。
- **影响**：token 计数公式以后出现回归时，错误会在下游（例如 embedding 合并）才暴露，难以定位。
- **行动**：建议作者在 postprocess 中加长度校验（与 LLaVA-OneVision 一致）；可选补一组 MMMU / MMStar 子集的 graph on/off 结果。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**：接口与 main 同步，capture / replay / eager 共用同一套计算，PP / offload 门控和单测都比较扎实，没有发现错误输出或 buffer 越界。合入前建议修复：裁掉 HF 补出的零 tile（与 LLaVA-OneVision 对齐）、在动态 FP8 encoder attention 下禁用 graph，并更正 benchmark 的 tile 数标注、补一组多图数据。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/models/llava_next.py:668-674` — ⚠️ comment

```text
I suppose we should count the real tiles here instead of `shape[0]`/`shape[1]`. With `do_pad=True` (the HF default), `LlavaNextImageProcessor` pads every image of one call with all-zero tiles up to the max tile count, and `batched("image")` keeps them in each item; the eager merge drops them via `[:num_patches]`, but here they still count toward the budget and run through the graph. For example, a 672x672 image (5 tiles) plus a 336x336 image (3 tiles padded to 5) in one prompt is counted as 10 tiles, which exceeds the largest default path budget (8 tiles, 4608 tokens), so the whole batch goes eager although 8 real tiles would fit. LLaVA-OneVision already handles this in `_get_image_tile_counts` (`1 + grid_h * grid_w`, then slicing in `select_encoder_cudagraph_items`). Could you do the same and add a padded 5D case to the unit test?
```

**C2** `vllm/model_executor/models/llava_next.py:736-746` — ⚠️ comment

```text
Can we also disable the graph when the encoder attention uses dynamic FP8 scales? CLIP/SigLIP use `MMEncoderAttention`, and with `--mm-encoder-attn-dtype fp8` but no `--mm-encoder-fp8-scale-path`, `_record_amax_and_update_scales` mutates host-side state and its docstring says it must not run inside CUDA graph capture/replay. The amax would also include the zero dummy tiles and the padded tail tiles. Phi4-SigLIP, LFM3-VL and Pixtral return empty `modalities` in this case; something like `any(getattr(m, "_fp8_dynamic_scale", False) for m in self.vision_tower.modules())` should work for both towers. FYI, LLaVA-OneVision has the same gap, so it could be fixed in a follow-up.
```

**C3** `docs/design/cuda_graphs_multimodal.md:30` — ⚠️ comment（锚定在本 PR 新增的文档行；问题在 PR 描述中）

```text
QQ about the benchmark table in the description: with llava-v1.6-mistral pinpoints, a 336x336 image maps to the 336x672 grid, so it is 3 tiles (same as 336x672), not 2; a real LLaVA-NeXT image always has at least 3 tiles. Could you fix the tile labels, and mention that with the default `encoder_cudagraph_max_token_budget=5120` the largest path budget is 8 tiles, not 16? It would also help to add one multi-image or concurrent-request run (`max_vision_items_per_batch` > 1, graph on/off) to show where the speedup goes away.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the LLaVA-NeXT integration. The graph, replay and eager paths share the same tower, projector and spatial_unpad merge, min_token_budget gives exact tile-multiple budgets, and the PP/offload guards and unit test are solid. Before merge: please count only the real AnyRes tiles so HF zero-padded tiles do not consume the budget (as LLaVA-OneVision does), disable the graph when dynamic FP8 encoder attention is on, and fix the tile labels in the benchmark table (336x336 is 3 tiles) with one multi-image data point. A few changes are needed before merge.
```
