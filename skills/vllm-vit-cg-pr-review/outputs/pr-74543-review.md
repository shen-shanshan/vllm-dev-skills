---
pr: 74543
repo: vllm-project/vllm
head_sha: 9d66ae9e31b78ec309b880a7bc8782173e3185e2
verdict: lgtm
reviewed_at: 2026-12-21T07:40:59Z
skill: vllm-vit-cg-pr-review
main_sha: c87c644b40
---

# PR #74543: [MM][CG] Support ViT encoder CUDA Graph for LLaVA-NeXT

> **Author**: @yaodong-shen | **State**: OPEN（非 draft，未触发上游 CI） | **Date**: 2026-12-15（最近 push 2026-12-20）
> **Branch**: fork → `main` | **Labels**: documentation, multi-modality, nvidia
> **Changes**: +538 -4 lines across 4 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `c87c644b40`）。

---

## 复审说明

上次 review 的 head 为 `4b1df22105`（verdict: needs-work，main `4ad0b8659f`）。此后作者新增 1 个提交 `9d66ae9e31`（"Count real AnyRes tiles and guard dynamic FP8 for LLaVA-NeXT"，+110 -36，只改 `llava_next.py` 与 `test_vit_cudagraph.py`），并在 12-20 逐条回复了 @shen-shanshan 的 3 条 inline 评论，同时更新了 PR 描述（更正 tile 数，补了一组双图数据）。

本次变化：
- 新增 `_get_pixel_items` / `_get_image_tile_counts`（照搬 LLaVA-OneVision 的写法），item specs、select、replay/eager 堆叠、postprocess 都改用 `image_sizes` 算出的真实 tile 数，HF `do_pad=True` 补出的零 tile 在 select 与 `_stack_pixel_values` 中被裁掉。
- `get_encoder_cudagraph_config` 在 vision tower 任一模块 `_fp8_dynamic_scale` 为真时返回空 `modalities`。
- 单测新增 5D 补零 batch（5 + 3 个真实 tile，补齐后 10 个，budget 9）命中 graph 的用例，以及动态 FP8 门控用例。
- main 从 `4ad0b8659f` 前进到 `c87c644b40`，其间合入了 Intern-S1（#64634），它也改了文档表、example 列表和 `test_vit_cudagraph.py`；本地三方合并无冲突。

| 旧意见 | 状态 | 证据（新 head） |
|--------|------|-----------------|
| ⚠️ 未裁剪 HF 补出的零 tile | ✅ 已解决 | `llava_next.py:676-703` 由 `get_anyres_image_grid_shape` 算 `1 + grid_h * grid_w`；`:705-721`、`:834-854` 裁掉补零 tile；`:814-832`、`:905-934` 使用同一组计数；单测 `test_vit_cudagraph.py:1767-1792` |
| ⚠️ 动态 FP8 encoder attention 下未禁用 graph | ✅ 已解决 | `llava_next.py:779-790`；单测 `test_vit_cudagraph.py:1808-1815` |
| ⚠️ benchmark 表 tile 数标注有误、只有单图 | ✅ 已解决 | PR 描述已把 336×336 改为 3 tile，最大值改为 8 tile，并新增双图 50/50 混合数据（mean -24.48%，P99 -39.57%） |
| 📝 与 LLaVA-OneVision 重复，`_tokens_per_tile` 未缓存 | ❌ 未解决 | `llava_next.py:657-666` 仍是 `@property`；新提交让每批的 tile 计数又多算了 3 次（specs / select / postprocess），重复代码也更多 |
| 📝 postprocess 缺少输出长度校验 | ❌ 未解决 | `llava_next.py:921-934` 仍未对比 `merged.shape[0]` 与 `per_item_out_tokens[orig_idx]`（LLaVA-OneVision 在 `llava_onevision.py:903` 做了这项检查） |

## 1. 总结 (Summary)

本 PR 让 `LlavaNextForConditionalGeneration` 实现 `SupportsEncoderCudaGraph`（仅图片）：先按 `image_sizes` 算出每张图真实的 AnyRes tile 数（`1 + grid_h * grid_w`），裁掉 HF 补出的零 tile，再把所有 tile 堆成 `[N_tiles, 3, H, W]`，让 `input_norm → vision_tower（CLIP/SigLIP）→ multi_modal_projector` 整段进入 CUDA graph；`spatial_unpad` 和 `image_newline` 拼接留在 graph 外的 `postprocess_encoder_output` 中逐图执行。budget 通过 `min_token_budget=tokens_per_tile` 取 tile 的整数倍。PP、CPU offload 和动态 FP8 encoder attention 下不捕获 graph。实现与 main 上的 LLaVA-OneVision（#57379）同构，capture、replay、eager 三条路径一致。上次的 3 条 ⚠️ 意见都已修复，只剩两条可放到 follow-up 的 📝 小建议。

## 2. 背景与动机 (Background & Motivation)

属于 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项。LLaVA-NeXT 使用固定尺寸 tile 的 AnyRes：一张图 = 1 个 336×336 的 base tile + 按 `image_grid_pinpoints` 选出的网格 tile（v1.6-mistral 至少 1×2，即至少 3 个 tile）。每个 tile 独立过 CLIP-L/14，得到 576 个 token。它和 LLaVA-OneVision（#57379）、DeepSeek-OCR 的固定尺寸 path（#65227 引入 `min_token_budget`）是同一类问题：输入形状只由 tile 数决定。

作者给出的结果（`vllm bench mm-processor`，H100，BF16，100 prompts，`encoder_forward_ms`）：单图 3–5 个 tile 时 encoder 平均延迟降低 12.34%–41.14%，P99 降低 34.60%–43.16%；新增的双图混合（336×336 / 672×672 各 50%，6/8/10 个真实 tile，默认上限 8 tile）平均降低 24.48%，P99 降低 39.57%。`vision_language_offline.py -m llava-next` 在 eager 和 graph 下输出文本一致；新单测、`test_encoder_cudagraph.py`（164 个）以及 `VLLM_GPU_SYNC_CHECK=error` 下的单测都通过。PR 勾选了 AI 辅助。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/llava_next.py` (+298 -4) | 类继承 `SupportsEncoderCudaGraph`；`_get_num_unpadded_features` 改为 `@staticmethod`；新增 `_tokens_per_tile`、`_get_pixel_items`、`_get_image_tile_counts`、`_stack_pixel_values`、`_resolve_image_sizes`、`_get_output_tokens_for_image`、`_encode_stacked_tiles` 及协议的 9 个方法；config 增加 PP / CPU offload / 动态 FP8 三种门控 |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+238) | `MODEL_CONFIGS` 新增 `llava_next`（dummy 权重，视觉塔 2 层）；`test_llava_next_encoder_cudagraph` 覆盖 list 输入混合 batch、5D 输入、`do_pad=True` 补零 batch、跨 replay 输出隔离、超 budget eager 回退、动态 FP8 门控和 CPU offload 门控 |
| `examples/generate/multimodal/vision_language_offline.py` (+1) | `MODELS_SUPPORT_VIT_CUDA_GRAPH` 末尾加 `"llava-next"` |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表新增 `LlavaNextForConditionalGeneration`（Image ✅︎ / Video ❌︎ / Multi-Path ❌︎），按字母序插入 |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[embed_multimodal 图片 batch<br/>pixel_values: 5D 或 list<br/>image_sizes 在 CPU] --> T[_get_image_tile_counts<br/>真实 tile = 1 + grid_h×grid_w<br/>由 image_sizes 推出]
    T --> B[get_encoder_cudagraph_item_specs<br/>input_size = 真实 tile 数<br/>path_output_tokens = tile×576<br/>output_tokens = unpad 后 token 数]
    B --> C{item 数 ≤ max_batch_size<br/>且 总 tile×576 ≤ 最大 budget?}
    C -- 否 --> E[encoder_eager_forward<br/>_stack_pixel_values 裁掉补零 tile 后 eager]
    C -- 是 --> S[select_encoder_cudagraph_items<br/>按 output_tokens 降序<br/>每张图只取前 count 个 tile]
    S --> R[prepare_encoder_cudagraph_replay_buffers<br/>torch.cat 真实 tile]
    R --> G[graph.replay<br/>input_norm → CLIP/SigLIP → projector]
    G --> Q[postprocess_encoder_output<br/>按真实 tile 偏移切片 → spatial_unpad<br/>+ image_newline，graph 外执行]
    E --> Q
```

```mermaid
graph LR
    subgraph 不捕获 graph 的情况
      X1[PP: vision_tower / projector 为 StageMissingLayer] --> Z[modalities 为空]
      X2[视觉塔或 projector 参数在 CPU] --> Z
      X3[视觉塔中任一模块 _fp8_dynamic_scale 为真<br/>--mm-encoder-attn-dtype fp8 且无 scale 文件] --> Z
    end
```

### 3.3 关键实现细节

- **真实 tile 计数**（`:676-703`）：`image_sizes` 为 `None` 时直接用提供的 tile 数；`provided <= 1` 时保留单 tile 路径；否则用与 eager `_merge_image_patch_embeddings`（`:408-417`）相同的 `get_anyres_image_grid_shape(image_size, image_grid_pinpoints, vision_config.image_size)` 计算，真实 tile 数超过提供数时抛出 `ValueError`。`image_sizes` 字段是 `keep_on_cpu=True`（`:232`），`.tolist()` 不会触发 GPU 同步。
- **一致性**：item specs、select、`_stack_pixel_values`（replay 与 eager 共用）、postprocess 都调用同一个 `_get_image_tile_counts`。select 之后的子集已经裁剪过，再次计数时结果不变。manager 的 eager fast path 会把原始 `mm_kwargs` 同时传给 eager forward 和 postprocess，两边也会得到相同的裁剪结果。
- **FP8 门控**（`:779-790`）：遍历 `self.vision_tower.modules()`，任一 `MMEncoderAttention` 的 `_fp8_dynamic_scale` 为真就不捕获 graph。main 上 `mm_encoder_attention.py:534` 在没有 scale 文件时把该标志置为真，与 phi4siglip / lfm3_vl / pixtral 的做法一致。
- **graph 内容与 budget**：与上一版相同。默认 `encoder_cudagraph_max_token_budget=5120` 时 path budget 为 576×1…8；capture 输入是 `budget // 576` 个零 tile，dtype 取 `input_norm.input_dtype or dtype`。

## 4. 涉及的技术原理 (Technical Principles)

**LLaVA-NeXT 视觉编码器**：AnyRes 预处理先用 `select_best_resolution` 从 `image_grid_pinpoints` 中选出目标分辨率，把图片缩放并 pad 到该分辨率后切成 336×336 的网格 tile，再加一个整图缩放得到的 base tile。所有 tile 独立过 CLIP ViT-L/14（576 个 patch token，`vision_feature_layer=-2`，`default` 策略去掉 CLS），再经过两层 MLP projector。之后在 LLM 侧把网格 tile 的特征拼回大特征图，按原图宽高比裁掉 pad 区域（`spatial_unpad`），每行末尾插入 `image_newline`，最后与 base tile 的 token 拼接。

**为什么适合 encoder graph**：每个 tile 形状固定，动态的只有 tile 数，所以只需按 tile 数捕获一组 graph，`min_token_budget` 让 budget 正好是 576 的倍数。ViT 部分是纯 batched 计算，没有 varlen 元数据，也没有 host 同步；unpad 后的输出长度依赖原图尺寸，必须放在 graph 外。

**HF 补零 tile**：`LlavaNextImageProcessor` 默认 `do_pad=True`，同一次调用中的多张图会被零 tile 补到相同的 tile 数，`batched("image")` 切片后这些零 tile 仍留在每张图的数据里。新版本先按 `image_sizes` 推出真实 tile 数再裁剪，例如 672×672（5 tile）加 336×336（3 tile，补到 5）的 prompt 现在按 8 个 tile 计，正好能放进默认最大的 8-tile graph；上一版按 10 个 tile 计，整批会走 eager。

**收益区间**：graph replay 只省 host launch 时间。单图 3 tile 时平均快约 40%，5 tile 时降到约 12%；双图混合的平均收益约 24%，其中两张 672×672 的 prompt（10 tile）超过上限，仍走 eager。

## 5. 评论区讨论亮点 (Discussion Highlights)

- @shen-shanshan 在 12-20 留下 3 条 inline 评论（补零 tile 计入 budget、动态 FP8 门控、benchmark 的 tile 数标注），作者当天逐条回复并在 `9d66ae9e31` 中修复：tile 计数照搬了 LLaVA-OneVision 的 `_get_image_tile_counts`，FP8 门控加了单测，描述中的 tile 数已更正并补了双图数据。三条都已处理。
- 作者的回复和 PR 描述都说修复在 `9c7829c1` 中，但 PR 历史里没有这个提交（实际是 `9d66ae9e31`，大概是 sign-off amend 前的本地 SHA），只影响可追溯性。
- 仍然没有 approve；claude[bot] 因为是 fork PR 未运行；CI 只跑了 DCO / readthedocs 等门禁，`test_vit_cudagraph.py` 还没有在上游 CI 跑过。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 数值 | 低 | 三条路径共用同一套 tile 计数、ViT、projector 和 merge；单测覆盖 list、5D、补零 5D 与极端宽高比 |
| 性能：补零 tile 计入 budget | 低（已修复） | 已按真实 tile 数计算 |
| 兼容性：动态 FP8 encoder attention | 低（已修复） | 已加门控和单测 |
| 可维护性：与 LLaVA-OneVision 重复 | 低 | 见「`_tokens_per_tile` 未缓存，tile 计数逻辑与 LLaVA-OneVision 重复」 |
| 测试：运行时长度校验 | 低 | 见「postprocess 缺少输出长度校验」 |
| CI | 低 | 上游 CI 尚未运行；合入 main 后与 #64634 的改动自动合并，无冲突 |

---

## 7. Review 意见 (Findings)

对照 vllm main `c87c644b40`（PR 基于 `bbeefbde4d`，落后 133 个提交；其间相关文件只有 Intern-S1 #64634、#72680、#75703 有改动，三方合并无冲突，manager / defs / interfaces 没有变化）。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（签名与 main 一致） | ✅ |
| 无已废弃接口 | ✅ |
| capture / replay / eager 共用同一套 ViT + projector + merge | ✅ |
| 与 sibling（LLaVA-OneVision）一致 | ⚠️ 补零 tile 裁剪已对齐，缺少输出长度校验 |
| 门控（PP / CPU offload / 动态 FP8） | ✅ |
| 文档支持表 | ✅ |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | ✅ |
| `test_vit_cudagraph.py` case | ✅ |
| 模型级单测 | ✅（新增补零 5D 用例与 FP8 门控用例） |
| benchmark（真正测到 encoder） | ✅ `mm-processor`，有单图和双图数据 |
| 精度 | ⚠️ 只有示例文本一致，没有 MMMU 等基准 |

| 意见类型 | 数量 |
|---------|------|
| 【可维护性】 | 1 |
| 【测试】 | 1 |
| 【注释/文档】 | 1 |

### 📝 建议 / 备注

**📝【可维护性】`_tokens_per_tile` 未缓存，tile 计数逻辑与 LLaVA-OneVision 重复**（旧意见，未解决） `[已验证]`
- **问题**：`llava_next.py:657-666` 的 `_tokens_per_tile` 仍是普通 `@property`，每次访问都重新构造 `get_vision_encoder_info`。它会在 `get_encoder_cudagraph_item_specs` 中被调用，而 manager 每批至少调用两次 item specs。新提交又在 specs / select / postprocess 中各算一次 `_get_image_tile_counts`（`:676-703`），并且这个函数基本是 `llava_onevision.py:656-678` 的拷贝。LLaVA-OneVision 的 `_tokens_per_tile` 用的是 `cached_property`（`llava_onevision.py:634`）。
- **影响**：热路径上有少量重复的 CPU 计算；两份同构实现以后要分别跟进接口变化。
- **行动**：建议作者把 `_tokens_per_tile` 改成 `functools.cached_property`；是否把两个模型的 AnyRes tile 计数抽成共享 helper，可以放到 follow-up。

**📝【测试】postprocess 缺少输出长度校验**（旧意见，未解决） `[已验证]`
- **问题**：`postprocess_encoder_output`（`llava_next.py:921-934`）仍未检查 `merged.shape[0] == per_item_out_tokens[orig_idx]`，LLaVA-OneVision 在 `llava_onevision.py:903-904` 做了这项检查。精度方面也仍然只有示例文本的对比。
- **影响**：如果 `_get_output_tokens_for_image` 与实际 unpad 结果以后出现偏差，错误要到下游合并 embedding 时才会暴露，难以定位。
- **行动**：建议作者加上与 LLaVA-OneVision 相同的长度校验（两行代码）；MMMU / MMStar 子集的 graph on/off 对比可选。

**📝【注释/文档】PR 描述与回复引用的提交 `9c7829c1` 不在 PR 历史中**（新） `[已验证]`
- **问题**：描述中的 "All unit, regression, and lint checks pass on commit `9c7829c1`" 以及三条回复都写的是 `9c7829c1`，但 PR 只有 `4b1df22105` 和 `9d66ae9e31` 两个提交，`9c7829c1` 在上游拉取的 ref 中不存在。
- **影响**：读者无法确认测试和 benchmark 结果是在哪个提交上得到的。
- **行动**：建议作者把描述中的 SHA 更新为 `9d66ae9e31`（如果代码相同）。

## 8. 结论 (Verdict)

✅ **LGTM**：上次的 3 条 ⚠️ 意见都已修复，真实 tile 计数、动态 FP8 门控和对应单测与 LLaVA-OneVision、phi4siglip 等 sibling 对齐，capture / replay / eager 三条路径一致。剩下的 `cached_property`、长度校验和描述中的 SHA 都是小建议，可以顺手修，也可以放到 follow-up；合入前需要 maintainer 触发一次上游 CI。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/models/llava_next.py:921-934` — 📝 comment

```text
Nit: could we add the same length check as LLaVA-OneVision here, i.e. raise if `merged.shape[0] != per_item_out_tokens[orig_idx]`? That way a mismatch between `_get_output_tokens_for_image` and the real unpad result fails here instead of later in the embedding merge.
```

**C2** `vllm/model_executor/models/llava_next.py:657-666` — 📝 comment

```text
Nit: `_tokens_per_tile` is read for every batch through the item specs, so a `cached_property` (as LLaVA-OneVision uses) would avoid rebuilding the encoder info each time. Sharing the AnyRes tile-count helper with LLaVA-OneVision can be a follow-up.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the quick update. Counting real AnyRes tiles now matches LLaVA-OneVision, zero-padded tiles no longer use the graph budget, dynamic FP8 encoder attention disables the graph, and both cases have unit tests. The benchmark table is also fixed and now includes a multi-image run. The remaining points are small: add the output-length check in postprocess, make _tokens_per_tile a cached_property, and update the commit SHA in the description. LGTM from the ViT CUDA graph side once upstream CI passes.
```
