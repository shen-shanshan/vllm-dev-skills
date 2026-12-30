---
pr: 78069
repo: vllm-project/vllm
head_sha: f5cb463fab7cc7369e6a8c3ded55e08b622a4ea4
verdict: needs-work
reviewed_at: 2026-12-30T07:38:14Z
skill: vllm-vit-cg-pr-review
main_sha: cf7709fcc0
---

# PR #78069: [MM][CG] Support ViT encoder CUDA Graph for Cohere2Vision

> **Author**: @yaodong-shen | **State**: OPEN（非 draft） | **Date**: 2026-12-26
> **Branch**: `feat/cohere2-vision-encoder-cudagraph` → `main` | **Labels**: documentation, multi-modality, nvidia, cohere
> **Changes**: +396 -3 lines across 3 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `cf7709fcc0`）。

---

## 1. 总结 (Summary)

本 PR 让 Command-A-Vision（`Cohere2VisionForConditionalGeneration`）实现 `SupportsEncoderCudaGraph`：把 SigLIP 视觉塔（27 层）+ `Cohere2VisionMultiModalProjector`（2×2 pixel shuffle + SwiGLU）整体录进 CUDA graph，输入是按 patch（512×512 tile）展平的 `pixel_values`，只支持图片。每个 tile 固定输出 256 token，所以用 `EncoderCudaGraphPathConfig(min_token_budget=256)` 让 budget 恰好是 tile 数的整数倍，padding 只是补零 tile。实现与 main 上的同类模型 Granite 4 Vision 几乎一一对应，capture / replay / eager 三条路径数学等价，manager 契约正确。主要欠缺在证据侧：没有真实 checkpoint 的端到端用例和精度对比，性能数字来自随机权重、TP1 的自写微基准，且收益集中在 1–2 个 tile 的小图。

## 2. 背景与动机 (Background & Motivation)

属于 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项（tracker 中列在 Cohere family）。Command-A-Vision 的视觉侧是标准的"固定尺寸 tile"结构：HF 处理器把图片切成若干 512×512 tile（多 tile 时另加一张缩略图），所有 tile 在 batch 维拼成 `(N_patches, 3, 512, 512)`，每张图的 tile 数放在 CPU 侧的 `num_patches`。这与 main 上已合入的 Granite 4 Vision（#74973）、Eagle2.5-VL（#72809）、LLaVA-NeXT（#74543）同属"固定 tile + 定长 token"模式，本 PR 的实现基本照 Granite 4 Vision 写成。

作者声称：H100 上 eager 视觉塔在 1–2 tile 时受 host launch 限制（约 7.5 ms），CUDA graph 后 1 tile 降到 3.88 ms（1.94×）、2 tile 降到 5.56 ms（1.38×）；4 tile 及以上收益只有 0.6–3.4%。graph 与 eager 在 `[1]`、`[2]`、`[4]`、`[2,4]`、`[1,3,4]` 上 `max_diff = 0`。由于 `CohereLabs/command-a-vision-07-2025` 是 gated 模型，以上数据用随机初始化权重、真实维度的视觉塔 + projector 测得。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/cohere2_vision.py` (+184 -3) | `__init__` 缓存 `_tokens_per_patch`；新增 `_encode_image_tokens()`（vision_tower → projector → `flatten(0, 2)`）；实现协议的 config / budget range / item specs / select / capture / replay / graph forward / eager forward，以及 `get_max_frames_per_video()`；PP 缺失层、CPU offload、动态 FP8 attention scale 时关闭 graph |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+211) | 新增 `test_cohere2_vision_encoder_cudagraph`：用 tmp 目录里的极小 config（64×64 tile、4 token/tile）随机权重建模型，直接构造 `EncoderCudaGraphManager`，覆盖 budget 网格、`[1,3,5]` 乱序 batch 的排序与回填、select 的空/恒等/子集、两次 replay 的输出隔离、`[5,5]` 超 budget 的 eager 回退、三类关闭 graph 的保护 |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表新增 `Cohere2VisionForConditionalGeneration` / `Command-A-Vision` 行（Image ✅︎ / Video ❌︎ / Multi-Path ❌︎，字母序正确） |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[embed_multimodal 的图片 batch<br/>pixel_values: N_patches×3×512×512<br/>num_patches CPU] --> B[get_encoder_cudagraph_item_specs<br/>每图 output = num_patches×256]
    B --> C{item 数 ≤ max_batch_size<br/>且总 tile×256 ≤ 最大 budget?}
    C -- 否 --> E[eager fast path<br/>不排序直接 encoder_eager_forward]
    C -- 是 --> D[select_encoder_cudagraph_items<br/>largest-first 重排 tile]
    D --> F[replay buffers: pixel_values<br/>manager 补零到 budget/256 个 tile]
    F --> G[graph.replay<br/>SigLIP 27 层 → pixel shuffle → SwiGLU → flatten]
    G --> H[默认 scatter_output_slices clone<br/>按原顺序回填]
    E --> H2[按 output_tokens 切分 + clone 共享存储]
    subgraph 启动时捕获
      K[budget = 256 × k, k=1..16 后 1/8 倍频程<br/>largest-first, 共享前缀 buffer] --> L[capture inputs: k 张全零 tile<br/>dtype = input_norm.input_dtype 或模型 dtype]
      L --> M[encoder_cudagraph_forward 录制]
    end
```

### 3.3 关键实现细节

- **token 数**：`_tokens_per_patch = (image_size // patch_size // downsample_factor)²`，Command-A-Vision 为 `(512/16/2)² = 256`。prompt 侧的替换是 `image_token * patch_size² + line_break`，`select_token_id(image_token_id)` 只把 image token 位置作为 embedding 位置，所以每 tile 正好需要 256 个 embedding，与 `EncoderItemSpec.output_tokens` 一致。
- **budget**：path 设了 `min_token_budget=256`，manager 用 `_item_multiple_budgets(256, max_budget)` 生成 256 的整数倍（1–16 个 tile 逐个，之后 1/8 倍频程）；`get_encoder_cudagraph_budget_range` 返回 `(256, min(max_num_batched_tokens, max_model_len))`，只影响 `max_batch_size = max_budget // 256`。全局上限 `encoder_cudagraph_max_token_budget`（默认 5120）→ 默认最多 20 个 tile 走 graph。
- **padding**：replay 时 manager 用默认 `_copy_padded_buffer` 把多余 tile 置零。SigLIP 每个 tile 是 batch 维上独立的序列（不跨 tile attention），projector 也逐 tile 计算，所以零 tile 不会影响有效 tile，尾部输出被 `scatter_output_slices` 丢弃。
- **eager 路径**：`encoder_eager_forward` 与 graph forward 调用同一个 `_encode_image_tokens()`；原 `_process_image_input()` 未改，仍各自写一遍 vision_tower → projector（见 §7）。
- **保护**：`vision_tower` 或 `multi_modal_projector` 是 `StageMissingLayer`/`PPMissingLayer`、任一参数在 CPU（非 UVA offload）、任一子模块 `_fp8_dynamic_scale=True` 时返回 `modalities=[]`，与 Granite 4 Vision / Eagle2.5-VL 的写法一致。
- **`eager_fallback_fast_path=True`**：超 budget 时不排序、不 select，直接整批 eager，之后 `clone_shared_storage_outputs`。eager 路径对 tile 顺序无要求，开启是安全的。

## 4. 涉及的技术原理 (Technical Principles)

**Command-A-Vision 视觉编码器**：SigLIP2-SO400M（patch 16，512×512 输入，27 层，hidden 1152）。HF 处理器按宽高比把图片切成最多 `max_patches`（默认 12）个 512×512 tile，多 tile 时再加一张整图缩略图。每个 tile 经 SigLIP 得到 32×32=1024 个 patch 特征，再经 2×2 pixel shuffle 变为 16×16=256 个、通道 4×1152 的特征，最后过 SwiGLU MLP（`MergedColumnParallelLinear` → `MulAndSilu` → `RowParallelLinear`）投到文本 hidden（4096 或 12288）。各 tile 完全独立，是最适合 CUDA graph 的形态：输入形状只有 tile 数一个动态维度。

**固定尺寸 item 的 budget**：manager 对声明了 `min_token_budget` 的 path 不用通用的四分之一倍频程网格，而是直接捕获"k 个 item"的 graph（k=1..16 逐个，之后 1/8 倍频程），因此 16 个 tile 以内的 batch 没有 padding；超过 16 个 tile 时最多约 9% 的零 tile。所有 budget 共享最大 budget 的输入/输出 buffer 前缀，额外 graph 只占 graph pool。

**何时有收益**：replay 只省 host 侧 kernel launch。1 个 tile 时 SigLIP 27 层的 GPU 时间很短，launch 占主导，graph 收益最大（作者测得 1.94×）；tile 一多就变成 GPU-bound，收益迅速趋零（4 tile 只有 3%）。由于多 tile 时处理器会加缩略图，大多数非方形或大于 512 的图片至少是 3 个 tile，所以实际工作负载的收益取决于图片尺寸分布。

**TP 下的 graph**：Command-A-Vision 是 112B 模型，example 用 TP4。默认 `mm_encoder_tp_mode="weights"` 时 SigLIP 与 projector 的线性层按 TP 切分，graph 内包含 all-reduce；`mm_encoder_tp_mode="data"` 时由 manager 做 DP 分片。作者的数据只在 TP1 上测得。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有 maintainer review；只有 mergify 的文档预览与两次"有冲突需要 rebase"提示。当前 GitHub 显示 `MERGEABLE`，与 main `cf7709fcc0` 本地 `merge-tree` 也无冲突（测试文件两边都有改动但可自动合并）。
- CI：`pre-run-check` 失败是"需要 ready 标签"的门禁，与代码无关；尚未跑上游 GPU CI。
- 描述结构完整（Motivation / Modifications / Result / Validation），给了 `VLLM_GPU_SYNC_CHECK=error` 下的单测结果；但 benchmark 脚本没有给出，权重是随机初始化的。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 数值 | 低 | 两条路径调用同一个 `_encode_image_tokens()`；零 tile padding 不跨 tile 传播；输出 token 数与 prompt 占位一致 |
| 测试覆盖：无真实 checkpoint 端到端用例与精度对比 | 中 | 见「缺少端到端用例与精度证据」 |
| 性能：证据不可复现、收益窄 | 中 | 见「性能数据不可复现且未覆盖真实部署形态」 |
| 兼容性：TP>1 | 低 | 机制与已有模型相同，但未实测；模型实际部署需要 TP≥4 |
| 可维护性：eager 逻辑两份 | 低 | 见「`_process_image_input` 与 `_encode_image_tokens` 重复」 |
| 文档：同架构的 Command-A+ 未列出、example 未注册 | 低 | 见「文档表与 example 注册」 |

---

## 7. Review 意见 (Findings)

对照 vllm main `cf7709fcc0`（PR 基于 `5a75d5f1ae`，落后 main 221 个提交；其间 encoder CG 框架只有 #77710 改了 manager 的捕获失败清理，不影响本 PR 的接口）。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（与 main 签名一致：`path` / `axis_keys` / `values`） | ✅ |
| capture / replay / eager 共用同一 forward | ✅ |
| 固定尺寸 item 用 `min_token_budget` | ✅ |
| 文档支持表（字母序、✅︎/❌︎、列数） | ✅（Models 列可补 Command-A+） |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | ❌ 未注册 `command_a_vision` |
| `test_vit_cudagraph.py` | ⚠️ 只有 manager 级单测，没有 `MODEL_CONFIGS` 端到端用例 |
| 单测（`test_encoder_cudagraph.py`） | — 无框架改动，不需要 |
| benchmark | ⚠️ 随机权重 TP1 微基准，无脚本 |
| 精度 | ❌ 无真实 checkpoint 的 eager vs CG 输出对比 |

| 意见类型 | 数量 |
|---------|------|
| 🔴 必须修复 | 0 |
| ⚠️ 建议修复 | 2 |
| 📝 建议/备注 | 3 |

**⚠️【测试】缺少端到端用例与精度证据** `[已验证]`
- **问题**：`tests/models/multimodal/generation/test_vit_cudagraph.py:1637` 起的新测试用 tmp 目录里手写的极小 config（64×64 tile、4 token/tile）直接驱动 `EncoderCudaGraphManager`，不经过 HF 处理器、prompt 替换和 `vllm_runner`；`MODEL_CONFIGS` 中没有 Command-A-Vision 的用例。PR 中也没有用真实 checkpoint 做的 eager vs `--enable-vit-cuda-graph` 输出对比或多模态精度。同一模式的 Granite 4 Vision 在 main 上既有同类单测（`test_granite4_vision_encoder_cudagraph`），也有 `MODEL_CONFIGS["granite4_vision"]`（`load_format="dummy"` + 缩小层数的 `hf_overrides`，`core_model`）。
- **影响**：处理器产出的 `pixel_values` / `num_patches` 形态（缩略图、dtype、`keep_on_cpu`）以及真实 512×512 / 256 token 配置下的 hit/miss 没有被 CI 覆盖；以后处理器或 SigLIP 改动可能静默让 graph 失效或错位。
- **行动**：建议作者仿照 `granite4_vision` 增加一个 `command_a_vision` 的 `MODEL_CONFIGS` 用例（dummy 权重 + `dummy_hf_overrides` 缩小文本层，显式小 budget），如果 gated 仓库在 CI 中不可访问，请在描述中说明；并请有权限的人用真实 checkpoint 跑一次 `vision_language_offline.py -m command_a_vision --modality image` 开/关 `--enable-vit-cuda-graph` 的输出对比（最好在 TP4 部署形态下）。

**⚠️【性能】性能数据不可复现且未覆盖真实部署形态** `[已验证]`（收益分布部分 `[推测]`）
- **问题**：描述中的 1.94× / 1.38× 来自随机权重、TP1、只跑视觉塔 + projector 的自写脚本，脚本和命令都没有给出；实际模型需要 TP≥4（example 里 `tensor_parallel_size=4`），graph 内的 TP all-reduce 会改变 launch 与计算的比例。作者自己的数据显示 4 tile 起收益只有 0.6–3.4%；而 HF 处理器在多 tile 时会追加缩略图，大于 512 或非方形的图通常至少 3 个 tile `[推测]`，所以真实负载中能拿到大幅收益的只有 ≤512×512 的小图。
- **影响**：读者会把"最高 1.94×"理解为该模型的典型收益；无法判断 TP4 下是否仍有收益。
- **行动**：建议作者附上 benchmark 脚本，或改用 `vllm bench mm-processor --dataset-name random-mm`（如 `512×512` 与 `1024×1024` 两档，graph 开/关）在部署 TP 下重测，并在描述中写明收益只在 1–2 个 tile 时明显。

**📝【注释/文档】文档表与 example 注册**  `[已验证]`
- **问题**：`docs/design/cuda_graphs_multimodal.md:14` 的 Models 列只写了 `Command-A-Vision`，而 `docs/models/supported_models.md` 中同一架构还覆盖 Command-A+（`CohereLabs/command-a-plus-05-2026`）；`examples/generate/multimodal/vision_language_offline.py` 的 `MODELS_SUPPORT_VIT_CUDA_GRAPH` 没有加入 `command_a_vision`，`--enable-vit-cuda-graph` 对它不起作用。
- **影响**：用户无法用 tracker 推荐的 example 命令验证本模型；表格可能被理解为 Command-A+ 不支持。
- **行动**：建议作者在 Models 列补上 `Command-A+`（若已确认 tile 配置相同），并把 `command_a_vision` 加入 `MODELS_SUPPORT_VIT_CUDA_GRAPH`。

**📝【可维护性】`_process_image_input` 与 `_encode_image_tokens` 重复** `[已验证]`
- **问题**：`cohere2_vision.py:465-468` 新增的 `_encode_image_tokens()` 与原 `_process_image_input()`（:406-411）写了同样的 vision_tower → projector；`embed_multimodal` 的普通 eager 路径没有改用新 helper。
- **影响**：以后若只改其中一处（例如加 `input_norm` 参数或 feature select），graph 路径与无 manager 的 eager 路径会分叉，而测试正是拿 `embed_multimodal` 当参考值。
- **行动**：建议作者让 `_process_image_input()` 调用 `_encode_image_tokens()` 后再按 `num_patches` 切分。

**📝【接口同步】`get_max_frames_per_video()` 与 `max_frames_per_video=0` 重复** `[已验证]`
- **问题**：`cohere2_vision.py:470` 重写了 `get_max_frames_per_video()` 返回 0，同时 config 里又设了 `max_frames_per_video=0`（:512）。main 的 manager 只读 `EncoderCudaGraphConfig.max_frames_per_video`，不调用该方法；对纯图片模型，默认值 1 也不会产生任何视频 buffer。
- **影响**：无功能影响，只是多一处需要同步的定义（main 上 Granite 4 Vision 等也有同样写法）。
- **行动**：建议作者保留其一（推荐只用 config 字段，或直接用默认值）。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK** —— 实现本身正确且与 Granite 4 Vision 的范式一致，未发现会产生错误输出的问题；合入前建议补上真实模型的端到端用例或至少一次真实 checkpoint 的 eager vs CG 对比，并让性能数据可复现、写清收益范围。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/models/multimodal/generation/test_vit_cudagraph.py:1637-1643` — ⚠️ comment

```text
Thanks for the thorough manager-level test. However, it builds the model from a hand-written tiny config and never goes through the HF processor or vllm_runner, so the real 512x512 / 256-token layout and the processor's pixel_values/num_patches are not covered. Can we also add a `command_a_vision` entry to MODEL_CONFIGS like `granite4_vision` (load_format="dummy" plus a dummy_hf_overrides that shrinks the text layers and a small explicit budget)? If the gated repo is not accessible in CI, please mention it in the description. It would also be great if someone with access could run `vision_language_offline.py -m command_a_vision --modality image` with and without `--enable-vit-cuda-graph` and compare the outputs.
```

**C2** `vllm/model_executor/models/cohere2_vision.py:505-514` — ⚠️ comment

```text
QQ: The numbers in the description come from a random-weight TP1 microbenchmark of the tower and projector, but Command-A-Vision is deployed with TP4, and the gain drops to about 3% from 4 tiles on. Since the processor adds a thumbnail whenever an image has more than one tile, I suppose most real images take 3+ tiles. Could you share the benchmark script, or re-measure with `vllm bench mm-processor --dataset-name random-mm` (e.g. 512x512 and 1024x1024, graph on/off) at the deployment TP, and state in the description that the speedup is mainly for 1-2 tile images?
```

**C3** `vllm/model_executor/models/cohere2_vision.py:465-468` — ⚠️ comment

```text
nit: `_encode_image_tokens()` duplicates the vision_tower -> projector code in `_process_image_input()`. I think `_process_image_input()` can just call it and then split by `num_patches`, so the eager path and the graph path cannot drift apart later.
```

**C4** `docs/design/cuda_graphs_multimodal.md:14` — ⚠️ comment

```text
Command-A+ (`CohereLabs/command-a-plus-05-2026`) uses the same architecture, so maybe it's better to list it in the Models column as well if its tile config is the same. Please also add `command_a_vision` to `MODELS_SUPPORT_VIT_CUDA_GRAPH` in `examples/generate/multimodal/vision_language_offline.py` so that `--enable-vit-cuda-graph` works for it.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the clean integration. It follows the Granite 4 Vision pattern closely: one shared encode helper for capture, replay and eager, exact tile-multiple budgets via min_token_budget, zero-tile padding that cannot leak across tiles, and the PP, offload and dynamic FP8 guards. Before merging, I would like an end-to-end case in MODEL_CONFIGS with dummy weights, or at least an eager versus CUDA graph output comparison on the real checkpoint, and reproducible benchmark numbers at the deployment TP that state the gain is mainly for one or two tile images. The doc and example registration nits are minor.
```
