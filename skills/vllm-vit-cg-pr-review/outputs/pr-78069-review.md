---
pr: 78069
repo: vllm-project/vllm
head_sha: 18bb9e542604caa73fda3bd75774a526dc419643
verdict: lgtm
reviewed_at: 2026-12-31T08:00:22Z
skill: vllm-vit-cg-pr-review
main_sha: 67984f11fc
---

# PR #78069: [MM][CG] Support ViT encoder CUDA Graph for Cohere2Vision

> **Author**: @yaodong-shen | **State**: OPEN（非 draft） | **Date**: 2026-12-26
> **Branch**: `feat/cohere2-vision-encoder-cudagraph` → `main` | **Labels**: documentation, multi-modality, nvidia, verified, cohere
> **Changes**: +422 -11 lines across 4 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `67984f11fc`）。本次为复审：首轮 review 基于 head `f5cb463`，作者在 `18bb9e5` 中处理了全部 4 条 inline 评论。

---

## 1. 总结 (Summary)

本 PR 让 Command-A-Vision / Command-A+（`Cohere2VisionForConditionalGeneration`）实现 `SupportsEncoderCudaGraph`：把 SigLIP 视觉塔（27 层）+ `Cohere2VisionMultiModalProjector`（2×2 pixel shuffle + SwiGLU）整体录进 CUDA graph，输入是按 512×512 tile 展平的 `pixel_values`，只支持图片。每个 tile 固定输出 256 token，用 `min_token_budget=256` 让 budget 恰好是 tile 数的整数倍，padding 只是补零 tile。实现与 main 上的 Granite 4 Vision 一一对应，capture / replay / eager 三条路径共用同一个 `_encode_image_tokens()`。复审时作者已处理首轮全部意见：eager 路径改为调用同一 helper、删除多余的 `get_max_frames_per_video()`、文档补 Command-A+、example 注册 `command_a_vision`、`MODEL_CONFIGS` 新增 dummy 权重的端到端用例。剩下的只是备注：新 e2e 用例作者因 gated 无法本地运行，PR 描述未同步更新，性能数据仍是 TP1 随机权重微基准。

## 2. 背景与动机 (Background & Motivation)

属于 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项（tracker 中列在 Cohere family）。Command-A-Vision 的视觉侧是标准的"固定尺寸 tile"结构：HF 处理器把图片切成若干 512×512 tile（多 tile 时另加一张缩略图），所有 tile 在 batch 维拼成 `(N_patches, 3, 512, 512)`，每张图的 tile 数放在 CPU 侧的 `num_patches`。这与 main 上已合入的 Granite 4 Vision（#74973）、Eagle2.5-VL（#72809）、LLaVA-NeXT（#74543）同属"固定 tile + 定长 token"模式，本 PR 的实现基本照 Granite 4 Vision 写成。

作者声称：H100 上 eager 视觉塔在 1–2 tile 时受 host launch 限制（约 7.5 ms），CUDA graph 后 1 tile 降到 3.88 ms（1.94×）、2 tile 降到 5.56 ms（1.38×）；4 tile 及以上收益只有 0.6–3.4%。graph 与 eager 在 `[1]`、`[2]`、`[4]`、`[2,4]`、`[1,3,4]` 上 `max_diff = 0`。由于 `CohereLabs/command-a-vision-07-2025` 是 gated 模型，以上数据用随机初始化权重、真实维度的视觉塔 + projector 测得。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/cohere2_vision.py` (+184 -3) | `__init__` 缓存 `_tokens_per_patch`；新增 `_encode_image_tokens()`（vision_tower → projector → `flatten(0, 2)`）；实现协议的 config / budget range / item specs / select / capture / replay / graph forward / eager forward；`_process_image_input()` 改为调用 `_encode_image_tokens()` 再按 `num_patches × 256` 切分；PP 缺失层、CPU offload、动态 FP8 attention scale 时关闭 graph |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+234) | `MODEL_CONFIGS` 新增 `command_a_vision`（dummy 权重 + `dummy_hf_overrides`，budget `[3328]` = 13 tile，`core_model`）；新增 `test_cohere2_vision_encoder_cudagraph`：用 tmp 目录里的极小 config（64×64 tile、4 token/tile）随机权重建模型，直接构造 `EncoderCudaGraphManager`，覆盖 budget 网格、`[1,3,5]` 乱序 batch 的排序与回填、select 的空/恒等/子集、两次 replay 的输出隔离、`[5,5]` 超 budget 的 eager 回退、三类关闭 graph 的保护 |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表新增 `Cohere2VisionForConditionalGeneration` / `Command-A-Vision`, `Command-A+` 行（Image ✅︎ / Video ❌︎ / Multi-Path ❌︎，字母序正确） |
| `examples/generate/multimodal/vision_language_offline.py` (+1) | `MODELS_SUPPORT_VIT_CUDA_GRAPH` 注册 `command_a_vision` |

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
- **eager 路径**：`encoder_eager_forward`、graph forward 和普通 eager 的 `_process_image_input()` 都调用同一个 `_encode_image_tokens()`（vision_tower → projector → `flatten(0, 2)`）。`_process_image_input()` 原来先按 `num_patches` 在 tile 维切分再逐图 `flatten(0, 2)`，现在先整体展平再按 `n × _tokens_per_patch` 切分；projector 输出为 `[N, nh, nw, D]` 且 `nh × nw = _tokens_per_patch`，两种写法逐元素等价。
- **保护**：`vision_tower` 或 `multi_modal_projector` 是 `StageMissingLayer`/`PPMissingLayer`、任一参数在 CPU（非 UVA offload）、任一子模块 `_fp8_dynamic_scale=True` 时返回 `modalities=[]`，与 Granite 4 Vision / Eagle2.5-VL 的写法一致。
- **`eager_fallback_fast_path=True`**：超 budget 时不排序、不 select，直接整批 eager，之后 `clone_shared_storage_outputs`。eager 路径对 tile 顺序无要求，开启是安全的。

## 4. 涉及的技术原理 (Technical Principles)

**Command-A-Vision 视觉编码器**：SigLIP2-SO400M（patch 16，512×512 输入，27 层，hidden 1152）。HF 处理器按宽高比把图片切成最多 `max_patches`（默认 12）个 512×512 tile，多 tile 时再加一张整图缩略图。每个 tile 经 SigLIP 得到 32×32=1024 个 patch 特征，再经 2×2 pixel shuffle 变为 16×16=256 个、通道 4×1152 的特征，最后过 SwiGLU MLP（`MergedColumnParallelLinear` → `MulAndSilu` → `RowParallelLinear`）投到文本 hidden（4096 或 12288）。各 tile 完全独立，是最适合 CUDA graph 的形态：输入形状只有 tile 数一个动态维度。

**固定尺寸 item 的 budget**：manager 对声明了 `min_token_budget` 的 path 不用通用的四分之一倍频程网格，而是直接捕获"k 个 item"的 graph（k=1..16 逐个，之后 1/8 倍频程），因此 16 个 tile 以内的 batch 没有 padding；超过 16 个 tile 时最多约 9% 的零 tile。所有 budget 共享最大 budget 的输入/输出 buffer 前缀，额外 graph 只占 graph pool。

**何时有收益**：replay 只省 host 侧 kernel launch。1 个 tile 时 SigLIP 27 层的 GPU 时间很短，launch 占主导，graph 收益最大（作者测得 1.94×）；tile 一多就变成 GPU-bound，收益迅速趋零（4 tile 只有 3%）。由于多 tile 时处理器会加缩略图，大多数非方形或大于 512 的图片至少是 3 个 tile，所以实际工作负载的收益取决于图片尺寸分布。

**TP 下的 graph**：Command-A-Vision 是 112B 模型，example 用 TP4。默认 `mm_encoder_tp_mode="weights"` 时 SigLIP 与 projector 的线性层按 TP 切分，graph 内包含 all-reduce；`mm_encoder_tp_mode="data"` 时由 manager 做 DP 分片。作者的数据只在 TP1 上测得。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 2026-12-30 @shen-shanshan 发了 4 条 inline 评论：补 `MODEL_CONFIGS` 端到端用例、`_process_image_input()` 复用 `_encode_image_tokens()`、文档补 Command-A+ 并在 example 注册、删除多余的 `get_max_frames_per_video()`。
- 2026-12-31 作者在 `18bb9e5` 中逐条处理并回复：核对了 `CohereLabs/command-a-plus-05-2026-bf16` 与 Command-A-Vision 的 tile 配置相同（512 / patch 16 / downsample 2 / max_patches 12 / 256 token 每 tile）；新 e2e 用例 budget 取 `[3328]`（12 tile + 1 缩略图）。
- CI：pre-commit、DCO、readthedocs 通过，已打 `verified` 标签；GPU CI 尚未运行。GitHub 显示 `MERGEABLE`。
- PR 描述没有随 `18bb9e5` 更新：Modifications 和 Validation 仍只列首版内容（见 §7）。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 数值 | 低 | 三条路径共用 `_encode_image_tokens()`；零 tile padding 不跨 tile 传播；`_process_image_input()` 新切分写法逐元素等价 |
| 测试覆盖：新 e2e 用例未在 gated 模型上跑过 | 低 | 见「新 e2e 用例尚未实际运行」 |
| 性能：证据为 TP1 随机权重微基准 | 低 | 见「性能数据仍为微基准」 |
| 文档：PR 描述过时 | 低 | 见「PR 描述未同步」 |

---

## 7. Review 意见 (Findings)

对照 vllm main `67984f11fc`（复审；PR head `18bb9e5`，GitHub 显示可无冲突合并）。

**首轮意见处理情况**

| 首轮意见 | 处理 |
|---------|------|
| 补 `command_a_vision` 的 `MODEL_CONFIGS` 端到端用例 | ✅ 已加，写法与 `granite4_vision` 一致（dummy 权重 + `dummy_hf_overrides`，显式 budget，`core_model`） |
| `_process_image_input()` 复用 `_encode_image_tokens()` | ✅ 已改，切分逐元素等价 |
| 文档补 Command-A+，example 注册 `command_a_vision` | ✅ 已改，作者核对了 tile 配置相同 |
| 删除多余的 `get_max_frames_per_video()` | ✅ 已删，单测改为断言 `cg_cfg.max_frames_per_video == 0` |

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（与 main 签名一致） | ✅ |
| capture / replay / eager 共用同一 forward | ✅ 包括普通 eager 的 `_process_image_input()` |
| 固定尺寸 item 用 `min_token_budget` | ✅ |
| 文档支持表 | ✅ Command-A-Vision、Command-A+ |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | ✅ |
| `test_vit_cudagraph.py` | ✅ manager 级单测 + `MODEL_CONFIGS` 端到端用例（后者作者未运行，见下） |
| 单测（`test_encoder_cudagraph.py`） | — 无框架改动，不需要 |
| benchmark | ⚠️ 随机权重 TP1 微基准 |
| 精度 | — 有 manager 级 graph 与 eager 的 `max_diff = 0` 对比；真实 checkpoint 对比按 maintainer 意见不再要求 |

| 意见类型 | 数量 |
|---------|------|
| 🔴 必须修复 | 0 |
| ⚠️ 建议修复 | 0 |
| 📝 建议/备注 | 3 |

**📝【测试】新 e2e 用例尚未实际运行** `[已验证]`
- **问题**：`test_vit_cudagraph.py:426-448` 新增的 `command_a_vision` 用例指向 gated 仓库 `CohereLabs/command-a-vision-07-2025`，作者在描述中说明自己没有访问权限；PR 描述的 Validation 也只列了 `-k test_cohere2_vision_encoder_cudagraph`，没有这条用例的运行结果。复审时本机也无法下载该仓库的 config（401 GatedRepoError），同架构的 `command-a-plus-05-2026-bf16` 是公开的。
- **影响**：`dummy_hf_overrides` 对 Cohere2 文本模型（1 层）、`max_model_len=4096` 与 13 tile × 256 = 3328 token 的组合是否能顺利启动，目前没有人验证过；`core_model` 标记意味着它会进 CI。
- **行动**：建议作者把模型临时换成公开的 Command-A+ 在本地跑一次 `-k "command_a_vision and image"`，把结果补进 Validation；CI 侧 registry 里已有该模型（`test_initialization` 会用到），一般可以访问。

**📝【注释/文档】PR 描述未同步** `[已验证]`
- **问题**：Modifications 仍写"Add `Command-A-Vision` to the Supported Models table"，没有提 Command-A+、example 注册、`MODEL_CONFIGS` 用例和 `_process_image_input()` 的改动；Validation 也没有新用例。
- **影响**：合入后 commit message 取自描述，读者看不到这些改动。
- **行动**：建议作者按 `18bb9e5` 更新 Modifications 和 Validation。

**📝【性能】性能数据仍为微基准** `[已验证]`
- **问题**：1.94× / 1.38× 来自随机权重、TP1、只跑视觉塔 + projector 的自写脚本，脚本未给出；实际部署是 TP4，作者自己的数据显示 4 tile 起收益只有 0.6–3.4%。
- **影响**：读者可能把"最高 1.94×"当成典型收益。
- **行动**：可选：建议作者在描述里写明收益主要在 1–2 tile 的小图上。首轮没有就此发评论，不阻塞合入。

## 8. 结论 (Verdict)

✅ **LGTM** —— 首轮 4 条意见均已正确处理，`_process_image_input()` 的新切分与原写法逐元素等价，三条路径共用同一 encode helper；剩下的只是新 e2e 用例的运行确认和 PR 描述同步，不阻塞合入。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/models/multimodal/generation/test_vit_cudagraph.py:426-448` — 📝 comment

```text
Thanks for adding the e2e case. Since the Command-A-Vision repo is gated for you, could you run it once with the public `CohereLabs/command-a-plus-05-2026-bf16` (same architecture and tile config) and add the result to the Validation section? Please also update the description for the new changes.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for addressing all the comments. The eager path now shares _encode_image_tokens with capture and replay, the new split is equivalent to the old one, Command-A+ is documented, the example is registered, and the MODEL_CONFIGS case follows granite4_vision. Please run the new e2e case once with the public Command-A+ checkpoint and update the description with the new changes. LGTM otherwise.
```
