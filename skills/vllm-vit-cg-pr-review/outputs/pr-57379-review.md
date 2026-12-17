---
pr: 57379
repo: vllm-project/vllm
head_sha: d37502b29b03d554d662dddb6f5cf67c2e71f195
verdict: needs-work
reviewed_at: 2026-12-17T13:18:14Z
skill: vllm-vit-cg-pr-review
main_sha: 8c77b78368
---

# PR #57379: [Model][Perf] Add LLaVA-OneVision encoder CUDA graph support

> **Author**: @trueoneplusone | **State**: OPEN（非 draft，已有 `ready` 标签） | **Date**: 2026-09-17（最近更新 2026-12-14，新 head `d37502b2`）
> **Branch**: `llava-onevision-encoder-cudagraph` → `main` | **Labels**: documentation, ready, multi-modality, nvidia, verified
> **Changes**: +580 -4 lines across 5 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `8c77b78368`）。本轮为增量 review（上一轮：head `ae613d53`，2026-12-10）。

---

## 1. 总结 (Summary)

本 PR 为 `LlavaOnevisionForConditionalGeneration` 实现 `SupportsEncoderCudaGraph`，图片和视频都支持。图里放的是 SigLIP vision tower（含设备侧归一化 `input_norm`）加 multimodal projector；anyres 的 unpad / 下采样 / newline 拼接和视频的 bilinear pooling 留在图外，由 `postprocess_encoder_output` 直接复用 eager 代码。path 声明 `EncoderCudaGraphPathConfig(min_token_budget=729)`，默认配置下只 capture 7 个 graph（1–7 个 tile），每个 batch 精确命中、没有 padding tile。12-14 maintainer 发出的三条 inline 意见，作者已在 `d37502b2` 中全部处理：tile token 数改为 `cached_property`，单测整文件标记 `core_model` 并改用真实 HF config，支持表移到 `Llama_Nemotron_Nano_VL` 之后，example 注册了 `llava-onevision`，同时删掉了冗余的 `supports_encoder_cudagraph`。实现仍然正确，没有数值或别名问题，与 main 无冲突。上一轮另外两条 ⚠️（E-only GPU 回归测试、端到端性能数据）还没有发到 PR 上，也没有处理，是合入前剩下的主要事项。

## 2. 背景与动机 (Background & Motivation)

本 PR 属于 tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成任务。LLaVA-OneVision 的视觉输入以固定 384×384 tile 为单位：图片是 1 个 base tile 加 anyres 网格 tile（`anyres_max_9`，checkpoint 的 pinpoints 为 384–2304 的 1×1 到 6×6 网格），视频的每一帧是一个 tile。每个 tile 经 SigLIP（patch 14 → 27×27 = 729 token）编码，所以 encoder 侧 token 数恒为 729 的整数倍。这正是 main 为 DeepSeek-OCR / Step3-VL 引入 path `min_token_budget`（#65084 / #65227）时针对的场景。

时间线：
- 11-26 @shen-shanshan 第一条 maintainer review（改用 `min_token_budget`、GPU 复验、文档写明默认覆盖范围）；11-29 作者推送 `d84a79a5` 逐项回应。
- 11-30 / 12-01 两次 `/ci run`（Buildkite #106463、#106851，另有作者发起的恢复构建 #107034），失败项均与本 PR 无关（gated 模型 401 等）。
- 12-10 作者推送 `ae613d53`：合入 main（Nemotron-VL ViT CG #72039），形参改为协议的 `values`。上一轮报告针对此 head。
- 12-14 @shen-shanshan 发出 3 条 inline 评论（缓存 tokens-per-tile、单测不进 CI、文档表顺序 + example 注册）；同日作者推送 `d37502b2` 处理，并在描述中新增 "Review follow-up on December 14"：`-m core_model` 选中整个模块 15 passed（之前 15 deselected），encoder metadata 每个模型实例只构造一次。GPU 计时与生成结果仍是 11-29 的数据。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/llava_onevision.py` (+324 -4) | 实现协议全部方法；token 计数（`_get_image_output_tokens` / `_get_video_output_tokens`）、tile 计数（`_get_image_tile_counts`）；`_encoder_tokens_per_tile` 现为 `cached_property`；config 声明 `paths={"default": EncoderCudaGraphPathConfig(min_token_budget=729)}`；capture 按 `token_budget // 729` 个 tile 分配 dummy |
| `tests/models/multimodal/test_llava_onevision_cudagraph.py`（新增 230 行） | 15 个 CPU 单测，整文件 `pytestmark = pytest.mark.core_model`；fixture 改用真实 `LlavaOnevisionConfig` + `SiglipVisionConfig`，不再 monkeypatch 729 |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+19) | `llava_onevision` case：`llava-onevision-qwen2-0.5b-ov-hf`，图片加 4 帧视频，显式 budget `[8192]`，`core_model` |
| `docs/design/cuda_graphs_multimodal.md` (+5) | 支持表新增一行（已按字母序放在 `Llama_Nemotron_Nano_VL` 之后）；"LLaVA-OneVision capture limits" 小节 |
| `examples/generate/multimodal/vision_language_offline.py` (+1) | `MODELS_SUPPORT_VIT_CUDA_GRAPH` 加入 `llava-onevision` |

本轮增量（`ae613d53` → `d37502b2`）：4 个文件 +19 -38，模型文件只把 `_encoder_tokens_per_tile()` 的 5 处调用改成属性访问并删除 `supports_encoder_cudagraph = True`。

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[mm_kwargs: pixel_values+image_sizes 或 pixel_values_videos] --> B[get_encoder_cudagraph_item_specs<br/>input_size = tile 数<br/>path tokens = tile 数 × 729<br/>output_tokens = unpad / pooling 后的 LLM token 数]
    B --> C{manager: item 数 ≤ max_batch_size<br/>且 总 tile token ≤ 最大 path budget?}
    C -- 否 --> E[encoder_eager_forward<br/>同一 SigLIP + projector]
    C -- 是 --> D[select_encoder_cudagraph_items<br/>按 output_tokens 降序<br/>裁掉 batch padding tile]
    D --> F[budget = tile 数 × 729 的 graph<br/>prepare_encoder_cudagraph_replay_buffers<br/>torch.cat 全部 tile]
    F --> G[replay: copy pixel_values → input_norm → SigLIP → projector]
    E --> H[postprocess_encoder_output]
    G --> H
    H --> I{modality}
    I -- image --> J[_merge_image_patch_embeddings<br/>spatial_unpad + 下采样 + newline（eager）]
    I -- video --> K[apply_pooling bilinear 27→14 + image_newline（eager）]
    J --> L[长度校验后 clone 写入 dest]
    K --> L
```

```mermaid
graph LR
    subgraph 启动时（默认配置）
      R[get_encoder_cudagraph_budget_range<br/>729, min max_num_batched_tokens, max_model_len] --> G1[_generate_budgets 729..cap 5120]
      G1 --> P[path min_token_budget=729<br/>_item_multiple_budgets 729, 5120]
      P --> B7[7 个 budget: 729 × 1..7<br/>largest-first capture，共享前缀 buffer]
    end
```

### 3.3 关键实现细节

- **graph 区域**：`encoder_cudagraph_forward` = `_image_pixels_to_features`（`input_norm` + SigLIP，`feature_select_strategy`）+ `multi_modal_projector`，输出 `flatten(0, 1)` 成 `[tiles × 729, hidden]`。图片和视频共用同一组 graph；eager 视频路径本来就是 projector → pooling 的顺序，把 pooling 移到 postprocess 后两者等价。`encoder_eager_forward` 直接复用同一函数。
- **budget**：`get_encoder_cudagraph_budget_range` 返回 `(729, min(max_num_batched_tokens, max_model_len))`。manager 先用 `_generate_budgets` 得到受 `encoder_cudagraph_max_token_budget`（默认 5120）约束的最大值，再按 path 的 `min_token_budget` 走 `_item_multiple_budgets`，得到 `[729, 1458, …, 5103]`。capture 时 `num_tiles = token_budget // 729`，与 replay 的 tile 数完全相同。
- **常量缓存**：`_encoder_tokens_per_tile` 改为 `functools.cached_property`。`nn.Module` 的 `__getattr__` 只在实例 `__dict__` 未命中时触发，`cached_property` 写入 `__dict__` 后后续访问直接命中，返回值是 `int`，不会被 `Module.__setattr__` 当作参数或 buffer 注册；单测用 `object.__new__` 构造的 stub 也能正常工作。
- **token 双口径**：`path_output_tokens["default"] = tile 数 × 729` 用于选 budget；`output_tokens` 是 unpad / pooling 后的 LLM token 数，用于 scatter 和长度校验（不符时 `raise ValueError`）。图片 token 数逻辑复制自 `LlavaOnevisionProcessingInfo._get_num_unpadded_features`；视频为 `frames × 14² + 1`。
- **tile 裁剪与排序**：manager 按 `output_tokens` 降序调用 `select_encoder_cudagraph_items`；模型用 `pixel_items[i][:tile_counts[i]]` 去掉 batch padding tile，`image_sizes[indices]` 同步重排，postprocess 用原始索引写回 `dest`。
- **dtype**：capture dummy 的 dtype 为 `self.input_norm.input_dtype or dtype`（设备侧归一化时为 `uint8`），与 replay 一致，满足共享前缀 buffer 的约束。
- **其他**：`get_max_frames_per_video()` 仍无调用者（config 直接传 `_MAX_FRAMES_PER_VIDEO`）；`self.vllm_config` 仍无人使用。

## 4. 涉及的技术原理 (Technical Principles)

**Budget 式 encoder CUDA graph**：manager 按 token budget 预先 capture 多个 graph，运行时每个 path 每个 batch 只 replay 一次"能装下整个 batch 的最小 budget"；超出最大 budget 或 item 数超过 `max_batch_size` 的 batch 整体走 eager。同一 path 的 budget 按从大到小 capture 并共享前缀 buffer，buffer 显存约为 1× 最大 budget，每个 graph 仍各自占用 graph pool 和启动 capture 时间。

**固定尺寸 item 的 path 预算**：`EncoderCudaGraphPathConfig(min_token_budget=N)` 声明"该 path 的 item 都是 N token 的整数倍"，manager 改用 `_item_multiple_budgets(N, max_budget)`：1–16 个 item 逐个计数，之后按 1/8 倍频程，16 个以内的 batch 都能精确放下。LLaVA-OneVision 每个 tile 恰好 729 token，用这个机制后不需要 capture axis，模型也不必知道 manager 的 budget 生成规则。12-10 合入 main 的 Nemotron-VL（#72039）也是固定 tile 模型，但它没有声明 `min_token_budget`，走的是通用网格。

**LLaVA-OneVision anyres**：图片先按 `image_grid_pinpoints` 选出最佳网格，切成 base tile 加网格 tile 分别编码，再 unpad 回原始宽高比；超过 9 个 tile 面积时 bilinear 下采样，每行末尾追加 `image_newline`。所以任意图片至少 2 个 tile（base + 1×1 网格）。按 checkpoint 的 1×1–6×6 pinpoints 计算：640×480 / 512×512 是 5 个 tile，1024×768 是 7 个，1280×720 是 9 个，1920×1080 是 16 个。视频每帧单独编码，再做 2× bilinear pooling（27→14），末尾加一个 newline。这些步骤的输出形状依赖原图尺寸，PR 把它们留在图外是合理选择。

**Graph 何时更快**：replay 只省 host 侧 kernel launch 时间。SigLIP-400M 每个 tile 的 GPU 计算量不小，tile 一多就转为 GPU-bound，graph 收益迅速收敛。作者的数据也是这个形状：1 tile 2.26×，2 tile 1.24×，4–7 tile 只有 1.04–1.07×。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 11-26 @shen-shanshan 的第一条 review（`min_token_budget`、GPU 复验、文档写明默认覆盖范围），作者 11-29 已逐项回应。
- 12-14 @shen-shanshan 发出 3 条 inline 评论：
  - `llava_onevision.py` 的 tokens-per-tile 每次重建 encoder info，建议在 `__init__` 缓存或用 `cached_property`；
  - 单测文件没有 `core_model` 标记，被 "Multimodal Models (Standard) 4" 的 `-m core_model` 全部过滤；
  - 支持表按字母序调整，example 注册 `llava-onevision`。

  作者当天在 `d37502b2` 中全部处理，但还没有在线程里回复。上一轮报告中关于 E-only GPU 测试和端到端性能数据的两条意见没有发出。
- claude[bot] 因 fork PR 未运行；CodeRabbit 跳过；DCO / docs 为绿。
- PR 描述有 AI 辅助声明（ChatGPT / Codex），每轮都附了可复现命令和数据来源，AI 代码风险不高。

**上一轮意见处理情况**（上一轮：head `ae613d53`，main `9822878689`）

| 上一轮意见 | 本轮状态 | 说明 |
|---|---|---|
| ⚠️ GPU 断言和新单测不进 CI | 部分解决 | 单测整文件 `core_model`，现在会在 Standard 4 中运行（已核对 yaml：根目录 `-m core_model` 命令没有 ignore 本文件）；E-only GPU 用例仍未加，e2e case 仍只测显式 `[8192]` 且只检查输出非空 |
| ⚠️ 端到端收益未被证明 | 未解决（未发出） | 计时仍是 11-29 的 `_run_budget_graph` 直调数据 |
| ⚠️ 热路径常量未缓存 | 已解决 | `cached_property`，作者实测每个模型实例只构造一次 encoder info |
| 📝 文档表顺序 / example 未注册 | 已解决 | 已移到 `Llama_Nemotron_Nano_VL` 之后；`MODELS_SUPPORT_VIT_CUDA_GRAPH` 已加 `llava-onevision` |
| 📝 e2e 精度只覆盖 2-tile 图片 | 未解决（未发出） | 没有新的精度数据 |
| 📝 token 计数复制 processing info 逻辑 | 未解决（未发出） | 仍在 |
| 📝 冗余成员 | 部分解决 | `supports_encoder_cudagraph` 已删；`self.vllm_config` 与未被调用的 `get_max_frames_per_video()` 仍在 |

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 数值正确性 | Low | graph 与 eager 共用 tower + projector，postprocess 复用 eager merge / pooling；本轮模型逻辑只改了常量访问方式 |
| 输出别名 | Low | `clone=True` 时对 merged 结果 `clone()` |
| 性能收益窄且证据不完整 | Medium | 见「实测收益集中在 1–2 tile，端到端收益未被证明」 |
| GPU 回归覆盖 | Medium | 见「graph 命中与 eager 等价仍没有 CI 断言」 |
| 当前 head 无 Buildkite 构建 | Low | 12-14 head 只有轻量检查；需要一次 `/ci run` 确认（特别是新进入 Standard 4 的 15 个单测） |
| 兼容性：TP / DP / LoRA / backend | Low | 无自有 DP 分片路径；SigLIP 按 tile 做 batched attention，不依赖 `cu_seqlens` |
| 维护性 | Low | 见「token 计数复制了 processing info 的逻辑」「残留的无用成员」 |

---

## 7. Review 意见 (Findings)

对照 vllm main `8c77b78368`。PR 的 merge-base 仍是 `a2531b7e`，落后 main 582 个提交，但其中只有两个碰到相关文件：#73407 改了 `test_vit_cudagraph.py` 中 Nemotron-VL 用例的图片尺寸，#52962 在 `interfaces.py` 加了两行 Mamba 相关字段，都与本 PR 不冲突（三方 merge-tree 无冲突）。main 上 `EncoderCudaGraphPathConfig.min_token_budget` 与 `EncoderCudaGraphManager._item_multiple_budgets` 仍在，PR 使用的接口没有漂移。本轮读了增量 diff 和修改后的单测 fixture（真实 `LlavaOnevisionConfig` 的 `text_config` 默认 hidden 4096、无 `spatial_pool_stride` 属性，模型代码对后者用 `getattr(..., 2)`，单测断言不依赖前者），没有发现新的正确性问题。

**CI 状态**：当前 head `d37502b2` 还没有 Buildkite 构建，只有 DCO / docs 等轻量检查为绿。上一轮核对过的 #106851 / #107034 中，本模型的 `test_vit_cudagraph_image/video[llava_onevision]` 在 H200 和 MI355 上都通过，失败项与本 PR 无关。

**集成清单**

| 项 | 状态 | 说明 |
|---|---|---|
| 协议实现（与 main 签名一致） | ✅ | path `min_token_budget`，无 capture axis；tokens-per-tile 已缓存 |
| eager / graph 共用实现 | ✅ | 同一 tower + projector，postprocess 复用 eager merge |
| 文档支持表 | ✅ | 位置已按字母序 |
| example 注册 | ✅ | `llava-onevision` 已加入 `MODELS_SUPPORT_VIT_CUDA_GRAPH` |
| `test_vit_cudagraph.py` | ⚠️ | 0.5B case 在 CI 中通过，但只测显式 `[8192]`，且只检查输出非空 |
| 单测 | ✅ | 15 个 CPU 单测已标 `core_model`，会进入 Standard 4 |
| benchmark | ⚠️ | 只有 kernel 级计时，没有端到端数据 |
| 精度 | ⚠️ | encoder parity 误差 0、6/6 token 一致；e2e 只覆盖 2-tile 图片 |

| 意见类型 | 数量 |
|---------|------|
| 【测试】 | 2 |
| 【性能】 | 1 |
| 【可维护性】 | 2 |

### ⚠️ 建议修复

**⚠️【测试】graph 命中与 eager 等价仍没有 CI 断言；main 已有固定 tile 模型的现成模板** `[已验证]`
- **问题**：
  - 单测进 CI 的问题已解决，但这 15 个用例都是 CPU stub，不 capture / replay 任何 graph。commit 标题 "exercise encoder graphs in core tests" 有些夸大。
  - `test_vit_cudagraph.py:351-369` 的 e2e case 固定 `encoder_cudagraph_token_budgets=[8192]`，不走默认的 `min_token_budget` 预算；通用的 image / video 测试只断言输出非空，graph 没被命中时也会通过。
  - 作者脚本里的 `encoder_checks`（默认 budget `729 × 1..7`、1/2/4/7 帧命中、8 帧回退、`manager.execute` 与 `embed_multimodal` 做 `assert_close`）仍只在 PR 描述里。
  - main 上同文件的 `test_nemotron_vl_eonly_cudagraph_outputs`（固定 tile 模型、`core_model`、E-only、单 tile / 混合 tile / 超 budget 三类 batch、retained-output 检查）几乎可以直接照搬。
- **影响**：以后 manager 的 path 预算规则、SigLIP 或 anyres merge 改动导致 LLaVA-OneVision 静默走 eager 或输出偏差，CI 发现不了。
- **行动**：建议作者参照 `test_nemotron_vl_eonly_cudagraph_outputs` 加一个 `core_model` 的 E-only 用例，至少覆盖：
  - 不传显式 budget，断言 `path_token_budgets == {"default": [729 * n for n in range(1, 8)]}`；
  - 单帧视频和一个 5–7 tile 的多 tile 图片 batch 命中 graph；
  - 一个超过 7 tile 的 batch 回退 eager；
  - 每个 batch 与 `embed_multimodal` 做 `assert_close`。

**⚠️【性能】实测收益集中在 1–2 tile，且计时绕过了 manager 的 host 开销；端到端收益未被证明** `[已验证]`
- **问题**：PR 描述里的计时仍是 11-29 的数据，脚本直接调用 `manager._run_budget_graph(kwargs, budget)` 与 `model.encoder_eager_forward(kwargs)`，graph 一侧不包含 `_execute_local` 中的第一次 item-spec 计算、`select_encoder_cudagraph_items` 和 `postprocess_encoder_output`。加速集中在小输入：1 tile 2.26×、2 tile 1.24×、4 tile 1.07×、7 tile 1.04×。任意图片至少 2 个 tile，所以 2.26× 只对单帧视频成立；640×480 是 5 个 tile（约 1.07×），1280×720 是 9 个 tile，默认上限下直接走 eager。标题带 `[Perf]`，但没有端到端（TTFT / `mm-processor`）数据。本轮缓存了 tokens-per-tile，host 开销有所下降，但仍没有数据说明 4–7 tile 时净收益为正。
- **影响**：用户开启后可能在常见分辨率上看不到收益。
- **行动**：建议作者用默认配置跑 `vllm bench mm-processor --dataset-name random-mm`，对比 graph 开 / 关，至少覆盖 `(384, 384, 1)`、`(640, 480, 1)`、`(1280, 720, 1)` 和一个短视频 bucket，报告 encoder 延迟与 TTFT。如果中等尺寸图片没有收益，在文档中写明"主要受益于小图和短视频"。

### 📝 建议 / 备注

**📝【测试】端到端精度对比只覆盖了 2-tile 图片** `[已验证]`
- **问题**：6 道题的两张图都被缩放到长边 384（384×259 / 384×256），都是 1×1 网格，即 2 个 tile，不走多 tile 拼接和 `anyres_max_9` 下采样分支。graph 区域按 tile 独立计算，merge 是共享的 eager 代码，风险低，但多 tile 图片路径没有端到端证据。
- **影响**：多 tile 图片 batch（排序、tile 裁剪、`image_sizes` 重排）只有 CPU 单测覆盖。
- **行动**：建议作者在上面的 E-only 用例里加入一个 5–7 tile 的图片 batch（如 640×480 加 1024×768），或贴一次 `vision_language_offline.py -m llava-onevision --modality image` 加与不加 `--enable-vit-cuda-graph` 的输出对比。

**📝【可维护性】token 计数复制了 processing info 的逻辑；残留的无用成员** `[已验证]`
- **问题**：
  - `_get_image_output_tokens`（`llava_onevision.py:588-616`）逐行复制了 `LlavaOnevisionProcessingInfo._get_num_unpadded_features`，`_get_video_output_tokens`（:618-623）复制了 `_get_num_frame_tokens`。postprocess 会在长度不符时 `raise ValueError`，两份逻辑不一致就会在运行时报错。
  - `get_max_frames_per_video()`（:762）没有调用者，config（:685）直接传 `_MAX_FRAMES_PER_VIDEO`；main 上 GLM-4.1V / MiniCPM-V 是在 config 中调用 `self.get_max_frames_per_video()`。`self.vllm_config`（:908）没有人使用。
- **影响**：processor 侧修正 token 计数时要同步改两处；无用成员增加阅读负担。
- **行动**：建议作者把 unpad 计数抽成模块级 helper，由 processing info 和模型共用；删除 `self.vllm_config`，config 改为 `max_frames_per_video=self.get_max_frames_per_video()`。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**：12-14 的三条意见都已处理，实现正确，单测现在会进 CI，文档和 example 也补齐了。合入前还剩两件事：
- 参照 Nemotron-VL 的 E-only 模板加一个 GPU 用例，断言默认 budget、graph 命中 / 回退以及与 eager 的等价；
- 补端到端性能数据，证明在常见分辨率上开启有收益（或在文档中写明适用范围）。

这两条还没发到 PR 上，建议直接贴出 §9 的 C1、C2，并请作者在当前 head 上 `/ci run`。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/models/multimodal/generation/test_vit_cudagraph.py:351-369` — ⚠️ comment

```text
Thanks for the quick follow-up, the unit tests now run under core_model. They still use CPU stubs, though, so no graph is captured or replayed in CI. This e2e config only uses an explicit [8192] budget, and the shared image/video tests only check that the output is non-empty, so they still pass when no graph is hit. Could you add a core_model E-only test like `test_nemotron_vl_eonly_cudagraph_outputs` in this file, based on your `encoder_checks` script? It should use the default budgets (assert `path_token_budgets == {"default": [729 * n for n in range(1, 8)]}`), cover a single-frame video and a 5-7 tile image batch that hit a graph, plus a >7 tile batch that falls back to eager, and `assert_close` each batch against `embed_multimodal`.
```

**C2** `vllm/model_executor/models/llava_onevision.py:675-691` — ⚠️ comment

```text
About the [Perf] claim: the timing script calls `manager._run_budget_graph()` directly, so it skips part of the host work in the real `manager.execute()` path (the first item-spec pass, `select_encoder_cudagraph_items` and `postprocess_encoder_output`). Also, every image has at least 2 tiles, so the 2.26x row only applies to single-frame videos, and 4-7 tiles give just 1.04-1.07x. Could you share `vllm bench mm-processor --dataset-name random-mm` results with the default config, graphs on and off, e.g. for 384x384, 640x480, 1280x720 and a short video? If mid-size images show no gain, please say in the doc that this mainly helps small images and short videos.
```

**C3** `vllm/model_executor/models/llava_onevision.py:908` — 📝 nit

```text
nit: `self.vllm_config` is not used anywhere. Also, `get_max_frames_per_video()` has no caller because the config passes `_MAX_FRAMES_PER_VIDEO` directly; GLM-4.1V and MiniCPM-V call `self.get_max_frames_per_video()` in their config, can we do the same here?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for addressing the last round so quickly. The cached tile token count, the core_model unit tests, the doc order and the example entry all look good, and the min_token_budget design keeps graph and eager on the same tower, projector and merge code. Before merge, please add an E-only core_model GPU test like the Nemotron-VL one (default budgets, graph hits and fallback, a multi-tile image, assert_close against eager), and share end-to-end mm-processor numbers with graphs on and off. A fresh /ci run on the current head would also help.
```
