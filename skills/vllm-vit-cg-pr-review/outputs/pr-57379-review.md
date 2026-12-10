---
pr: 57379
repo: vllm-project/vllm
head_sha: ae613d5343e3527f585650b5f6ba155dd2937d74
verdict: needs-work
reviewed_at: 2026-12-10T06:33:56Z
skill: vllm-vit-cg-pr-review
main_sha: 9822878689
---

# PR #57379: [Model][Perf] Add LLaVA-OneVision encoder CUDA graph support

> **Author**: @trueoneplusone | **State**: OPEN（非 draft，已有 `ready` 标签，maintainer 已两次 `/ci run`） | **Date**: 2026-09-17（最近更新 2026-12-10，新 head `ae613d53` 为 merge main 的提交）
> **Branch**: `llava-onevision-encoder-cudagraph` → `main` | **Labels**: documentation, ready, multi-modality, nvidia, verified
> **Changes**: +599 -4 lines across 4 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `9822878689`）。

---

## 1. 总结 (Summary)

本 PR 为 `LlavaOnevisionForConditionalGeneration` 实现 `SupportsEncoderCudaGraph`，图片和视频都支持。图里放的是 SigLIP vision tower（含设备侧归一化 `input_norm`）加 multimodal projector；anyres 的 unpad / 下采样 / newline 拼接和视频的 bilinear pooling 留在图外，由 `postprocess_encoder_output` 直接复用 eager 的代码完成。path 声明 `EncoderCudaGraphPathConfig(min_token_budget=729)`，默认配置下 manager 只 capture 7 个 graph（729…5103，对应 1–7 个 tile），每个 batch 精确命中、没有 padding tile。上一轮 review 之后作者只做了三件事：把 `encoder_cudagraph_forward` 的形参从 `inputs` 改名为协议里的 `values`，修了一个类型检查告警，并两次合入 main（现在只落后 main 4 个提交）。模型逻辑没有变化，实现仍然正确，没有发现数值或别名问题；在 CI 里，本模型的 `test_vit_cudagraph` 用例已在 MI355 上通过。上一轮提出的几条意见都还没有处理：没有端到端性能数据，GPU 断言和新单测不进 CI，热路径常量没有缓存，文档表顺序不对，example 没有注册。从 PR 页面看，这些意见还没有发到 PR 上。

## 2. 背景与动机 (Background & Motivation)

本 PR 属于 tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成任务。LLaVA-OneVision 的视觉输入以固定 384×384 tile 为单位：图片是 1 个 base tile 加 anyres 网格 tile（`anyres_max_9`，checkpoint 的 pinpoints 为 384–2304 的 1×1 到 6×6 网格），视频的每一帧是一个 tile。每个 tile 经 SigLIP（patch 14 → 27×27 = 729 token）编码，所以 encoder 侧 token 数恒为 729 的整数倍。这正是 main 为 DeepSeek-OCR / Step3-VL 引入 path `min_token_budget`（#65084 / #65227）时针对的场景。

时间线：
- 11-26 @shen-shanshan 提交第一条 maintainer review，要求改用 `min_token_budget`、在 GPU 上复验、在文档里写明默认上限下视频和大图基本走 eager。
- 11-29 作者推送 `d84a79a5` 逐项回应（7 个 graph、encoder parity 误差 0、6/6 token 一致、文档新增 "LLaVA-OneVision capture limits" 小节）。上一轮报告就是针对这个 head。
- 11-30 / 12-01 @shen-shanshan 两次 `/ci run`（Buildkite #106463、#106851）；11-30 mergify 报 pre-commit 失败，作者用 `4bfcf1a7` 给测试 fixture 的 `object.__new__` 加了 `# type: ignore[type-abstract]`。
- 12-02 作者发起 L4 恢复构建 #107034。
- 12-10 作者推送 `ae613d53`：合入 main `a2531b7e`（即 Nemotron-VL ViT CG #72039），解决 `MODEL_CONFIGS` 的冲突，两个 config 都保留；同时把形参改成 `values`。PR 描述新增 "Validation on December 10"（只在合并后的源码上跑了 15 个 CPU 单测和 ty），GPU 计时和 parity 数据仍是 11-29 的。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/llava_onevision.py` (+324 -4) | 实现协议全部方法；新增 token 计数（`_get_image_output_tokens` / `_get_video_output_tokens`）、tile 计数（`_get_image_tile_counts`）、`_encoder_tokens_per_tile`；config 声明 `paths={"default": EncoderCudaGraphPathConfig(min_token_budget=729)}`；capture 时直接按 `token_budget // 729` 个 tile 分配 dummy；`__init__` 中保存 `self.vllm_config` |
| `tests/models/multimodal/test_llava_onevision_cudagraph.py`（新增 251 行） | 15 个 CPU 单测（`object.__new__` + `SimpleNamespace` 构造假模型）：item spec、capture/replay dtype、postprocess 与 eager merge 等价、token 计数、fixed-tile budget 与 capture 形状一致 |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+19) | 新增 `llava_onevision` case：`llava-onevision-qwen2-0.5b-ov-hf`，图片加 4 帧视频，显式 budget `[8192]`，`core_model` |
| `docs/design/cuda_graphs_multimodal.md` (+5) | 支持表新增一行（Image ✅︎ / Video ✅︎ / Multi-Path ❌︎）；新增 "LLaVA-OneVision capture limits" 小节 |

与上一轮 head `d84a79a5` 的净 diff 对比（各自对其 merge-base），PR 自身代码只变了三处：`encoder_cudagraph_forward(self, values, path)` 形参改名（manager 是位置传参，所以这只是和协议签名对齐）、单测 fixture 加 `type: ignore`、单测改用 `values=` 关键字调用。其余都是 main 合入带来的行号平移（模型文件 +93 行）。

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
- **budget**：`get_encoder_cudagraph_budget_range` 返回 `(729, min(max_num_batched_tokens, max_model_len))`。manager 先用 `_generate_budgets` 得到受 `encoder_cudagraph_max_token_budget`（默认 5120）约束的最大值，再按 path 的 `min_token_budget` 走 `_item_multiple_budgets`，得到 `[729, 1458, …, 5103]`。capture 时 `num_tiles = token_budget // 729`，与 replay 的 tile 数完全相同。超过 16 个 tile 才会出现按 1/8 倍频程补零 tile 的情况；SigLIP 按 tile 独立做 attention，补零 tile 不会混进有效输出，postprocess 也只取前 `total_tiles × 729` 行。
- **token 双口径**：`path_output_tokens["default"] = tile 数 × 729` 用于选 budget；`output_tokens` 是 unpad / pooling 后的 LLM token 数，用于 scatter 和长度校验（不符时 `raise ValueError`）。图片 token 数由 `_get_image_output_tokens` 计算，逻辑复制自 `LlavaOnevisionProcessingInfo._get_num_unpadded_features`；视频为 `frames × 14² + 1`。main 的 #68583 已改为按 `pixel_values_videos.shape[0]` 决定视频占位符数量，与本 PR 的视频计数口径一致。
- **tile 裁剪与排序**：manager 按 `output_tokens` 降序调用 `select_encoder_cudagraph_items`；模型用 `pixel_items[i][:tile_counts[i]]` 去掉 batch padding tile，`image_sizes[indices]` 同步重排。postprocess 用 selected 后的 `batch_mm_kwargs` 计算 tile 偏移，用原始索引写入 `dest`，两者顺序一致。本 PR 没有开启 main 的 `eager_fallback_fast_path`（默认 False），所以全量 eager 回退时也会先经过 select，postprocess 看到的总是裁剪后的 tile。
- **dtype**：capture dummy 的 dtype 为 `self.input_norm.input_dtype or dtype`（设备侧归一化时为 `uint8`），与 replay 的 `pixel_values` 一致，满足共享前缀 buffer 的 dtype 约束。
- **其他**：重复声明 `supports_encoder_cudagraph = True`；实现了 `get_max_frames_per_video()`，但 config 直接传 `_MAX_FRAMES_PER_VIDEO`；`self.vllm_config` 没有人使用。

## 4. 涉及的技术原理 (Technical Principles)

**Budget 式 encoder CUDA graph**：manager 按 token budget 预先 capture 多个 graph，运行时每个 path 每个 batch 只 replay 一次"能装下整个 batch 的最小 budget"；超出最大 budget 或 item 数超过 `max_batch_size` 的 batch 整体走 eager。同一 path 的 budget 按从大到小 capture 并共享前缀 buffer，buffer 显存约为 1× 最大 budget，每个 graph 仍各自占用 graph pool 和启动 capture 时间。

**固定尺寸 item 的 path 预算**：`EncoderCudaGraphPathConfig(min_token_budget=N)` 声明"该 path 的 item 都是 N token 的整数倍"，manager 改用 `_item_multiple_budgets(N, max_budget)`：1–16 个 item 逐个计数，之后按 1/8 倍频程，16 个以内的 batch 都能精确放下。LLaVA-OneVision 每个 tile 恰好 729 token，用这个机制后不需要 capture axis，模型也不必知道 manager 的 budget 生成规则。今天合入 main 的 Nemotron-VL（#72039）也是固定 tile 模型，但它没有声明 `min_token_budget`，走的是通用网格。

**LLaVA-OneVision anyres**：图片先按 `image_grid_pinpoints` 选出最佳网格，切成 base tile 加网格 tile 分别编码，再 unpad 回原始宽高比；超过 9 个 tile 面积时 bilinear 下采样，每行末尾追加 `image_newline`。所以任意图片至少 2 个 tile（base + 1×1 网格）。按 checkpoint 的 1×1–6×6 pinpoints 计算：640×480 / 512×512 是 5 个 tile，1024×768 是 7 个，1280×720 是 9 个，1920×1080 是 16 个。视频每帧单独编码，再做 2× bilinear pooling（27→14），末尾加一个 newline。这些步骤的输出形状依赖原图尺寸，PR 把它们留在图外是合理选择。

**Graph 何时更快**：replay 只省 host 侧 kernel launch 时间。SigLIP-400M 每个 tile 的 GPU 计算量不小，tile 一多就转为 GPU-bound，graph 收益迅速收敛。作者的数据也是这个形状：1 tile 2.26×，2 tile 1.24×，4–7 tile 只有 1.04–1.07×。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 唯一一条 maintainer review 仍是 11-26 @shen-shanshan 的 COMMENTED（`min_token_budget`、GPU 复验、文档写明默认覆盖范围），作者 11-29 已逐项回应。之后 @shen-shanshan 只发了两次 `/ci run`，PR 也有了 `ready` 标签，说明 maintainer 在推动合入。PR 上没有 11-26 之后的 review 或 inline 评论，所以上一轮报告列出的问题看来都还没发给作者。
- 作者在描述里如实说明了 CI 的两项失败。下文 §7 核对了日志，两项都与本 PR 无关。
- claude[bot] 因 fork PR 未运行；CodeRabbit 跳过；DCO / docs / Devin Review 为绿。
- PR 描述有 AI 辅助声明（ChatGPT / Codex 参与实现、测试、benchmark 自动化与描述撰写）。描述解释了设计取舍，也给出了可复现脚本，AI 代码风险不高。

**上一轮意见处理情况**（上一轮：head `d84a79a5`，main `8aceb970`）

| 上一轮意见 | 本轮状态 | 说明 |
|---|---|---|
| ⚠️ 端到端收益未被证明（计时绕过 manager） | 未解决 | 描述里的计时仍是 11-29 的 `_run_budget_graph` 直调数据，没有 mm-processor / TTFT 数据 |
| ⚠️ GPU 断言和新单测不进 CI | 未解决 | 单测文件仍无 `core_model` 标记；`encoder_checks` 仍只在描述里。main 现在有可直接照搬的固定 tile 模板（见 §7） |
| ⚠️ 热路径常量未缓存 | 未解决 | `_encoder_tokens_per_tile()` 仍每次重建 encoder info |
| 📝 文档表顺序 / example 未注册 | 未解决 | 插入位置不变；`MODELS_SUPPORT_VIT_CUDA_GRAPH` 仍无 `llava-onevision` |
| 📝 e2e 精度只覆盖 2-tile 图片 | 未解决 | 没有新的精度数据 |
| 📝 token 计数复制 processing info 逻辑；rebase | 部分解决 | 已合入 main（落后 4 个提交），复制逻辑仍在 |
| 📝 冗余成员 | 未解决 | `supports_encoder_cudagraph`、`self.vllm_config` 仍在；`get_max_frames_per_video()` 仍无调用者 |
| （新）pre-commit 类型检查失败 | 已解决 | `4bfcf1a7` 加 `type: ignore[type-abstract]`，与同目录 NanoNemotron fixture 一致 |
| （新）形参名与协议不一致 | 已解决 | `encoder_cudagraph_forward` 改为 `values`，与 main 协议签名一致 |

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 数值正确性 | Low | graph 与 eager 共用 `_image_pixels_to_features` 与 projector，postprocess 复用 eager merge / pooling；作者实测最大误差 0、token 6/6 一致；本轮模型逻辑未变 |
| 输出别名 | Low | `clone=True` 时对 merged 结果 `clone()`，merge 本身也产生新张量 |
| 性能收益窄且证据不完整 | Medium | 见「实测收益集中在 1–2 tile，端到端收益未被证明」 |
| 热路径重复计算 | Medium | 见「每个 batch 多次重建常量」 |
| 测试覆盖 | Medium | 见「GPU 断言和新单测仍不进 CI」 |
| 兼容性：attention backend | Low | SigLIP 按 tile 做 batched attention，不依赖 `cu_seqlens`；作者只测了 TORCH_SDPA，CI 在 H200 / MI355 上用的是默认 backend |
| 兼容性：TP / DP / LoRA | Low | 没有自己的 `run_dp_sharded_*` 路径；tower LoRA 已由 main 的 #72066 统一拦截 |
| 维护性 | Low | 见「token 计数复制了 processing info 的逻辑」「冗余成员」 |

---

## 7. Review 意见 (Findings)

对照 vllm main `9822878689`。PR 的 merge-base 是 `a2531b7e`，落后 main 4 个提交，这 4 个提交都没有改 encoder CG 框架、本模型文件或相关测试。我读了 PR head 中 capture / replay / eager / postprocess 的实现，以及 main 上 `EncoderCudaGraphManager` 的 `__init__`（budget 与 path 预算）、`_capture_budget_graph`、`_run_budget_graph`、`_execute_local`（含 `eager_fallback_fast_path` 分支），没有发现数值、越界或别名问题。

**CI 状态**：当前 head `ae613d53` 还没有 Buildkite 构建，只有 DCO / docs / Devin Review 等轻量检查为绿。上一个 head `76dc4a81`（= `d84a79a5` + 类型修复 + 合入 main）的构建 #106851 / #107034 中，87 个 step 有 85 个通过，包括 H200 和 MI355 的 "Multimodal Models (Standard) 4"。MI355 日志里能看到 `test_vit_cudagraph_image[llava_onevision]` / `test_vit_cudagraph_video[llava_onevision]` 都运行并通过。失败的两个 step 与本 PR 无关：
- "(L4) Distributed Models"：日志显示拉取 gated 的 `meta-llama/Llama-3.2-1B-Instruct` 时报 `GatedRepoError` 401。
- "Check every test ran"：分片中断后缺少执行记录，日志只列出 `distributed(num_gpus=2)` 的命令。

新 head 只是合入 main 并给 `MODEL_CONFIGS` 解冲突，CI 结论预计不变，但合入前仍需要在当前 head 上跑一次 `/ci run`。

**集成清单**

| 项 | 状态 | 说明 |
|---|---|---|
| 协议实现（与 main 签名一致） | ✅ | 形参已改为 `values`；path `min_token_budget`，无 capture axis；仍有少量冗余成员 |
| eager / graph 共用实现 | ✅ | 同一 tower + projector，postprocess 复用 eager merge |
| 文档支持表 | ⚠️ | 已加行和限制说明，但位置不对 |
| example 注册 | ❌ | `MODELS_SUPPORT_VIT_CUDA_GRAPH` 未加入 `llava-onevision` |
| `test_vit_cudagraph.py` | ⚠️ | 0.5B case 已在 CI 中通过，但只测显式 `[8192]`，且只检查输出非空 |
| 单测 | ⚠️ | 15 个 CPU 单测，CI 中会被整体过滤 |
| benchmark | ⚠️ | 有可复现脚本，但只计 encoder kernel 时间，没有端到端数据 |
| 精度 | ⚠️ | encoder parity 误差 0、6/6 token 一致；e2e 只覆盖 2-tile 图片 |

| 意见类型 | 数量 |
|---------|------|
| 【性能】 | 2 |
| 【测试】 | 2 |
| 【注释/文档】 | 1 |
| 【可维护性】 | 2 |

### ⚠️ 建议修复

**⚠️【测试】GPU 断言和新单测仍不进 CI；main 已有固定 tile 模型的现成模板（上一轮意见，未处理）** `[已验证]`
- **问题**：
  - `tests/models/multimodal/test_llava_onevision_cudagraph.py` 仍没有任何 `core_model` 标记。覆盖 `tests/models/multimodal` 根目录的 CI step（`.buildkite/test_areas/models_multimodal.yaml` 的 "Multimodal Models (Standard) 4"）只运行 `-m core_model`。main 的 #71081 为没有被任何 job 选中的根目录测试补了一个 `-m 'not core_model'` 命令，但它只显式列出 `test_cohere_asr.py` / `test_conformer_encoder.py` / `test_nano_nemotron_vl.py`，不包括本文件。
  - pre-commit 的 `check_test_tethering.py` 会放过这个文件：它把"被 marker 表达式缩小的文件"也算作已运行（该脚本第 267 行附近的说明），但实际 15 个用例一个都不会执行。
  - `test_vit_cudagraph.py:351-369` 的 e2e case 固定 `encoder_cudagraph_token_budgets=[8192]`，通用的 image / video 测试只断言输出非空，graph 没被命中时也会通过。
  - 作者脚本里的 `encoder_checks`（默认 budget 为 `729 × 1..7`、1/2/4/7 帧命中、8 帧回退、`manager.execute` 与 `embed_multimodal` 做 `assert_close`）仍只在 PR 描述里。
  - 今天合入 main 的 Nemotron-VL（#72039）同样是固定 tile 模型，它在同一文件里加了 `test_nemotron_vl_eonly_cudagraph_outputs`（`core_model`、E-only、单 tile / 混合 tile / 超 budget 三类 batch、retained-output 快照检查）。这个模板几乎可以直接照搬。
- **影响**：PR 描述中的 "15 passed" 和 GPU 断言都不会出现在 upstream CI。以后 manager 的 path 预算规则、SigLIP 或 anyres merge 一旦改动，导致 LLaVA-OneVision 静默走 eager 或输出偏差，CI 都发现不了。
- **行动**：建议作者参照 `test_nemotron_vl_eonly_cudagraph_outputs` 加一个 `core_model` 的 E-only 用例，至少覆盖：
  - 不传显式 budget，断言 `path_token_budgets == {"default": [729 * n for n in range(1, 8)]}`；
  - 单帧视频和一个 5–7 tile 的多 tile 图片 batch 命中 graph；
  - 一个超过 7 tile 的 batch 回退 eager；
  - 每个 batch 与 `embed_multimodal` 做 `assert_close`。

  单测文件给有价值的用例（postprocess 与 eager merge 等价、token 计数）加 `pytest.mark.core_model`，或者把它加入 #71081 的显式列表。

**⚠️【性能】实测收益集中在 1–2 tile，且计时绕过了 manager 的 host 开销；端到端收益未被证明（上一轮意见，未处理）** `[已验证]`
- **问题**：PR 描述里的计时数据仍是 11-29 的。脚本直接调用 `manager._run_budget_graph(kwargs, budget)` 与 `model.encoder_eager_forward(kwargs)`，graph 一侧不包含 `_execute_local` 中的第一次 item-spec 计算、`select_encoder_cudagraph_items` 和 `postprocess_encoder_output`，与真实请求走的 `manager.execute` 路径不同。加速只集中在小输入：1 tile 2.26×、2 tile 1.24×、4 tile 1.07×、7 tile 1.04×。任意图片至少有 2 个 tile，所以 2.26× 只对单帧视频成立。按 checkpoint 的 pinpoints 计算，640×480 是 5 个 tile（kernel 级约 1.07×），1280×720 是 9 个 tile，在默认上限下直接走 eager。标题带 `[Perf]`，但没有端到端（TTFT / `mm-processor`）数据。
- **影响**：graph 路径每个 batch 多出几次 Python 侧 token / tile 计数（见下一条），4–7 tile 时 4–7% 的 kernel 收益可能被抵消，用户开启后在常见分辨率上看不到收益。
- **行动**：建议作者用默认配置跑 `vllm bench mm-processor --dataset-name random-mm`，对比 graph 开 / 关，至少覆盖 `(384, 384, 1)`（2 tile）、`(640, 480, 1)`（5 tile）、`(1280, 720, 1)`（9 tile，预期走 eager）和一个短视频 bucket，报告 encoder 延迟与 TTFT。如果中等尺寸图片没有收益，在文档中写明"主要受益于小图和短视频"。

**⚠️【性能】每个 batch 多次重建常量（上一轮意见，未处理）** `[已验证]`
- **问题**：`_encoder_tokens_per_tile()`（`llava_onevision.py:628-638`）每次都调用 `get_vision_encoder_info(self.config)` 构造 encoder info，再重新算 tile token 数。它在三处被调用：`get_encoder_cudagraph_item_specs`（:707）、`prepare_encoder_cudagraph_capture_inputs`（:791）和 `postprocess_encoder_output`（:856）。main 的 manager 每个 batch 调用两次 `get_encoder_cudagraph_item_specs`（`_execute_local` 和 `_run_budget_graph` 各一次），每次都会重算 tokens-per-tile，并对每张图做 `image_size.tolist()` 和 `get_anyres_image_grid_shape`；`select_encoder_cudagraph_items` 还会再算一遍 tile 数。同类的 Nemotron-VL 在 `__init__` 里把 `num_image_token` 存成成员，各协议方法直接读取。
- **影响**：本模型的收益本来就集中在 launch-bound 的小输入上，这类 host 开销会直接吃掉其中一部分。
- **行动**：建议作者在 `__init__` 中缓存 tokens-per-tile（或用 `functools.cached_property`）。也可以考虑在 `get_encoder_cudagraph_item_specs` 中一次算出 tile 数与输出 token 数，避免在 select 中重复计算。

### 📝 建议 / 备注

**📝【注释/文档】支持表位置不对，example 未注册（上一轮意见，未处理）** `[已验证]`
- **问题**：`docs/design/cuda_graphs_multimodal.md:24` 把 `LlavaOnevisionForConditionalGeneration` 插在 `InternVLChatModel` 与 `KimiVLForConditionalGeneration` 之间。按 Architecture 字母序，它应该放在 `Llama_Nemotron_Nano_VL` 之后、`Mistral3ForConditionalGeneration` 之前。`examples/generate/multimodal/vision_language_offline.py` 已有 `run_llava_onevision`（key `llava-onevision`，没有写死 `enforce_eager`），但 `MODELS_SUPPORT_VIT_CUDA_GRAPH` 里没有它，`--enable-vit-cuda-graph` 对这个模型不起作用，也不会报错。同期的 Nemotron-VL #72039 两处都改了。
- **影响**：文档不一致；用户和 reviewer 无法用 example 做 eager 与 graph 的对比，tracker 集成流程缺了 example 这一步。
- **行动**：建议作者调整表格位置，并把 `"llava-onevision"` 加入 example 列表。

**📝【测试】端到端精度对比只覆盖了 2-tile 图片（上一轮意见，未处理）** `[已验证]`
- **问题**：6 道题用的两张图都被缩放到长边 384（384×259 / 384×256），按 pinpoints 计算都是 1×1 网格，即 2 个 tile，不会走多 tile 拼接和 `anyres_max_9` 下采样分支。encoder 级 parity 只用了随机 uint8 视频帧。graph 区域按 tile 独立计算，merge 是共享的 eager 代码，所以风险低，但声称支持的多 tile 图片路径没有端到端证据。
- **影响**：多 tile 图片 batch（排序、tile 裁剪、`image_sizes` 重排）只被 CPU 单测覆盖，而这些单测不进 CI。
- **行动**：建议作者在上面的 E-only 用例里加入一个 5–7 tile 的图片 batch（如 640×480 加 1024×768），或者贴一次 `vision_language_offline.py -m llava-onevision --modality image` 加与不加 `--enable-vit-cuda-graph` 的输出对比。如有余力，补一个 MMMU 之类的多模态精度结果。

**📝【可维护性】token 计数复制了 processing info 的逻辑** `[已验证]`
- **问题**：`_get_image_output_tokens`（`llava_onevision.py:589-616`）逐行复制了 `LlavaOnevisionProcessingInfo._get_num_unpadded_features`（同文件 :157），`_get_video_output_tokens`（:618-623）复制了 `_get_num_frame_tokens` / `get_num_video_tokens`。postprocess 会在长度不符时 `raise ValueError`，两份逻辑一旦不一致就会在运行时报错。rebase 这一项已经解决（现在落后 main 4 个提交）。
- **影响**：以后 processor 侧修正 token 计数时，需要同步改两处。
- **行动**：建议作者把 unpad 计数抽成模块级 helper，由 processing info 和模型共用。

**📝【可维护性】冗余成员** `[已验证]`
- **问题**：`llava_onevision.py:568` 重复声明了协议自带的 `supports_encoder_cudagraph = True`（同一 hunk 还删掉了原有的一个空行）。`get_max_frames_per_video()`（:761）是 main 协议中没有默认实现的方法，需要保留，但 config（:684）直接传 `_MAX_FRAMES_PER_VIDEO`，这个方法没有调用者；main 上的 GLM-4.1V / MiniCPM-V 是在 config 中调用 `self.get_max_frames_per_video()`。`self.vllm_config`（:907）没有人使用。
- **影响**：增加阅读负担，后来者容易误以为这些成员是必需的。
- **行动**：建议作者删除 `supports_encoder_cudagraph = True` 和 `self.vllm_config`，并在 config 中改为 `max_frames_per_video=self.get_max_frames_per_video()`。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**：实现正确，`min_token_budget` 设计简洁，本模型的 e2e 用例已在 MI355 CI 中通过，没有正确性问题。合入前还需要：
- 参照 Nemotron-VL 的 E-only 模板把 GPU 断言写成 CI 用例，并让单测真正在 CI 中运行；
- 补端到端性能数据；
- 缓存热路径常量；
- 修正文档表位置并注册 example。

上一轮的这些意见看来都还没发到 PR 上，建议直接贴出 §9 的评论。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/models/multimodal/generation/test_vit_cudagraph.py:351-369` — ⚠️ comment

```text
This config only uses an explicit [8192] budget, and the shared image/video tests only check that the output is non-empty, so they still pass when no graph is hit. FYI, #72039 just added `test_nemotron_vl_eonly_cudagraph_outputs` in this file for another fixed-tile model. Could you add a similar `core_model` E-only test for LLaVA-OneVision based on your `encoder_checks` script? It should use the default budgets (assert `path_token_budgets == {"default": [729 * n for n in range(1, 8)]}`), cover a single-frame video and a 5-7 tile image batch that hit a graph, plus a >7 tile batch that falls back to eager, and `assert_close` each batch against `embed_multimodal`.
```

**C2** `tests/models/multimodal/test_llava_onevision_cudagraph.py:1-20` — ⚠️ comment (anchored on the start of the new file)

```text
These unit tests still won't run in CI. The step that covers the root of `tests/models/multimodal` runs `pytest tests/models/multimodal -m core_model`, and none of these tests has the `core_model` marker. The tethering pre-commit check passes because it counts marker-filtered files as collected. Could you mark the valuable ones (postprocess vs eager merge, token counts) with `pytest.mark.core_model`, or add this file to the explicit root-test command from #71081?
```

**C3** `vllm/model_executor/models/llava_onevision.py:674-690` — ⚠️ comment

```text
Thanks for switching to `min_token_budget`, all 7 default graphs are reachable now. About the [Perf] claim: the timing script calls `manager._run_budget_graph()` directly, so it skips part of the host work in the real `manager.execute()` path (the first item-spec pass, `select_encoder_cudagraph_items` and `postprocess_encoder_output`). Also, every image has at least 2 tiles, so the 2.26x row only applies to single-frame videos, and 4-7 tiles give just 1.04-1.07x. Could you share `vllm bench mm-processor --dataset-name random-mm` results with the default config, graphs on and off, e.g. for 384x384, 640x480, 1280x720 and a short video? If mid-size images show no gain, please say in the doc that this mainly helps small images and short videos.
```

**C4** `vllm/model_executor/models/llava_onevision.py:628-638` — ⚠️ comment

```text
This value is fixed, but `get_vision_encoder_info()` is rebuilt on every call. It runs in item specs (which the manager calls twice per batch), in capture and in postprocess. Since the gain here is mostly in the launch-bound small-input case, we can cache it in `__init__` (like `num_image_token` in nemotron_vl.py) or use a `cached_property`. While at it, `supports_encoder_cudagraph = True` (line 568) already comes from the protocol, `self.vllm_config` (line 907) is unused, and the config could use `self.get_max_frames_per_video()` instead of the module constant.
```

**C5** `docs/design/cuda_graphs_multimodal.md:24` — 📝 comment

```text
Please keep the table in alphabetical order (after `Llama_Nemotron_Nano_VL`). Also, please add `llava-onevision` to `MODELS_SUPPORT_VIT_CUDA_GRAPH` in `examples/generate/multimodal/vision_language_offline.py` so `--enable-vit-cuda-graph` works for it.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for keeping this in sync with main. The min_token_budget design is clean, graph and eager share the same tower, projector and merge code, and the llava_onevision cases pass in CI. Before merge, please add an E-only core_model test like test_nemotron_vl_eonly_cudagraph_outputs (default budgets, hits and fallback, a multi-tile image, assert_close) and mark or move the unit tests, since CI deselects them; share end-to-end mm-processor numbers with graphs on and off; and cache tokens-per-tile. Please also fix the doc table order and register llava-onevision in the example.
```
