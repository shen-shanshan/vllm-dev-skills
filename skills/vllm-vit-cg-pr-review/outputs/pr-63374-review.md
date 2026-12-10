---
pr: 63374
repo: vllm-project/vllm
head_sha: 653d1affe20e5a0cdc38b3d4a13f8d6e9dbc099e
verdict: needs-work
reviewed_at: 2026-12-10T06:37:06Z
skill: vllm-vit-cg-pr-review
main_sha: 9822878689
---

# PR #63374: [MM][CG] Support ViT full CUDA graph for Qwen2.5-Omni

> **Author**: @nlpkiddo-2001 | **State**: OPEN（非 draft；`needs-rebase` 标签已移除，未触发上游 CI） | **Date**: 2026-10-23（2026-12-07 rebase，head `653d1affe2`）
> **Branch**: `qwen2_5_omni_vit_cudagraph` → `main` | **Labels**: documentation, multi-modality, qwen, nvidia
> **Changes**: +179 -150 lines across 4 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成（附带 Qwen2.5-VL 小重构）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `9822878689`）。本次为**复审**（上一轮：head `a27441607a`，main `632ba4f`，结论 needs-work）。

---

## 1. 总结 (Summary)

本 PR 为 Qwen2.5-Omni 的 thinker（`Qwen2_5OmniThinkerForConditionalGeneration`）开启 ViT 全 CUDA graph（图片 + 视频；音频塔保持 eager）。rebase 之后，实现方式改为在 main 已有的 `Qwen2VLEncoderCudaGraphMixin`（#66067）之上加一个薄子类 `Qwen2_5_VLEncoderCudaGraphMixin`。这个子类只放 Qwen2.5 视觉塔特有的三个方法（窗口注意力版 `get_encoder_cudagraph_config` / `get_max_frames_per_video` / `prepare_encoder_cudagraph_capture_inputs`）和一个 EVS 钩子，Qwen2.5-VL 与 Omni 共同继承；Omni 侧只改了 4 行。上一轮的两个主要问题（与 main mixin 重复冲突、过时的 `mm_counts=` 调用）都已解决，代码与 main 一致，且能无冲突合入当前 main。剩下的问题集中在证据上：PR 描述和全部测试 / benchmark 数据都还是 rebase 前的，描述中“把 12 个方法整体搬入 mixin”“默认 power-of-two budget”等说法已与代码和 main 不符；另外仍缺少单图 graph 与原生 eager 的对比。

## 2. 背景与动机 (Background & Motivation)

- 属于 tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项；作者在 tracker 认领 Qwen2.5-Omni，沿用 Qwen2.5-VL 的实现（[#40830](https://github.com/vllm-project/vllm/pull/40830)）。Omni thinker 的视觉塔就是 `Qwen2_5_VisionTransformer`，所以主要工作是复用 Qwen2.5-VL 的实现，而不是复制一份。
- 2026-12-07 作者 rebase 到 `4064369ebc`（main 上已有 #66067 的 `Qwen2VLEncoderCudaGraphMixin`、#65084/#65227 的共享前缀 buffer 与细粒度 budget 网格、#66608 的 `num_videos=` 签名），并在评论中说明：现在只新增一个小 mixin；Qwen2.5-VL 侧是纯搬移；**测试和 benchmark 都是 rebase 前跑的，GPU 被占用，尚未重跑**。
- 描述中声称的结果（1×H200，BF16，TP=1，`Qwen/Qwen2.5-Omni-3B`，均为 rebase 前）：
  - `test_vit_cudagraph.py` 的 image + video 用例通过（`VLLM_GPU_SYNC_CHECK=error`）；
  - eager 跑 graph 实际 replay 的同一份 padded buffer（同一 `max_seqlen_full/window`）时，输出与 graph **bit-identical**（FA3 与 FlashInfer）；
  - encoder-only：小图最高 5.50×，大图 / 多图因为 pad 到 budget 反而变慢（最差 0.61×）；
  - 端到端 TTFT：4 个 workload 中只有“并发 1 + 单张 1280×720 + 调优 budget”一项变快（113.9→110.8 ms）。
- 作者列出的未测范围：FA2、Blackwell、ROCm、Omni-7B、`use_audio_in_video=True` 的视频。

## 3. 代码修改分析 (Code Change Analysis)

PR 当前基于 `4064369ebc`（2026-12-07），落后 main 312 个提交；这期间 main 没有改动 `qwen2_5_vl.py` 和 encoder CG 框架，四个文件的重叠改动都能自动合并（`git merge-tree` 无冲突）。

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/qwen2_5_vl.py` (+162 -149) | 新增 `Qwen2_5_VLEncoderCudaGraphMixin(Qwen2VLEncoderCudaGraphMixin)`（:1238）：`_get_encoder_cudagraph_modalities()` 默认 `["image","video"]`，以及从 `Qwen2_5_VLForConditionalGeneration` 原样搬来的 `get_encoder_cudagraph_config` / `get_max_frames_per_video` / `prepare_encoder_cudagraph_capture_inputs`；Qwen2.5-VL 改为继承该子类，只保留 `_get_encoder_cudagraph_modalities()` 覆盖（EVS 开启时返回 `[]`，:1873） |
| `vllm/model_executor/models/qwen2_5_omni_thinker.py` (+4 -1) | 继承 `Qwen2_5_VLEncoderCudaGraphMixin`（:1239）；设置 `self.model_config`（:1291）；`multimodal_config` 改用 `get_multimodal_config()`（:1289，与 Qwen2.5-VL 一致） |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+11) | 新增 `qwen2_5_omni` 配置（:243，真实 `Qwen/Qwen2.5-Omni-3B`，image + video，`core_model`） |
| `docs/design/cuda_graphs_multimodal.md` (+2) | 支持表新增一行（Image ✅︎ / Video ✅︎ / Multi-Path ❌︎，:34）；note 中写明 Omni 只测过 FA3 与 FlashInfer（Hopper，:56） |

逐行比对：子类里的三个方法与 main 上 `Qwen2_5_VLForConditionalGeneration` 中被删除的版本逐字相同（含 `num_videos=` 调用和 `MMEncoderAttention.get_cu_seqlens_padding_logics`），唯一的行为抽象是把 `modalities` 的计算挪进 `_get_encoder_cudagraph_modalities()`。

### 3.2 架构 / 流程图

rebase 后的继承关系：

```mermaid
classDiagram
    class SupportsEncoderCudaGraph {
        <<Protocol>>
        get_encoder_cudagraph_budget_range() 默认
        postprocess_encoder_output() 默认 scatter
    }
    class Qwen2VLEncoderCudaGraphMixin {
        <<main #66067 encoder_cudagraph_utils.py>>
        get_input_modality()
        get_encoder_cudagraph_item_specs()
        select_encoder_cudagraph_items()
        prepare_encoder_cudagraph_capture_inputs() 无窗口
        prepare_encoder_cudagraph_replay_buffers()
        encoder_cudagraph_forward() / encoder_eager_forward()
    }
    class Qwen2_5_VLEncoderCudaGraphMixin {
        <<本 PR 新增 qwen2_5_vl.py:1238>>
        _get_encoder_cudagraph_modalities() 默认 image+video
        get_encoder_cudagraph_config() 11 个 buffer key
        get_max_frames_per_video() num_videos=
        prepare_encoder_cudagraph_capture_inputs() 窗口注意力
    }
    class Qwen2_5_VL {
        _get_encoder_cudagraph_modalities() EVS 开启时返回空
    }
    class Qwen2_5OmniThinker {
        visual: Qwen2_5_VisionTransformer
        audio_tower 保持 eager
        model_config / multimodal_config
    }
    SupportsEncoderCudaGraph <|-- Qwen2VLEncoderCudaGraphMixin
    Qwen2VLEncoderCudaGraphMixin <|-- Qwen2_5_VLEncoderCudaGraphMixin
    Qwen2_5_VLEncoderCudaGraphMixin <|-- Qwen2_5_VL
    Qwen2_5_VLEncoderCudaGraphMixin <|-- Qwen2_5OmniThinker
```

Omni 的一次 encoder 调用在 main 的 V2 runner（`EncoderRunner.execute_mm_encoder`）中的走向：

```mermaid
flowchart TD
    A[按模态分组的 mm_kwargs batch] --> B{modality}
    B -->|audio| E1[embed_multimodal → audio_tower eager]
    B -->|image / video| C{manager.supports_batch?}
    C -->|否| E2[embed_multimodal → visual eager]
    C -->|是| D[item 数 ≤ max_batch_size 且<br/>总 token 有可容纳 budget?]
    D -->|否, 例如超过 5120| E3[encoder_eager_forward 整批 eager]
    D -->|是| G[prepare_encoder_cudagraph_replay_buffers<br/>pixel_values + RoPE cos/sin + window_index<br/>+ cu_seqlens/cu_window_seqlens + max_seqlen]
    G --> X{replay 超过捕获容量?<br/>例如视频帧数 > max_frames_per_batch}
    X -->|是| E3
    X -->|否| H[按 padding_logics 写入共享前缀 buffer]
    H --> I[graph.replay → 32 层 ViT + merger]
    I --> J[postprocess_encoder_output 默认 scatter, clone]
    J --> K[gather 时附加 modality / mm_placement<br/>audio-in-video 交织合并与路径无关]
```

### 3.3 关键实现细节

- **EVS 钩子**：Omni 没有实现 `SupportsMultiModalPruning`，直接用子类默认的 `["image", "video"]`；Qwen2.5-VL 覆盖为 `[] if self.is_multimodal_pruning_enabled`，行为与 main 相同。Qwen2.5-VL 的子类（`Exaone4_5_ForConditionalGeneration`、`OpenCUAForConditionalGeneration`）通过继承拿到同样的方法，行为不变。
- **帧数上限**：`get_max_frames_per_video()` 断言 processing info 是 `Qwen2VLProcessingInfo`。Omni 的 `Qwen2_5OmniThinkerProcessingInfo` 继承自 `Qwen2_5_VLProcessingInfo`，断言成立；它自己的覆盖 `get_num_frames_with_most_features(seq_len, num_videos, max_frames_per_video=None)` 按“最大分辨率帧”估算，签名与调用一致。估算偏小时，manager 的 `_replay_exceeds_capture` 会让该 batch 回退 eager，不会越界。
- **eager 路径**：Omni 的 `_process_image_input` / `_process_video_input` 在 `set_forward_context(None, vllm_config)` 下调用 `self.visual(pixel_values, grid_thw=...)` 后按 `grid_thw.prod(-1) // m²` 切分；mixin 的 `encoder_eager_forward` 直接调用 `self.visual(pixel_values, grid_thw)`，默认 `postprocess_encoder_output` 按 `EncoderItemSpec.output_tokens = t·(h/m)·(w/m)` 切分，两者 token 数相同。Qwen2.5-VL 在 main 上的 eager 路径本来就不设 forward context，所以 graph 路径不需要它。
- **测试**：新配置只跑通用冒烟测试（输出非空即通过，`encoder_cudagraph_max_vision_items_per_batch=1`、`max_frames_per_batch=16`），不比较 graph 与 eager，也不断言 graph 命中。

## 4. 涉及的技术原理 (Technical Principles)

**Qwen2.5 视觉塔**：14×14 patch、temporal patch 2、2×2 spatial merge；32 层 ViT 中大部分是**窗口注意力**（112 px 窗口，merge 后 4×4 token），少数层是全注意力。所以 graph 要记录的元数据比 Qwen2-VL / Qwen3-VL 多：`window_index` / `reverse_indices`（窗口重排及其逆）、`cu_window_seqlens` 与 `max_seqlen_window`、`sequence_lengths_window`。通用 `Qwen2VLEncoderCudaGraphMixin` 的 capture 不传窗口参数，所以 Qwen2.5 系必须覆盖 `get_encoder_cudagraph_config` 与 `prepare_encoder_cudagraph_capture_inputs`（窗口序列数上界来自 `get_encoder_cudagraph_max_window_seqs`，窗口 `max_seqlen` 按固定几何 `(112/14/2)²·4 = 64` 烘焙）。本 PR 把这三个覆盖方法从 Qwen2.5-VL 类挪到一个按视觉塔划分的子类上，符合 main mixin docstring“模型差异通过覆盖协议方法处理、不在 mixin 里加分支”的约定。

**Budget 捕获与共享前缀 buffer（main #65084/#65227）**：默认 budget 在 `[64, min(max_num_batched_tokens, max_model_len)]` 上生成：1024 以下按四分之一倍频程，1024–2560 每 128 一档，之后按 1/8 倍频程，上限 `encoder_cudagraph_max_token_budget=5120`。所有 budget 从大到小捕获，同一 path 共享最大 budget 的 buffer 前缀；每个 batch 只 replay 一次能容纳它的最小 budget，否则整批 eager。PR 描述中的“default budgets”列是在旧的 2 的幂网格上测的。在新网格下，1196 token 的图会 pad 到 1280（约 7%），而不是 2048（约 71%）；8×1280×720（9568 token）超过 5120，会直接整批 eager，不再是“0.62× 的 graph”。

**graph 何时有收益**：graph 只省 host 侧 kernel launch 时间，replay 的 GPU 时间按整个捕获形状（含 padding）计算。小图（launch-bound）收益大；大图、多图（GPU-bound）时 padding 浪费会抵消收益。PR 的 encoder-only 表正好体现了这一点（64 token 5.5×，4608 token 0.61×）。

**Omni 的音视频交织**：`use_audio_in_video=True` 时，视频与音频 token 在 prompt 中交织。合并依赖 gather 阶段 `set_mm_embedding_modality` 给每个 embedding 附加的 `modality` / `mm_placement`，与 encoder 走 graph 还是 eager 无关；视频像素仍按 `pixel_values_videos` + `video_grid_thw` 独立编码。所以 graph 路径原则上不受影响，但 PR 没有实测。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前仍没有人工 review；`claude[bot]` 因 fork PR 未运行；mergify 在 11-12 标记的冲突已随 12-07 的 rebase 解决，`needs-rebase` 标签已移除。
- 作者 12-07 的评论如实说明了 rebase 的变化（改为在 `Qwen2VLEncoderCudaGraphMixin` 之上加薄子类、Qwen2.5-VL 纯搬移），也说明测试和 benchmark 尚未在新 head 上重跑，“重跑后再请求 review”。这正好对应上一轮的第一条意见。
- PR checklist 勾选了“使用 AI 辅助 / `/pr-checklist` skill”，rebase 评论也注明使用了 AI 辅助；正文解释了设计取舍（WHY 充足），但正文未随 rebase 更新，见 §7。

**上一轮意见处理情况**（上一轮：head `a27441607a`，main `632ba4f`）

| 上一轮意见 | 状态 | 说明 |
|---|---|---|
| ⚠️ 整体搬移 Qwen2.5-VL 实现，与 main 的 `Qwen2VLEncoderCudaGraphMixin` 重复冲突 | ✅ 已解决 | 改为 `Qwen2_5_VLEncoderCudaGraphMixin(Qwen2VLEncoderCudaGraphMixin)`，只含 3 个窗口注意力方法 + EVS 钩子；旧 padding helper 与自写 budget range 均已去掉 |
| ⚠️ `get_max_frames_per_video()` 使用已删除的 `mm_counts=` | ✅ 已解决 | 改为 `num_videos=`，与 Omni 的覆盖签名一致 |
| ⚠️ benchmark 基于旧 budget 网格 | ❌ 仍成立 | 并入本轮“验证与描述未随 rebase 更新” |
| ⚠️ 缺少单图 padded replay 与原生 eager 的对比 | ❌ 仍成立 | 测试与描述没有变化 |
| 📝 CI 用真实 Omni-3B，与 Qwen2.5-VL 同一 ViT | ❌ 仍成立 | 配置未变 |
| 📝 文档表字母序与 example 注册 | ❌ 仍成立 | Omni 行仍在 Qwen2.5-VL 之后；`MODELS_SUPPORT_VIT_CUDA_GRAPH` 仍无 `qwen2_5_omni` |
| 📝 `use_audio_in_video=True` 未测 | ❌ 仍成立（推测） | 文档 note 未提及 |

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 数值 | 低 | capture/replay/forward 与 main 上 Qwen2.5-VL 的实现完全相同；Omni 的 eager 与 graph 切分 token 数一致；但缺少原生 eager 对比，见「正确性证据只覆盖同一 padded buffer」 |
| 证据过时：所有数据早于 rebase / 新 budget 网格 | 中 | 见「验证与 PR 描述未随 rebase 更新」 |
| 兼容性：rebase 后的 Qwen2.5-VL | 低 | 纯搬移；当前 main 上可无冲突合入；Exaone4.5 / OpenCUA 继承行为不变 |
| 测试覆盖：冒烟测试不能证明 graph 被命中 | 中 | 见「正确性证据只覆盖同一 padded buffer」 |
| CI 成本：真实 Omni-3B 与 Qwen2.5-VL 同一 ViT | 低 | 见「CI 用例使用完整 Omni-3B checkpoint」 |
| `use_audio_in_video=True` 未测 | 低 | 机制上与 graph 无关，但属于声明支持的视频路径 |

---

## 7. Review 意见 (Findings)

对照 vllm main `9822878689`（2026-12-10）。PR merge-base 为 `4064369ebc`（2026-12-07），已包含 #65084、#65227、#65453、#66067、#66608；此后 main 没有改动 `qwen2_5_vl.py` 和 encoder CG 框架，可无冲突合入。本轮为复审，上一轮意见的处理情况见 §5 末尾的表。

**集成清单**

| 项 | 状态 | 说明 |
|---|---|---|
| 接口实现（与 main 签名一致，复用 main mixin） | ✅ | 薄子类复用 `Qwen2VLEncoderCudaGraphMixin`，签名与 main 一致 |
| 文档支持表 | ⚠️ | 已加行，但字母序不对 |
| example 注册（`MODELS_SUPPORT_VIT_CUDA_GRAPH`） | ❌ | `run_qwen2_5_omni` 已存在（未写死 `enforce_eager`），但列表中没有 `qwen2_5_omni` |
| `test_vit_cudagraph.py` | ⚠️ | 已加冒烟用例；真实 3B checkpoint，不断言命中、不比对 eager |
| 单测 | — | 无新 manager 行为 |
| benchmark | ⚠️ | 测法正确（random-mm、encoder-only + serve），但在 rebase 前、旧 budget 网格上测量 |
| 精度 | ⚠️ | 只有 padded 同输入的 bit-identical 对比，没有原生 eager / 文本输出 / 基准对比 |

| 意见类型 | 数量 |
|---------|------|
| 【注释/文档】 | 3 |
| 【测试】 | 2 |
| 【可维护性】 | 1 |

### ⚠️ 建议修复

**⚠️【注释/文档】验证与 PR 描述未随 rebase 更新，性能数据仍基于旧 budget 网格**（本轮新增，合并上一轮“benchmark 需在新网格重测”） `[已验证]`
- **问题**：PR 描述开头自己注明“validation below was run before the rebase and is being re-run”，作者 12-07 的评论也确认尚未重跑。正文仍写着旧设计：“the Qwen2.5-VL encoder CUDA graph methods move into a shared mixin”“11 of the 12 Qwen2.5-VL encoder CUDA graph methods … Copying them would add about 300 duplicated lines”“with the default power-of-two budgets a 1196-token image runs in a 2048 budget”。实际 head `653d1affe2` 只搬了 3 个方法（+162 -149），main 的默认网格也已不是 2 的幂：1196 token 现在 pad 到 1280；8×1280×720（9568 token）超过默认上限 5120，会整批 eager。表中“Graph, default budgets”一列（0.66×、0.62× 等）不能代表合入后的默认行为。
- **影响**：reviewer 无法从描述判断合入的到底是什么，也无法判断 Omni 是否值得开启 encoder CG；文档 note（:56）“FA3 and FlashInfer have been tested”也是基于旧代码。
- **行动**：作者应当在 head `653d1affe2`（或之后的 head）上重跑 `test_vit_cudagraph.py -k "qwen2_5_omni or qwen2_5_vl"`，用当前默认网格重测 encoder-only 与 `vllm bench serve --dataset-name random-mm`（graph on/off），并按 rebase 后的设计更新 Overview / Claims / Details（只新增 3 个方法的薄子类，“约 300 行”等说法删掉），写明在哪些输入规模下开启 encoder CG 有收益。

**⚠️【测试】正确性证据只覆盖“eager 跑同一份 padded buffer”，缺少单图 padded replay 与原生 eager 的对比**（上一轮遗留） `[已验证]`
- **问题**：描述中的 bit-identical 对比让 eager 跑 graph 实际 replay 的 padded buffer，并使用相同的 `max_seqlen`。这只验证了 capture 是否正确，没有验证 padding / 窗口元数据。最常见的场景是单张图 replay 到更大的 budget（例如 96 token 的图用 256 的 budget），它与原生 eager `embed_multimodal` 的对比没有报告。作者的“非 batch-invariant”理由针对的是多图 batch，用 rtol/atol 0.016 的阈值确实不合适，但这不妨碍给出单图的相对误差或文本输出对比。新增的 `qwen2_5_omni` 配置（`test_vit_cudagraph.py:243-253`）只跑冒烟测试（输出非空即通过），即使 graph 完全没有命中、全部走了 eager，也会通过。
- **影响**：如果 `cu_window_seqlens` / `max_seqlen_window` 覆盖值或帧数上界在 Omni 输入上有偏差，例如回退到 eager 或输出漂移，CI 和描述都发现不了。
- **行动**：建议作者贴出 `python examples/generate/multimodal/vision_language_offline.py -m qwen2_5_omni --modality image`（以及 `--modality video`）加和不加 `--enable-vit-cuda-graph` 的输出对比（需先注册 example，见下文），或给出 224²、448×224、1280×720 单图 graph 与原生 eager 的 max-abs / 余弦相似度；如果能在测试中读取 `manager.get_cumulative_stats()` 断言 `graph_hits > 0`，冒烟用例就能证明 graph 真的被走到。

### 📝 建议/备注

**📝【测试】CI 用例使用完整 Omni-3B checkpoint，且与 Qwen2.5-VL 是同一 ViT**（上一轮遗留） `[已验证]`
- **问题**：`test_vit_cudagraph.py:243-253` 加载真实 `Qwen/Qwen2.5-Omni-3B`（包含 talker / token2wav 权重的下载），image 与 video 都跑，`core_model`。ViT 与已有的 `qwen2_5_vl` 用例完全相同；@Isotr0py 在 #44720 指出过共用 ViT 的变体再加 CI 是浪费。main 上最近的集成（如 #72039 nemotron_vl）用的是 `load_format="dummy"` + `dummy_hf_overrides`。
- **影响**：增加 CI 下载量和运行时间。不过 Omni 的宿主类确实与 Qwen2.5-VL 不同（多一个音频塔、自己的帧数估算），保留一个轻量用例有价值。
- **行动**：建议作者改用 `load_format="dummy"` + `hf_overrides=dummy_hf_overrides`（参照 #43082 / #72039），或只保留 video 用例；最终是否保留由 maintainer 决定。

**📝【注释/文档】文档表字母序与 example 注册**（上一轮遗留） `[已验证]`
- **问题**：`docs/design/cuda_graphs_multimodal.md:34` 把 `Qwen2_5OmniThinkerForConditionalGeneration` 放在 `Qwen2_5_VLForConditionalGeneration` 之后；按 Architecture 字母序（`O` < `_`），它应排在前面（表中 `Qwen2VL…` 排在 `Qwen2_5…` 之前也是按这个规则）。`examples/generate/multimodal/vision_language_offline.py` 已有 `run_qwen2_5_omni`，但 `MODELS_SUPPORT_VIT_CUDA_GRAPH`（main :2194）中没有 `qwen2_5_omni`，`--enable-vit-cuda-graph` 对它不生效。
- **影响**：集成工作流的文档 / example 步骤不完整，用户和 reviewer 无法用 example 做 graph on/off 对比。
- **行动**：建议作者把 Omni 行移到 Qwen2.5-VL 行之前，并把 `qwen2_5_omni` 加入 `MODELS_SUPPORT_VIT_CUDA_GRAPH`。

**📝【注释/文档】`use_audio_in_video=True` 未测，应在文档中写清**（上一轮遗留） `[推测]`
- **问题**：描述的未测列表包括 `use_audio_in_video=True` 的视频，但文档 note（:56）只写了“测过 FA3 与 FlashInfer”。音视频交织合并依赖 gather 阶段的 `mm_placement`，原则上与 graph 无关，但没有实测。
- **影响**：用户可能在交织场景下直接开启，出问题时难以定位。
- **行动**：建议 review 时追问作者能否补跑一次 `use_audio_in_video=True` 的视频请求（graph on/off 输出一致即可）；否则在文档 note 中注明该场景未验证。

**📝【可维护性】新子类中的函数内 import 与缺失的返回类型**（本轮新增） `[已验证]`
- **问题**：`qwen2_5_vl.py:1251-1253` 与 `:1300-1302` 在方法体内从 `vllm.v1.worker.encoder_cudagraph_defs` 导入；`qwen2_5_vl.py:98` 已在顶部导入 `encoder_cudagraph_utils`，而后者本身就在模块顶层导入了同一个 defs 模块，所以不存在循环依赖。`get_encoder_cudagraph_config()`（:1250）和 `prepare_encoder_cudagraph_capture_inputs()`（:1290）也没有返回类型注解，而父类 mixin 有。这些写法是从 main 原样搬来的，不是本 PR 引入的。
- **影响**：只影响可读性和类型检查。
- **行动**：既然这几个方法已挪进独立的 mixin，建议作者顺手把 import 提到模块顶部，并补上 `-> EncoderCudaGraphConfig` / `-> EncoderCudaGraphCaptureInputs`，与 `Qwen2VLEncoderCudaGraphMixin` 保持一致。不改也可以合入。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK** — 代码已经到位：rebase 后的薄子类复用了 main 的 `Qwen2VLEncoderCudaGraphMixin`，Qwen2.5-VL 是纯搬移，Omni 只需继承它并设置 `model_config`，上一轮的两条接口问题都已解决，且可无冲突合入当前 main，没有发现会导致错误输出的问题。剩下的是证据问题：需要在新 head 上重跑测试、在当前默认 budget 网格上重测，并把描述改成与代码一致；同时补一份 graph 与原生 eager 的对比（example 输出对比即可），并修正文档表顺序、注册 example。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/models/qwen2_5_omni_thinker.py:1239` — ⚠️ comment

```text
Thanks for the rebase, building `Qwen2_5_VLEncoderCudaGraphMixin` on top of `Qwen2VLEncoderCudaGraphMixin` looks much cleaner. However, the description and all numbers still predate it: it says 11 of 12 methods move and that default budgets are power-of-two, but this head only moves 3 methods, and main's default grid now pads a 1196-token image to 1280 (not 2048) and runs batches above 5120 tokens eagerly. Could you re-run `test_vit_cudagraph.py` for qwen2_5_omni/qwen2_5_vl on this head, re-measure encoder-only and `vllm bench serve --dataset-name random-mm` with the current default budgets (graph on/off), and update the description accordingly?
```

**C2** `tests/models/multimodal/generation/test_vit_cudagraph.py:243-253` — ⚠️ comment

```text
This smoke test passes even if no graph is hit, and the bit-identical check in the description runs eager on the same padded buffers, so padding and window metadata are not validated against plain eager. I understand the batch-invariance issue for multi-image batches, but could you post the outputs of `vision_language_offline.py -m qwen2_5_omni --modality image` (and video) with and without `--enable-vit-cuda-graph`, or single-image graph vs plain eager diffs for e.g. 224x224, 448x224 and 1280x720? Also, since the ViT is identical to Qwen2.5-VL, I suppose `load_format="dummy"` with `dummy_hf_overrides` would be enough for this CI case, see #72039.
```

**C3** `docs/design/cuda_graphs_multimodal.md:34` — 📝 comment（锚定在本 PR 新增的表格行；example 文件不在 diff 中）

```text
Please keep the table in alphabetical order: `Qwen2_5OmniThinkerForConditionalGeneration` should go before `Qwen2_5_VLForConditionalGeneration`. Could you also add `qwen2_5_omni` to `MODELS_SUPPORT_VIT_CUDA_GRAPH` in `examples/generate/multimodal/vision_language_offline.py`? `run_qwen2_5_omni` already exists, but `--enable-vit-cuda-graph` has no effect for it until it is registered.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the rebase. Qwen2_5_VLEncoderCudaGraphMixin is now a thin subclass of Qwen2VLEncoderCudaGraphMixin with only the window-attention overrides, the num_videos= call matches main, and Omni needs just a few lines. Remaining asks: the description and all numbers predate the rebase, so please re-run the tests on this head, re-measure with main's current default budgets, and update the text; add a graph-vs-plain-eager comparison (e.g. example outputs with and without --enable-vit-cuda-graph); and fix the table order and register qwen2_5_omni in the example. Close to ready once validation is refreshed.
```
