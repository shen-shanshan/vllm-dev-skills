---
pr: 74975
repo: vllm-project/vllm
head_sha: 8be67aade3ff6415c2a0d69d6e11960a8c0975b7
verdict: needs-work
reviewed_at: 2026-12-21T09:00:45Z
skill: vllm-vit-cg-pr-review
main_sha: 82a2e12f89
---

# PR #74975: [MM][CG] Support vision encoder CUDA graph for Nemotron-Parse

> **Author**: @Lei9Yang | **State**: OPEN（非 draft，@shen-shanshan 已做首轮 review） | **Date**: 2026-12-16（最近更新 2026-12-21，第二次复审）
> **Branch**: `feat/nemotron-parse-encoder-cudagraph` → `main` | **Labels**: documentation, nvidia, verified
> **Changes**: +309 -2 lines across 3 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `82a2e12f89`）。

---

## 复审说明（第二次，2026-12-21）

上次审查的 head 为 `d800c14660`（main `c87c644b40`），本次 head 为 `8be67aade3`（main `82a2e12f89`）。

- **代码**：只新增一个提交 `8be67aade3`（+12 -13，只改 `nemotron_parse.py`，没有变基），回应 @shen-shanshan 12-21 关于重复代码的评论：新增模块级 `_get_num_image_tokens(config)`（`nemotron_parse.py:366-369`），处理器的 `get_num_image_tokens()` 和模型的 `_num_image_tokens` 都调用它；新增 `_encode_pixel_values()`（:720-723），eager 的 `_process_image_input` 和 `encoder_cudagraph_forward` 都调用它。
- **核对**：旧的模型侧公式用 `self.vision_config.patch_size`，`vision_config` 就是 `config.encoder`（:644），与 helper 中的 `config.encoder.patch_size` 等价；`_encode_pixel_values` 的三行与原实现逐字相同，capture / replay / eager 的计算不变。作者报告 15 个 Nemotron-Parse 单测在 `VLLM_GPU_SYNC_CHECK=error` 下通过。
- **main 变化**：PR 基于 `d1fcf9bb7c`，落后 main 388 个提交，与 `82a2e12f89` 仍可干净合并。CI：pre-commit、DCO 通过，readthedocs 运行中。

| 上次 finding | 状态 | 依据（新 head） |
|-------------|------|----------------|
| ⚠️ CI 缺少真实模型路径的 graph-vs-eager 用例 | ❌ 未解决（未发评论） | 测试文件未改动 |
| 📝 实测无加速，合入价值需要 maintainer 明确 | ❌ 未解决（未发评论） | maintainer 尚未答复作者的 opt-in 提问 |
| 📝 graph / eager 两份代码，token 公式重复 | ✅ 已解决 | 见上 |
| 📝 budget 上限被 `max_model_len` 限制 | ❌ 未解决 | `nemotron_parse.py:822-831` 不变 |
| 📝 单测细节 | 🟡 部分解决（不变） | 测试文件未改动 |

<details>
<summary>第一次复审说明（head <code>d800c14660</code>）</summary>

上次 review 的 head 为 `7784b65f8f`（对照 main `4ad0b8659f`）。此后作者推送了 1 个提交 `d800c14660`（+6 -6），并重写了 PR 描述：

- **代码**：从 `nemotron_parse.py` 删除 `get_input_modality` / `get_max_frames_per_video`；测试里的 `_NemotronParseHost` 新增两个 fail-fast 桩方法（`get_max_frames_per_video`、`get_mm_lora_token_counts`），作者说明是为了让 `ty` 能实例化 host（main 上协议的 `get_max_frames_per_video` 仍是只有 `...` 的声明）。
- **描述**：合成小模型 benchmark 换成真实 checkpoint `NVIDIA-Nemotron-Parse-2.0`（2048×1664、BF16、`FLASH_ATTN`、RTX PRO 5000）的 encoder 延迟、HTTP 流式 TTFT 和 graph 显存数据，结论是**没有可测的加速**；写明默认 5120 上限下只有单图命中 graph；附上真实 checkpoint 的 graph-vs-eager 对比（encoder 输出 `max_abs_diff=0`，18 组 32-token greedy 生成共 576 个位置的 token 与 top-5 logprobs 全部一致）。
- **讨论**：@shen-shanshan 的两条 inline 意见（真实画布 benchmark、删除两个方法）作者都已回复并处理，并反问能否作为 opt-in 支持合入 #38175。
- **main 漂移**：这段时间 main 上与本 PR 相关的提交只有 #64634（Intern-S1，改了同一张文档表）和 #74909（废弃 `compile_mm_encoder`），对本 PR 没有接口影响；三方合并无冲突，GitHub 显示 MERGEABLE（BLOCKED 只是缺 approval）。CI 的 pre-commit、DCO、readthedocs 均已通过。

**旧 findings 状态**

| 旧 finding | 状态 | 新 head 证据 |
|-----------|------|-------------|
| ⚠️ benchmark 没有用真实 checkpoint 与真实分辨率，默认只有单图走 graph | ✅ 已解决 | PR 描述 "Real-checkpoint validation / Full encoder latency / End-to-end streaming TTFT" 三节：2048×1664 真实画布，单图 257.36 vs 257.39 ms，双图默认回退，显式 budget 时 graph 显存 0.76→1.42 GiB；"Changes and limits" 写明 5120 上限只容一张图 |
| ⚠️ 缺少真实 checkpoint 的 e2e / graph-vs-eager 覆盖 | 🟡 部分解决 | 描述里已有真实 checkpoint 的 graph-vs-eager 对比（encoder 输出完全相同、576 个位置 greedy 一致）；但 CI 仍无覆盖：PR 只改 3 个文件，`tests/models/multimodal/generation/test_vit_cudagraph.py` 与 `test_nemotron_parse.py` 都没动 |
| ⚠️ `get_input_modality` / `get_max_frames_per_video` 不需要实现 | ✅ 已解决 | `nemotron_parse.py:801-829`：`get_encoder_cudagraph_config` 后直接是 `get_encoder_cudagraph_budget_range`，两个方法已删除 |
| 📝 graph forward 与 eager `_process_image_input` 两份代码，token 公式重复 | ❌ 未解决 | `nemotron_parse.py:889-898` 与 `:712-719` 仍是同样三行；`_num_image_tokens`（:795-799）与 `get_num_image_tokens()`（:377-382）仍各写一份 |
| 📝 encoder-decoder 模型的 budget 上限被 `max_model_len` 限制 | ❌ 未解决 | `nemotron_parse.py:820-829` 不变（作者的 benchmark 为此把 `max_model_len` 设成 8192） |
| 📝 单测细节（容差、list 分支、注释、backend） | 🟡 部分解决 | 只有 backend 一项通过描述补充（真实模型用 `FLASH_ATTN`）；`test_encoder_cudagraph.py:2590` 仍是 `atol=2e-3, rtol=1.6e-2`，:2468 注释仍是 `(64/16)*(64/64)+1`，`nemotron_parse.py:838-857` 的 list 分支仍在 |

</details>

---

## 1. 总结 (Summary)

本 PR 让 encoder-decoder 文档解析模型 Nemotron-Parse（`NemotronParseForConditionalGeneration`）实现 `SupportsEncoderCudaGraph`：输入归一化（`FusedMMInputNorm` / `IdentityInputNorm`）和整个 `RadioWithNeck`（32 层 RADIO ViT-H 加 conv/projection neck）一起录进同一张 CUDA graph，item 规格固定（每张图 `_num_image_tokens` 个输出 token），通过 `EncoderCudaGraphPathConfig(min_token_budget=_num_image_tokens)` 让 budget 恰好是图片张数的整数倍；MBart decoder 不受影响。capture / replay / eager 三条路径计算一致，`uint8` 与 bf16 两种 buffer dtype 处理正确，作者在真实 checkpoint 上验证了 graph 输出与 eager 完全相同。复审时多余的两个协议方法已删除，PR 描述也换成了真实画布（2048×1664，每图 3329 token）的数据：encoder 延迟和 TTFT 都**没有可测的加速**，默认配置下只有单图 batch 命中 graph，捕获的 graph 约占 0.76 GiB。剩下的主要缺口是 CI 里没有真实模型路径的 graph-vs-eager 用例；作者同时请 maintainer 决定是否以"opt-in、无加速"的形式合入。

## 2. 背景与动机 (Background & Motivation)

属于 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项。Nemotron-Parse 的处理器把每张文档图放到固定画布 `config.image_size` 上（`_parse_and_validate_image_input` 用 `TensorSchema` 强制 `(B, 3, H, W)` 等于该尺寸），因此每张图的 encoder 输入形状和输出 token 数都固定，正好适合 main 上为固定尺寸 item 设计的"item 整数倍 budget"路径（#65084 → #65227 引入、DeepSeek-OCR / Step3-VL / LLaVA-OneVision 已在用）。同一 RADIO 塔的 sibling `Llama_Nemotron_Nano_VL`（`nemotron_vl.py`）已在 main 支持 encoder CG。

作者的验证（复审时的描述）：`test_encoder_cudagraph.py -k NemotronParse` 15 个用例通过（`VLLM_GPU_SYNC_CHECK=error`）；真实 checkpoint `NVIDIA-Nemotron-Parse-2.0`（`4e021c03`，BF16，TP=1，RADIO 32 层用 `FLASH_ATTN`，RTX PRO 5000 72 GB）上的 encoder 微基准与 HTTP 流式 TTFT，graph on/off 基本相同；encoder 输出与 eager 完全一致。作者注明测试环境的 Python 版本低于 vLLM 性能声明要求，数据仅作参考。描述勾选了 AI 辅助。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/nemotron_parse.py` (+133 -2) | 类继承 `SupportsEncoderCudaGraph`；新增 `_num_image_tokens` 属性与 8 个协议方法（config、budget range、item specs、select、capture inputs、replay buffers、graph forward、eager forward） |
| `tests/v1/cudagraph/test_encoder_cudagraph.py` (+175) | 用 2 层、随机权重、64×64 画布（5 token/图）的 `RadioWithNeck` 构造 host（含两个 fail-fast 桩方法）；host 侧测 config / item specs / select / capture dtype，GPU 侧测 budgets `[5,10,20]`、`max_batch_size=4` 下 1–4 张图的 replay 与 eager 对比，以及 5 张图的整体 eager 回退 |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表新增 `NemotronParseForConditionalGeneration` 行（字母序正确，Image ✅︎ / Video ❌︎ / Multi-Path ❌︎；与 #64634 新增的 Intern-S1 行不冲突） |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[EncoderDecoderModelState.prepare_inputs_embeds<br/>encoder_runner.execute_mm_encoder] --> B{manager 已捕获<br/>且 supports_batch image?}
    B -- 否 --> E0[embed_multimodal<br/>返回 B×T×1024, 按第一维拆成每图]
    B -- 是 --> C{张数 ≤ max_batch_size<br/>且 张数×N 落在某个 item 整数倍 budget?}
    C -- 否, eager_fallback_fast_path --> E[encoder_eager_forward<br/>_process_image_input 整批 eager]
    C -- 是 --> D[prepare_encoder_cudagraph_replay_buffers<br/>pixel_values 原样返回]
    D --> F[拷贝进共享前缀 buffer<br/>尾部补零]
    F --> G[graph.replay<br/>input_norm uint8→bf16 归一化 → RADIO ViT-H 32 层 → conv1/LN/conv2 1x4/LN + summary 投影]
    G --> H[默认 postprocess: scatter_output_slices clone]
    E --> H2[scatter 不 clone, 超大 storage 再 clone]
    H --> O[encoder_outputs 列表 → decoder cross-attention]
    H2 --> O
    E0 --> O
    subgraph 启动时捕获 largest-first
      K[path budgets = N 的整数倍<br/>默认配置下只有 N=3329 一档] --> L[prepare_encoder_cudagraph_capture_inputs<br/>zeros cdiv budget,N ×3×H×W<br/>dtype = input_norm.input_dtype or dtype]
      L --> M[encoder_cudagraph_forward 录制]
    end
```

### 3.3 关键实现细节

- **token 数**：`_num_image_tokens = (H/16) * ((W/16)//4) + 1`，即 neck 的 `conv2`（kernel/stride `(1,4)`）把宽度方向压缩 4 倍后的 patch token，加 1 个 summary token；与处理器的 `NemotronParseProcessingInfo.get_num_image_tokens()` 共用模块级 `_get_num_image_tokens()`（第二次复审时抽出）。2048×1664 画布下每图 128×104=13312 个 ViT patch，输出 128×26+1=3329 个 token。
- **budget**：`get_encoder_cudagraph_budget_range()` 返回 `(N, max(N, min(max_num_batched_tokens, max_model_len)))`，`max(...)` 保护 `max_model_len` 很小（如现有 e2e 测试的 1024）时不触发 manager 的 `min_budget > max_budget` 报错。path 设置 `min_token_budget=N` 后，manager 用 `_item_multiple_budgets(N, token_budgets[-1])` 生成 path budgets；`token_budgets[-1]` 受 `encoder_cudagraph_max_token_budget`（默认 5120）截断，所以默认只有 `[3329]` 一档，即只有单图 batch 走 graph（作者已在描述中写明，并用 `encoder_cudagraph_token_budgets=[3329,6658]` 验证了双图 replay）。
- **capture 输入**：`pixel_values` 为 `(cdiv(budget, N), 3, H, W)` 的零张量，dtype 取 `input_norm.input_dtype`（`FusedMMInputNorm` 为 `uint8`，`IdentityInputNorm` 为 `None` → 模型 dtype）。所有 budget 的 dtype/尾维一致，满足共享前缀 buffer 条件；replay 每次都提供 `pixel_values`，不会读到别的 budget 的残值。
- **graph forward 与 eager**：`encoder_cudagraph_forward`（:891-897）与 eager 的 `_process_image_input`（:714-718）都调用 `_encode_pixel_values()`（:720-723），graph 侧只多一次 `reshape(-1, D)`。RADIO 内部：位置编码在固定 `input_dims` 下是静态插值；`pack_uniform_batches` 时 `cu_seqlens` 由设备上的 `torch.arange` 生成、`max_seqlen` 留在 CPU，capture 中没有 host 同步。
- **StageMissingLayer**：encoder 被裁掉时 `modalities=[]`，manager 的 `capture()` 直接跳过，与 `phi4siglip` / `kanana_v_decide` 的写法一致。
- **测试 host 桩方法**（新提交）：main 上 `SupportsEncoderCudaGraph.get_max_frames_per_video` 仍是只有 `...` 的声明，类型检查器会把它当成抽象方法，因此测试 host 补了一个抛 `AssertionError` 的实现；manager 只读 `config.max_frames_per_video`，不会调用它。另一个桩 `get_mm_lora_token_counts` 在 `SupportsMultiModal` 上已有具体（抛 `NotImplementedError`）的默认实现，是否真的必要不确定，但只影响测试文件。

## 4. 涉及的技术原理 (Technical Principles)

**Nemotron-Parse 视觉编码器**：C-RADIO 系 ViT-H/16（hidden 1280，32 层）对固定 2048×1664 画布做 16×16 patch 切分，得到 128×104 个 patch token（外加 cls/register token），双向 attention 在整张图上进行。neck 部分先用 1×1 conv 把 1280 维降到 1024 并 LayerNorm，再用 `(1,4)` stride 的 conv 在宽度方向把每 4 个相邻 patch 合成 1 个 token（128×26），最后把 RADIO 的多 teacher summary 经 `sum_proj` 投影成 1 个 token 拼到末尾。输出作为 MBart decoder 的 cross-attention K/V，只在 prefill 第一步写入 KV cache。

**item 整数倍 budget**：固定尺寸 item 若走通用网格（1024 以下四分之一倍频程、1024–2560 每 128 一档、之后 1/8 倍频程），每档都会有 padding；声明 `min_token_budget` 后 manager 只为"1..16 张，再按 1/8 倍频程"的整数张数捕获，replay 永远零 padding。代价是上限仍受全局 `encoder_cudagraph_max_token_budget` 约束——对 3329 token 的大 item，默认 5120 的上限只容得下 1 张图。

**为什么这里没有加速**：replay 只省 host 侧 kernel launch 开销，GPU 计算量不变。ViT-H 在 13k token 上每层都是大 GEMM 与长序列 attention，作者实测单图 encoder 约 257 ms，launch 开销在其中可以忽略，所以 graph on/off 差异在 0.1 ms 以内；TTFT 在单请求、双并发、6 请求突发下也都相同。另外作者观察到 async scheduling 下 worker 每次 forward 只处理一页，所以即使打开双图 budget 也很少命中。这与设计文档"GPU-bound 时 graph 不会更快"的原则一致；对这个模型，encoder CG 的意义主要是 tracker 的覆盖完整性，而不是性能。

**encoder-decoder 路径**：V2 runner 的 `EncoderDecoderModelState` 与 decoder-only 模型共用 `EncoderRunner.execute_mm_encoder`，因此 manager 的创建门控（`not enforce_eager and cudagraph_mm_encoder and supports_encoder_cudagraph(model)`）与捕获时机都一样；encoder 输出不进 encoder cache，直接作为 `encoder_outputs` 传给 decoder。`cudagraph_mm_encoder` 在 main 上默认关闭，所以不开启时没有任何影响。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@shen-shanshan（2026-12-20，COMMENTED）**：两条 inline 意见——① 真实模型固定 2048×1664 画布、每图 3329 token，512/1024 的 benchmark 不代表真实情况，且默认 5120 上限下只有单图命中 graph，要求用真实 checkpoint 测并在描述里写明限制；② `get_input_modality` / `get_max_frames_per_video` 已不需要。
- **@shen-shanshan（2026-12-21）**：指出 `encoder_cudagraph_forward` 与 `_process_image_input` 重复、`_num_image_tokens` 与处理器公式重复，建议各抽一个 helper。作者在 `8be67aade3` 中照做并回复，已解决。
- **作者回复（2026-12-20）**：① 已换成 `NVIDIA-Nemotron-Parse-2.0` 真实画布数据，单图 encoder P50 257.36 ms（eager）vs 257.39 ms（replay），双图默认回退，显式捕获 6658 token 可 replay 但服务中多占 0.65 GiB 且无加速，因此保持默认不变，并问"是否接受作为 #38175 下的 opt-in 模型支持"；② 两个方法已在 `d800c14660` 删除，测试 host 只为 `ty` 保留一个 fail-fast 桩。两条均已处理；第 ① 条中作者的问题尚待 maintainer 回答。
- claude[bot] 因 fork PR 未运行；mergify 在 12-20 提示过 pre-commit 失败，新提交后 pre-commit 已通过。
- AI 代码预过滤：描述勾选 AI 辅助、提交信息含 Codex 共同作者。复审时重新核对了新提交（只删方法、加测试桩），capture / replay / eager 三条路径不变，未发现新的一致性问题。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 数值 | 低 | 两条路径代码逐行相同，replay 零 padding；真实 checkpoint 上 encoder 输出与生成结果完全一致 |
| 性能：无收益但占显存 | 低 | 实测无加速，默认单图 graph 约 0.76 GiB；`cudagraph_mm_encoder` 默认关闭，只有用户主动开启才付出。见「实测无加速，合入价值需要 maintainer 明确」 |
| 测试覆盖：CI 无真实模型路径 | 中 | 见「CI 仍缺少真实模型路径的 graph-vs-eager 用例」 |
| 兼容性：attention backend / TP | 低 | 单测 `TRITON_ATTN`、真实模型 `FLASH_ATTN` 已验证；`TORCH_SDPA` 未验证；TP 行为与 eager 相同 |

---

## 7. Review 意见 (Findings)

对照 vllm main `82a2e12f89`（PR 基于 `d1fcf9bb7c`，落后 388 个提交；其间只有 #64634 改同一张文档表、#74909 废弃 `compile_mm_encoder`，均不影响本 PR 的接口，三方合并无冲突）。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（与 main 签名一致：`path` / `axis_keys` / `values`） | ✅ |
| 固定尺寸 item 使用 `min_token_budget` | ✅ |
| 不实现已废弃/有默认值的方法 | ✅（复审时已删除） |
| eager / graph 共用实现 | ✅（第二次复审时抽出共用 helper） |
| 文档支持表（字母序、✅︎/❌︎、列数） | ✅ |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | — `vision_language_offline.py` 没有 Nemotron-Parse 的 runner，不适用 |
| `test_vit_cudagraph.py` case / 真实模型 e2e（CI） | ❌ |
| 单测（`test_encoder_cudagraph.py`） | ✅ 合成小模型 capture/replay/fallback |
| 真实 checkpoint 的 benchmark | ✅ 真实画布 encoder 延迟 + TTFT + 显存（结论：无加速） |
| 精度 | ✅ 真实 checkpoint graph on/off 输出完全一致（描述中，非 CI） |

| 意见类型 | 数量 |
|---------|------|
| 【测试】 | 2 |
| 【设计】 | 2 |

### ⚠️ 建议修复

**⚠️【测试】CI 仍缺少真实模型路径的 graph-vs-eager 用例**（旧 finding，🟡 部分解决） `[已验证]`
- **问题**：作者已在描述中贴出真实 checkpoint 的 graph-vs-eager 对比，证据充分；但这些脚本只在描述里，CI 中的覆盖仍然只有 `tests/v1/cudagraph/test_encoder_cudagraph.py` 的 2 层、随机权重、64×64 画布 host（budgets 手写为 `[5,10,20]`）。真实模型路径——3329 token 的单档 budget、`max_model_len=1024` 时 `max(min_budget, max_budget)` 的保护分支（`nemotron_parse.py:822-831`）、`EncoderDecoderModelState` 把 graph 输出交给 cross-attention——在 CI 中都没有用例。PR 没有修改 `tests/models/multimodal/generation/test_vit_cudagraph.py` 或 `test_nemotron_parse.py`。
- **影响**：今后 encoder-decoder runner 或 RADIO 塔的改动可能悄悄破坏这条 graph 路径，而 CI 不会报错；描述里的一次性验证无法防回归。
- **行动**：建议作者在 `test_nemotron_parse.py` 的 vLLM runner 上加一个 `compilation_config={"cudagraph_mm_encoder": True}` 的参数化，与 eager 对比 logprobs（该文件已有 `check_logprobs_close` 和 bbox token 掩码），或在 `test_vit_cudagraph.py` 加一个用 `dummy_hf_overrides` 减层的 case 并断言 graph 命中；必要时用 `max_model_len=1024` 同时覆盖上限保护分支。

### 📝 建议 / 备注

**📝【设计】实测无加速，合入价值需要 maintainer 明确**（旧 finding，❌ 未解决） `[已验证]`
- **问题**：作者的真实画布数据显示单图 encoder 257.36 vs 257.39 ms、TTFT 在三种负载下都相同，而默认配置下 graph 约占 0.76 GiB（显式双图 1.42 GiB）。作者在回复中直接问 maintainer 是否接受"opt-in、无加速"的支持。
- **影响**：`cudagraph_mm_encoder` 默认关闭，合入不影响默认用户；但文档表里的 ✅︎ 可能让用户以为打开它会有收益，结果只多占显存。
- **行动**：建议 review 时给出明确答复；若接受合入（与 tracker 对覆盖完整性的目标一致），建议作者在模型文件的注释或 PR 描述中写一句"大固定画布、GPU-bound，graph 不带来加速，主要为覆盖完整性"，方便后来者判断。

**📝【设计】encoder-decoder 模型的 budget 上限被 decoder 的 `max_model_len` 限制**（旧 finding，❌ 未解决） `[已验证]`
- **问题**：`get_encoder_cudagraph_budget_range()`（:822-831）沿用 decoder-only 模型的 `min(max_num_batched_tokens, max_model_len)`。Nemotron-Parse 的 encoder 输出只进 cross-attention，不占 decoder 上下文；`max_model_len` 小（现有 e2e 测试为 1024）时上限被压回单图，即使调高 `encoder_cudagraph_max_token_budget` 也捕获不到多图 graph，且没有提示。作者的 benchmark 为此把 `max_model_len` 设为 8192。
- **影响**：默认配置下结果相同（本来就被 5120 截断）；考虑到实测无加速，实际影响很小，主要是行为不直观。
- **行动**：建议作者至少加一行注释说明 `max(...)` 是为了兼容小 `max_model_len`，以及多图 graph 需要足够大的 `max_model_len`。

**📝【测试】单测细节**（旧 finding，🟡 部分解决） `[已验证]`
- **问题**：① `test_replay_matches_eager`（`test_encoder_cudagraph.py:2590`）仍用 `atol=2e-3, rtol=1.6e-2`，而作者在真实模型上测得 replay 与 eager 完全相同，回退用例也用的是 `atol=0`；② `get_encoder_cudagraph_item_specs` / `select_encoder_cudagraph_items` 的 `list` 分支（`nemotron_parse.py:838-857`）在固定尺寸下不会出现，出现了 `prepare_encoder_cudagraph_replay_buffers` 也会把 list 交给 manager 而报错；③ :2468 注释 `(64/16)*(64/64)+1` 应为 `(64/16)*((64/16)//4)+1`；④（已处理）backend 已在描述中说明。另外新增的 `get_mm_lora_token_counts` 桩（:2465）在 `SupportsMultiModal` 已有具体默认实现的情况下是否必要，值得确认。
- **影响**：宽松容差会掩盖 graph 与 eager 的小偏差；不可达分支让读者误以为支持 list 输入。
- **行动**：建议作者在零 padding 用例上改为 `atol=0, rtol=0`；删除 list 分支或改为断言；修正注释；确认 `get_mm_lora_token_counts` 桩是否可以去掉。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK** — 上次的两个主要问题已解决：多余的协议方法已删除，真实画布的 benchmark、显存与 graph-vs-eager 对比都很完整且如实（无加速）。实现本身正确，没有发现错误输出风险。合入前建议补上一个 CI 用例覆盖真实模型的 graph-vs-eager 路径（`test_nemotron_parse.py` 参数化或 `test_vit_cudagraph.py` 减层 case），并由 maintainer 明确是否接受这个无加速的 opt-in 支持；其余为小的单测清理。第二次复审时作者已抽出共用 helper，graph 与 eager 不会再分叉。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/v1/cudagraph/test_encoder_cudagraph.py:2557-2561` — ⚠️ comment

```text
Thanks for the real-checkpoint parity check in the description, but CI still only covers a 2-layer random host with hand-written budgets. Could you parametrize `tests/models/multimodal/generation/test_nemotron_parse.py` with `cudagraph_mm_encoder` on and compare logprobs against eager, or add a reduced-layer case to `test_vit_cudagraph.py`? That way regressions in the encoder-decoder runner path are caught.
```

**C2** `vllm/model_executor/models/nemotron_parse.py:803-819` — 📝 comment

```text
Thanks for the detailed real-canvas numbers. Since the encoder is GPU-bound at 2048x1664 and the graph costs about 0.76 GiB, I'm fine with this as opt-in support for coverage under #38175. Could you add a short comment here (or a note in the description) that no speedup is expected for this model, so users don't enable it for performance?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the quick updates. Sharing the token-count and encode helpers keeps the eager and graph paths in sync, and the real-canvas latency, TTFT, graph memory and exact graph-vs-eager parity make this easy to evaluate; the implementation looks correct. Since there is no measurable speedup, I think it is acceptable as opt-in support for coverage, with a short note saying so. Before merge, please add a CI case that runs the real model path with cudagraph_mm_encoder on and compares against eager. Tightening the unit-test tolerance would be a nice follow-up.
```
