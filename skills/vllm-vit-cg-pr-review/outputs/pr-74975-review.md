---
pr: 74975
repo: vllm-project/vllm
head_sha: 7784b65f8f1620aac4f90f4d119c8a7643464b10
verdict: needs-work
reviewed_at: 2026-12-20T02:10:15Z
skill: vllm-vit-cg-pr-review
main_sha: 4ad0b8659f
---

# PR #74975: [MM][CG] Support vision encoder CUDA graph for Nemotron-Parse

> **Author**: @Lei9Yang | **State**: OPEN（非 draft，尚无 maintainer review） | **Date**: 2026-12-16
> **Branch**: `feat/nemotron-parse-encoder-cudagraph` → `main` | **Labels**: documentation, nvidia
> **Changes**: +309 -2 lines across 3 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `4ad0b8659f`）。

---

## 1. 总结 (Summary)

本 PR 让 encoder-decoder 文档解析模型 Nemotron-Parse（`NemotronParseForConditionalGeneration`）实现 `SupportsEncoderCudaGraph`：输入归一化（`FusedMMInputNorm` / `IdentityInputNorm`）和整个 `RadioWithNeck`（32 层 RADIO ViT-H 加 conv/projection neck）一起录进同一张 CUDA graph，item 规格固定（每张图 `_num_image_tokens` 个输出 token），通过 `EncoderCudaGraphPathConfig(min_token_budget=_num_image_tokens)` 让 budget 恰好是图片张数的整数倍；MBart decoder 不受影响。capture / replay / eager 三条路径的计算一致，buffer dtype 处理（`uint8` 原始像素与 bf16 两种情况）也正确，没有发现会导致错误输出的问题。主要不足：性能数据来自合成小模型和真实模型不会出现的分辨率（真实 checkpoint 固定 2048×1664，默认配置下只捕获单图 graph）；没有真实 checkpoint 的 e2e / graph-vs-eager 覆盖；另外实现了两个 main 上已不需要的协议方法。

## 2. 背景与动机 (Background & Motivation)

属于 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项。Nemotron-Parse 的处理器把每张文档图放到固定画布 `config.image_size` 上（`_parse_and_validate_image_input` 用 `TensorSchema` 强制 `(B, 3, H, W)` 等于该尺寸），因此每张图的 encoder 输入形状和输出 token 数都固定，正好适合 main 上为固定尺寸 item 设计的"item 整数倍 budget"路径（#65084 → #65227 引入、DeepSeek-OCR / Step3-VL / LLaVA-OneVision 已在用）。同一 RADIO 塔的 sibling `Llama_Nemotron_Nano_VL`（`nemotron_vl.py`）已在 main 支持 encoder CG。

作者给出的验证：RTX PRO 5000 上 `test_encoder_cudagraph.py -k NemotronParse` 15 个用例通过（`TRITON_ATTN`、`VLLM_GPU_SYNC_CHECK=error`）；用 `vit_huge_patch16_224` 结构的 `RadioWithNeck` + `uint8` 输入做的微基准，在 512×512 与 1024×1024、bs=1/2 下加速 1.01–1.05×、`max_abs_diff=0`。描述勾选了 AI 辅助。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/nemotron_parse.py` (+139 -2) | 类继承 `SupportsEncoderCudaGraph`；新增 `_num_image_tokens` 属性与 10 个协议方法（config、budget range、item specs、select、capture inputs、replay buffers、graph forward、eager forward，以及多余的 `get_input_modality` / `get_max_frames_per_video`） |
| `tests/v1/cudagraph/test_encoder_cudagraph.py` (+169) | 用 2 层、随机权重、64×64 画布（5 token/图）的 `RadioWithNeck` 构造 host；host 侧测 config / item specs / select / capture dtype，GPU 侧测 budgets `[5,10,20]`、`max_batch_size=4` 下 1–4 张图的 replay 与 eager 对比，以及 5 张图的整体 eager 回退 |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表新增 `NemotronParseForConditionalGeneration` 行（字母序正确，Image ✅︎ / Video ❌︎ / Multi-Path ❌︎） |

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

- **token 数**：`_num_image_tokens = (H/16) * ((W/16)//4) + 1`，即 neck 的 `conv2`（kernel/stride `(1,4)`）把宽度方向压缩 4 倍后的 patch token，加 1 个 summary token；与处理器的 `NemotronParseProcessingInfo.get_num_image_tokens()` 公式相同（两处各写一份）。真实 checkpoint `nvidia/NVIDIA-Nemotron-Parse-v1.2` 的 `image_size=[2048, 1664]`、`patch_size=16`，每图 128×104=13312 个 ViT patch，输出 128×26+1=3329 个 token。
- **budget**：`get_encoder_cudagraph_budget_range()` 返回 `(N, max(N, min(max_num_batched_tokens, max_model_len)))`，`max(...)` 保护 `max_model_len` 很小（如现有 e2e 测试的 1024）时不触发 manager 的 `min_budget > max_budget` 报错。path 设置 `min_token_budget=N` 后，manager 用 `_item_multiple_budgets(N, token_budgets[-1])` 生成 path budgets；`token_budgets[-1]` 受 `encoder_cudagraph_max_token_budget`（默认 5120）截断，所以 N=3329 时默认只有 `[3329]` 一档，即只有单图 batch 走 graph。
- **capture 输入**：`pixel_values` 为 `(cdiv(budget, N), 3, H, W)` 的零张量，dtype 取 `input_norm.input_dtype`（`FusedMMInputNorm` 为 `uint8`，`IdentityInputNorm` 为 `None` → 模型 dtype）。所有 budget 的 dtype/尾维一致，满足共享前缀 buffer 条件；replay 每次都提供 `pixel_values`，不会读到别的 budget 的残值。
- **graph forward 与 eager**：`encoder_cudagraph_forward` 与 eager 的 `_process_image_input` 逐行相同（`input_norm(pixel_values.flatten(1), dtype)` → `encoder(flat.view(shape))`），只多一次 `reshape(-1, D)`。RADIO 内部：位置编码在固定 `input_dims` 下是静态插值；`pack_uniform_batches` 时 `cu_seqlens` 由设备上的 `torch.arange` 生成、`max_seqlen` 留在 CPU，capture 中没有 host 同步。
- **StageMissingLayer**：encoder 被裁掉时 `modalities=[]`，manager 的 `capture()` 直接跳过，与 `phi4siglip` / `kanana_v_decide` 的写法一致。

## 4. 涉及的技术原理 (Technical Principles)

**Nemotron-Parse 视觉编码器**：C-RADIO 系 ViT-H/16（hidden 1280，32 层）对固定 2048×1664 画布做 16×16 patch 切分，得到 128×104 个 patch token（外加 cls/register token），双向 attention 在整张图上进行。neck 部分先用 1×1 conv 把 1280 维降到 1024 并 LayerNorm，再用 `(1,4)` stride 的 conv 在宽度方向把每 4 个相邻 patch 合成 1 个 token（128×26），最后把 RADIO 的多 teacher summary 经 `sum_proj` 投影成 1 个 token 拼到末尾。输出作为 MBart decoder 的 cross-attention K/V，只在 prefill 第一步写入 KV cache。

**item 整数倍 budget**：固定尺寸 item 若走通用网格（1024 以下四分之一倍频程、1024–2560 每 128 一档、之后 1/8 倍频程），每档都会有 padding；声明 `min_token_budget` 后 manager 只为"1..16 张，再按 1/8 倍频程"的整数张数捕获，replay 永远零 padding。代价是上限仍受全局 `encoder_cudagraph_max_token_budget` 约束——对 3329 token 的大 item，默认 5120 的上限只容得下 1 张图。

**Graph 何时更快**：replay 只省 host 侧 kernel launch 开销，GPU 计算量不变。ViT-H 在 13k token 上每层的 attention 与 MLP 都是大 GEMM，单图 encoder 时间在数十到上百毫秒量级，launch 开销占比很小；作者在 1024×1024（约 4k patch）已只测到 1.01×，到真实 2048×1664 画布收益预计更接近 1.0×。这类 OCR 模型更可能的价值是在小 batch 时稳定 encoder 延迟，而不是吞吐。

**encoder-decoder 路径**：V2 runner 的 `EncoderDecoderModelState` 与 decoder-only 模型共用 `EncoderRunner.execute_mm_encoder`，因此 manager 的创建门控（`not enforce_eager and cudagraph_mm_encoder and supports_encoder_cudagraph(model)`）与捕获时机都一样；encoder 输出不进 encoder cache，直接作为 `encoder_outputs` 传给 decoder。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 暂无 maintainer review 与 inline 评论。claude[bot] 因 fork PR 未运行；mergify 只贴了文档预览链接。
- CI：`pre-run-check` 失败是未加 `ready` 标签的门禁，与代码无关；readthedocs 失败未能确认原因，本 PR 的文档改动只有一行表格，暂不归因于本 PR。GitHub 显示可合并（mergeable），PR 基线 `d1fcf9bb7c` 之后 main 上只有一个只改 docstring 的提交触及这些文件，没有接口漂移。
- AI 代码预过滤命中 3 项（描述勾选 AI 辅助、只有合成模型的单一类型 benchmark、实现了已废弃的协议方法），属于"AI 代码风险升高"。为此逐项核对了 capture / replay / eager 三条路径、buffer dtype 与共享前缀约束，未发现一致性问题。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 数值 | 低 | 两条路径代码逐行相同，capture 内无 host 同步，replay 零 padding；GPU 单测覆盖 bf16 / uint8 两种输入 |
| 性能：收益未在真实形状上证明 | 中 | 见「benchmark 没有用真实 checkpoint 与真实分辨率」 |
| 测试覆盖：无真实 checkpoint e2e | 中 | 见「缺少真实 checkpoint 的 e2e / graph-vs-eager 覆盖」 |
| 可维护性：多余接口与重复实现 | 低 | 见「`get_input_modality` / `get_max_frames_per_video` 不需要」与「graph forward 与 `_process_image_input` 两份代码」 |
| 兼容性：attention backend / TP | 低 | 只测了 `TRITON_ATTN`；RADIO 在 `TORCH_SDPA` 下不打包、走普通 batched attention，capture 理论上可行但未验证；TP 行为与 eager 相同，本 PR 未改变 |
| 显存 | 低 | 默认只捕获 1 张 graph（单图 3329 token），graph pool 约为一次 ViT-H 13k token 前向的激活峰值，未报告实测值 |

---

## 7. Review 意见 (Findings)

对照 vllm main `4ad0b8659f`（PR 基于 `d1fcf9bb7c`，落后 320 个提交，其间无 encoder CG 接口变更）。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（与 main 签名一致：`path` / `axis_keys` / `values`） | ✅ |
| 固定尺寸 item 使用 `min_token_budget` | ✅ |
| 不实现已废弃/有默认值的方法 | ❌ 多了 `get_input_modality`、`get_max_frames_per_video` |
| eager / graph 共用实现 | ⚠️ 计算相同但是两份代码 |
| 文档支持表（字母序、✅︎/❌︎、列数） | ✅ |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | — `vision_language_offline.py` 没有 Nemotron-Parse v1 的 runner，不适用 |
| `test_vit_cudagraph.py` case / 真实 checkpoint e2e | ❌ |
| 单测（`test_encoder_cudagraph.py`） | ✅ 合成小模型 capture/replay/fallback |
| 真实 checkpoint 的 benchmark | ❌ 只有合成 `RadioWithNeck`，分辨率不是真实画布 |
| 精度 | ❌ 无真实模型的 graph on/off 输出对比 |

| 意见类型 | 数量 |
|---------|------|
| 【性能】 | 1 |
| 【测试】 | 2 |
| 【接口同步】 | 1 |
| 【可维护性】 | 1 |
| 【设计】 | 1 |

### ⚠️ 建议修复

**⚠️【性能】benchmark 没有用真实 checkpoint 与真实分辨率，默认配置下只有单图走 graph** `[已验证]`
- **问题**：描述中的数据来自 `vit_huge_patch16_224` 结构的合成 `RadioWithNeck`，分辨率是 512×512 和 1024×1024。但 Nemotron-Parse 的输入形状被 `_parse_and_validate_image_input`（`nemotron_parse.py:697-704`）固定为 `config.image_size`；`nvidia/NVIDIA-Nemotron-Parse-v1.2` 是 2048×1664，即每图 13312 个 ViT patch、3329 个输出 token，描述里的两种分辨率在生产中都不会出现。另外，`_num_image_tokens=3329` 时，path budgets 由 `_item_multiple_budgets(3329, token_budgets[-1])` 生成，而 `token_budgets[-1]` 被默认 `encoder_cudagraph_max_token_budget=5120` 截断，所以默认只捕获 `[3329]` 一档，2 张及以上的 batch 全部 eager。描述中"captures exact image-count multiples"在默认配置下实际只有 1 张。
- **影响**：作者自己在 1024×1024 已只测到 1.01×，真实画布更加 GPU-bound，收益可能测不出来，而 graph 会额外占用一次 13k token ViT-H 前向的 pool 显存。没有真实形状的数据，reviewer 无法判断这个集成是否值得维护。
- **行动**：建议作者用真实 checkpoint、默认 budget 测 graph on/off 的 encoder 延迟（例如 `vllm bench mm-processor --model nvidia/NVIDIA-Nemotron-Parse-v1.2 --dataset-name random-mm` 并把图片尺寸设为真实画布，或用 `vllm bench serve` 报 TTFT），同时给出单图与多图（调高 `encoder_cudagraph_max_token_budget` 后）两种情况和 graph 显存占用，并在描述中说明默认只有单图会命中 graph。

**⚠️【测试】缺少真实 checkpoint 的 e2e / graph-vs-eager 覆盖** `[已验证]`
- **问题**：新增测试全部在 `tests/v1/cudagraph/test_encoder_cudagraph.py`，用 2 层、随机权重、64×64 画布（5 token/图）的 host，且 budgets 是手写的 `[5,10,20]`。真实模型的路径——3329 token 的单档 budget、`max_model_len=1024` 时 `max(min_budget, max_budget)` 的保护分支、`EncoderDecoderModelState` 把 graph 输出交给 cross-attention——在 CI 中都没有覆盖。`tests/models/multimodal/generation/test_vit_cudagraph.py` 没有新增 case，现有的 `tests/models/multimodal/generation/test_nemotron_parse.py` 也没有开启 `cudagraph_mm_encoder` 的变体。tracker 的集成流程第 2、4 步（e2e 与 CI）尚未完成。
- **影响**：单测证明了 manager 与模型协议能配合，但不能证明真实 32 层模型在真实画布和真实 budget 下与 eager 输出一致，也不能保证 encoder-decoder runner 的后续改动不会悄悄破坏这条路径。
- **行动**：建议作者在 `test_vit_cudagraph.py` 加一个 Nemotron-Parse case（用 `image_prompt` 指定 `</s><s><predict_bbox>...` prompt、断言 graph 命中），或在 `test_nemotron_parse.py` 加 `compilation_config={"cudagraph_mm_encoder": True}` 的参数化，与 eager 对比 logprobs；如果显存紧张，可参照其他模型用 `hf_overrides=dummy_hf_overrides` 减少层数。并在描述中贴一次真实 checkpoint graph on/off 的文本输出对比。

**⚠️【接口同步】`get_input_modality` 与 `get_max_frames_per_video` 不需要实现** `[已验证]`
- **问题**：`nemotron_parse.py:820-824` 实现了 `get_input_modality()`（恒返回 `"image"`）和 `get_max_frames_per_video()`（恒返回 1）。main 上协议的 `get_input_modality` 默认就返回 `"image"`（#44484）；`max_frames_per_video` 已改为 `EncoderCudaGraphConfig` 字段，默认 1（#41234），manager 只读 `self.config.max_frames_per_video`，在 `vllm/v1/worker/encoder_cudagraph.py` 中不会调用 `get_max_frames_per_video`。同塔 sibling `nemotron_vl.py` 也没有实现这两个方法。
- **影响**：死代码，并会让后来者以为 manager 依赖这两个方法；@shen-shanshan 在 #41992 等多个 PR 里都要求删除同类代码。
- **行动**：建议作者删除这两个方法。

### 📝 建议 / 备注

**📝【可维护性】graph forward 与 eager `_process_image_input` 是两份相同代码，token 公式也与处理器重复** `[已验证]`
- **问题**：`encoder_cudagraph_forward`（`nemotron_parse.py:895-904`）复制了 `_process_image_input`（:712-719）的三行计算；`_num_image_tokens`（:795-799）复制了 `NemotronParseProcessingInfo.get_num_image_tokens()`（:377-382）的公式。sibling `nemotron_vl.py` 的 graph 与 eager 路径共用同一个 `extract_feature()`。
- **影响**：今后若有人改 eager 路径（例如换 input norm 的调用方式或 neck 输出），graph 路径可能漏改，两者悄悄分叉；token 公式分叉则会让 `EncoderItemSpec.output_tokens` 与处理器插入的 placeholder 数不一致。
- **行动**：建议作者把 `input_norm + encoder` 抽成一个 helper，`_process_image_input` 与 `encoder_cudagraph_forward` 都调用它（`encoder_eager_forward` 也可直接复用）；token 公式抽成模块级函数，处理器与模型共用。

**📝【设计】encoder-decoder 模型的 budget 上限被 decoder 的 `max_model_len` 限制** `[已验证]`
- **问题**：`get_encoder_cudagraph_budget_range()`（:826-835）沿用 decoder-only 模型的 `min(max_num_batched_tokens, max_model_len)`。Nemotron-Parse 的 encoder 输出只进 cross-attention，不占 decoder 上下文；用户常把 `max_model_len` 设得很小（现有 e2e 测试为 1024）。这时上限被 `max(min_budget, ...)` 压回单图，即使调高 `encoder_cudagraph_max_token_budget` 也捕获不到多图 graph，而且不会有任何提示。
- **影响**：默认配置下结果相同（本来就被 5120 截断），但多图 graph 的开关和 decoder 长度耦合在一起，行为不直观。
- **行动**：建议 review 时追问：对 encoder-decoder 模型，上限是否只用 `max_num_batched_tokens`（即 encoder 计算预算 `max_num_encoder_input_tokens`）更合适；至少加一行注释说明 `max(...)` 是为了兼容小 `max_model_len`。

**📝【测试】单测细节** `[已验证]`
- **问题**：① `test_replay_matches_eager`（`test_encoder_cudagraph.py:2584`）使用 `atol=2e-3, rtol=1.6e-2`，而描述称 `max_abs_diff=0`、replay 又是零 padding 的精确 budget，回退用例用的是 `atol=0`；② `get_encoder_cudagraph_item_specs` / `select_encoder_cudagraph_items` 的 `list` 分支（:839-861）在固定尺寸下不会出现（`group_and_batch_mm_kwargs` 会把同形状张量堆叠成一个张量），即使出现，`prepare_encoder_cudagraph_replay_buffers` 也会把 list 交给 manager 的 `src.ndim`，直接报错；③ :2462 注释 `(64/16)*(64/64)+1` 应为 `(64/16)*((64/16)//4)+1`；④ 只在 `TRITON_ATTN` 下验证过。
- **影响**：宽松容差会掩盖 graph 与 eager 之间的小偏差；不可达分支会让读者误以为支持 list 输入。
- **行动**：建议作者在零 padding 用例上尝试 `atol=0, rtol=0`（若因 cuBLAS 算法选择确实不相等，在注释中说明）；删除 list 分支或改为断言；修正注释；在描述中写明测过的 `--mm-encoder-attn-backend`。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK** — 实现本身正确：capture / replay / eager 计算一致，`uint8` 与 bf16 两种 buffer dtype、共享前缀 buffer 约束和 item 整数倍 budget 都处理得当，没有发现会导致错误输出的问题。合入前需要：用真实 checkpoint 与真实 2048×1664 画布给出 graph on/off 数据（并说明默认只有单图命中 graph）、补上真实 checkpoint 的 e2e graph-vs-eager 覆盖，并删除两个多余的协议方法。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/models/nemotron_parse.py:812-817` — ⚠️ comment

```text
I suppose the benchmark in the description doesn't reflect the real model: Nemotron-Parse always feeds the fixed `config.image_size` canvas (2048x1664 for v1.2), i.e. 13312 ViT patches and 3329 output tokens per image, so 512x512 / 1024x1024 never reach the encoder in practice. Also, with `min_token_budget=3329` the path budgets are capped by the default `encoder_cudagraph_max_token_budget=5120`, so only the single-image budget is captured and every multi-image batch runs eagerly. Could you measure graph on/off encoder latency with the real checkpoint at the real canvas (e.g. `vllm bench mm-processor --dataset-name random-mm`), for one image and for a raised budget cap, and report the graph memory? Please also mention in the description that only single-image batches hit the graph by default.
```

**C2** `tests/v1/cudagraph/test_encoder_cudagraph.py:2551-2560` — ⚠️ comment

```text
These unit tests are useful, but they only use a 2-layer, randomly initialized encoder on a 64x64 canvas with hand-written budgets. The real path (3329-token budget, the small `max_model_len` guard, and the encoder-decoder model state passing graph outputs to cross-attention) is not covered anywhere. Could you add a Nemotron-Parse case to `tests/models/multimodal/generation/test_vit_cudagraph.py`, or parametrize `tests/models/multimodal/generation/test_nemotron_parse.py` with `cudagraph_mm_encoder` on and compare against eager? Dummy weights with fewer layers are fine if memory is a concern. A graph on/off output comparison with the real checkpoint in the description would also help.
```

**C3** `vllm/model_executor/models/nemotron_parse.py:820-824` — ⚠️ comment

```text
These two methods are not needed anymore. `get_input_modality` already defaults to "image" for image-only models since #44484, and `max_frames_per_video` is now a field of `EncoderCudaGraphConfig` (default 1) since #41234; the manager never calls `get_max_frames_per_video`. Could you remove them? FYI, the RADIO-based `nemotron_vl.py` doesn't implement them either.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the Nemotron-Parse integration. Using min_token_budget for the fixed-size images is the right fit, and the capture buffer dtype handling for uint8 inputs looks correct; graph and eager compute the same thing. Before merge: please measure graph on/off with the real checkpoint at the real 2048x1664 canvas, noting that only single-image batches hit the graph under the default 5120 budget cap; add a real-checkpoint e2e graph-vs-eager test; and drop get_input_modality and get_max_frames_per_video, which main no longer needs. Changes needed before merge.
```
