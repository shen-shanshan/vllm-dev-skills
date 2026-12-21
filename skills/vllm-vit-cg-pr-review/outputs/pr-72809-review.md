---
pr: 72809
repo: vllm-project/vllm
head_sha: 049b7ac44a20d7debe925b6e68d7919aa50505d5
verdict: needs-work
reviewed_at: 2026-12-21T07:40:10Z
skill: vllm-vit-cg-pr-review
main_sha: c87c644b40
---

# PR #72809: [MM][CG] Add encoder CUDA graph support for Eagle2.5-VL

> **Author**: @ForsakenDelusion | **State**: OPEN（非 draft，等待 maintainer 再次 review 并批准 CI） | **Date**: 2026-12-08（最近更新 2026-12-20）
> **Branch**: `feat/eagle25-encoder-cudagraph` → `main` | **Labels**: documentation, speculative-decoding, multi-modality, nvidia
> **Changes**: +429 -4 lines across 4 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `c87c644b40`）。

---

## 复审说明 (Re-review Notes)

上次 review：head `08751e6c39`，对照 main `4ad0b8659f`，结论 ⚠️ NEEDS WORK。本次：head `049b7ac44a`，对照 main `c87c644b40`。

**自上次 review 以来的变化**

- 新增 1 个提交 `049b7ac44a`（"Address review: declare 256-token tile path and drop unused method"，+16 -7，2 个文件）：
  - `eagle2_5_vl.py`：`get_encoder_cudagraph_config()` 新增 `paths={"default": EncoderCudaGraphPathConfig(min_token_budget=self.num_image_token)}`；删除 `get_max_frames_per_video()`。
  - `test_vit_cudagraph.py`：预算从 `[8, 16]` 改为 `[16]`，并断言 `paths["default"].min_token_budget == num_image_token` 与 `mgr.path_token_budgets == {"default": [4, 8, 12, 16]}`。
- maintainer @shen-shanshan 于 12-20 发了 2 条 inline 评论（`min_token_budget`、删除未使用方法），作者均已在 `049b7ac44a` 中处理并回复；上次报告中"head 上补验证"的评论没有发出。
- PR 描述更新了 Modifications 与 provenance 说明（提到 26 → 16 个 budget），但所有真实权重结果、GPU 单测和显存数字仍来自 `a168b4c7`，没有在新 head 上重跑。
- main 前进到 `c87c644b40`（PR base `2ad1e9531b` 落后 563 个提交）。其间合入的同族 Intern-S1（#64634）也用了 `min_token_budget=self.num_image_token`，Eagle 现在与它一致；与 main 的三个共同修改文件（文档表、example、`test_vit_cudagraph.py`）均可自动合并，无冲突。Buildkite 尚未运行（只有 DCO / docs / Summary 等 4 项检查，全部通过；上次失败的 readthedocs 现已通过）。

**旧意见处理情况**

| # | 旧意见 | 状态 | 证据（head `049b7ac44a`） |
|---|--------|------|------|
| 1 | ⚠️ 固定 256 token tile 应使用 `min_token_budget` path 配置 | ✅ 已解决 | `eagle2_5_vl.py:483-487` 声明 path；`test_vit_cudagraph.py:1701,1733` 断言精确倍数预算。显存数字未重测，另列为新意见 |
| 2 | ⚠️ 真实权重结果来自 #72703 之前的 commit，head 默认 uint8 路径缺少验证 | ❌ 未解决 | 描述仍写明全部结果在 `a168b4c7` 上测得；head 默认路径仍为 uint8 buffer（`eagle2_5_vl.py:582`） |
| 3 | ⚠️ `get_max_frames_per_video()` 不会被调用，应删除 | ✅ 已解决 | 方法已删除（原 `:482-483`），config 之后直接是 `get_encoder_cudagraph_budget_range`（`:490`） |
| 4 | 📝 单测声称覆盖 uint8 / bfloat16，CI 实际只跑 uint8 | ❌ 未解决 | `test_vit_cudagraph.py:1655-1662` 仍未传 `mm_device_do_normalize`；描述仍写"`uint8` / `bfloat16` `input_norm` dtypes" |
| 5 | 📝 没有 `MODEL_CONFIGS` 端到端 case，DP 模式未测 | ❌ 未解决 | 无变化（可接受，checkpoint 需授权） |
| 6 | 📝 收益区间与显存代价可写进设计文档 | ❌ 未解决 | `docs/design/cuda_graphs_multimodal.md` 只有表格行（可选，可放后续 PR） |

---

## 1. 总结 (Summary)

本 PR 让 Eagle2.5-VL（`Eagle2_5_VLForConditionalGeneration`，SigLIP-SO400M 视觉塔 + pixel shuffle + `mlp1` 投影 + Qwen2 语言模型）实现 `SupportsEncoderCudaGraph`。做法与 main 上的 InternVL / Intern-S1 同构：每个 448×448 tile 固定输出 256 token，整个 `extract_feature()`（SigLIP 全部层 + pixel shuffle + `mlp1`）进入 graph，唯一的 graph buffer 是 `pixel_values_flat`；最新提交声明了 `min_token_budget=256` 的 default path，budget 变成 1..16 个 tile 的精确倍数（max_model_len=4096 时 16 个 graph，不再有永远不回放的 graph）。输入解析与按图切分留在 graph 外，由默认 `scatter_output_slices` 完成；PP 缺层、视觉/投影权重被 CPU offload、动态 FP8 attention scale 时关闭 graph。实现正确，capture / replay / eager 三条路径一致，上次的两条代码意见都已处理；剩下的问题是验证：所有真实权重结果和显存数字仍来自 #72703 合入前、且使用旧 budget 网格的 commit，head 的默认路径（uint8 输入 + graph 内归一化 + 新 budget）还没有运行结果。

## 2. 背景与动机 (Background & Motivation)

属于 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项。Eagle2.5-VL 复用 InternVL 的处理器（`BaseInternVLProcessingInfo` / `BaseInternVLMultiModalProcessor`，动态 tile + thumbnail），因此作者参照 InternVL 的集成（#41759）和 LLaVA-OneVision（#57379）的固定 tile path 写法，并参照 Phi-4-reasoning-vision（SigLIP 系）的保护条件（PP / CPU offload / 动态 FP8）与 checkpoint-free 单测写法。

作者给出的结论（RTX 4090，`nvidia/Eagle2.5-8B` BF16，TP1，均在 `a168b4c7` 上测得）：
- encoder 延迟：1 tile 时 Mean −17.0%、P99 −22.5%（FLASH_ATTN）；2–3 tile 约 −3%；≥5 tile 基本持平（−0.4% 到 +0.9%）。
- `vllm bench mm-processor`（random-mm，50% 448×448 + 50% 896×448）：`encoder_forward_ms` Mean −7.1%、Median −17.7%。
- `vllm bench serve`（random-mm）：1 tile、c=1 的 TTFT −6.7%；c≥4 或混合尺寸时基本持平。
- 精度：ChartQA 100 条 token 完全一致（25/100 → 25/100），FLASH_ATTN 下 encoder 输出 `max_abs_diff = 0.0`，TRITON_ATTN 12/12 token 一致。
- 代价：graph 显存增加约 0.46–1.03 GiB（17–28 个 graph），1 tile serving 的 KV cache 从 91,136 降到 82,944 token。

需要注意：`08751e6c` 只是 rebase 到 #72703 之后并改了单测输入 dtype，`049b7ac4` 改了 budget 配置；这两个提交都没有新的运行结果，描述中的 graph 数量与显存仍是旧通用网格下的测量值。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/eagle2_5_vl.py` (+203 -4) | 类继承 `SupportsEncoderCudaGraph`；缓存 `self.image_size`（遵循 `force_image_size`）；新增 8 个协议方法：`get_encoder_cudagraph_config`（含 PP / CPU offload / 动态 FP8 保护，default path `min_token_budget=256`）、`get_encoder_cudagraph_budget_range`（min=256）、`get_encoder_cudagraph_item_specs`、`select_encoder_cudagraph_items`、capture / replay / graph forward / eager forward |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+224) | 新增 `test_eagle2_5_vl_encoder_cudagraph`：tmp 目录生成 tiny 配置（64×64 tile，4 token/tile），默认 backend + TRITON_ATTN 各跑一遍：断言 path budget 为 `[4, 8, 12, 16]`、[1, 3] tile 多图 batch、先大后小验证共享前缀 buffer 与输出不别名、5 tile 超预算回退 eager、`image_embeds` 绕过、CPU offload 后 `modalities == []` |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表新增 `Eagle2_5_VLForConditionalGeneration` 行（Image ✅︎ / Video ❌︎ / Multi-Path ❌︎） |
| `examples/generate/multimodal/vision_language_offline.py` (+1) | `MODELS_SUPPORT_VIT_CUDA_GRAPH` 追加 `"eagle2_5"`（`run_eagle2_5` 未写死 `enforce_eager`，开关有效） |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[图片 batch<br/>pixel_values_flat + image_num_patches] --> B{manager.supports_batch<br/>image 且无 image_embeds?}
    B -- 否 --> X[embed_multimodal 原 eager 路径]
    B -- 是 --> C[get_encoder_cudagraph_item_specs<br/>每图 n 个 tile → n×256 token]
    C --> D{图片数 ≤ max_batch_size<br/>且总 token ≤ 最大 budget?}
    D -- 否 --> E[encoder_eager_forward<br/>extract_feature 全量]
    D -- 是 --> F[select_encoder_cudagraph_items<br/>按 token 降序重排 tile]
    F --> G[replay_buffers: pixel_values_flat]
    G --> H[拷入共享前缀 buffer<br/>恰好 k 个 tile 的 budget，无 tile 级 padding]
    H --> I[graph.replay<br/>input_norm → SigLIP 27 层 → pixel shuffle → mlp1]
    I --> J[默认 postprocess<br/>scatter_output_slices clone=True]
    E --> J
    subgraph 启动时捕获 largest-first
      K[path budget = k×256<br/>k=1..16，之后 1/8 倍频程] --> L[capture_inputs<br/>zeros k × 3 × 448 × 448<br/>dtype = uint8 或模型 dtype]
      L --> M[encoder_cudagraph_forward 录制]
    end
```

```mermaid
graph LR
    subgraph get_encoder_cudagraph_config
      Q1{vision_model 或 mlp1<br/>是 StageMissingLayer?} -- 是 --> Z[modalities = 空<br/>不捕获]
      Q1 -- 否 --> Q2{参数全在加速器上<br/>且无动态 FP8 scale?}
      Q2 -- 否 --> Z
      Q2 -- 是 --> Y[modalities = image<br/>buffer_keys = pixel_values_flat<br/>paths.default.min_token_budget = 256]
    end
```

### 3.3 关键实现细节

- **graph 内容**：`encoder_cudagraph_forward` 与 `encoder_eager_forward` 都直接调用同一个 `extract_feature()`，再 `view(-1, text_hidden_size)`（`eagle2_5_vl.py:611-627`）；eager 原路径 `_process_image_input` 也是 `extract_feature()` + 按 `num_patches × 256` 切分。三条路径共用同一实现。
- **budget**：manager 先由 `get_encoder_cudagraph_budget_range()`（min=256，max=`min(max_num_batched_tokens, max_model_len)`）得到通用网格，只用它的最大值作为上限；default path 声明了 `min_token_budget=256`，main 的 `_item_multiple_budgets` 生成 1..16 个 tile 的精确倍数，之后按 1/8 倍频程增长。最大 budget 为 4096 / 8192 / 16384 时分别是 16 / 23 / 30 个 graph（旧网格为 26 / 28 / 更多）。`max_batch_size` 仍由通用网格推出（4096 时为 16）。
- **输入 dtype**：capture buffer 的 dtype 取 `vision_model.vision_model.input_norm.input_dtype or dtype`（`:582`）。默认开启 `mm_device_do_normalize`（#72703）时为 uint8，归一化在 graph 内的 `FusedMMInputNorm` 完成；关闭时为模型 dtype。与 InternVL 一致。
- **padding**：现在 batch 总是恰好落在 `k×256` 的 budget 上，不再有 tile 级 padding；SigLIP 是按 batch 维计算的普通 attention（`cu_seqlens=None`），每个 tile 独立，默认 postprocess 只取前 `sum(output_tokens)` 行。
- **select**：`image_num_patches` 在处理器中是 `keep_on_cpu=True`，`.tolist()` 不触发 D2H；全量有序时直接返回原 dict，否则按累积 tile 偏移 `torch.cat` 切片。
- **保护条件**：与 Phi-4 SigLIP 一致。PP 缺层分支（`:461-465`）返回的 config 没有声明 path，但此时 `modalities=[]`，manager 不会捕获，无影响。

## 4. 涉及的技术原理 (Technical Principles)

**Eagle2.5-VL 视觉编码器**：图片先按 InternVL 风格的动态分辨率切成若干 448×448 tile（多 tile 时额外加一张 thumbnail），所有 tile 拼成 `pixel_values_flat: [num_tiles, 3, 448, 448]`，`image_num_patches` 记录每张图的 tile 数。每个 tile 经 SigLIP-SO400M（patch 14 → 32×32=1024 patch，27 层）得到 1024 个特征，pixel shuffle（`downsample_ratio=0.5`）合并为 256 个 token，再经 `LayerNorm → Linear → GELU → Linear` 投影到 LLM hidden size。每个 tile 的输出 token 数恒为 256，只有 tile 数是动态的。

**固定尺寸 item 的 path budget**：manager 为每个 budget 捕获一张 graph（largest-first，同一 path 的所有 budget 共享最大尺寸 buffer 的前缀视图），运行时回放能装下 batch 的最小 budget。对每个 item 都是 256 整数倍的模型，通用网格里的 320/384/448 等 budget 只能装 1 个 tile，永远不会被选中；`EncoderCudaGraphPathConfig(min_token_budget=256)` 让 budget 直接按 item 个数生成，去掉这些冗余 graph，同时小 batch 没有 tile 级 padding。DeepSeek-OCR、LLaVA-OneVision、Intern-S1 在 main 上都用这个写法。

**Graph 何时更快**：replay 只省 host 侧 kernel launch 时间。1 tile 时 SigLIP 27 层的小 kernel launch 开销占比高，收益最大；≥5 tile 时 GPU 计算占主导，graph 与 eager 持平。Eagle 的动态 tiling 对常见非方形或较大图片通常会产生 ≥5 个 tile，因此真实负载中的收益集中在小图、低并发场景。

**在 graph 内做设备侧归一化**：开启 `mm_device_do_normalize` 后，uint8 原始像素直接传到 GPU，`FusedMMInputNorm` 在 SigLIP 前完成 `x/255 → (x−mean)/std`。它在 graph 内运行，capture buffer 必须是 uint8。

## 5. 评论区讨论亮点 (Discussion Highlights)

- @shen-shanshan（12-20）：review body "the integration follows InternVL nicely"，两条 inline：声明 256-token tile path（参照 #57379）、删除未使用的 `get_max_frames_per_video()`。作者在 `049b7ac4` 中都已处理，并在单测中加了 `path_token_budgets` 断言；作者同时请求批准 CI 运行。
- claude[bot] 因 fork PR 未运行，Copilot 因配额不足未运行；mergify 只发了文档预览链接。
- 描述写得完整：按 tile 数分档的 encoder 延迟、`mm-processor` 与 `bench serve` 两种真正把图片送进 encoder 的 benchmark、ChartQA token 对比与 encoder bit-exact 对比，并说明了显存代价和"何时不划算"。描述声明使用了 AI 辅助；结构验证未发现幻觉接口或孪生分歧。
- CI：目前只有 DCO / docs / Summary / Meta 4 项检查，全部通过；Buildkite（包含本 PR 新增的 `core_model` 单测）还没有运行。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 数值 | 低 | 三条路径共用 `extract_feature()`；tile 是独立 batch 元素；默认 postprocess 带 clone，单测验证了输出不别名 |
| 测试覆盖：head 的默认路径缺少真实权重证据 | 中 | 见「真实权重结果均来自 #72703 合入前的 commit」 |
| 性能 / 显存：描述中的数字已过时 | 低 | 见「描述中的 graph 数量与显存仍是旧网格的测量值」 |
| 性能：冗余 graph | 已解决 | `min_token_budget` path 已声明 |
| 兼容性：attention backend | 低 | 验证了 FLASH_ATTN、TRITON_ATTN；TORCH_SDPA 在 batched 路径无 host 同步；ROCm 未测 |
| 兼容性：`mm_encoder_tp_mode="data"` | 低 | eager 路径不做 DP 分片，manager 在 graph 路径分片后 all_gather；该组合没有测试 |

---

## 7. Review 意见 (Findings)

对照 vllm main `c87c644b40`（PR base `2ad1e9531b`，落后 main 563 个提交；其间合入了 LLaVA-OneVision #57379 与同族 Intern-S1 #64634，两者都用 `min_token_budget` 表达固定尺寸 tile，Eagle 现已一致；协议签名与 manager 调用约定没有变化，与 main 可自动合并）。上次的 2 条代码意见已解决（见复审说明），以下只列仍未解决的意见和新意见。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（与 main 签名一致：`path` / `axis_keys` / `values`） | ✅ |
| eager / graph 共用实现（`extract_feature()`） | ✅ |
| capture / replay buffer 一致（key、dtype、tile 形状） | ✅ |
| 固定尺寸 item 的 budget 配置（`min_token_budget`） | ✅（本轮修复） |
| 无多余协议方法 | ✅（本轮修复） |
| 文档支持表（✅︎/❌︎、列数） | ✅ |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | ✅ |
| `test_vit_cudagraph.py` | ⚠️ 只有 checkpoint-free 单测（checkpoint 需授权，已说明）；head 上未贴运行结果，Buildkite 未运行 |
| benchmark（真正经过 encoder） | ✅ `mm-processor` / `bench serve` random-mm，分档完整（旧 commit） |
| 精度 | ⚠️ ChartQA token 一致、encoder bit-exact，但都在 #72703 之前、旧 budget 网格下测得 |

| 意见类型 | 数量 |
|---------|------|
| 【测试】 | 3 |
| 【注释/文档】 | 2 |

### ⚠️ 建议修复

**⚠️【测试】真实权重结果均来自 #72703 合入前的 commit，head 的默认路径（uint8 输入 + graph 内归一化）仍缺少验证**（旧意见，未解决） `[已验证]`
- **问题**：描述的 provenance 段仍写明 ChartQA、encoder bit-exact 对比、TRITON 对比、所有 benchmark 和 GPU 单测都在 `a168b4c7` 上运行。之后 #72703 让 Eagle2.5 默认开启 `mm_device_do_normalize`，head 上的默认路径变成 uint8 capture buffer（`eagle2_5_vl.py:582`）+ graph 内 `FusedMMInputNorm`；`049b7ac4` 又把 budget 换成了 tile 精确倍数（`:483-487`）。这两处变化都没有对应的运行结果，`test_eagle2_5_vl_encoder_cudagraph` 在 head 上的结果也没有贴出，Buildkite 尚未运行。
- **影响**：当前 main 用户默认走的 uint8 + 新 budget 路径在 graph 下没有任何已报告的结果；描述中的精度与性能数字对应的不是合入后的默认配置。
- **行动**：建议作者在 head 上重跑 `test_eagle2_5_vl_encoder_cudagraph` 并贴出结果，同时在真实权重上用默认配置（不覆盖 `mm_device_do_normalize`）补一组 eager vs graph 对比，例如 `vision_language_offline.py --model-type eagle2_5` 加/不加 `--enable-vit-cuda-graph`，或重跑 ChartQA-100 的 token 对比。

### 📝 建议 / 备注

**📝【注释/文档】描述中的 graph 数量与显存仍是旧网格的测量值**（新） `[已验证]`
- **问题**：`049b7ac4` 之后 max_model_len=4096 只捕获 16 个 graph（8192 时为 23 个，旧网格为 26 / 28），但描述的 Details 和原始数据仍写"`~0.46–1.03 GiB` (17–28 graphs)"、"17 encoder graphs; graph memory `0.09 → 0.55 GiB`, KV cache `91,136 → 82,944`"、`num_budgets: 26`。Details 里的 provenance 段只说"从 26 个通用 budget 减到 16 个"，没有重测显存。
- **影响**：读者会按旧数字估计显存代价和 KV cache 损失；新配置下这些数字应该更小，但没有实测值。
- **行动**：建议作者在补做上一条验证时顺便记录新 head 的 graph 数量、graph 显存和 KV cache token 数，并替换描述中的旧数字（或明确标注为旧配置的测量值）。

**📝【测试】单测描述称覆盖了 uint8 / bfloat16 两种输入 dtype，但 CI 实际只跑 uint8**（旧意见，未解决） `[已验证]`
- **问题**：`test_vit_cudagraph.py:1655-1662` 构造 `ModelConfig` 时没有传 `mm_device_do_normalize`，Eagle 默认开启，`input_dtype` 恒为 uint8；`make_tiles` 的 bfloat16 分支（`:1722-1724`）在 CI 中不会执行。描述仍写覆盖了"`uint8` / `bfloat16` `input_norm` dtypes"。
- **影响**：关闭设备侧归一化（或使用会强制关闭该选项的 Rust frontend）时的模型 dtype capture buffer 路径没有 CI 覆盖。
- **行动**：建议作者对 `mm_device_do_normalize` 参数化（True/False），或修改描述中的覆盖范围说明。

**📝【测试】没有 `MODEL_CONFIGS` 端到端 case，DP 模式未测**（旧意见，未解决） `[推测]`
- **问题**：`nvidia/Eagle2.5-8B` 需要授权下载，作者只加了 checkpoint-free 单测；`mm_encoder_tp_mode="data"` + TP>1 的组合没有测试。
- **影响**：处理器 → `image_num_patches` → manager 的真实端到端链路只在作者本地验证过；DP 分片后 all_gather 的路径没有覆盖。
- **行动**：建议 review 时追问是否有可公开下载的 Eagle2.5 系 checkpoint 可用于 dummy 权重 e2e case；若没有，保持现状即可。

**📝【注释/文档】收益区间与显存代价可写进设计文档**（旧意见，未解决，可选） `[已验证]`
- **问题**：收益集中在 1–3 tile、低并发，≥5 tile 持平；`encoder_cudagraph_max_token_budget=1024` 的建议只写在 PR 描述里，`docs/design/cuda_graphs_multimodal.md` 只加了表格行（main 已有 LLaVA-OneVision capture limits 小节作为先例）。
- **影响**：用户只能从 PR 描述中了解何时值得开启。
- **行动**：建议作者在重测显存后，在设计文档中加一小段 Eagle2.5-VL 说明；也可以放到后续 PR。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK** — 上一轮的两条代码意见（`min_token_budget` path、删除未使用方法）都已正确处理，代码本身可以合入，且与同族 Intern-S1 写法一致。剩下的是验证：请在 head 上贴出单测结果，并用默认配置（uint8 + 设备侧归一化 + 新 budget）补一组真实权重 eager vs graph 对比，同时更新描述中的 graph 数量与显存数字；Buildkite 跑通后即可 LGTM。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/models/multimodal/generation/test_vit_cudagraph.py:1730-1735` — ⚠️ comment

```text
Thanks for the update, the new path budgets look right. All real-weight results and the GPU test run are still from a168b4c7, before #72703 made uint8 input with in-graph normalization the default and before the budget change. Could you re-run this test on the head commit and do one default-config eager vs graph check, e.g. `vision_language_offline.py --model-type eagle2_5` with and without `--enable-vit-cuda-graph`?
```

**C2** `tests/models/multimodal/generation/test_vit_cudagraph.py:1655-1662` — 📝 nit

```text
Eagle2.5 enables `mm_device_do_normalize` by default, so this test always gets uint8 tiles and the bfloat16 branch of `make_tiles` never runs. Can we parametrize `mm_device_do_normalize` (True/False), or drop the bfloat16 claim from the description?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the quick update. Declaring the 256-token tile path removes the never-replayed graphs and matches Intern-S1, and the unused method is gone, so the code looks good to me. What is still missing is validation on the current head: all real-weight results were measured before uint8 input with in-graph normalization became the default and before the budget change. Please paste the unit test result on the head, add one default-config eager vs graph check, and refresh the graph count and memory numbers in the description. Then this should be ready.
```
