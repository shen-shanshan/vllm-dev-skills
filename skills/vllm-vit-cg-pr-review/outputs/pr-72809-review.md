---
pr: 72809
repo: vllm-project/vllm
head_sha: 08751e6c39367ba74519b94fcd8f6237592b4f03
verdict: needs-work
reviewed_at: 2026-12-20T02:08:37Z
skill: vllm-vit-cg-pr-review
main_sha: 4ad0b8659f
---

# PR #72809: [MM][CG] Add encoder CUDA graph support for Eagle2.5-VL

> **Author**: @ForsakenDelusion | **State**: OPEN（非 draft，mergeable，等待 review） | **Date**: 2026-12-08（最近更新 2026-12-15）
> **Branch**: `feat/eagle25-encoder-cudagraph` → `main` | **Labels**: documentation, speculative-decoding, multi-modality, nvidia
> **Changes**: +420 -4 lines across 4 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `4ad0b8659f`）。

---

## 1. 总结 (Summary)

本 PR 让 Eagle2.5-VL（`Eagle2_5_VLForConditionalGeneration`，SigLIP-SO400M 视觉塔 + pixel shuffle + `mlp1` 投影 + Qwen2 语言模型）实现 `SupportsEncoderCudaGraph`。做法与 main 上的 InternVL 完全同构：每个 448×448 tile 固定输出 256 token，整个 `extract_feature()`（SigLIP 全部层 + pixel shuffle + `mlp1`）进入 graph，唯一的 graph buffer 是 `pixel_values_flat`，capture 时按 `token_budget // 256` 个 tile 分配；输入解析与按图切分留在 graph 外，由默认 `scatter_output_slices` 完成。PP 缺层、视觉/投影权重被 CPU offload、动态 FP8 attention scale 时关闭 graph。实现正确，capture / replay / eager 三条路径一致，未发现会导致错误输出的问题；需要改进的是：用固定尺寸 item 的 path 配置（`min_token_budget`）去掉约 40% 永远不会被回放的冗余 graph，并在当前 head（默认 uint8 输入 + 设备侧归一化）上补一次验证。

## 2. 背景与动机 (Background & Motivation)

属于 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项。Eagle2.5-VL 复用 InternVL 的处理器（`BaseInternVLProcessingInfo` / `BaseInternVLMultiModalProcessor`，动态 tile + thumbnail），因此作者直接参照 InternVL 的集成（#41759），并参照 Phi-4-reasoning-vision（SigLIP 系）的保护条件（PP / CPU offload / 动态 FP8）与 checkpoint-free 单测写法。

作者给出的结论（RTX 4090，`nvidia/Eagle2.5-8B` BF16，TP1）：
- encoder 延迟：1 tile 时 Mean −17.0%、P99 −22.5%（FLASH_ATTN）；2–3 tile 约 −3%；≥5 tile 基本持平（−0.4% 到 +0.9%）。
- `vllm bench mm-processor`（random-mm，50% 448×448 + 50% 896×448）：`encoder_forward_ms` Mean −7.1%、Median −17.7%。
- `vllm bench serve`（random-mm）：1 tile、c=1 的 TTFT −6.7%；c≥4 或混合尺寸时基本持平。
- 精度：ChartQA 100 条 token 完全一致（25/100 → 25/100），FLASH_ATTN 下 encoder 输出 `max_abs_diff = 0.0`，TRITON_ATTN 12/12 token 一致。
- 代价：graph 显存增加约 0.46–1.03 GiB（17–28 个 graph），1 tile serving 的 KV cache 从 91,136 降到 82,944 token。

需要注意：描述注明所有真实权重实验与 GPU 单测都在 `a168b4c7` 上运行，当时 #72703（Eagle2.5 默认开启 `mm_device_do_normalize`）尚未合入；head `08751e6c` rebase 之后只改了单测的输入 dtype，没有给出新的运行结果。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/eagle2_5_vl.py` (+198 -4) | 类继承 `SupportsEncoderCudaGraph`；缓存 `self.image_size`（遵循 `force_image_size`）；新增 9 个协议方法：`get_encoder_cudagraph_config`（含 PP / CPU offload / 动态 FP8 保护）、`get_max_frames_per_video`（返回 0）、`get_encoder_cudagraph_budget_range`（min=256）、`get_encoder_cudagraph_item_specs`、`select_encoder_cudagraph_items`、capture / replay / graph forward / eager forward |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+220) | 新增 `test_eagle2_5_vl_encoder_cudagraph`：在 tmp 目录生成 tiny 配置（64×64 tile，4 token/tile），默认 backend + TRITON_ATTN 各跑一遍：[1, 3] tile 多图 batch、先大后小验证共享前缀 buffer 与输出不别名、5 tile 超预算回退 eager、`image_embeds` 绕过、CPU offload 后 `modalities == []` |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表新增 `Eagle2_5_VLForConditionalGeneration` 行（字母序正确，Image ✅︎ / Video ❌︎ / Multi-Path ❌︎） |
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
    G --> H[拷入共享前缀 buffer<br/>尾部补零 tile]
    H --> I[graph.replay<br/>input_norm → SigLIP 27 层 → pixel shuffle → mlp1]
    I --> J[默认 postprocess<br/>scatter_output_slices clone=True]
    E --> J
    subgraph 启动时捕获 largest-first
      K[budget 网格 256..max] --> L[capture_inputs<br/>zeros budget//256 × 3 × 448 × 448<br/>dtype = uint8 或模型 dtype]
      L --> M[encoder_cudagraph_forward 录制]
    end
```

```mermaid
graph LR
    subgraph get_encoder_cudagraph_config
      Q1{vision_model 或 mlp1<br/>是 StageMissingLayer?} -- 是 --> Z[modalities = 空<br/>不捕获]
      Q1 -- 否 --> Q2{参数全在加速器上<br/>且无动态 FP8 scale?}
      Q2 -- 否 --> Z
      Q2 -- 是 --> Y[modalities = image<br/>buffer_keys = pixel_values_flat]
    end
```

### 3.3 关键实现细节

- **graph 内容**：`encoder_cudagraph_forward` 与 `encoder_eager_forward` 都直接调用同一个 `extract_feature()`，再 `view(-1, text_hidden_size)`；eager 原路径 `_process_image_input` 也是 `extract_feature()` + 按 `num_patches × 256` 切分。三条路径共用同一实现，不存在重写算法导致的数值漂移。
- **输入 dtype**：capture buffer 的 dtype 取 `vision_model.vision_model.input_norm.input_dtype or dtype`。默认开启 `mm_device_do_normalize`（#72703）时是 `FusedMMInputNorm`，`input_dtype = uint8`，归一化在 graph 内完成；关闭时是 `IdentityInputNorm`（`input_dtype = None`），buffer 为模型 dtype。与 InternVL 的写法一致。
- **padding**：SigLIP 是按 batch 维计算的普通 attention（`cu_seqlens=None`），每个 tile 是独立的 batch 元素；manager 默认把尾部补零 tile，补出的 tile 只产生尾部输出，不会参与有效 tile 的 attention，默认 postprocess 只取前 `sum(output_tokens)` 行。
- **budget**：`min_budget = num_image_token = 256`，`max_budget = min(max_num_batched_tokens, max_model_len)`，未设置 path 级 `min_token_budget`，因此使用通用网格（见 §7 第 1 条）。`max_batch_size = min(max//256, min(budgets))`，例如 max_model_len=4096 时为 16。
- **select**：`image_num_patches` 在处理器中是 `keep_on_cpu=True`，`.tolist()` 不触发 D2H；全量有序时直接返回原 dict，否则按累积 tile 偏移 `torch.cat` 切片。
- **保护条件**：与 Phi-4 SigLIP 的写法一致（PP 缺层、CPU offload、动态 FP8）。Eagle 不需要像 Phi-4 那样排除 TORCH_SDPA：batched 路径 `cu_seqlens=None` 时 `torch_sdpa_wrapper` 直接调用 `apply_sdpa`，没有 `.tolist()`。

## 4. 涉及的技术原理 (Technical Principles)

**Eagle2.5-VL 视觉编码器**：图片先按 InternVL 风格的动态分辨率切成若干 448×448 tile（多 tile 时额外加一张 thumbnail），所有 tile 拼成 `pixel_values_flat: [num_tiles, 3, 448, 448]`，`image_num_patches` 记录每张图的 tile 数。每个 tile 经 SigLIP-SO400M（patch 14 → 32×32=1024 patch，27 层，去掉 pooling head）得到 1024 个特征，pixel shuffle（`downsample_ratio=0.5`）把 2×2 邻域合并为 256 个 token，再经 `LayerNorm → Linear → GELU → Linear` 投影到 LLM hidden size。所以每个 tile 的输出 token 数恒为 256，与图片分辨率无关，只有 tile 数是动态的。

**固定尺寸 tile 的 budget 捕获**：manager 为一组 token budget 各捕获一张 graph（largest-first，同一 path 的所有 budget 共享最大尺寸输入/输出 buffer 的前缀视图），运行时每个 batch 只回放能装下它的最小 budget，超出最大 budget 或图片数超过 `max_batch_size` 时整体 eager。对 Eagle 这种每个 item 都是 256 的整数倍的模型，只有 256 的整数倍 budget 有意义；main 为此提供了 `EncoderCudaGraphPathConfig(min_token_budget=...)`，让 budget 变成 1..16 个 item 的精确倍数，再按 1/8 倍频程增长（DeepSeek-OCR 的 global path、LLaVA-OneVision #57379 都在用）。

**Graph 何时更快**：replay 只省 host 侧 kernel launch 时间。1 tile 时 SigLIP 27 层每层几个小 kernel，launch 开销占比高，收益最大；≥5 tile 时 GPU 计算占主导，graph 与 eager 持平。作者的数据与这一原理吻合。Eagle 的动态 tiling 对常见非方形或较大图片通常会产生 ≥5 个 tile（例如 1344×896 为 7 tile），因此真实负载中的收益集中在小图、低并发场景。

**在 graph 内做设备侧归一化**：开启 `mm_device_do_normalize` 后，uint8 原始像素直接传到 GPU，`FusedMMInputNorm` 在 SigLIP 前完成 `x/255 → (x−mean)/std`。它在 graph 内运行，capture buffer 必须是 uint8；补零 tile 归一化后是 `−mean/std` 常数 tile，仍然只影响被丢弃的尾部输出。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有 maintainer review；claude[bot] 因 fork PR 未运行，Copilot 因配额不足未运行；mergify 只发了文档预览链接。
- 描述写得很完整：给出了按 tile 数分档的 encoder 延迟、`mm-processor` 与 `bench serve` 两种真正把图片送进 encoder 的 benchmark、ChartQA token 对比与 encoder 输出 bit-exact 对比，还说明了显存代价和"何时不划算"（≥5 tile、c≥4），WHY 充分。描述声明使用了 AI 辅助；结构验证（§7）未发现幻觉接口或孪生分歧，AI 代码风险未见明显升高。
- CI：除 `docs/readthedocs.org` 失败外其余检查通过；PR 只给支持表加了一行，该失败大概率与 PR 无关（未核对构建日志，[推测]）。GitHub 显示 `mergeable`，与当前 main 无冲突（本地 merge-tree 也无冲突）。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 数值 | 低 | 三条路径共用 `extract_feature()`；tile 是独立 batch 元素，补零 tile 不泄漏；默认 postprocess 带 clone，单测还验证了输出不别名 |
| 性能 / 显存：冗余 graph | 中 | 见「固定 256 token tile 应使用 `min_token_budget` path 配置」；26 个 budget 中 11 个永远不会被回放，却占用捕获时间和 graph pool |
| 测试覆盖：head 的默认路径缺少真实权重证据 | 中 | 见「真实权重结果均来自 #72703 合入前的 commit」 |
| 可维护性：多余的协议方法 | 低 | 见「`get_max_frames_per_video` 不会被调用」 |
| 兼容性：attention backend | 低 | 验证了 FLASH_ATTN、TRITON_ATTN；TORCH_SDPA 在 batched 路径无 host 同步；FLASHINFER 的 wrapper 要求 `cu_seqlens`，SigLIP eager 本身就不支持，与本 PR 无关；ROCm 未测 |
| 兼容性：`mm_encoder_tp_mode="data"` | 低 | 模型声明 `supports_encoder_tp_data`，eager 路径不做 DP 分片（SigLIP 权重复制、每个 rank 全量计算），manager 在 graph 路径分片后 all_gather，不会二次分片；但该组合没有测试 |

---

## 7. Review 意见 (Findings)

对照 vllm main `4ad0b8659f`（PR 基于 `2ad1e9531b`，落后 main 501 个提交；其间 #57379 合入了 LLaVA-OneVision 的 encoder CUDA graph，它的单 path 配置就是用 `min_token_budget` 表达固定尺寸 tile；协议签名与 manager 调用约定没有变化，PR 无冲突）。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（与 main 签名一致：`path` / `axis_keys` / `values`） | ✅ |
| eager / graph 共用实现（`extract_feature()`） | ✅ |
| capture / replay buffer 一致（key、dtype、tile 形状） | ✅ |
| 固定尺寸 item 的 budget 配置 | ⚠️ 未用 `min_token_budget`，有冗余 graph |
| 文档支持表（字母序、✅︎/❌︎、列数） | ✅ |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | ✅ |
| `test_vit_cudagraph.py` | ⚠️ 只有 checkpoint-free 单测，没有 `MODEL_CONFIGS` 端到端 case（checkpoint 需要授权，已在描述中说明） |
| benchmark（真正经过 encoder） | ✅ `mm-processor` / `bench serve` random-mm，分档完整 |
| 精度 | ⚠️ ChartQA token 一致、encoder bit-exact，但都在 #72703 之前的 commit 上测得 |

| 意见类型 | 数量 |
|---------|------|
| 【性能】 | 1 |
| 【测试】 | 3 |
| 【接口同步】 | 1 |
| 【注释/文档】 | 1 |

### ⚠️ 建议修复

**⚠️【性能】固定 256 token 的 tile 应使用 `min_token_budget` path 配置，当前约 40% 的 graph 永远不会被回放** `[已验证]`
- **问题**：`eagle2_5_vl.py:476-480` 返回的 `EncoderCudaGraphConfig` 没有设置 `paths`，manager 用通用网格 `_generate_budgets(256, max)`。以 max_model_len=4096 为例生成 26 个 budget：`256, 320, 384, 448, 512, 640, 768, 896, 1024, 1152, …, 3840, 4096`（与作者 ChartQA 日志中的 `num_budgets: 26` 一致；max_model_len=8192 时为 28 个，与描述中"17–28 graphs"的上限一致）。capture 容量是 `token_budget // 256` 个 tile，所以 320/384/448 都只装 1 个 tile，640 只装 2 个……26 个 graph 只对应 15 种 tile 容量。由于 Eagle 的 batch token 数总是 256 的整数倍，"最小可容纳 budget"永远会选到恰好是整数倍的那一档，这 11 个非整数倍 budget 永远不会被回放。另外 14 个 tile 的 batch 会被 pad 到 3840（15 tile）。
- **影响**：每次启动多捕获 11 个 27 层 SigLIP graph，延长启动时间并占用 graph pool；作者测到的 0.46–1.03 GiB graph 显存（1 tile serving 的 KV cache 减少约 9%）有一部分来自这些不会被使用的 graph，而这项功能的收益只有个位数到 17%。
- **行动**：建议作者参照 main 上 LLaVA-OneVision（#57379）的写法，在 config 中加入 `paths={"default": EncoderCudaGraphPathConfig(min_token_budget=self.num_image_token)}`。这样 budget 变成 1..16 tile 的精确倍数（max_model_len=4096 时为 16 个 graph，8192 时为 18 个），没有重复，也没有 tile 级 padding。改完后请在描述中更新 graph 数量与显存。

**⚠️【测试】真实权重结果均来自 #72703 合入前的 commit，head 的默认路径（uint8 输入 + graph 内归一化）缺少验证** `[已验证]`
- **问题**：描述写明 ChartQA、encoder bit-exact 对比、TRITON 对比、所有 benchmark 和 GPU 单测都在 `a168b4c7` 上运行，对比的是"当时 upstream 的 `eagle2_5_vl.py`"；#72703（`f1e010219a`）随后让 Eagle2.5 默认开启 `mm_device_do_normalize`，于是 head 上的默认路径变成 uint8 capture buffer（`eagle2_5_vl.py:577`）+ graph 内的 `FusedMMInputNorm`。head 只把单测改成生成 uint8 tile（`test_vit_cudagraph.py:1700-1720`），描述没有给出 head 上的单测或真实权重结果。
- **影响**：当前 main 上用户默认会走 uint8 路径，而这条路径在 graph 下（尤其是补零 tile 归一化后的常数 tile、uint8 的 `_copy_padded_buffer`）没有任何已报告的运行结果；描述中的精度与性能数字对应的也不是合入后的默认配置。
- **行动**：建议作者在 head 上重跑 `test_eagle2_5_vl_encoder_cudagraph` 并贴出结果，同时在真实权重上至少补一组默认配置（不加 `--mm-device-do-normalize` 覆盖）的 eager vs graph 对比，例如 `vision_language_offline.py --model-type eagle2_5` 加/不加 `--enable-vit-cuda-graph`，或重跑 ChartQA-100 的 token 对比。

**⚠️【接口同步】`get_max_frames_per_video()` 不会被调用，应删除** `[已验证]`
- **问题**：`eagle2_5_vl.py:482-483` 实现了 `get_max_frames_per_video()` 并返回 0。main 的 `EncoderCudaGraphManager` 只读取 `EncoderCudaGraphConfig.max_frames_per_video`（image-only 模型使用默认值 1 即可），整个 `vllm/v1/worker/` 中没有调用这个方法；main 上仍实现它的模型，都只是在自己的 `get_encoder_cudagraph_config()` 内部使用。
- **影响**：留下一个看似有意义却不会生效的接口（返回 0 还容易让人误以为会影响 `max_frames_per_batch`），以后清理协议时又多一处要改的地方。
- **行动**：建议作者删除该方法；Eagle 只支持图片，保持 `max_frames_per_video` 默认值即可。

### 📝 建议 / 备注

**📝【测试】单测描述称覆盖了 uint8 / bfloat16 两种输入 dtype，但 CI 实际只跑 uint8** `[已验证]`
- **问题**：`test_vit_cudagraph.py:1655-1668` 构造 `ModelConfig` 时没有传 `mm_device_do_normalize`，Eagle 默认开启（`supports_mm_device_do_normalize = True`），`input_dtype` 恒为 uint8；`make_tiles` 中的 bfloat16 分支在 CI 中不会执行。
- **影响**：关闭设备侧归一化（或使用 Rust frontend，它会强制关闭该选项）时使用的模型 dtype capture buffer 路径没有 CI 覆盖。
- **行动**：建议作者对 `mm_device_do_normalize` 参数化（True/False），或修改描述中的覆盖范围说明。

**📝【测试】没有 `MODEL_CONFIGS` 端到端 case，DP 模式未测** `[推测]`
- **问题**：`nvidia/Eagle2.5-8B` 需要授权才能下载，作者因此只加了 checkpoint-free 单测（与 main 上 Phi-4 SigLIP 的单测写法相同，但 Phi-4 另外还有一个使用 dummy 权重的 `MODEL_CONFIGS` case）。`mm_encoder_tp_mode="data"` + TP>1 的组合没有测试。
- **影响**：处理器 → `image_num_patches` → manager 的真实端到端链路只在作者本地验证过；DP 分片后 all_gather 的路径没有覆盖。
- **行动**：建议 review 时追问是否有可公开下载的 Eagle2.5 系 checkpoint 可用于 dummy 权重 e2e case；若没有，保持现状即可。DP 模式可以补一次本地 TP2 + `mm_encoder_tp_mode=data` 的 token 对比。

**📝【注释/文档】收益区间与显存代价可写进设计文档** `[已验证]`
- **问题**：作者的数据表明收益集中在 1–3 tile、低并发，≥5 tile 持平，显存代价约 0.5–1 GiB；描述中给出了 `encoder_cudagraph_max_token_budget=1024` 的建议，但这些信息没有写进 `docs/design/cuda_graphs_multimodal.md`（main 已有 LLaVA-OneVision capture limits 小节作为先例）。
- **影响**：用户只能从 PR 描述中了解何时值得开启。
- **行动**：建议作者在采用 `min_token_budget` 并重测显存后，在设计文档中加一小段 Eagle2.5-VL 说明（默认 budget 覆盖的 tile 数、何时建议调低 `encoder_cudagraph_max_token_budget`）。可选，也可以放到后续 PR。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK** — 实现干净正确：graph 与 eager 共用 `extract_feature()`，buffer、dtype、padding 与 main 上的 InternVL 一致，保护条件完整，benchmark 真正经过 encoder 并给出了收益区间。合入前建议改用 `min_token_budget` path 配置去掉 11 个冗余 graph，在 head 上补一次默认 uint8 路径的验证，并删除不会被调用的 `get_max_frames_per_video()`。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/models/eagle2_5_vl.py:476-480` — ⚠️ comment

```text
Since every Eagle2.5 tile always yields exactly 256 tokens, I suppose this path should declare `paths={"default": EncoderCudaGraphPathConfig(min_token_budget=self.num_image_token)}`, like LLaVA-OneVision in #57379. With the generic grid, max_model_len=4096 gives 26 budgets (256, 320, 384, 448, 512, 640, ...), but capture only holds `budget // 256` tiles, so they map to just 15 distinct tile counts. A batch always has a multiple of 256 tokens, so the 11 non-multiple budgets are captured but never replayed, adding capture time and graph memory. With the item-multiple budgets you get exactly 1..16 tiles with no tile-level padding. Could you switch to it and update the graph count and memory numbers in the description?
```

**C2** `tests/models/multimodal/generation/test_vit_cudagraph.py:1700-1720` — ⚠️ comment

```text
QQ: The description says the GPU test, ChartQA parity, encoder bit-exact probe and all benchmarks were run at a168b4c7, before #72703 turned on `mm_device_do_normalize` for Eagle2.5. On the current head the default path captures a uint8 `pixel_values_flat` buffer and runs `FusedMMInputNorm` inside the graph, and I can't find a run of that path. Could you re-run this test on the head commit and paste the result? Also, can you run `vision_language_offline.py --model-type eagle2_5` with and without `--enable-vit-cuda-graph` (default settings) and compare the outputs?
```

**C3** `vllm/model_executor/models/eagle2_5_vl.py:482-483` — ⚠️ comment

```text
I suppose this method is not needed: `EncoderCudaGraphManager` only reads `EncoderCudaGraphConfig.max_frames_per_video`, and nothing under `vllm/v1/worker/` calls `get_max_frames_per_video()`. Since Eagle2.5 is image-only, the config default is enough, so we can just remove it.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the Eagle2.5-VL integration. Reusing extract_feature() for both graph and eager paths keeps them equivalent, the guards for PP, CPU offload and dynamic FP8 are thorough, and the benchmarks clearly show where graphs help. A few asks before merge: declare min_token_budget for the fixed 256-token tiles so the 11 never-replayed budgets are not captured; re-run the test and a real-weight eager vs graph check on the head commit, since the default path is now uint8 with on-device normalization; and drop the unused get_max_frames_per_video(). Needs a small round of changes.
```
