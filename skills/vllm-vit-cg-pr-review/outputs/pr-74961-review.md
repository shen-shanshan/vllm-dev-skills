---
pr: 74961
repo: vllm-project/vllm
head_sha: e651b8cefa194c61535059551aa32bb6e18ae9bc
verdict: block
reviewed_at: 2026-12-21T07:39:25Z
skill: vllm-vit-cg-pr-review
main_sha: 4ad0b8659f
---

# PR #74961: [MM][CG] Support ViT encoder CUDA graph for Molmo

> **Author**: @ZYY39 | **State**: CLOSED（2026-12-20 作者关闭，未合入） | **Date**: 2026-12-16（最新提交 2026-12-19）
> **Branch**: `molmo-vit-cudagraph` → `main` | **Labels**: documentation, multi-modality, nvidia
> **Changes**: +455 -33 lines across 5 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `4ad0b8659f`）。

---

## 复审说明（2026-12-21）

- PR 已于 2026-12-20 由作者关闭，未合入；head 仍为 `e651b8c`，与上一轮 review 相同，代码无变化。
- 关闭原因：@cjackal 指出 Molmo v1 计划弃用（#72871），且在当前 vLLM + transformers 下 checkpoint 自带的 `image_preprocessing_molmo.py` 依赖 tensorflow，模型无法端到端加载；作者同意后关闭，避免给待弃用模型增加维护负担。
- 下文 §1–10 保留上一轮内容作为存档，所有意见不再需要跟进；§9/§10 的评论不要再发。如果之后 Molmo v1 不再弃用、作者重开，需要按新 head 重新 review。

---

## 1. 总结 (Summary)

本 PR 让 Molmo v1（`MolmoForCausalLM`，`allenai/Molmo-7B-D-0924`）的视觉骨干 `MolmoVisionBackbone`（23 层 ViT + 2×2 attention pooling + SwiGLU projector）接入 `SupportsEncoderCudaGraph`。整个 vision backbone 按 crop 维度进入 graph：每个 336×336 crop 固定 576 patch、输出 144 token，budget 以 "crop 数 × 144" 计（最小 288 = global + 1 个 local crop）；按 `image_input_idx` 过滤无效 token 并重排的步骤留在 graph 外，`image_input_idx` 改为 `keep_on_cpu=True`，在 host 上算好 index 后再 H2D + `index_select`。实现与 main 接口一致，capture / replay / eager 共用 `_encode_image_crops()`，单测覆盖较完整；但新增的 E2E case 用的是在当前 Transformers 版本下无法加载的 Molmo checkpoint，并且 Molmo v1 已被多模态 maintainer 表示"很可能弃用"。所以这个 PR 是否还要合入，需要 maintainer 先做决定。

## 2. 背景与动机 (Background & Motivation)

属于 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项，参照 Qwen3-VL（#35963）的协议实现。动机有两点：多 crop 输入下（每张图 2–13 个 crop）ViT 的 host 侧 launch 开销；以及原 `_process_image_input` 在 GPU 上对 `image_input_idx` 做布尔索引和 `argsort`，形状依赖数据并且会隐式同步，无法放进 graph。

作者给出的验证全部来自独立 PyTorch 脚本（RTX 4090，torch 2.11+cu128，`set_sync_debug_mode("error")`）：单 crop `max_abs_diff=0.0`，异构多 crop `[2,5,3]` 为 `6.71e-4`，`[6,6]` 与连续 replay 为 `0.0`。作者说明本地驱动装不了 cu132 nightly wheel，**新增的 vLLM 单测与 E2E 测试没有在本地运行**，请求 CI 运行。描述里没有任何 encoder 延迟、吞吐或精度数据。

同族对照：Molmo2 的 ViT CG 集成在另一个 open PR [#72510](https://github.com/vllm-project/vllm/pull/72510) 中进行（见 §5）。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/molmo.py` (+216 -28) | `image_input_idx` 改为 `keep_on_cpu=True`；`_process_image_input` 拆为 `_encode_image_crops()`（eager 与 graph 共用）和 `_gather_image_features()`（host 侧算 index，再 `async_tensor_h2d` + `index_select`）；`_get_image_masks()` 在 `image_masks=None` 时补全 1；实现协议 9 个方法（config / budget range / item specs / select / capture / replay / graph forward / eager forward / postprocess） |
| `tests/v1/cudagraph/test_encoder_cudagraph.py` (+182) | 用 `LlamaConfig` 构造的无权重小 Molmo：CPU（meta）上测试 item specs / select / replay 时的 mask 补全 / postprocess 重排；GPU 上测试捕获、共享前缀 buffer、异构 batch、`image_masks=None` 刷新、全空 index、超额回退 eager，以及 bf16 与 fp16+关闭 pinned memory 两种情况下的 sync check |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+55 -5) | 新增 `molmo` 配置（真实 7B checkpoint、`core_model`、budget `[1872, 3744]`）；在通用 `test_vit_cudagraph_image` 里加 molmo 专属分支：读 graph hit 统计，再启动一个 eager engine，用 `check_logprobs_close` 比较两者的 logprobs |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表新增 `MolmoForCausalLM` 行（Image ✅︎ / Video ❌︎ / Multi-Path ❌︎，字母序正确） |
| `examples/generate/multimodal/vision_language_offline.py` (+1) | `MODELS_SUPPORT_VIT_CUDA_GRAPH` 加入 `"molmo"`（`run_molmo` 未写死 `enforce_eager`） |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[图片 batch mm_kwargs<br/>images / image_masks 在 GPU<br/>image_input_idx / num_crops 在 CPU] --> B[get_encoder_cudagraph_item_specs<br/>path_output_tokens = crops×144<br/>output_tokens = 有效 idx 数]
    B --> C{item 数 ≤ max_batch_size<br/>且 crops×144 总和 ≤ 最大 budget?}
    C -- 否 --> E[eager 快速路径<br/>encoder_eager_forward → _encode_image_crops]
    C -- 是 --> D[select_encoder_cudagraph_items 大的在前<br/>prepare_encoder_cudagraph_replay_buffers<br/>images + image_masks 缺省补 1]
    D --> F[拷入共享前缀 buffer，尾部补零<br/>graph.replay：ViT → pad_embed → 2×2 pooling → projector]
    F --> G[postprocess_encoder_output<br/>_gather_image_features]
    E --> G
    G --> H[CPU 上 nonzero + argsort 得到 order<br/>async_tensor_h2d → index_select<br/>每个 item 独立存储]
    subgraph 启动时捕获
      K[budgets 288..max 默认网格, largest-first] --> L[capture: images 形状 budget//144 × 576 × 588<br/>image_masks 形状 budget//144 × 576 全零]
      L --> M[encoder_cudagraph_forward 录制<br/>输出 crops×144 × hidden]
    end
```

### 3.3 关键实现细节

- **capture 布局**：`num_crops = max(1, token_budget // 144)`，`images` 为 `[num_crops, 576, 588]`（vision dtype），`image_masks` 为 `[num_crops, 576]` float32。用 floor，保证 capture 容量不超过 budget；`_execute_local` 用 `crops×144` 匹配 budget，所以选中的 budget ≥ `n×144`，`floor(budget/144) ≥ n`，不会越界。
- **padding 安全**：ViT attention 是按 crop 分 batch 的非 varlen attention（`cu_seqlens=None`，FA wrapper 用 `torch.arange` 生成，不发生 host 同步）；pooling 与 projector 都按 crop/token 独立计算。补零的 crop 只产生被丢弃的尾部输出（`image_features[: sum(crops)*144]`），不会混入有效 crop。
- **`image_masks` 共享 buffer**：largest-first 捕获后，`image_masks` 是共享前缀 key；replay 总会提供它（`None` 时补全 1），所以不会读到别的 budget 留下的值——作者描述中的 "stale mask" 问题已覆盖，单测也测了这一点。补全 1 后 `all_pad`/`partial_pad` 都为 0，与"无 mask"的语义相同。
- **graph 外 gather**：`image_input_idx` 留在 CPU，`nonzero`/`argsort` 都在 host 上完成；有 pinned memory 时用 `async_tensor_h2d` 异步拷贝，没有时包在 `gpu_sync_allowed()` 里。`index_select` 总会分配新存储，所以 `clone=False` 的 eager 快速路径与 `clone=True` 的 replay 路径都不会和 graph 输出 buffer 别名。
- **安全回退**：`StageMissingLayer`、vision 权重在 CPU（offload）、动态 FP8（`mm_encoder_attn_dtype="fp8"` 且没有 scale 文件）三种情况下 `modalities=[]`，manager 跳过捕获。

## 4. 涉及的技术原理 (Technical Principles)

**Molmo v1 视觉编码器**：图片被切成 `tiling_h × tiling_w` 个带重叠边距的 local crop，加 1 个 global crop（`num_crops = tiling_h*tiling_w + 1`，因此每张图至少 2 个 crop，`max_crops=12` 时最多 13 个）。每个 crop 固定 336×336、14×14 patch，得到 576 个 patch，加 CLS 后送入 23 层 ViT（非 varlen，batch 维就是 crop）。取 `[-2, -9]` 两层的特征拼接，按 `image_masks` 加 `pad_embed`（全 padding / 部分 padding 两种），再做 2×2 attention pooling（query 为窗口均值），得到 12×12=144 个 token，最后经过 SwiGLU projector。只有 `image_input_idx >= 0` 的 token 对应 prompt 中的 patch 占位符，并按 idx 重排。

**为什么 budget 按 crop 计**：crop 尺寸固定，所以 graph 的输入形状只取决于 crop 数。模型通过 `EncoderItemSpec.path_output_tokens = crops×144` 告诉 manager 每个 item 在 graph 中占多少 token，而 `output_tokens`（有效 token 数）用于结果切分和 DP gather。这样"数据依赖的有效 token 筛选"被完全移出 graph，graph 只处理形状固定的 crop 张量。

**Graph 何时更快**：replay 只节省 host 侧 kernel launch 时间。Molmo 每个 crop 有 577 token，一张图 2–13 个 crop，ViT 处理 1k–7.5k token，大部分情况下是 GPU-bound；收益主要出现在 2–3 crop 的小图。因此需要实测数据（见 §7）。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@cjackal（12-19）**：Molmo 即将弃用（引用 #72871）；在当前 vLLM 与 Transformers 版本下，Molmo checkpoint 的 `image_preprocessing_molmo.py` 里有 `tensorflow` import，模型加载不了，"我们可能不想为 vLLM 端到端跑不起来的模型更新代码"。作者尚未回复。
- 这一点有据可查：#72871（`mm_device_do_normalize` tracker）的 "Not planned" 列表写着 "Molmo and Molmo2. Molmo2 moves to the Transformers backend (#70139), and Molmo will likely be deprecated"；@lucamotz 在该 issue 中回复 "Molmo will be taken care of, please don't open additional PRs for it. Molmo1 will most likely be deprecated"。`tests/models/registry.py` 中 Molmo 的 `max_transformers_version="4.48"`（原因：processor 中被误检测到的 `tensorflow` import），而 main 的 `requirements/common.txt` 要求 `transformers >= 5.18.0`。
- **与 Molmo2 #72510 的对比**：#72510 把 `token_pooling` 和有效 token 散射（`index_add` 到 `embed_input_ids`）都放进 graph，crop 容量用 `token_budget // 64` 的经验上限，还实现了 main 已移除的 `get_max_frames_per_video`。本 PR 用 `path_output_tokens` 让 budget 与 crop 对齐，筛选和重排放在 graph 外的 host 上完成，更贴合当前 main 的接口，也更容易证明 capture 不会越界。不过 Molmo2 也在迁移到 Transformers backend（#70139），两个 PR 面临同样的"是否还值得在 vLLM 原生实现上做"的问题。
- claude[bot] 因为是 fork PR 没有运行；mergify 12-18 报过冲突，现在 head 已基于 `e57cd7a034`（落后 main 7 个提交，相关文件无变化），GitHub 显示可合并。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 测试覆盖：E2E case 在 CI 中无法加载模型 | 高 | 见「E2E case 在当前 Transformers 下加载不了 Molmo」 |
| 可维护性：为即将弃用、无法端到端运行的模型增加约 200 行 | 中 | 见「Molmo v1 的弃用状态」 |
| 正确性：graph 与 eager 数值 | 低 | 共用 `_encode_image_crops()`，padding 只影响被丢弃的尾部 crop，mask 共享 buffer 每次都会刷新；单测在随机权重下比较了 graph 与 eager |
| 性能：收益没有数据、budget 网格有冗余 | 中 | 见「没有 encoder 性能与精度数据」「默认 budget 网格与 144 token 的 crop 不对齐」 |
| 测试可维护性：通用测试被模型分支污染 | 中 | 见「通用 `test_vit_cudagraph_image` 中的 molmo 专属分支」 |
| 兼容性：attention backend / DP | 低 | 非 varlen 路径在 FA 下无 host 同步；FlashInfer 对 batched 输入的处理与 eager 一致（不是本 PR 引入的）；Molmo 没有声明 encoder DP，`mm_encoder_tp_mode="data"` 会回退为 weights |

---

## 7. Review 意见 (Findings)

对照 vllm main `4ad0b8659f`（PR 基于 `e57cd7a034`，落后 7 个提交，ViT CG 相关文件无变化）。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（与 main 签名一致：`path` / `axis_keys` / `values`，没有使用已移除的接口） | ✅ |
| capture / replay / eager 共用计算 | ✅ |
| 共享前缀 buffer 每次都会刷新、输出不别名 | ✅ |
| 文档支持表（字母序、✅︎/❌︎、列数） | ✅ |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | ✅ |
| `test_vit_cudagraph.py` case | ❌ 模型在 CI 的 Transformers 版本下无法加载；还带有模型专属分支 |
| 单测（`test_encoder_cudagraph.py`） | ✅ 无权重，覆盖了 mask 刷新、空 index、回退和输出所有权 |
| benchmark | ❌ 无 |
| 精度 | ⚠️ 设计了 logprob 对比，但从未运行 |

| 意见类型 | 数量 |
|---------|------|
| 【测试】 | 2 |
| 【设计】 | 1 |
| 【性能】 | 2 |
| 【可维护性】 | 1 |

### 🔴 必须修复

**🔴【测试】E2E case 在当前 Transformers 下加载不了 Molmo，CI 必然失败** `[已验证]`
- **问题**：`tests/models/multimodal/generation/test_vit_cudagraph.py:370-381` 新增 `allenai/Molmo-7B-D-0924` 配置，标记为 `core_model`。CI 任务 "(H200 MIG 35GB) Multimodal Models (Standard) 4" 会运行 `test_vit_cudagraph.py -m core_model`。main 的 `tests/models/registry.py` 中 `MolmoForCausalLM` 的 `max_transformers_version="4.48"`（原因是 remote processor 中的 `tensorflow` import），而 `requirements/common.txt` 要求 `transformers >= 5.18.0`。`test_common.py` 中已有的 molmo case 靠 `check_transformers_version(on_fail="skip")` 被跳过，但 `test_vit_cudagraph.py` 没有这层检查，所以触发条件就是 CI 环境本身：`test_vit_cudagraph_image[molmo]` 会在加载模型时报错，而不是被跳过。@cjackal 在评论中也确认了"molmo model does not load"。（本 review 为静态检查，没有实际运行，结论来自 registry 版本上限、依赖下限和 maintainer 评论。）此外，这个 case 用完整 7B 权重，还会再启动一个 eager engine 做对比，每次 CI 加载两次 7B 模型；其他大模型 case 都使用 `dummy_hf_overrides`。
- **影响**：合入后多模态 CI 任务会持续失败；PR 中"graph 与 eager logprobs 一致"的 E2E 证据在任何 CI 环境中都无法产生。
- **行动**：作者应当先与 maintainer 确认 Molmo v1 的去留（见下一条）。如果要保留，至少需要让该 case 在 Transformers 版本不满足时跳过（复用 `HF_EXAMPLE_MODELS.get_hf_info(...).check_transformers_version(on_fail="skip")`），或者直接不加 E2E case，只依赖不需要 HF processor 的单测；同时不要用真实 7B 权重跑两次。

### ⚠️ 建议修复

**⚠️【设计】Molmo v1 处于弃用边缘，并且在 vLLM 中无法端到端运行，合入价值需要 maintainer 先确认** `[已验证]`
- **问题**：#72871 的 "Not planned" 列表写着 "Molmo will likely be deprecated"，@lucamotz 也在该 issue 中明确表示 "Molmo will be taken care of, please don't open additional PRs for it. Molmo1 will most likely be deprecated"。在 main 要求的 Transformers 版本下，Molmo 的 HF processor 加载失败，所以用户目前根本走不到本 PR 新增的 graph 路径。
- **影响**：为一个无法运行、即将移除的模型新增约 200 行协议实现和约 240 行测试，删除模型时还要一起清理；作者的验证也只能在 vLLM 之外完成。
- **行动**：建议作者在 PR 中回应 @cjackal，并请 @shen-shanshan / @Isotr0py 与 Molmo 的维护者（#72871 中的 @lucamotz / @hmellor）确认是否还接受 Molmo v1 的 ViT CG 支持。如果结论是弃用，建议关闭本 PR，并把 host 侧 gather、`path_output_tokens` 按 crop 对齐的做法作为经验，分享给仍在进行的 Molmo 家族集成（#72510，或者未来 Molmo3 的原生实现）。

**⚠️【测试】通用 `test_vit_cudagraph_image` 中的 molmo 专属分支** `[已验证]`
- **问题**：`test_vit_cudagraph.py:714-715`、`:756-766`、`:779-797` 在所有模型共用的测试函数里加了三处 `if model_id == "molmo"` / `if graph_outputs is not None`：设置 `VLLM_ALLOW_INSECURE_SERIALIZATION`，改用 `generate_greedy_logprobs`，读取 hit 统计，再启动一个 eager engine 比较 logprobs。
- **影响**：hit 断言和 eager 对比本身适用于所有模型，却只对 molmo 生效；每个想做同样检查的模型都得再加一个 `if`，通用测试会越来越难维护。
- **行动**：建议作者把"断言命中 + 与 eager 比较 logprobs"做成 `VitCudagraphTestConfig` 的可选字段（所有模型都可以打开），或者写成独立的 molmo 测试函数；不要在共享测试里按 `model_id` 分支。如果按上一条结论不再保留 E2E case，这些改动可以一并去掉。

**⚠️【性能】没有 encoder 性能与精度数据，验证没有经过 vLLM 端到端** `[已验证]`
- **问题**：PR 描述的 Result 只有 `py_compile`、`git diff --check`，以及一个独立 PyTorch 脚本中的 graph 与 eager 误差；没有 encoder 延迟或 TTFT 数据，也没有 MMMU 等精度结果或 example 输出对比。新增的 vLLM 单测和 E2E 都"请求 CI 运行"，本地没有运行过。
- **影响**：Molmo 每个 crop 577 token，一张图 2–13 个 crop，ViT 大多是 GPU-bound；graph 只节省 launch 时间，在大图或多图时 padding 还可能让它变慢。没有数据，就无法判断这个功能有没有收益，也不知道默认 budget 是否合适。
- **行动**：如果 PR 继续推进，建议作者在 vLLM 中用 `vllm bench mm-processor --dataset-name random-mm`（graph on/off，至少覆盖 2 crop 小图、典型图和 13 crop 大图）测量 encoder 延迟，并跑一次 `vision_language_offline.py -m molmo --modality image` 加与不加 `--enable-vit-cuda-graph` 的输出对比（需要 Transformers ≤ 4.48 的环境）。

**⚠️【性能】默认 budget 网格与 144 token 的 crop 不对齐，约 1/5 的 graph 是冗余的** `[已验证]`
- **问题**：`molmo.py:1491-1497` 只返回 `(288, max)` 的 budget range，`paths` 用的是默认的 `EncoderCudaGraphPathConfig()`，因此 manager 用通用的四分之一倍频程 / 128 步长网格生成 budget。以 `max=4096` 为例，会生成 26 个 budget，按 `floor(budget/144)` 换算成 crop 容量只有 21 种：320、384 与 288 一样都是 2 crop，512 与 448 一样是 3 crop，1280 与 1152 一样是 8 crop，2432 与 2304 一样是 16 crop。这些 graph 永远不会比更小的那个多装一个 crop，却仍会被选中并占用捕获时间和 graph pool。
- **影响**：多出 5 次捕获与对应的 graph 内存；部分 batch 会被路由到容量相同但更大的 budget（例如 3 crop 的 432 token 选 448，没问题，但 2 crop 永远不会用到 320、384）。
- **行动**：crop 是固定尺寸的 item，正好适用 main 为此提供的 `EncoderCudaGraphPathConfig(min_token_budget=...)`（DeepSeek-OCR global path 的做法）。建议作者在 `get_encoder_cudagraph_config()` 中设置 `paths={"default": EncoderCudaGraphPathConfig(min_token_budget=144)}`，让 budget 变为 144 的整数倍（1–16 个 crop 精确匹配），去掉冗余 graph。

### 📝 建议 / 备注

**📝【可维护性】模型级测试放在 manager 单测文件中** `[已验证]`
- **问题**：`test_molmo_crop_budget_and_output_assembly` 与 `test_molmo_encoder_cudagraph_replay`（约 180 行，带 `LlamaConfig` 构造 helper）放在 `tests/v1/cudagraph/test_encoder_cudagraph.py`，这个文件原本只测 model-agnostic 的 manager 行为。main 上同类模型级测试（phi4siglip、lfm3_vl、kimi_k3、dots_ocr）都放在 `tests/models/multimodal/generation/test_vit_cudagraph.py`。
- **影响**：manager 单测文件会随着模型集成越来越大，删除模型时也不容易找到对应测试。测试本身质量不错：mask 刷新、空 index、超额回退、连续 replay 的输出所有权、fp16 + 关闭 pinned memory 的 sync check 都有覆盖。
- **行动**：建议作者把这两个测试移到 `test_vit_cudagraph.py`（或 molmo 自己的测试文件），沿用那里 `dist_init` + 小配置的写法。

## 8. 结论 (Verdict)

🔴 **BLOCK** — 模型侧实现本身是正确的：budget 按 crop 对齐、有效 token 筛选移到 graph 外、mask 共享 buffer 每次都会刷新、输出不与 graph buffer 别名。但新增的 `core_model` E2E case 用的 Molmo checkpoint 在 main 要求的 Transformers（≥ 5.18）下无法加载，CI 必然失败；而且 Molmo v1 已被 maintainer 表示很可能弃用。需要先确认这个模型还要不要支持，然后再处理测试、budget 对齐和性能数据。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/models/multimodal/generation/test_vit_cudagraph.py:370-381` — 🔴 blocking

```text
I suppose this case cannot pass in CI. `tests/models/registry.py` caps Molmo at `max_transformers_version="4.48"` (the remote processor imports tensorflow), while main requires `transformers >= 5.18.0`. `test_common.py` skips Molmo through `check_transformers_version(on_fail="skip")`, but `test_vit_cudagraph.py` has no such check, so `test_vit_cudagraph_image[molmo]` will fail to load the model in the core_model job. It also loads the full 7B checkpoint twice (graph + eager engine), while other large models here use `dummy_hf_overrides`. Could you skip it on unsupported Transformers versions, or drop the E2E case and rely on the weight-free unit tests?
```

**C2** `vllm/model_executor/models/molmo.py:1288-1295` — ⚠️ comment

```text
QQ: before we go further, can we confirm Molmo v1 is still worth supporting? In #72871, Molmo is listed as "will likely be deprecated", and the maintainers asked not to open more PRs for it; as @cjackal noted, the model cannot load end-to-end with the current Transformers version, so users cannot reach this graph path. The host-side gather and crop-aligned `path_output_tokens` design here is nice, but if Molmo v1 is going away, I think it's better to close this and carry the approach over to the remaining Molmo family integrations. CC @Isotr0py
```

**C3** `tests/models/multimodal/generation/test_vit_cudagraph.py:756-766` — ⚠️ comment

```text
I suppose it's better not to add `if model_id == "molmo"` branches to the shared image test. The hit assertion and the eager-vs-graph logprob comparison are useful for every model, so could you make them an optional field on `VitCudagraphTestConfig` (or a separate molmo test function) instead? Otherwise every model that wants the same check needs another branch here.
```

**C4** `vllm/model_executor/models/molmo.py:1484-1489` — ⚠️ comment

```text
Since every crop yields exactly 144 tokens, the default budget grid captures several graphs with the same crop capacity (e.g. 288/320/384 all hold 2 crops, 1152/1280 both hold 8). Can we set `paths={"default": EncoderCudaGraphPathConfig(min_token_budget=144)}` here, like the DeepSeek-OCR global path? Then the budgets are exact crop multiples and the redundant graphs go away.
```

**C5** `vllm/model_executor/models/molmo.py:1472-1475` — ⚠️ comment

```text
Could you also share some numbers measured inside vLLM? The current results come from a standalone PyTorch script, and the description has no encoder latency or accuracy data. Since each Molmo image runs 2-13 crops of 577 tokens through the ViT, the encoder is often GPU-bound, so please run `vllm bench mm-processor --dataset-name random-mm` with graph on/off for small, typical and 13-crop images, and compare `vision_language_offline.py -m molmo --modality image` outputs with and without `--enable-vit-cuda-graph`.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the Molmo integration. Aligning budgets to 144-token crops through path_output_tokens, moving the valid-token gather to the host, and refreshing image_masks on every replay are clean, and the weight-free unit tests are thorough. However, the new core_model E2E case loads Molmo-7B, which cannot load with the Transformers version main requires, so CI will fail; and Molmo v1 is likely to be deprecated per #72871. Please confirm with maintainers first. If it stays, skip that case on unsupported versions, remove the molmo branches from the shared test, set min_token_budget=144, and add in-vLLM benchmark numbers.
```
