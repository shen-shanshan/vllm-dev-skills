---
pr: 67124
repo: vllm-project/vllm
head_sha: e4133dca167699f60f57860f9cad9139a77cb47b
verdict: needs-work
reviewed_at: 2026-12-30T07:38:28Z
skill: vllm-vit-cg-pr-review
main_sha: cf7709fcc0
---

# PR #67124: [MM][CG] ViT full CUDA graph support for Skywork-R1V (refs #38175)

> **Author**: @sachinsharma3191 | **State**: OPEN（非 draft，GitHub 显示可合并，未触发上游 CI） | **Date**: 2026-11-12（分支基于 main `b0179fb876`，2026-12-27）
> **Branch**: `design/vllm-38175` → `main` | **Labels**: documentation, nvidia
> **Changes**: +148 -3 lines across 2 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `cf7709fcc0`）。

---

## 1. 总结 (Summary)

本 PR 让 Skywork-R1V（`SkyworkR1VChatModel`）的图片编码路径实现 `SupportsEncoderCudaGraph`。做法几乎逐行照搬 main 上 InternVL（`InternVLChatModel`）的图片分支：唯一的 graph buffer 是 `pixel_values_flat`，每个 448×448 tile 输出 256 个 token；InternViT、pixel shuffle 和 `mlp1` projector 整体进入 CUDA graph；只支持图片（该模型本身也只支持图片）。实现与 eager 路径共用 `extract_feature()`，数值上等价，也正确处理了 `force_image_size`。不足有四点：没有任何测试、精度或 benchmark 证据；没有像 Intern-S1 / Eagle2.5-VL / Granite 4 Vision 那样按整 tile 设置 budget，默认会捕获 28 个 graph，其中 11 个是冗余的；保留了 main 已有默认实现的 `get_input_modality`；文档行没有按字母序插入，example 也没有注册。

## 2. 背景与动机 (Background & Motivation)

属于 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项。Skywork-R1V（38B，HF checkpoint `Skywork/Skywork-R1V-38B`）的视觉部分是 InternViT-6B-448px-V2.5（45 层，hidden 3200，25 头，`qk_normalization=True`），处理器与 InternVL 相同：动态切 tile（`max_dynamic_patch=6`）并加一张 thumbnail，所有 tile 都是 448×448。因此本 PR 直接参照 InternVL 的集成 [#41759](https://github.com/vllm-project/vllm/pull/41759)。

PR 描述只有两句话：说明参照了 InternVL，并在文档里加了一行。没有 Test Plan，没有 Test Result，也没有性能或精度数据。claude[bot] 因为 PR 来自 fork 而没有运行自动 review，此外没有其他人工 review。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/skyworkr1v.py` (+147 -3) | `SkyworkR1VChatModel` 增加 `SupportsEncoderCudaGraph` 基类，新增 9 个协议方法加 1 个 helper（`_get_tile_counts`），代码与 main `internvl.py:942-1110` 的图片分支一致；capture buffer 的边长改为 `force_image_size or vision_config.image_size` |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表新增 `SkyworkR1VChatModel` 行（Image ✅︎ / Video ❌︎ / Multi-Path ❌︎），插在 `IsaacForConditionalGeneration` 与 `KimiVLForConditionalGeneration` 之间 |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A["请求: N 张图片<br/>pixel_values_flat [T,3,448,448]<br/>image_num_patches = 每张图 tile 数"] --> B{"Manager: 总输出 token = T×256<br/>≤ 最大 budget?"}
    B -- 否 --> E["encoder_eager_forward<br/>extract_feature(pixel_values_flat)"]
    B -- 是 --> C["选最小可容纳 budget B<br/>capture 容量 = B // 256 个 tile"]
    C --> D["把 pixel_values_flat 拷贝进共享 buffer<br/>其余 tile 补零"]
    D --> G["graph.replay()"]
    subgraph Graph["CUDA graph 内（encoder_cudagraph_forward）"]
        G1["input_norm（可选 device 归一化）"] --> G2["InternViT-6B 45 层<br/>每 tile 1025 token，tile 之间相互独立"]
        G2 --> G3["去 CLS → pixel shuffle 0.5"] --> G4["mlp1 projector → [tiles×256, H_llm]"]
    end
    G --> Graph
    Graph --> H["默认 postprocess: 按 output_tokens 切出有效 token"]
    E --> H
```

```mermaid
flowchart LR
    subgraph Grid["默认 budget 网格（min=256, 上限 5120）"]
        g1["256/320/384/448 → 1 tile"] --> g2["512/640 → 2 tile"] --> g3["... 128 步长到 2560<br/>每 2 档对应同一 tile 数"] --> g4["3456→13, 3840→15, 4224→16,<br/>4608→18, 5120→20 tile"]
    end
    subgraph Whole["整 tile budget（min_token_budget=256）"]
        w1["1,2,...,16 tile 各一档"] --> w2["18, 20 tile"]
    end
```

### 3.3 关键实现细节

- `get_encoder_cudagraph_config()`：`modalities=["image"]`，`buffer_keys=["pixel_values_flat"]`，`out_hidden_size = text_config.hidden_size`；没有设置 `paths`，因此使用默认的 `"default"` path 和通用 budget 网格。
- `get_encoder_cudagraph_budget_range()`：`min = num_image_token`（448/14 = 32，32² × 0.5² = 256），`max = min(max_num_batched_tokens, max_model_len)`。
- `get_encoder_cudagraph_item_specs()`：`input_size` 为 tile 数，`output_tokens` 为 tile 数 × 256（thumbnail 已包含在 `image_num_patches` 中）。
- `prepare_encoder_cudagraph_capture_inputs()`：分配 `zeros(budget // 256, 3, S, S)`，`S = force_image_size or vision_config.image_size`，dtype 取 `input_norm.input_dtype or dtype`（开启 `mm_device_do_normalize` 时为 uint8）。这一点比 InternVL 更严谨：InternVL 只用 `vision_config.image_size`。
- `prepare_encoder_cudagraph_replay_buffers()`：直接返回 `mm_kwargs["pixel_values_flat"]`，由 manager 拷贝进共享 buffer并补零。
- `encoder_cudagraph_forward()` / `encoder_eager_forward()`：都调用 `extract_feature()` 再 `view(-1, H_llm)`，与原 `_process_image_input` 的计算相同。
- 没有实现 `postprocess_encoder_output`，沿用默认的 `scatter_output_slices`。
- `get_input_modality()` 被重写为恒返回 `"image"`。

## 4. 涉及的技术原理 (Technical Principles)

**InternVL 系 tile 编码**：处理器按宽高比把图片切成 1–6 个 448×448 tile，再加一张 thumbnail。每个 tile 单独过 InternViT：14×14 patch 共 1024 个，加 1 个 CLS，共 1025 个 token。ViT 输出去掉 CLS，经 0.5 的 pixel shuffle 变成 256 个 token，再由 `mlp1`（LayerNorm + 两层 Linear + GELU）映射到 LLM hidden。各 tile 之间没有 cross-attention，所以把 tile 堆成 batch 维、用零 tile 补齐时，补齐部分不会影响有效 tile 的输出。graph 的形状只由 tile 数决定，不需要 `cu_seqlens` 等变长元数据，这也是 config 里只有一个 buffer key 的原因。

**Budget 与容量**：manager 从 `(min, max)` 生成 budget 网格：1024 以下按 1/4 倍频程，1024–2560 每 128 一档，再往上按 1/8 倍频程，默认上限 `encoder_cudagraph_max_token_budget=5120`。每个 budget B 的 capture 容量是 `B // 256` 个 tile。replay 时选最小的 B ≥ 有效 token 数。对固定尺寸 item 的 path，main 提供了 `EncoderCudaGraphPathConfig(min_token_budget=...)`，budget 会改为 item token 数的整数倍（1–16 个 item 各一档，之后按 1/8 倍频程）。这样既不会出现"两个 budget 容量相同"的冗余 graph，也不会出现"多 pad 一个 tile"的情况。Intern-S1（`interns1.py:890-892`）、Eagle2.5-VL、Granite 4 Vision 已经这样做；open PR [#78202](https://github.com/vllm-project/vllm/pull/78202) 正在把 InternVL、Llama 4、Nemotron VL、Gemma 3 改成同样的方式。

**计算量与收益区间**：InternViT-6B 每个 tile 约 6B 参数 × 1025 token，粗算单 tile 约 12 TFLOP，明显是 GPU 计算主导；45 层 ViT 的 kernel launch 开销相对于单 tile 的计算时间很小（估算，未实测）。CUDA graph 只节省 host launch 时间，所以 Skywork-R1V 的收益可能远小于 InternVL3-1B 这类小 ViT；而每多 pad 一个 tile，就要多做一次完整的 6B ViT 前向。

**TP / DP**：InternViT-6B 有 25 个注意力头，在 TP=2/4/8 下不能整除，因此 attention 层自动退回副本计算，MLP 仍按 TP 切分并在 graph 内做 all-reduce，这与已支持的其他模型相同。Skywork 没有声明 `supports_encoder_tp_data`，`--mm-encoder-tp-mode data` 会被 `ModelConfig` 回退为 `weights`（`vllm/config/model.py:977-986`）。因此不会出现 manager DP 分片与 `InternVisionModel.forward` 内部 `run_dp_sharded_vision_model` 重复分片的问题。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 没有人工 review。claude[bot] 因 PR 来自 fork 未运行。
- mergify 曾提示 merge conflict；作者之后已 rebase（当前基线为 12-27 的 `b0179fb876`），GitHub 现在显示可合并。
- CI 只跑了 DCO、readthedocs 等轻量检查，没有跑多模态测试。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性 | Low | graph 与 eager 共用 `extract_feature()`，tile 之间相互独立，补零不会泄漏；但没有任何 graph vs eager 对比证据（见"没有测试、精度或性能证据"） |
| 性能 | Medium | 6B ViT 以计算为主，收益未知；通用网格会多 pad tile 并捕获冗余 graph（见"未按整 tile 设置 budget"） |
| 兼容性 | Low | 只支持图片，与模型能力一致；DP 模式会被配置回退为 weights |
| 测试覆盖 | Medium | `test_vit_cudagraph.py` 中无 case，example 未注册，CI 从未执行这条路径 |
| 可维护性 | Low–Medium | 约 140 行是 InternVL 的拷贝；`get_input_modality` 冗余 |

---

## 7. Review 意见 (Findings)

对照 vllm main `cf7709fcc0`（2026-12-30）。PR 基于 `b0179fb876`（12-27），落后 main 三天，期间协议接口没有变化；PR 中用到的协议方法、`EncoderCudaGraphConfig` 字段和 defs 类在 main 上都存在，签名一致。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（与 main 签名一致：`path` / `axis_keys` / `values`） | ✅ |
| eager / graph 共用计算 | ✅（同一 `extract_feature()`） |
| 固定尺寸 tile 的整 tile budget（`min_token_budget`） | ❌ 未设置 |
| 复用已有实现 / 去除冗余方法 | ⚠️ `get_input_modality` 冗余，整段复制 InternVL |
| 文档支持表 | ⚠️ 已加，但不在字母序位置 |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | ❌ 未注册 `skywork_chat` |
| `test_vit_cudagraph.py` case | ❌ 无 |
| 单测（`test_encoder_cudagraph.py`） | — 无框架改动，不需要 |
| benchmark | ❌ 无 |
| 精度 / eager vs graph 输出对比 | ❌ 无 |

| 意见类型 | 数量 |
|---------|------|
| 【性能】/【设计】 | 2 |
| 【测试】 | 1 |
| 【接口同步】 | 1 |
| 【可维护性】 | 1 |
| 【注释/文档】 | 1 |

### ⚠️ 建议修复

**⚠️【测试】没有测试、精度或性能证据** `[已验证]`
- **问题**：PR 只改了模型文件和文档表格。`tests/models/multimodal/generation/test_vit_cudagraph.py` 的 `MODEL_CONFIGS` 中没有 Skywork-R1V；描述里没有 Test Plan / Test Result；没有 eager 与 graph 的输出对比、MMMU 等精度数据，也没有 graph on/off 的 benchmark。上游 CI 只跑了 DCO 和文档构建。
- **影响**：无法确认 capture / replay 能真正跑通（例如 TP≥2 下 InternViT-6B 的 attention 退回副本计算、MLP 在 graph 内 all-reduce），也无法确认输出与 eager 一致。以后 manager 改动时，这条路径没有 CI 保护。
- **行动**：作者应当在 `test_vit_cudagraph.py` 加一个 Skywork-R1V case。38B checkpoint 太大，建议参照已有的 `_granite4_vision_dummy_hf_overrides` / `_lfm3_vl_dummy_hf_overrides`，用 `hf_overrides` 缩减 LLM 与 ViT 层数。还要注意 `tests/models/registry.py:1505-1515` 中 `SkyworkR1VChatModel` 带有 `max_transformers_version="4.57"`，需要确认该 case 在当前 Transformers 5.x 环境下不会被跳过。另外请贴一次 `python examples/generate/multimodal/vision_language_offline.py -m skywork_chat --modality image` 加 / 不加 `--enable-vit-cuda-graph` 的输出对比。

**⚠️【性能】固定尺寸 tile 未按整 tile 设置 budget：默认会捕获 11 个冗余 graph，并在 14/17/19 个 tile 时多 pad 一个 6B ViT tile** `[已验证]`
- **问题**：`skyworkr1v.py:307-317` 的 config 没有设置 `paths={"default": EncoderCudaGraphPathConfig(min_token_budget=self.num_image_token)}`，manager 因此使用通用网格。按 main `encoder_cudagraph.py:255-286` 的 `_generate_budgets` 计算（min=256，默认上限 5120）：会捕获 28 个 budget，容量依次为 `[1,1,1,1,2,2,3,3,4,4,5,5,...,9,9,10,11,12,13,15,16,18,20]` 个 tile，其中 11 个与更小的 budget 容量相同。batch 为 14、17、19 个 tile 时，replay 会落到 15、18、20 个 tile 的 graph，多编码一个全零 tile。Intern-S1（`interns1.py:890-892`）、Eagle2.5-VL、Granite 4 Vision 已经设置了整 tile budget；#78202 正在为 InternVL 等模型做同样的修改，它的描述中给出的正是"28 个 graph 里有 11 个与更小的 graph 编码相同 tile 数"。
- **影响**：每个冗余 graph 都要做一次完整的 InternViT-6B（45 层）capture，白白增加启动时间和 graph pool 占用；多 pad 的那个 tile 每次 replay 都要多做一次约 12 TFLOP 的 6B ViT 前向（粗算）。对 Skywork 这种大 ViT，这部分浪费比 InternVL3-1B 严重得多。
- **行动**：建议作者在 `get_encoder_cudagraph_config()` 中加入 `paths={"default": EncoderCudaGraphPathConfig(min_token_budget=self.num_image_token)}`，与 Intern-S1 一致。改后网格为 1–16 个 tile 各一档，再加 18 和 20 个 tile 两档，共 18 个 graph，且全部按整 tile 容纳。

**⚠️【性能】大 ViT 下的收益没有论证** `[推测]`
- **问题**：InternViT-6B 每个 tile 处理 1025 个 token，过 45 层 hidden 3200 的 Transformer，属于计算主导；CUDA graph 只能省掉 host launch 时间。PR 没有给出任何 graph on/off 的对比。
- **影响**：如果收益在噪声范围内，这个集成只增加了 capture 时间、显存和维护负担；如果在多 tile batch 下因为 padding 变慢，用户也无从得知。
- **行动**：建议作者用 `vllm bench mm-processor`（`--dataset-name random-mm`，`--random-mm-bucket-config` 分别取 1 tile 的小图和 6+1 tile 的大图，`--compilation-config '{"cudagraph_mm_encoder": true}'` 开关对照）报告 encoder 时间或 TTFT，并注明 GPU 型号、TP 大小和 attention backend。

**⚠️【接口同步】`get_input_modality` 与 main 的默认实现相同，应删除** `[已验证]`
- **问题**：`skyworkr1v.py:319-323` 重写了 `get_input_modality()`，恒返回 `"image"`。main `interfaces.py` 中 `SupportsEncoderCudaGraph.get_input_modality` 的默认实现正是 `return "image"`（"default: image-only"），这是 #44484 为纯图片模型去掉该方法时引入的。
- **影响**：冗余代码；以后协议默认行为调整时，这里的覆盖会悄悄偏离。
- **行动**：建议作者删除该方法。

**⚠️【可维护性】约 140 行逐行复制自 InternVL** `[已验证]`
- **问题**：`skyworkr1v.py:305-444` 的 `get_encoder_cudagraph_budget_range`、`_get_tile_counts`、`get_encoder_cudagraph_item_specs`、`select_encoder_cudagraph_items`、`prepare_encoder_cudagraph_capture_inputs`、`prepare_encoder_cudagraph_replay_buffers`、`encoder_cudagraph_forward`、`encoder_eager_forward`，与 main `internvl.py:964-1110` 的图片分支几乎相同（注释也一致）。两者都使用 `InternVisionModel` + `pixel_shuffle` + `mlp1`，以及同名的 `pixel_values_flat` / `image_num_patches`。
- **影响**：InternVL 一族（InternVL、Skywork、以及以后的同构模型）会各有一份 capture / replay 约定的拷贝。#78202 改 InternVL 的 budget 时，Skywork 不会自动跟进，正是上一条整 tile 问题的成因。
- **行动**：建议 review 时追问作者能否把 InternVL 的图片分支抽成一个小 mixin（或模块级 helper），让 Skywork 只提供 `get_encoder_cudagraph_config()`，参照 `Qwen2VLEncoderCudaGraphMixin` 的做法；如果维护者认为不值得，至少先把整 tile budget 与 InternVL 对齐。

### 📝 建议 / 备注

**📝【注释/文档】文档行不在字母序位置，example 未注册** `[已验证]`
- **问题**：① `docs/design/cuda_graphs_multimodal.md:29` 把 `SkyworkR1VChatModel` 插在 `IsaacForConditionalGeneration` 与 `KimiVLForConditionalGeneration` 之间，按 Architecture 字母序应放在 `Qwen3_5MoeForConditionalGeneration`（:47）与 `Step3VLForConditionalGeneration`（:48）之间。② `examples/generate/multimodal/vision_language_offline.py` 已有 `run_skyworkr1v`（key 为 `skywork_chat`），但 `MODELS_SUPPORT_VIT_CUDA_GRAPH` 中没有它。
- **影响**：表格难以查找；`--enable-vit-cuda-graph` 对 Skywork 静默无效，用户和 reviewer 无法用 example 做对照。
- **行动**：建议作者调整表格行的位置，并把 `"skywork_chat"` 加入 `MODELS_SUPPORT_VIT_CUDA_GRAPH`。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK** — 实现在结构上是正确的：graph 与 eager 共用 `extract_feature()`，tile 之间相互独立，补零安全，DP 模式会被配置回退，没有发现会导致错误输出的问题。但 PR 没有任何测试、精度或性能证据；没有像 Intern-S1 那样按整 tile 设置 budget，对 6B ViT 来说冗余 capture 和多 pad 的 tile 代价很高；另外需要删除冗余的 `get_input_modality`，并补上 example 注册和正确的文档表位置。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/models/skyworkr1v.py:307-317` — ⚠️ comment

```text
Since every Skywork-R1V tile is 448x448 (256 output tokens), I suppose we should set `paths={"default": EncoderCudaGraphPathConfig(min_token_budget=self.num_image_token)}` here, like Intern-S1 does in `interns1.py`. With the generic grid and the default 5120 cap, the manager captures 28 budgets, and 11 of them hold the same number of tiles as a smaller one; batches of 14, 17 or 19 tiles also replay one extra zero tile. With InternViT-6B, each redundant capture and each padded tile costs a full 45-layer ViT forward. FYI, #78202 makes the same change for InternVL.
```

**C2** `vllm/model_executor/models/skyworkr1v.py:305` — ⚠️ comment

```text
Can you add a test and some evidence? There's no Skywork-R1V case in `tests/models/multimodal/generation/test_vit_cudagraph.py`, and the description has no test plan, accuracy or benchmark results. The 38B checkpoint is too large for CI, so could you use `hf_overrides` to shrink the LLM and ViT layers, like the granite4_vision / lfm3_vl configs? Please also check that the registry's `max_transformers_version="4.57"` does not skip it on Transformers 5.x. It would also help to paste the outputs of `vision_language_offline.py -m skywork_chat --modality image` with and without `--enable-vit-cuda-graph`, plus a graph on/off `vllm bench mm-processor` run, since a 6B ViT is mostly compute-bound.
```

**C3** `vllm/model_executor/models/skyworkr1v.py:319-323` — ⚠️ comment

```text
This can be removed: `SupportsEncoderCudaGraph.get_input_modality` already returns "image" by default for image-only models (#44484).
```

**C4** `docs/design/cuda_graphs_multimodal.md:29` — 📝 comment

```text
Please keep the table in alphabetical order by architecture; this row should go between `Qwen3_5MoeForConditionalGeneration` and `Step3VLForConditionalGeneration`. Also, could you add `skywork_chat` to `MODELS_SUPPORT_VIT_CUDA_GRAPH` in `examples/generate/multimodal/vision_language_offline.py`, so `--enable-vit-cuda-graph` works for it?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the Skywork-R1V integration. Reusing extract_feature() for both paths keeps graph and eager numerically aligned, and honoring force_image_size for the capture buffer is a nice touch. Before merge: please set a whole-tile min_token_budget like Intern-S1, since the generic grid captures redundant InternViT-6B graphs and pads extra tiles; add a test_vit_cudagraph case with shrunk hf_overrides plus eager vs graph outputs and a graph on/off benchmark; and drop the redundant get_input_modality. Also fix the doc row order and register skywork_chat in the example. Changes needed before merge.
```
