---
pr: 63074
repo: vllm-project/vllm
head_sha: 05d883646bd1374c25505afbc92f3d129268660b
verdict: lgtm
reviewed_at: 2026-11-30T04:17:40Z
skill: vllm-vit-cg-pr-review
main_sha: 8aceb970
---

# PR #63074: [Model] dots.ocr: support encoder CUDA graph

> **Author**: @LLBeYourself | **State**: OPEN（非 draft，`verified` 标签；@shen-shanshan 11-26 给出 CHANGES_REQUESTED 后作者已按意见重写，尚未触发上游 GPU CI） | **Date**: 2026-10-22（最近一次 force-push 2026-11-26）
> **Branch**: `feat/dots-ocr-encoder-cudagraph` → `main` | **Labels**: documentation, multi-modality, nvidia, verified
> **Changes**: +252 -12 lines across 4 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `8aceb970`）。

---

## 1. 总结 (Summary)

本 PR 让 dots.ocr（`DotsOCRForCausalLM`）的视觉编码器支持 encoder CUDA graph（仅图片）。`DotsVisionTransformer.forward` 中依赖 `grid_thw` 的元数据（RoPE、按 `max_batch_size` 补齐的 `cu_seqlens`、留在 CPU 的 `max_seqlen`）被拆到 `prepare_encoder_metadata()`，eager 与 graph 共用；模型类改为继承 main 上的 `Qwen2VLEncoderCudaGraphMixin`，只实现 `get_encoder_cudagraph_config()`，并因 patch embedding 位于 `patchifier` 下、且没有 `input_norm` 而覆盖了 `prepare_encoder_cudagraph_capture_inputs()`；另加一个 `visual` 属性把 `vision_tower` 暴露给 mixin。整个 vision tower（patch embed + 全部 ViT block + merger）进入 graph。上一版硬编码的 512 token 上限已删除，改用框架默认 budget 范围。新增使用 dummy 权重的 replay/阈值专项测试，文档表与 example 也已注册。对照 main 未发现正确性问题，剩下的都是测试与验证层面的小建议。

## 2. 背景与动机 (Background & Motivation)

属于 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项。dots.ocr 的视觉塔与 Qwen2-VL 系同构：拼接后的 `pixel_values` + `image_grid_thw`、2D RoPE、varlen attention、2×2 patch merger。因此本版直接复用 #66067 引入的 `Qwen2VLEncoderCudaGraphMixin`，与 Qwen2-VL / Qwen2.5-VL / Qwen3-VL / GLM-4.1V 走同一条 capture/replay 约定。

演进过程：上一版（`a862d87f`）自行实现了全部协议方法，并因旧版 power-of-2 budget 网格下文档页被 pad 到 2048（0.56–0.61×）而把上限压到 512。11-26 @shen-shanshan 的 review 要求：复用 mixin、在当前细粒度网格上重新测量并去掉 512 上限、把模型特定断言移出共享测试、注册 example。作者当天 rebase 到 `23b246364`，压成一个提交（`05d88364`），四点全部处理。

描述中的新数据（A100-80GB、BF16、TP1、只测 encoder、单图、20 次取中位数、对比未 pad 的 eager）：64→64 为 3.35×，128 为 1.99×，256 为 1.26×，512 为 1.03×，513→640 为 0.78×，1024 为 1.01×，1025→1152 为 0.98×，4096 为 1.00×。作者的解释是：超过约 512 token 后，42 层的 tower 已经 GPU-bound，graph 只在小图上有收益；以大页面为主的部署可以调低 `encoder_cudagraph_max_token_budget`。正确性验证在 RTX 3090 上完成：专项测试 6 个 case 通过，恢复 512 上限后 6 个全部失败（反向对照）；真实权重的共享图片测试通过；`LLM.generate` 下 64/128/768/1610 token 的图和一个混合 batch 全部命中 graph（6 hits / 0 misses），输出 token ID 与 eager 完全一致；默认 budget（64–4096 共 34 档）捕获耗时 9 s、显存 1.52 GiB。描述明确列出未覆盖的范围：H100、ROCm、量化部署、本提交上的 TP>1、在线 serving benchmark。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/dots_ocr.py` (+133 -12) | `DotsVisionTransformer.prepare_encoder_metadata(grid_thw, *, max_batch_size, max_seqlen_override, device)`；`forward(hidden_states, grid_thw, *, encoder_metadata=None)`；`DotsOCRForCausalLM` 继承 `Qwen2VLEncoderCudaGraphMixin`，新增 `visual` 属性、`get_encoder_cudagraph_config()`（`modalities=["image"]`，4 个 buffer key）和图片专用的 `prepare_encoder_cudagraph_capture_inputs()` |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+117) | `MODEL_CONFIGS["dots_ocr"]`（真实 checkpoint、`core_model`、显式 budget `[4096]`）；新增 `_check_dots_ocr_replay_and_threshold` + `test_dots_ocr_vit_cudagraph_replay_and_threshold`（dummy 权重，1 层 text + 1 层 vision，`encoder_cudagraph_max_token_budget=1024`，6 个参数化 case） |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表新增 `DotsOCRForCausalLM` 行（字母序正确，Image ✅︎ / Video ❌︎ / Multi-Path ❌︎） |
| `examples/generate/multimodal/vision_language_offline.py` (+1) | `MODELS_SUPPORT_VIT_CUDA_GRAPH` 加入 `dots_ocr`（字母序正确；`run_dots_ocr` 没有写死 `enforce_eager`） |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[embed_multimodal 的图片 batch<br/>pixel_values + image_grid_thw] --> B{EncoderCudaGraphManager<br/>item 数 ≤ max_batch_size<br/>且总 token ≤ 最大 budget?}
    B -- 否 --> E[mixin.encoder_eager_forward<br/>visual pixel_values, grid_thw]
    B -- 是 --> S[mixin.select_encoder_cudagraph_items<br/>按 token 数降序重排]
    S --> C[mixin.prepare_encoder_cudagraph_replay_buffers<br/>visual.prepare_encoder_metadata grid, max_batch_size]
    C --> D[拷贝进共享前缀 buffer<br/>pixel_values / rotary_pos_emb 补零<br/>cu_seqlens 重复末值，max_seqlen 为 0-dim 不共享]
    D --> G[graph.replay<br/>patch_embed → N×VisionBlock varlen attn → post norm → merger]
    G --> H[默认 postprocess: scatter_output_slices clone]
    E --> H
    subgraph 启动时捕获 largest-first
      K[默认 range 64 .. min max_num_batched_tokens, max_model_len<br/>再被 encoder_cudagraph_max_token_budget 截断] --> L[DotsOCR.prepare_encoder_cudagraph_capture_inputs<br/>grid 1×m×ceil budget/B ·m<br/>patch 维取自 patchifier，max_seqlen_override = budget·m²]
      L --> M[mixin.encoder_cudagraph_forward 录制]
    end
```

```mermaid
graph LR
    P[DotsVisionTransformer.prepare_encoder_metadata]
    P --> F1[eager forward：encoder_metadata 为 None 时调用]
    P --> F2[capture：DotsOCR 覆盖版，带 max_batch_size + max_seqlen_override]
    P --> F3[replay：mixin 图片分支，带 max_batch_size]
    V[DotsOCRForCausalLM.visual 属性] -->|返回| T[self.vision_tower]
    MX[Qwen2VLEncoderCudaGraphMixin] -->|读取 self.visual| V
```

### 3.3 关键实现细节

- **元数据外提**：与 main 上 `Qwen2VisionTransformer.prepare_encoder_metadata` 结构一致：CPU 上 `accumulate` 得到 `cu_seqlens`，按 `max_batch_size` 用末值补齐后 `async_tensor_h2d`；`max_seqlen` 在 H2D 之前于 CPU 上计算，非 FA 系 backend 下为 `None`（replay 时 manager 跳过 `None`，`max_seqlen` 为 0-dim、不在共享 key 中，不会触发缺失报错）。
- **capture 覆盖**：与 mixin 图片分支逐行对应（ceil 容量、`[1, m, per_item*m]` grid、`max_seqlen_override = budget*m**2`），只有两点不同：patch 维度 `num_channels*temporal_patch_size*patch_size²` 取自 `patch_embed.patchifier`；dummy `pixel_values` 直接用 manager 传入的 dtype（dots.ocr 没有 `input_norm`）。没有视频分支，`max_frames_per_batch` 被忽略，因为 `modalities=["image"]`。
- **其余协议方法来自 mixin**：`get_input_modality`、`get_encoder_cudagraph_item_specs`（`output_tokens = t·(h/m)·(w/m)`，与 `_process_image_input` 的切分一致）、`select_encoder_cudagraph_items`、`prepare_encoder_cudagraph_replay_buffers`、`encoder_cudagraph_forward`、`encoder_eager_forward`。预计算 embedding（`image_embeds`）的 batch 由 `supports_batch` 排除，不会进入 mixin。
- **budget**：使用协议默认 `get_encoder_cudagraph_budget_range()`，即 `(64, min(max_num_batched_tokens, max_model_len))`，再由 `_generate_budgets()` 用 `encoder_cudagraph_max_token_budget`（默认 5120）截断。专项测试断言 `max_token_budget=1024` 时最大 budget 为 1024，作为防止上限被重新写死的回归测试。
- **测试**：专项测试复刻 main 上的 `test_kimi_k3_vit_cudagraph_replay_and_threshold`，在 worker 内直接调用 `manager.execute()`，用 `encoder_eager_forward` 作参考，误差上限为输出幅值的 2 个 bf16 ulp。6 个 case 依次覆盖：恰好填满最小 budget（64）、pad 到 224、恰好填满最大 budget（1024）、超出（1056）后走 eager、两图共享一次 replay、混合 batch 超出后整体走 eager。

## 4. 涉及的技术原理 (Technical Principles)

**dots.ocr 视觉编码器**：NaViT 式动态分辨率 ViT。图片按 14×14 patch 切分后拼接成 `[num_patches, C·T·P·P]`，每张图对应一行 `image_grid_thw=[1, h, w]`。2D RoPE 由 `(h, w)` 位置生成；attention 是按 `cu_seqlens` 分段的 varlen attention，每张图一个序列；42 个 block 之后是 post-trunk RMSNorm，最后由 2×2 `PatchMerger` 把 4 个相邻 patch 合成 1 个 token。结构与 Qwen2-VL 视觉塔相同，区别只在 patch embed 的封装（`DotsViTPreprocessor.patchifier`，Conv2d + RMSNorm，取 temporal 维第 0 帧）以及没有设备侧输入归一化。所以复用 Qwen2-VL mixin 时，只需要换掉 capture 时 dummy 输入的形状和 dtype。

**基于 token budget 的捕获与回放**：启动时按 budget 从大到小逐个捕获。同一 path 的所有 budget 共享一组最大尺寸的输入/输出 buffer，小 budget 使用其前缀视图；0-dim 的 `max_seqlen` 每个 budget 各自保存。运行时每个 batch 只回放能装下它的最小 budget，超出最大 budget 或 item 数超过 `max_batch_size` 时整批走 eager。padding 方式：`pixel_values`/`rotary_pos_emb` 尾部补零；`cu_seqlens` 重复末值，使 padded 序列长度为 0，varlen attention 不会把 padding 混进有效序列；merger 按 4 个 token 一组计算，有效 token 数总是 4 的倍数，padding 只产生被丢弃的尾部输出。

**`max_seqlen` 烘焙**：FA/Triton wrapper 在 Python 侧对 `max_seqlen` 做 `.item()`，捕获后这个值就固定在 kernel 参数里。capture 时用"单图吃满 budget"的上界（`budget·m²` 个 patch），保证任何能装进该 budget 的 batch 都正确；replay 时较大的 `max_seqlen` 只会多启动一些立即退出的 block。

**graph 何时更快**：一次 replay 只省掉 host 侧的 kernel launch 时间，却要付整个 captured 形状（含 padding）的 GPU 时间。作者的数据与 design doc 的 "One Replay per Batch" 一节吻合：64–256 token 的小图处于 launch-bound 区，收益为 1.3–3.4×；512 以上 GPU-bound，满 budget 基本持平，pad 较多的档位（513→640，padding 约 25%）慢约 22%。main 的网格在 1024 以下按四分之一倍频程取档，因此这一区间单档最多约 25% padding；1024 以上每 128 一档，padding 约 10%，基本持平（1025→1152 为 0.98×）。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@shen-shanshan（11-26，CHANGES_REQUESTED）**：要求 rebase 并复用 `Qwen2VLEncoderCudaGraphMixin`；在当前细粒度网格上重测 512 上限（该上限会压住 `encoder_cudagraph_max_token_budget`，让文档页一直走 eager）；把 `dots_ocr` 专属断言移出共享图片测试；在 example 列表中注册。**作者当天全部处理**：模型侧 diff 从约 +257 行降到约 +125 行；512 上限删除并附重测表；共享测试只保留配置项；新增专项测试，并给出恢复旧上限后 6 个 case 全部失败的反向对照。
- 作者说明 `tests/v1/cudagraph/test_encoder_cudagraph.py` 中有 3 个 `TestQwen3OmniAudioEncoderCudaGraphReplay` 失败，在其本地的干净 main 上同样失败，与本 PR 无关（本 PR 不改框架代码）。
- 上游 GPU CI 尚未触发：当前只有 DCO、readthedocs、Meta 内部检查和 Summary 通过；claude[bot] 因 PR 来自 fork 未运行。mergify 11-26 提示的冲突已通过 rebase 解决；对 main `8aceb970` 用 merge-tree 检查无冲突，且 `23b246364..8aceb970` 之间没有提交修改 encoder CG 框架、mixin、dots_ocr 或共享测试。
- 描述披露 AI 辅助（Claude，早期为 Codex），作者声明逐行审阅并重跑了专项测试。描述解释了设计取舍（为何覆盖 capture、为何保留默认上限），还给出了反向对照，AI 代码风险未见升高。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 数值 | 低 | 三条路径共用 `prepare_encoder_metadata()`；capture 覆盖与 mixin 图片分支逐行对应；作者报告 4 种尺寸加混合 batch 的 token ID 与 eager 一致，专项测试按 2 ulp 上限比对 |
| 性能：513–约 600 token 区间变慢 | 低 | 默认配置下单图 513→640 为 0.78×；design doc 已说明 eager 何时更快取决于模型，用户可调 `encoder_cudagraph_max_token_budget`；见「性能数据的可复现性」 |
| 兼容性：TP>1 / `mm_encoder_tp_mode="data"` | 低 | 本提交未在 TP>1 上验证；main 上的 dots TP 测试用 `enforce_eager=True`，不覆盖 encoder graph；见「TP / DP 下的 encoder graph 没有验证」 |
| 测试覆盖：共享配置用真实 3B 权重 | 低 | 见「共享测试配置可改用 dummy 权重」 |
| 可维护性：测试 helper 重复、eager 切片不对称 | 低 | 见对应 📝 条目 |
| 兼容性：attention backend | 低 | 只在 FA 系上验证；`TORCH_SDPA` 等 backend 的捕获限制是框架层面的通用问题（Qwen 系同样存在），非本 PR 引入 |

---

## 7. Review 意见 (Findings)

对照 vllm main `8aceb970`（PR 基于 `23b246364`，落后 main 145 个提交，期间没有影响 encoder CG 接口的改动，无合并冲突）。相对上一次 review（head `a862d87f`，对照 main `632ba4f`），新提交已处理以下意见：**512 token 上限已删除**，改用默认 range，并有回归测试防止上限被重新写死；**改为复用 `Qwen2VLEncoderCudaGraphMixin`**；**共享图片测试中的 `if model_id == "dots_ocr"` 分支已移除**，默认 budget 网格由新的专项测试覆盖；**example 已注册**；函数内 import 与 `values.pop` 修改入参两个小问题随迁移到 mixin 一并解决。仍未处理的有两项：共享测试配置仍使用真实 checkpoint；eager `[:, :hidden_size]` 切片在 graph 路径没有对应操作。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（与 main 签名一致：`path` / `axis_keys` / `values`） | ✅ |
| 复用 main 已有实现（mixin） | ✅ 仅覆盖必要的 capture |
| eager / graph 共用元数据 | ✅ |
| budget range（不硬编码上限） | ✅ 使用默认 range |
| 文档支持表（字母序、✅︎/❌︎、列数） | ✅ |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | ✅ |
| `test_vit_cudagraph.py` case | ✅ 共享配置 + 专项 replay/阈值测试（⚠️ 共享配置用真实权重） |
| 单测（`test_encoder_cudagraph.py`） | — 无框架改动，不需要 |
| 当前 main 上的 benchmark | ⚠️ 有 encoder 微基准（A100），未给出命令，没有端到端数据 |
| 精度 | ✅ 输出 token ID 与 eager 完全一致（OCR 场景足够） |

| 意见类型 | 数量 |
|---------|------|
| 【测试】 | 1 |
| 【兼容性】 | 1 |
| 【性能】 | 1 |
| 【可维护性】 | 2 |

（🔴 0 / ⚠️ 0 / 📝 5）

### 📝 建议 / 备注

**📝【测试】共享测试配置可改用 dummy 权重** `[已验证]`
- **问题**：`test_vit_cudagraph.py:479-491` 的 `MODEL_CONFIGS["dots_ocr"]` 使用完整的 `rednote-hilab/dots.ocr`（约 3B）并带 `core_model` 标记，而共享的 `test_vit_cudagraph_image` 只断言输出非空。同一 PR 的专项测试（:1119-1120）已证明 `load_format="dummy"` + `dummy_hf_overrides(model_arch="DotsOCRForCausalLM")` 对这个模型可用；main 上 `kimi_k3` 的配置正是把这两项放进 `vllm_runner_kwargs`，供共享测试和专项测试共用。
- **影响**：每次 CI 都要下载并加载 3B 权重（作者本地 83 s），却没有比 dummy 权重多验证任何东西；专项测试则需要单独再写一遍 dummy 参数。main 上也有 Qwen2.5-VL-3B 用真实权重的先例，所以这只是改进项，不构成阻塞。
- **行动**：建议作者把 `load_format="dummy"` 和 `hf_overrides` 移进 `MODEL_CONFIGS["dots_ocr"].vllm_runner_kwargs`，专项测试直接用 `**config.vllm_runner_kwargs`（参照 `test_kimi_k3_vit_cudagraph_replay_and_threshold`）；真实权重的 OCR 正确性已有 `test_dots_ocr.py` 覆盖。

**📝【兼容性】TP / DP 下的 encoder graph 没有验证** `[已验证]`
- **问题**：模型声明了 `supports_encoder_tp_data = True`。`mm_encoder_tp_mode="data"` 且 TP>1 时，manager 会用 `_dp_shard` / `_dp_gather` 自行分片并 all_gather（依赖 `out_hidden_size`），不再走 eager 的 `run_dp_sharded_mrope_vision_model`。描述写明 "TP>1 on this commit" 未覆盖；main 上 `test_dots_ocr_tensor_parallel_without_host_sync` 用的是 `enforce_eager=True`，encoder graph 不会被创建。上一版只在旧的自定义实现上测过 TP2。
- **影响**：路径本身与 Qwen 系共用、属于框架通用代码，风险低；但 dots.ocr 的 TP2 / DP 组合在 graph 开启时目前没有任何验证。
- **行动**：建议作者在本提交上补跑一次 TP=2（默认模式与 `mm_encoder_tp_mode="data"` 各一次）、不加 `enforce_eager` 的 OCR 对比，并把结果写进描述。

**📝【性能】性能数据的可复现性** `[已验证]`
- **问题**：描述中的加速表是 A100 上"只测 encoder、单图"的微基准，没有给出脚本或命令，也没有 `vllm bench mm-processor --dataset-name random-mm` 这类端到端 graph on/off 对照。表中 513→640 为 0.78×，说明默认配置下这一尺寸区间的 encoder 延迟会变差；捕获 34 档 graph 需要 1.52 GiB 显存。
- **影响**：数字方向可信，与 design doc 的 launch-bound 分析一致，PR 也没有把性能作为卖点，所以不阻塞；但别人无法复现，部署者也看不到端到端 TTFT 的影响。
- **行动**：建议作者在描述中补充微基准脚本或命令；如有条件，补一组 `vllm bench mm-processor`（例如 448×448 与 1000×800 两档，graph on/off）的结果。

**📝【可维护性】专项测试 helper 与 `_check_k3_replay_and_threshold` 几乎相同** `[已验证]`
- **问题**：`test_vit_cudagraph.py:1031-1078` 的 `_check_dots_ocr_replay_and_threshold` 与 main 上的 `_check_k3_replay_and_threshold` 只有构造 `kwargs` 的几行不同（`pixel_values` 形状/dtype 与 `grid_thws` / `image_grid_thw` 键名），manager 获取、hit/miss 断言、2 ulp 误差上限完全一样。另外 6 个参数化 case 各自启动一次引擎并捕获 17 张 graph。
- **影响**：以后再有模型照搬这个模式，会出现第三份、第四份拷贝；修改误差上限或 manager 访问方式时要逐份同步。
- **行动**：建议作者把公共部分提成一个接受 `make_kwargs(runner, grids)` 回调的 helper，供 K3 与 dots.ocr 共用（也可以留作 follow-up）；可选地在一次 `vllm_runner` 内依次跑完 6 个 case，以减少 CI 启动次数。

**📝【可维护性】eager 切片与 capture 覆盖的小问题** `[已验证]`
- **问题**：① `_process_image_input`（`dots_ocr.py:780`，不在 diff 中）对 tower 输出做了 `[:, : self.config.hidden_size]` 切片，而 graph 路径和 manager 的 eager fallback（mixin 的 `encoder_eager_forward`）都不做。当前 checkpoint 的视觉输出宽度与 LLM hidden size 都是 1536，切片实际不起作用。② `prepare_encoder_metadata` 没有 `max_frames_per_batch` 关键字参数，mixin 的视频分支和默认 capture 都会传这个参数。现在靠 `modalities=["image"]` 和覆盖 capture 避开，但如果以后有人删掉覆盖、改用 mixin 默认实现，会直接报 `TypeError`。
- **影响**：如果出现视觉输出宽度与 LLM hidden size 不同的变体 checkpoint，开启 graph 后 embedding 宽度会与 eager 不一致；mixin 演进时 dots.ocr 容易被漏掉。
- **行动**：建议作者删掉 eager 路径中不起作用的切片，或在 `get_encoder_cudagraph_config` 旁用断言保证两个宽度相等；给 `prepare_encoder_metadata` 加一个被忽略的 `max_frames_per_batch: int | None = None` 参数，与 Qwen2-VL tower 的签名保持一致。

## 8. 结论 (Verdict)

✅ **LGTM** — 上一轮的四条主要意见（复用 mixin、删除 512 上限、清理共享测试、注册 example）都已按 maintainer 要求处理。实现与 main 上 Qwen2-VL 系 mixin 的约定逐行一致，eager 与 graph 共用元数据，有反向对照测试，token ID 与 eager 完全一致，没有发现会导致错误输出、捕获越界或输出别名的问题。剩下的 5 条 📝（dummy 权重、TP/DP 验证、benchmark 命令、测试 helper 去重、切片不对称）可以在合入前顺手处理，也可以放到 follow-up；合入前需要 maintainer 触发 `/ci run`。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/models/multimodal/generation/test_vit_cudagraph.py:479-491` — 📝 comment

```text
Nit: the new replay/threshold test already shows that dummy weights work for this model, so could we put `load_format="dummy"` and `hf_overrides=partial(dummy_hf_overrides, model_arch="DotsOCRForCausalLM")` into this config's `vllm_runner_kwargs`, like the `kimi_k3` entry? The shared image test only checks that the output is non-empty, so loading the full 3B checkpoint in CI does not add coverage, and OCR correctness with real weights is already covered by `test_dots_ocr.py`. Then `test_dots_ocr_vit_cudagraph_replay_and_threshold` can just pass `**config.vllm_runner_kwargs`.
```

**C2** `tests/models/multimodal/generation/test_vit_cudagraph.py:1031-1040` — 📝 comment

```text
This helper is almost identical to `_check_k3_replay_and_threshold`; only the kwargs construction differs. Maybe it's better to factor the shared part into one helper that takes a `make_kwargs(runner, grids)` callback, so the next model following this pattern does not add a third copy. A follow-up PR is fine too.
```

**C3** `vllm/model_executor/models/dots_ocr.py:818-823` — 📝 comment

```text
QQ: Have you tried TP=2 on this commit with encoder CUDA graphs enabled, both in the default mode and with `mm_encoder_tp_mode="data"`? The model sets `supports_encoder_tp_data = True`, so in data mode the manager shards and all-gathers by itself (using `out_hidden_size`) instead of going through `run_dp_sharded_mrope_vision_model`. The existing `test_dots_ocr_tensor_parallel_without_host_sync` uses `enforce_eager=True`, so it does not cover this path. A quick OCR comparison against eager in the PR description would be enough.
```

**C4** `vllm/model_executor/models/dots_ocr.py:812-816` — 📝 comment（锚定在新增的 `visual` 属性；`_process_image_input` 中的切片在 :780，不在 diff 中）

```text
Small asymmetry: the eager `_process_image_input` still slices the tower output with `[:, : self.config.hidden_size]`, but the graph path and the manager's eager fallback (`encoder_eager_forward` from the mixin) do not. It is a no-op for the current checkpoint (both widths are 1536), but I suppose we should either drop that slice or assert that the two widths match, so the graph and eager outputs cannot diverge for a future variant.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the quick update. Reusing Qwen2VLEncoderCudaGraphMixin with only the capture override, sharing prepare_encoder_metadata() between eager and graph, dropping the 512-token cap, and adding a replay/threshold test with a negative control all look good, and token IDs match eager. A few optional nits: move dummy weights into the shared dots_ocr test config, factor the duplicated replay-check helper, and confirm TP=2 or data-parallel encoder mode with graphs enabled on this commit. LGTM from the ViT CUDA graph side once CI passes.
```
