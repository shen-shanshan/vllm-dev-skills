---
pr: 69223
repo: vllm-project/vllm
head_sha: 12a2f66b004d4bf9b2dbca49f9a34b8c374442c1
verdict: lgtm
reviewed_at: 2026-11-30T04:16:16Z
skill: vllm-vit-cg-pr-review
main_sha: 8aceb970
---

# PR #69223: [MM][CG] Add encoder CUDA graph support for Phi-4-reasoning-vision

> **Author**: @shuoyue21 | **State**: OPEN（非 draft，`verified` 标签，未加 `ready`，完整 CI 未运行） | **Date**: 2026-11-22（最近更新 2026-11-26）
> **Branch**: `feat/phi4siglip-vit-cudagraph` → `main` | **Labels**: documentation, multi-modality, nvidia, verified
> **Changes**: +772 -75 lines across 5 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `8aceb970`）。本次为复审：上一版报告针对 head `a14b4a2c`，新 head `12a2f66b` 只多了 1 个提交（注册 example），PR 描述同步更新了按分辨率分档的性能数据。

---

## 1. 总结 (Summary)

本 PR 为 `Phi4ForCausalLMV`（`microsoft/Phi-4-reasoning-vision-15B`，NaFlex SigLIP2 vision tower 加 LLaVA MLP projector）实现 `SupportsEncoderCudaGraph`。按 1D token budget 把 `vision_tower`（取倒数第二层）和 `multi_modal_projector` 捕获进 CUDA graph；位置编码插值和 attention 元数据在 graph 外，由 CPU 侧 `spatial_shapes` 预先算好。eager 路径的打包方式也一并改了：不再用 mask，改为按 `spatial_shapes` 取每行前缀，去掉了 3 次 host-device 同步。新提交把 `phi4_siglip` 注册进了 offline example。PR 描述补充了 256 到 3600 patch 的 10 档 encoder 延迟数据：小图快 27–61%，1024–2304 patch 基本持平，约 3100–3600 patch 的大图因 bucket padding 比 eager 慢 4.5–6.7%，并说明用户可以调低 `encoder_cudagraph_max_token_budget` 来规避。E2E 的结论也改成了"处于噪声范围内"。上一轮的 ⚠️ 意见已全部处理，剩下的都是 📝 级备注。

## 2. 背景与动机 (Background & Motivation)

本 PR 是 ViT full CUDA graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项。main 上已有一个 SigLIP2 NaFlex tower 的 CG 先例：LFM2-VL（`lfm2_vl.py`，同样复用 `lfm2_siglip2.Siglip2Model`）。本 PR 没有照搬 LFM2-VL 手工拆开 embeddings/encoder 的写法，而是把打包后的位置编码计算抽成 `Siglip2VisionEmbeddings.get_packed_pos_embeds()`，并给 `Siglip2Model.forward` 加上 `pos_embeds` / `sequence_lengths` 两个关键字参数。这样 graph 路径可以直接复用完整的 `Siglip2Model.forward`（包括 `select_layers=[-2]`）。

作者给出的结果（RTX 4090 / BF16 / TP=1 / FLASH_ATTN / 默认 budget，28 档 `[256..5120]`，0.79 GiB）：
- `vllm bench mm-processor` random-mm，每个分辨率 20 次 warmup 加 100 次计时：256×256 均值 13.99→5.40 ms（−61.4%），448×448 −26.8%，512–768 基本持平（P99 最多 −21.6%），896×896 到 1280×960 慢 4.5–6.7%。
- `vllm bench serve`：TTFT 在噪声范围内，700 个请求、1400 张图全部命中 graph。
- MMStar 120 个样本：准确率 61.67% 不变，120/120 输出完全一致。
- 描述中特别注明：HF `refs/pr/8` 的 remote code（`modeling_phi4_visionr.py:347`）在 `transformers >= 5.4` 下把 CHW 张量的维度取错，导致所有分辨率都塌缩成 256 patch。多分辨率 benchmark 用的是本地修补过的副本。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/model_executor/models/phi4siglip.py` (+461 −42) | 实现全部协议方法。新增 `_pack_pixel_values`（前缀切片打包）、`_prepare_vision_attn_metadata`（按 backend 生成 `cu_seqlens` / `max_seqlen` / `sequence_lengths`）和 `_encode_images`（eager 共用）；`Phi4SiglipImagePixelInputs` 允许 `list[Tensor]`（`d` 维可以不同） |
| `vllm/model_executor/models/lfm2_siglip2.py` (+96 −33) | 新增 `get_packed_pos_embeds()`；embeddings/transformer/model 的 `forward` 支持预先算好的 `pos_embeds`；`sequence_lengths` 一路透传到 `MMEncoderAttention`，并加进 `support_torch_compile` 的 `dynamic_arg_dims` |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+213) | 新增 `phi4siglip` e2e case（dummy 权重、2 层 vision、budget `[3600, 7200]`）；新增 176 行 GPU 单测：tiny config，以 SDPA eager 为参考，对每个可用 backend 做 capture+replay，用 NaN 填充 padding 来验证隔离，最后验证回退 |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表新增 `Phi4ForCausalLMV`（Image ✅︎ / Video ❌︎ / Multi-Path ❌︎），位置符合字母序 |
| `examples/generate/multimodal/vision_language_offline.py` (+1，**新提交**) | 把 `"phi4_siglip"` 加入 `MODELS_SUPPORT_VIT_CUDA_GRAPH`。该列表在 main 上本来就不是字母序，追加在末尾可以接受 |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[mm_kwargs: pixel_values 补齐张量或 list<br/>spatial_shapes 在 CPU] --> B{EncoderCudaGraphManager<br/>batch token 数 ≤ 最大 budget<br/>且 item 数 ≤ max_batch_size?}
    B -- 否 --> E[encoder_eager_forward<br/>_encode_images]
    B -- 是 --> C[prepare_encoder_cudagraph_replay_buffers<br/>CPU 上算 lengths = h*w]
    C --> PK[_pack_pixel_values<br/>按前缀切片后拼接]
    C --> PE[get_packed_pos_embeds<br/>逐图双线性插值，在 graph 外]
    C --> AM[_prepare_vision_attn_metadata<br/>cu_seqlens / sequence_lengths<br/>丢弃 max_seqlen，保留捕获时的上界]
    PK & PE & AM --> D[manager 拷入共享前缀 buffer<br/>cu_seqlens 重复末值 / 其余补零]
    D --> G[[CUDA graph replay:<br/>patch_embed + pos_embeds → SigLIP2 encoder 取倒数第二层 → MLP projector]]
    G --> H[scatter_output_slices，clone]
    E --> SP[torch.split 按 h*w 切分]
```

```mermaid
graph LR
    P[phi4siglip.Phi4ForCausalLMV<br/>eager 与 graph 共用] --> S[lfm2_siglip2.Siglip2Model.forward<br/>新增 pos_embeds / sequence_lengths]
    CE[Cosmos3-Edge eager/compile] --> S
    L[lfm2_vl graph 路径<br/>自己的 _get_lfm2vl_pos_embeds] -->|手工调用| S2[Siglip2VisionEmbeddings / Siglip2Encoder]
    S --> S2
```

### 3.3 关键实现细节

- **协议实现与 main 对齐**：签名带 `path` / `axis_keys`，使用 `EncoderCudaGraphCaptureInputs(values=...)`，没有用已删除的接口。base `cb85c4e9ef` 到 main `8aceb970` 之间，`interfaces.py` / `encoder_cudagraph.py` / `encoder_cudagraph_defs.py` 只多了 #69116 的 audio `eager_fallback_fast_path`（可选开启，与本模型无关）。
- **buffer 设计**：`buffer_keys = [pixel_values_packed, pos_embeds, cu_seqlens, max_seqlen]`，FLASHINFER 下再加 `sequence_lengths`。capture 时用一条 `[token_budget]` 长序列，`cu_seqlens` 补齐到 `max_batch_size`。replay 时去掉 `max_seqlen`（0-dim scalar，不参与共享前缀 buffer），保留捕获时的上界。FLASHINFER 的 `cu_seqlens` 用 `MMEncoderAttention.get_cu_seqlens_padding_logics` 填充。对 main 上非 FlashInfer backend（包括 #69116 之后同样接受 `sequence_lengths` 的 TRITON_ATTN），`maybe_compute_seq_lens` 返回 `None`，capture 和 replay 的 key 集合一致。
- **dtype 一致**：capture 的 `pos_embeds` 用 `position_embedding.weight.dtype`，replay 的 `resize_positional_embeddings_packed` 输出同一 dtype；pixel buffer 用 `patch_embedding.params_dtype`。
- **budget range**：min 为 `min_num_patches`（默认 256，可以被 `mm_processor_kwargs` 覆盖），max 为 `min(max_num_batched_tokens, max_model_len)`，没有在模型里写死上限。`EncoderItemSpec.output_tokens == input_size == h*w`（projector 不做 merge）。在 main 的网格上，3136 patch 落到 3456 档，3600 落到 3840 档，与作者表格中的 padding 比例一致。
- **安全回退**：TORCH_SDPA（wrapper 内部调用 `.tolist()`）、动态 FP8 vision attention、或 vision/projector 任一参数在 CPU 上（非 UVA offload）时，返回 `modalities=[]`。
- **eager 路径改写（所有用户都会走到）**：不再读 `pixel_attention_mask`，按 `spatial_shapes` 的 `h*w` 取每行前缀；TORCH_SDPA 下 `cu_seqlens` 留在 CPU。

## 4. 涉及的技术原理 (Technical Principles)

**NaFlex SigLIP2**：图像保持原始宽高比，切成数量可变的 16×16 patch（Phi-4-reasoning-vision 默认 256 到 3600 个），每张图的 `(h, w)` 都不同。位置编码要从固定网格（`position_embedding_size²`）双线性插值到 `(h, w)`。这个形状取决于输入数据，所以必须在 graph 外、host 已经知道 `h, w` 的时候完成，再作为固定大小的 buffer 传进 graph。

**基于 budget 的 encoder CUDA graph**：manager 按 token budget 预先捕获若干张 graph（main 网格：1024 以内按 1/4 倍频程，2560 以内步长 128，再往上 1/8 倍频程并向上取整到 128，上限 `encoder_cudagraph_max_token_budget=5120`）。每个 batch 只 replay 一次能装下整个 batch 的最小 budget。graph 只节省 host launch 时间：小图受 launch 限制，收益大；大图受 GPU 算力限制，padding 带来的额外计算会让 graph 反而更慢。作者的分档数据清楚地展示了这三个区间（launch-bound / 交叉区 / compute-bound）。

**变长 attention 的 padding**：打包后的序列用 `cu_seqlens` 标出边界。padding 段通过重复 `cu_seqlens` 的末值变成长度为 0 的序列，不参与任何真实序列的 attention；补零的 pixel/pos 行产生的输出会被 `scatter_output_slices` 丢掉。单测用 NaN 填充 padding 区域，直接验证了这一点。

**共享前缀 buffer（#65084）**：budget 从大到小依次捕获，同一 path 的输入/输出 buffer 按最大 budget 分配，较小的 budget 使用它的前缀视图。因此 replay 必须提供每个共享 buffer，0-dim scalar（如 `max_seqlen`）则各自独立。本 PR 的 key 处理符合这一约束。

## 5. 评论区讨论亮点 (Discussion Highlights)

- @shen-shanshan 在 11-26 留了一条 COMMENTED review（内容与上一版报告 §10 相同），要求补充真实分辨率下的 encoder 延迟、说明变慢区间（而不是在模型里写死 budget 上限）、收敛 E2E 结论、注册 example。
- 作者 11-26 回复并处理了全部四点：新提交 `12a2f66b` 注册了 example，并跑了 `--enable-vit-cuda-graph` 冒烟测试；PR 描述补了 10 档分辨率的数据表，写明慢 4.5–6.7% 的区间和规避办法（调低 `encoder_cudagraph_max_token_budget`）；E2E 改为"处于噪声范围内"。
- 作者此前补充过 `lfm2_siglip2.py` 的向后兼容验证：对 `Lfm2VLForConditionalGeneration`（eager 加 CG capture/replay，`rtol=atol=0.016`）和 `Cosmos3EdgeVisionEncoder`（`compile_mm_encoder=True`，动态帧数）都用 tiny config 在 GPU 上验证过。
- claude[bot] / copilot 因为 fork 权限和配额问题没有实际 review。CI 只跑了 pre-commit / DCO / readthedocs（全部通过），还没有 `ready` 标签，模型测试没有跑。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 大图（约 3100–3600 patch）在默认配置下比 eager 慢 4.5–6.7% | Low | 已在 PR 描述中如实说明并给出规避办法；功能默认关闭 |
| benchmark 依赖本地修补过的 HF remote code | Low | 见 §7「性能数字依赖本地修补的 remote code」 |
| 共享 SigLIP2 代码改动影响 LFM2-VL / Cosmos3-Edge | Low | 位置参数保持兼容，作者已做 tiny 验证；模型 CI 尚未运行 |
| eager 打包假设"有效 patch 是每行前缀" | Low | 对 HF Siglip2 processor 成立，见 §7 备注 |
| TP>1 / FLASHINFER 未验证，CI 未覆盖默认 budget 网格 | Low | 见 §7「测试覆盖」 |
| 落后 main 451 个提交 | Low | 与 main 三方合并没有冲突，框架接口未变；合入前需要跑一次 CI |

---

## 7. Review 意见 (Findings)

对照 vllm main `8aceb970`。PR base `cb85c4e9ef` 落后 main 451 个提交，但 encoder CG 框架在这段时间只多了可选开启的 audio fast path（#69116）。`docs` / `examples` / `test_vit_cudagraph.py` 与 #64311（DeepSeek-OCR2）有重叠改动，用 `git merge-tree` 检查过，没有冲突。

**相对上一版（head `a14b4a2c`）已处理的意见**：
- 「性能证据只覆盖 256×256」→ 已补 256 到 3600 patch 共 10 档数据，写明变慢区间和 `encoder_cudagraph_max_token_budget` 规避办法，没有在模型里写死上限。✅
- 「E2E TTFT 表述偏强」→ 已改为"处于噪声范围内"。✅
- 「example 未注册」→ 新提交 `12a2f66b` 已加入 `MODELS_SUPPORT_VIT_CUDA_GRAPH`。✅
- 仍未处理（代码未改）：`get_max_frames_per_video` 冗余、静默回退只打 info 日志、与 LFM2-VL 的孪生实现、前缀假设的 docstring、TP>1 覆盖。这些原本就是 📝 级，下面保留。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（对齐 main 接口） | ✅ |
| capture / replay key 集合与 dtype 一致、共享前缀 buffer 约束 | ✅ |
| 文档支持表（字母序、✅︎/❌︎、列数） | ✅ |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | ✅（新提交） |
| `test_vit_cudagraph.py` e2e（小/dummy 模型） | ✅ dummy 权重 + 2 层 vision |
| graph vs eager 单测 | ✅ 多 backend + NaN padding 隔离 + 回退 |
| encoder benchmark（真正送图，按分辨率分档） | ✅ 10 档，含变慢区间 |
| 精度 | ✅ MMStar 120 样本 + 120/120 输出一致 |

| 意见类型 | 数量 |
|---------|------|
| 【性能】 | 1 |
| 【接口同步】 | 1 |
| 【兼容性】 | 1 |
| 【可维护性】 | 1 |
| 【测试】 | 1 |
| 【正确性】 | 1 |

### 📝 建议/备注

**📝【性能】性能数字依赖本地修补的 HF remote code，需要说明精度测试用的是哪份 processor** `[已验证]`
- **问题**：PR 描述写明，HF `refs/pr/8` 的 `modeling_phi4_visionr.py:347` 在 `transformers >= 5.4` 下把每张图都塌缩成 `min_num_patches=256`，多分辨率 benchmark 用的是本地修补过的副本。vLLM 的 processor 走的就是这份 remote code（`trust_remote_code=True`，registry 里固定 `revision="refs/pr/8"`）。描述没有说明 MMStar 精度测试和 E2E serving 用的是修补版还是原版 processor。
- **影响**：用 stock checkpoint 无法复现分档表。如果 MMStar 用的是原版 processor，那么"120/120 一致"只覆盖了 256-token 这一档 graph，大 budget（例如 3840）的端到端一致性只有单测（tiny config，最大 160 token）在支撑。当前 stock 用户实际上所有图都是 256 patch，正好落在 graph 收益最大的区间。
- **行动**：建议作者在描述中注明 MMStar / serving 用的是哪份 processor；如果用的是原版，最好用修补版补一次 MMStar（或者至少几张大图的 eager vs graph 输出对比）。同时附上提交给 HF 仓库的修复链接（如果有），方便 reviewer 复现。

**📝【接口同步】`get_max_frames_per_video()` 返回 0 是冗余实现** `[已验证]`
- **问题**：`phi4siglip.py:605-606`。main 上的 manager 不调用这个方法，只读 `EncoderCudaGraphConfig.max_frames_per_video`（默认 1）；只有声明视频模态的模型会在自己的 config 里调用它（glm4_1v / lfm3_vl / minicpmv / qwen2_5_vl）。本模型只支持图片，而且显式继承了协议，删掉也不影响 `supports_encoder_cudagraph` 的判断。maintainer 在 #41759 / #43591 / deepseek_vl2 等 PR 中都要求删除同类实现（参考 #41234）。
- **影响**：没有运行时影响，但会让后来者误以为这是必需方法。sibling LFM2-VL 也有同样的写法，容易被继续照抄。
- **行动**：建议作者删除该方法。

**📝【兼容性】不安全配置下静默回退，用户只能看到 info 级日志** `[已验证]`
- **问题**：`phi4siglip.py:582-599` 在 TORCH_SDPA / 动态 FP8 / CPU offload 时返回 `modalities=[]`。main 上 `EncoderCudaGraphManager.capture()`（`encoder_cudagraph.py:331-333`）只打印一条 `logger.info("Encoder CUDA graph capture skipped: no supported modalities.")`，不说明原因。
- **影响**：用户显式开了 `cudagraph_mm_encoder`，却不知道为什么没生效（比如平台默认的 ViT backend 是 TORCH_SDPA）。
- **行动**：建议作者在返回空 modalities 时用 `logger.warning_once` 打出具体原因（不满足的是哪一个条件）。

**📝【可维护性】与 LFM2-VL 的 SigLIP2 graph 路径形成孪生实现** `[已验证]`
- **问题**：本 PR 新增的 `Siglip2VisionEmbeddings.get_packed_pos_embeds()`（`lfm2_siglip2.py:50-77`）和 main 上 `lfm2_vl.py:1004` 的 `_get_lfm2vl_pos_embeds()` 做的是同一件事，后者还手工拆开了 embeddings/encoder 的调用。
- **影响**：两套实现以后可能会漂移（maintainer 在 #40830 提过的"消除冗余"问题）。
- **行动**：不阻塞本 PR。建议作者在 follow-up 中让 LFM2-VL 改用 `get_packed_pos_embeds` / `pos_embeds` 参数。

**📝【测试】CI 未覆盖默认 budget 网格；只验证了 TP=1** `[推测]`
- **问题**：e2e case 固定 `encoder_cudagraph_token_budgets=[3600, 7200]`（`test_vit_cudagraph.py:579`），单测固定 `[64, 160]`，作者报告的默认网格（28 档，min=256）在 CI 中没有覆盖。所有验证都是 TP=1，而 FLASHINFER 的 `cu_seqlens` 缩放依赖 `_vision_tp_size`。
- **影响**：默认配置的捕获路径和 TP>1 + FLASHINFER 组合缺少覆盖（作者的 benchmark 已经手工跑过默认网格，风险不大）。
- **行动**：建议 review 时追问是否测过 TP=2 + FLASHINFER；e2e case 可以考虑去掉显式 budget，直接走模型的自动推断范围。

**📝【正确性】eager 打包改为依赖"有效 patch 是每行前缀"** `[推测]`
- **问题**：`_pack_pixel_values`（`phi4siglip.py:371-409`）不再读 `pixel_attention_mask`，改为按 `h*w` 取前缀切片。这对 HF Siglip2 processor（在尾部 padding）成立，作者也给出了 `max_abs_diff=0` 的对比。
- **影响**：如果以后 processor 改了 padding 布局，这里会静默取错 patch；而且这个改动对没开 CG 的用户同样生效。
- **行动**：建议作者在 `_pack_pixel_values` 的 docstring 中写明这个前提（或者在 debug 模式下断言 mask 的有效前缀等于 `h*w`）。

**亮点（无需修改）**：capture/replay 的 buffer key 集合一致，`max_seqlen` 的处理符合共享前缀 buffer 规则；`spatial_shapes` 使用 `keep_on_cpu=True`，在 `VLLM_GPU_SYNC_CHECK=error` 下测试通过；单测用 NaN 填充 padding 验证隔离，并覆盖 list / stacked 两种输入和回退；分档 benchmark 如实报告了 graph 变慢的区间，并给出用全局旋钮规避的办法，没有在模型里写死上限。

## 8. 结论 (Verdict)

✅ LGTM：实现正确，与 main 接口一致；上一轮的三条 ⚠️（真实分辨率的性能数据、E2E 结论、example 注册）都已处理，剩下的都是 📝 级清理和澄清（删除冗余的 `get_max_frames_per_video`、回退时打 warning、说明精度测试用的是哪份 processor），可以在本 PR 顺手改，也可以放到 follow-up。合入前需要加 `ready` 跑一次完整 CI。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/models/phi4siglip.py:605-606` — 📝 comment

```text
This method is not needed: the manager only reads EncoderCudaGraphConfig.max_frames_per_video (default 1), and get_max_frames_per_video() is only called by models that build a video config themselves. Since this model is image-only and explicitly inherits SupportsEncoderCudaGraph, removing it does not affect supports_encoder_cudagraph(). FYI, the same cleanup was requested in #41759 and #43591 (see #41234). Can we just remove it?
```

**C2** `vllm/model_executor/models/phi4siglip.py:582-599` — 📝 comment

```text
When graph_safe is False we return modalities=[], and the manager only logs "Encoder CUDA graph capture skipped: no supported modalities." at info level. Since the user explicitly enabled cudagraph_mm_encoder, could we log a warning_once with the actual reason here (TORCH_SDPA backend, dynamic FP8 attention, or CPU-offloaded weights)? That would make it much easier to understand why the graph is not used, e.g. on platforms whose default ViT backend is TORCH_SDPA.
```

**C3** `tests/models/multimodal/generation/test_vit_cudagraph.py:584` — 📝 comment（锚定在新增的 `refs/pr/8` 配置行；问题本身在 PR 描述中）

```text
Thanks for the per-resolution table, it clearly shows where graphs help and where padding makes them slower. QQ: the description says the multi-resolution benchmark used a locally patched copy of refs/pr/8's modeling_phi4_visionr.py, because with transformers >= 5.4 every image collapses to 256 patches. Was the MMStar parity run done with the patched or the stock processor? If it was the stock one, all items only hit the 256-token graph, so could you rerun it (or compare eager vs graph outputs for a few large images) with the patched processor? A link to the HF-side fix would also help others reproduce the numbers.
```

**C4** `vllm/model_executor/models/lfm2_siglip2.py:50-77` — 📝 comment

```text
Nice refactor. get_packed_pos_embeds() does the same thing as _get_lfm2vl_pos_embeds() in lfm2_vl.py, whose graph path also calls the embeddings and encoder by hand. Not blocking this PR, but maybe it's better to let LFM2-VL reuse get_packed_pos_embeds() and the new pos_embeds argument in a follow-up, so the two SigLIP2 graph paths don't drift apart.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the updates. The integration matches current main: capture and replay buffers are consistent, max_seqlen keeps the captured bound, and the NaN-padding unit test plus MMStar parity are convincing. The new per-resolution encoder table honestly documents the slower range for large images with a user-side workaround, the E2E claim is now accurate, and the example is registered. Remaining nits: drop get_max_frames_per_video, log a warning when capture is disabled, and clarify which processor the MMStar run used. LGTM once CI passes.
```
