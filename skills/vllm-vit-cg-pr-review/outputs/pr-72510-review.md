---
pr: 72510
repo: vllm-project/vllm
head_sha: 2c0c3e410b470ea850230c6441029de6242bb410
verdict: needs-work
reviewed_at: 2026-12-20T02:11:56Z
skill: vllm-vit-cg-pr-review
main_sha: 4ad0b8659f
---

# PR #72510: [MM] Add encoder CUDA graph support for Molmo2

> **Author**: @VivaMelos | **State**: OPEN（非 draft，fork PR，未触发 buildkite CI） | **Date**: 2026-12-07（最近更新 2026-12-10）
> **Branch**: `molmo2-encoder-cudagraph` → `main` | **Labels**: documentation, multi-modality, nvidia
> **Changes**: +270 -8 lines across 3 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `4ad0b8659f`）。

---

## 1. 总结 (Summary)

本 PR 让 Molmo2（`Molmo2ForConditionalGeneration`）实现 `SupportsEncoderCudaGraph`，仅支持图片。进入 graph 的是整条图片编码链路：SigLIP ViT（全部 crop）、2×2 attention pooling、image projector，再加上 LM 的 `embed_input_ids`（生成 `<im_start>` / 列分隔符等特殊 token 的 embedding），最后用 `index_add` 把图片特征写到 `<im_patch>` 位置。graph 输出的是完整的图片 span embedding，所以可以直接用默认的 `postprocess_encoder_output`。为了让形状固定，`token_pooling` 用 `-1` 补齐，`_prepare_molmo2_pooling` 对整行都是 padding 的行改为 attend 全部位置，避免 NaN；视频和 dynamic-scale FP8 ViT attention 走 eager。接口与 main 一致，capture / replay / eager 三条路径的数值等价性没有发现问题。主要问题是性能：capture buffer 的 crop 容量与 token budget 脱钩，默认配置下每次 replay 都要对 128 个 crop 跑 ViT，而一张图实际只有 2–9 个 crop。此外，CI case 只检查输出非空，作者自己报告的 bit-exact 对比没有放进 CI。

## 2. 背景与动机 (Background & Motivation)

属于 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项。Molmo2 的图片 span 和 Qwen 系不同，不是纯 placeholder：span 中 `<im_patch>` 与 `<im_start>`/`<im_end>`/列 token 交错，eager 路径（`_process_image_input`）本来就在 encoder 侧生成完整 span 的 embedding。所以作者把 `embed_input_ids` + `index_add` 也放进 graph，这一点和多数 sibling（只录 ViT + merger）不同。

作者的验证（描述）：
- dummy 权重下三种尺寸 `encoder_cudagraph_forward` 与 `embed_multimodal` bit-exact（3 hits / 0 misses）；修复多图 `token_pooling` rebasing bug（e13f336）后，同一 prompt 两张不同 crop 数的图片以及同一 batch 的两个请求都 bit-exact。
- 真实权重 `allenai/Molmo2-4B`（FP8）在 graph on/off 下三种尺寸 greedy 输出一致。
- `test_vit_cudagraph.py -k molmo2` 在 RTX 5070 Ti Laptop 上通过（FLEX_ATTENTION + TORCH_SDPA）。
- TTFT（离线 `LLM.generate`，`max_tokens=1`，单请求，Laptop GPU）：588²/1176²/1568² 下 graph 比 eager 快 0.8–2.3 ms（2–6%）。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/molmo2.py` (+251 -8) | `_prepare_molmo2_pooling`：全 `-1` 行的 attention mask 改为全 True，用 `row_valid` 输出；`Molmo2VisionBackbone.forward` 新增 `filter_valid`（graph 路径保留静态行数并把无效行置零）；`Molmo2ForConditionalGeneration` 实现协议 8 个方法 + `get_max_frames_per_video()` + `_get_max_crops_per_item()` |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+18) | 新增 `molmo2` 配置：`allenai/Molmo2-4B`、dummy 权重、仅图片、`encoder_cudagraph_token_budgets=[1024]`、`core_model` |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表新增 `Molmo2ForConditionalGeneration` 行（Image ✅︎ / Video ❌︎ / Multi-Path ❌︎，字母序正确） |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[图片 batch mm_kwargs<br/>pixel_values 按 crop 拼接<br/>image_token_pooling 每图局部索引] --> S[select_encoder_cudagraph_items<br/>按 output_tokens 降序<br/>token_pooling 重定位到所选 crop 拼接]
    S --> B{item 数 ≤ max_batch_size<br/>且 span token 总数 ≤ 某个 budget?}
    B -- 否 --> E[encoder_eager_forward<br/>_process_image_input]
    B -- 是 --> R[prepare_encoder_cudagraph_replay_buffers<br/>patch_positions = nonzero image_tokens==im_patch]
    R --> X{crop 数 ≤ buffer 的 max_crops?}
    X -- 否 --> E
    X -- 是 --> C[拷贝进共享前缀 buffer<br/>pixel_values/image_tokens/patch_positions 补零<br/>token_pooling 补 -1]
    C --> G[graph.replay]
    subgraph G1[CUDA graph 内]
      V[ViT: max_crops 个 crop × 729 patch] --> P[2x2 attention pooling<br/>token_budget 行]
      P --> J[image_projector<br/>无效行 × 0]
      T[LM embed_input_ids image_tokens] --> I[index_add 到 patch_positions]
      J --> I
    end
    G --> G1
    I --> O[默认 scatter_output_slices clone=True]
    E --> O2[每图完整 span embedding]
```

```mermaid
graph LR
    subgraph capture 输入 每个 budget
      K1["pixel_values: max_crops × 729 × 588<br/>max_crops = min(B·(max_crops_proc+1), max(budget//64, 2B))"]
      K2["token_pooling: budget × 4 (填 -1)"]
      K3["image_tokens / patch_positions: budget"]
    end
    K1 --> N[默认 B=64 时 max_crops 恒为 128<br/>与 budget 无关]
```

### 3.3 关键实现细节

- **输出即 LM embedding**：`encoder_cudagraph_forward` = `vision_backbone(..., filter_valid=False)` → `embed_input_ids(image_tokens)` → `index_add(0, patch_positions, features)`。padding 行的 features 为 0，`patch_positions` 补零后指向位置 0，相当于给位置 0 加 0，不影响有效输出；超出有效 token 数的尾部由 scatter 丢弃。
- **NaN 防护**：Molmo2-4B 的 `pooling_attention_mask=true`，pooling 走 `F.scaled_dot_product_attention(attn_mask=...)`。全 `-1` 行如果全被 mask 掉，softmax 会出 NaN，NaN × 0 仍是 NaN，再经 `index_add` 就会污染位置 0。PR 让这类行 attend 全部（值为 0 的 key），输出有限，再乘 0。eager 路径中真实数据不存在全 `-1` 行（否则 `_process_image_input` 里 `len(features) == num_pooled_patches.sum()` 的断言会失败），所以 eager 行为不变。
- **token_pooling rebasing**：原始 `image_token_pooling` 的索引是每张图局部的，eager 在 `_parse_and_validate_image_input` 中按 `accum_patches` 加偏移。`select_encoder_cudagraph_items` 现在按所选 item 的顺序累加 `crops × patches_per_crop`，与 eager 约定一致（e13f336 修复的就是这里；最初版本减去全局偏移，多图时会静默读到另一张图的 crop）。
- **capture 容量**：`token_pooling`/`image_tokens`/`patch_positions` 行数 = `token_budget`，`pixel_values` 的 crop 数为 `min(B·(max_crops+1), max(budget//64, 2B))`。crop 数超出时由 manager 的 `_replay_exceeds_capture` 回退 eager，不会越界。
- **门控**：`modalities=["image"]`（视频 eager）；ViT attention 存在 `_fp8_dynamic_scale` 时 `modalities=[]`，与 LFM3-VL / Pixtral 的做法一致。

## 4. 涉及的技术原理 (Technical Principles)

**Molmo2 视觉编码器**：SigLIP（so400m 级，378×378 输入，patch 14 → 每 crop 27×27=729 patch，取第 -3/-9 层特征拼接，ViT 截断到 25 层）。图片做 overlap tiling：最多 `max_crops=8` 个高分辨率 crop（每边 overlap margin 4 patch）加 1 个 overview crop。ViT 按 crop 做 batched attention（无 varlen `cu_seqlens`）。随后按 `token_pooling` 从所有 crop 的 patch 特征中为每个输出 token 取 2×2 个 patch，经 attention pooling（query 为均值）和 MLP projector 得到 LM 维度特征。span 长度 = overview 网格（14×14=196）+ 高分辨率网格 + 每行一个列 token + 4 个起止 token。最小图（1×1 tiling）约 196+196+14+4 = 410 token、2 个 crop；最大约 1190 token、9 个 crop。

**为什么 graph 要包含 LM embedding**：Molmo2 的 placeholder span 中特殊 token 与 patch token 交错，`embed_multimodal` 返回的是整段 span 的 embedding，而不只是 ViT 特征。把 `embed_input_ids` + `index_add` 放进 graph，graph 输出就能和 eager 逐元素对齐，默认 scatter 也不用改。代价是 `patch_positions` 依赖数据，只能在 host 侧准备（见 §7）。

**Budget 与 padding 成本**：manager 每个 batch 只 replay 一次能装下它的最小 budget graph；replay 节省的是 host launch 时间，但要付出整个 captured 形状的 GPU 计算。对 Molmo2 来说，ViT 的计算量与 **crop 数** 成正比（每 crop 约 729 token × 25 层），而不是与输出 token 数成正比。因此 `pixel_values` buffer 的 crop 容量决定 replay 的 ViT 成本：容量必须随 budget 缩放，并且尽量贴近"该 budget 能装下的最大 crop 数"，否则小 budget 的 replay 也会跑满 ViT。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@paolo-perrone**（非 maintainer）发现了真实 bug：最初的 `select_encoder_cudagraph_items` 把 `image_token_pooling` 当作 batch 全局索引来减偏移，而原始数据是每图局部的。同一个 encoder step 里有两张图时，第二张图会 pool 第一张图的 crop，不报错，结果静默错误。作者确认并在 e13f336 修复，补充了多图与多请求的 bit-exact 验证（本地，未进 CI）。修复后的逻辑与 eager 的 `accum_patches` 约定一致，已核对。
- claude[bot] 因 fork PR 未运行；mergify 曾提示冲突，作者随后合入 main。PR 基线 `12ce625362` 落后当前 main 870 个提交，但与 main 文本合并无冲突（main 在同一表格/测试文件中新增了 LLaVA-OneVision #57379、Nemotron-VL #72039 的条目）。
- 尚无 @shen-shanshan / @Isotr0py 的 review；作者请求 maintainer 触发 CI。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 性能：每次 replay 对固定 128 个 crop 跑 ViT | 高 | 见「capture 的 crop 容量与 budget 脱钩」；默认配置下开启 encoder CG 可能比 eager 慢一个数量级，graph pool 显存也会放大 |
| 性能：小 budget graph 永远不会命中 | 中 | 见「沿用默认 min budget 64」 |
| 测试覆盖 | 中 | 见「CI case 只检查输出非空」；e13f336 这类多图索引 bug 在 CI 中不会被发现 |
| 性能证据 | 中 | 见「TTFT 数据无法证明 graph 被命中」 |
| 正确性：graph vs eager | 低 | 输出为完整 span，padding 置零 + `index_add` 加 0，NaN 已防护；rebasing 与 eager 约定一致 |
| 兼容性：DP / 视频 / FP8 | 低 | Molmo2 未声明 `supports_encoder_tp_data`，`mm_encoder_tp_mode="data"` 会回退为 weights；视频与动态 FP8 走 eager |
| 可维护性 | 低 | 失效的 `get_max_frames_per_video`、硬编码 pooling 宽度 4、描述中"避免 GPU sync"的说法不成立 |

---

## 7. Review 意见 (Findings)

对照 vllm main `4ad0b8659f`（PR 基线 `12ce625362`，与 main 文本合并无冲突；期间 molmo2.py 只有 #72380 的 prefix 修复，框架接口无变化）。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（签名与 main 一致：`path` / `axis_keys` / `values`） | ✅ |
| capture / replay / eager 数值等价（静态核对） | ✅ |
| 冗余 / 已失效接口 | ⚠️ `get_max_frames_per_video()` 不会被 manager 调用 |
| budget / capture 容量 | ❌ crop 容量与 budget 脱钩；min budget 未按模型推导 |
| 文档支持表（字母序、✅︎/❌︎、列数） | ✅ |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | ❌ 未注册 |
| `test_vit_cudagraph.py` case | ⚠️ 已加（dummy 权重），但只检查输出非空 |
| graph vs eager 对比测试（CI） | ❌ 只在本地做过 |
| benchmark | ⚠️ 只有 Laptop GPU 上的 TTFT，未报告 hit/miss 与配置 |
| 精度 | ⚠️ 只有真实权重的 greedy 输出对比，无 MMMU 等基准 |

| 意见类型 | 数量 |
|---------|------|
| 【性能】 | 2 |
| 【设计】 | 1 |
| 【测试】 | 1 |
| 【接口同步】 | 1 |
| 【可维护性】 | 2 |
| 【注释/文档】 | 2 |

### ⚠️ 建议修复

**⚠️【性能】capture 的 crop 容量与 token budget 脱钩：默认配置下每次 replay 都对 128 个 crop 跑 ViT** `[已验证]`
- **问题**：`molmo2.py:2530-2533` 的 `max_crops = min(B·(max_crops+1), max(token_budget // 64, B·2))` 中，`B·2` 这一项在常见配置下压过了 `token_budget // 64`。protocol 默认 budget range 是 `(64, min(max_num_batched_tokens, max_model_len))`，manager 自动推断 `B = min(max_budget // 64, min(budgets)) = 64`（例如 example `run_molmo2` 的 `max_num_batched_tokens=36864`，或常见的 8192）。此时 `max(budget//64 ≤ 80, 128) = 128`，所以从 64 到 5120 的**每一个** budget graph 都按 128 个 crop（约 93k 个 ViT token）捕获。测试配置（`[1024]`、`max_model_len=4096`）同样得到 B=64、128 个 crop。实际一张图只有 2–9 个 crop；按 span 长度计，每个 crop 至少约 110 个 token，1024 budget 最多装下约 9 个 crop。
- **影响**：ViT 的计算量与 crop 数成正比，所以一个 2-crop 的小图（约 410 token）replay 时要做约 64 倍的 ViT 计算，最大的单图（9 crop）也要做约 14 倍。开启 `cudagraph_mm_encoder` 后 Molmo2 的 encoder 很可能显著慢于 eager，与"降低 TTFT"的目标相反。此外 `Molmo2VisionBlockCollection.forward` 会保留全部 25 层的 hidden states，128 crop 时峰值约 25 × 215 MB ≈ 5.4 GB（bf16 估算），这块内存会常驻 graph pool；约 38 个 budget 各自用 128 crop 捕获两次，启动时间也会明显增加。
- **行动**：作者应当让 crop 容量随 budget 缩放，并以真实的"每 crop 最少 token 数"作为下界来推导，例如 `min(B·(max_crops+1), ceil(token_budget / min_tokens_per_crop))`，其中 `min_tokens_per_crop` 由 processor 的 crop 尺寸、overlap margin 和 pooling 尺寸算出，并配推导注释，同时去掉 `B·2` 下限。超出容量的 batch 已有 eager 回退，不会出错。改完后请在描述中报告 graph on/off 的 encoder 耗时（见下文 benchmark 条目）。

**⚠️【设计】沿用默认 min budget 64，而 Molmo2 最小图约 410 token，小于此值的 budget graph 永远不会命中** `[已验证]`
- **问题**：PR 没有覆盖 `get_encoder_cudagraph_budget_range()`，所以用的是 protocol 默认的 `(64, …)`。按 `allenai/Molmo2-4B` 的 processor（378 crop、patch 14、pooling 2×2、overlap 4、`image_use_col_tokens=true`），最小图（1×1 tiling）span 约为 196（overview）+ 196 + 14（列 token）+ 4 = 410 token，因此 64–384 的约 11 个 budget 不可能被任何图片命中。B 也因为 `max_budget // 64` 被推高到 64，进一步放大了上一条的 crop 容量问题。
- **影响**：浪费 capture 时间和 graph 数量（每个都带 128 crop 的 ViT），同时让自动推断的 `max_batch_size` 远大于 Molmo2 在 budget 内实际能装下的图片数（5120 / 410 ≈ 12）。
- **行动**：建议作者覆盖 `get_encoder_cudagraph_budget_range()`，把 min budget 设为由 processor 配置推导的最小 span 长度（附推导注释），max 保持默认 `min(max_num_batched_tokens, max_model_len)`，不要在模型里硬编码上限。

**⚠️【测试】CI case 只检查输出非空，作者报告的 bit-exact / 多图对比没有进入 CI** `[已验证]`（命中情况为 `[推测]`）
- **问题**：新增的 `molmo2` 配置只参与 `test_vit_cudagraph_image`，该测试只断言输出非空，没有 graph vs eager 对比，也没有 hit/miss 断言。配置固定 `encoder_cudagraph_token_budgets=[1024]`、`max_num_seqs=2`。按上面的 span 公式，两张测试图（stop_sign / cherry_blossom，多 crop tiling）每张约 900–1200 token；两张图同一步调度时合计超过 1024，整个 batch 会走 eager（`[推测]`）。graph 一次都没被 replay，测试照样通过。
- **影响**：e13f336 修复的那类多图索引 bug（结果静默错误、不报错）在 CI 中仍然不会被发现。capture/replay 路径实际上没有回归保护。
- **行动**：建议作者参照 main 上的 `test_nemotron_vl_eonly_cudagraph_outputs`（#72039，同样是非 Qwen 处理器），加一个 `mm_encoder_only=True` 的 Molmo2 用例：通过 `collective_rpc` 调用 `manager.execute` 与 `embed_multimodal` 做 `assert_close`，覆盖单图、两张不同 crop 数的图同 batch、超出 budget 回退三种情况，并断言 hit/miss 变化和输出所有权；budget 也要选到测试图确实能命中的值。

**⚠️【性能】TTFT 数据无法证明 graph 被命中，测法不足以支撑性能结论** `[推测]`
- **问题**：TTFT 表只在 RTX 5070 Ti Laptop 上测了单请求、三种尺寸，没有给出 compilation config（budget / `max_vision_items_per_batch`）和 hit/miss 统计。按上面的容量推导，默认配置下 replay 要跑 64–128 个 crop 的 ViT（数十 TFLOP），在 Laptop GPU 上不可能只用约 34 ms；graph 与 eager 相差仅 2–6%，更像是 graph 没被命中、走了 eager，或者测试时用了未披露的小 `max_vision_items_per_batch`。
- **影响**：描述中"与其它模型持平、大 GPU 收益更大"的结论缺乏依据，reviewer 也无法判断默认配置下的实际效果。
- **行动**：建议作者在数据中心 GPU 上用 `vllm bench mm-processor --dataset-name random-mm`（graph on/off，覆盖小图 / 典型图 / 多图三档）报告 encoder 耗时与 hit/miss，写明完整 compilation config 和 attention backend，并说明在哪些输入下 graph 比 eager 慢。

**⚠️【接口同步】`get_max_frames_per_video()` 不会被 manager 调用，描述中"由它让视频走 eager"的说法不成立** `[已验证]`
- **问题**：`molmo2.py:2449-2450` 实现了 `get_max_frames_per_video() -> 0`。main 的 `EncoderCudaGraphManager` 只读 `EncoderCudaGraphConfig.max_frames_per_video`（`encoder_cudagraph.py:190`），整个 `vllm/v1` 中没有调用这个方法。视频之所以走 eager，是因为 `modalities=["image"]`（`supports_modality`）。maintainer 在 #44394 等 PR 中也要求过删除这个方法。
- **影响**：留下死代码，描述对机制的解释也是错的，后来的读者会以为这个方法有作用。
- **行动**：建议作者删除该方法，并把描述改为"video falls back to eager because `modalities=["image"]`"。

### 📝 建议 / 备注

**📝【注释/文档】replay 时 `patch_positions` 的 `nonzero` 作用在 GPU 张量上，"避免 GPU sync"的说法不成立** `[已验证]`
- **问题**：`molmo2.py:2571-2576` 对 `mm_kwargs["image_tokens"]` 做 `nonzero`。`image_tokens` 是 `flat_from_sizes` 字段，没有 `keep_on_cpu`，V2 `encoder_runner.execute_mm_encoder` 调用 `group_and_batch_mm_kwargs(..., device=self.device)` 时它已经在 GPU 上，后面的 `.to(device, non_blocking=True)` 是 no-op，`nonzero` 每次 replay 都会触发一次 host 同步（不在 manager 的 `gpu_sync_allowed` 范围内）。
- **影响**：正确性不受影响，eager 路径本来也有同样的 sync；但描述说法有误，启用 GPU sync 检查时会被报告。
- **行动**：建议作者修正描述；如果想真正去掉 sync，可以在 host 侧由 `image_grids` 推出的 span 结构计算位置，或者把 `image_tokens` 标为 `keep_on_cpu` 并评估对 eager 的影响。

**📝【可维护性】pooling 宽度硬编码为 4，`_get_max_crops_per_item()` 每次 capture 都重新取 processor** `[已验证]`
- **问题**：`molmo2.py:2544-2545` 把 `token_pooling` 的列数写死为 4（注释为 "2x2 pooling window"），而 processor 的真实值来自 `image_processor.pooling_size`（Molmo2-4B 为 `[2, 2]`）。如果 checkpoint 使用其它 pooling 尺寸，replay 时 `dst[:n].copy_(src)` 会因形状不匹配而报错。`_get_max_crops_per_item()`（:2614）每个 budget capture 都要经过 `MULTIMODAL_REGISTRY.get_processing_info(...).get_hf_processor()`。
- **影响**：引入魔法常数，每次 capture 重复做 host 侧工作。
- **行动**：建议作者在 `__init__` 或 `cached_property` 中一次性取出 `pooling_size` 与 `max_crops`，并在 capture 中使用它们（`min_tokens_per_crop` 也可以在这里一并算好）。

**📝【注释/文档】example 未注册** `[已验证]`
- **问题**：`examples/generate/multimodal/vision_language_offline.py` 已有 `run_molmo2`，但 `MODELS_SUPPORT_VIT_CUDA_GRAPH` 里没有 `"molmo2"`。
- **影响**：`--enable-vit-cuda-graph` 对 Molmo2 不生效，无法用 example 对比 eager 与 graph 的输出。
- **行动**：建议作者把 `"molmo2"` 加入该列表，并贴一次 `-m molmo2 --modality image` 加/不加 `--enable-vit-cuda-graph` 的输出对比。

**📝【可维护性】`select_encoder_cudagraph_items` 不是幂等的（DP 路径上会重复 rebase）** `[已验证]`
- **问题**：`molmo2.py:2468-2509` 假设输入的 `image_token_pooling` 是每图局部索引。main 的 `_dp_shard` 会先 select 一次，`_execute_local` 再 select 一次，第二次会在已 rebase 的索引上再加偏移。目前 Molmo2 没有声明 `supports_encoder_tp_data`，`mm_encoder_tp_mode="data"` 会被 `ModelConfig` 回退为 weights，所以这条路径走不到。
- **影响**：以后如果给 Molmo2 打开 encoder DP，graph 路径会静默读错 crop。
- **行动**：建议作者在方法 docstring 中注明"输入必须是原始的每图局部索引"，或者让返回的 dict 携带已 rebase 标记，以免将来启用 DP 时踩坑。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**：接口与 main 一致，完整 span embedding 进 graph 的设计合理，padding / NaN 防护和 token_pooling rebasing 与 eager 等价，没有发现会导致错误输出的问题。但 capture 的 crop 容量与 budget 脱钩，默认配置下每次 replay 都对 128 个 crop 跑 ViT，很可能比 eager 更慢；min budget 应按模型推导；CI 需要加入 graph vs eager（含多图）对比；性能数据需要带配置和 hit/miss 重测。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/models/molmo2.py:2527-2533` — ⚠️ comment

```text
I suppose the crop capacity here should scale with the budget. With the default budget range, the manager infers max_batch_size = min(max_budget // 64, min(budgets)) = 64, so `max(token_budget // 64, max_batch_size * 2)` is 128 for every budget from 64 to 5120 (also for the test's [1024]). That means every replay runs the ViT on 128 crops (~93k patches), while a single image has only 2-9 crops, so a small image does ~64x the ViT work of eager, and the graph pool keeps all 25 ViT hidden states for 128 crops. Can we derive a real lower bound of span tokens per crop from the processor (crop size, overlap margins, pooling size) and use ceil(token_budget / min_tokens_per_crop) without the `max_batch_size * 2` floor? Batches above the capacity already fall back to eager.
```

**C2** `vllm/model_executor/models/molmo2.py:2418-2420` — ⚠️ comment（锚定在 `get_encoder_cudagraph_config`；budget range 方法未在 diff 中实现）

```text
Since this model does not override `get_encoder_cudagraph_budget_range()`, it uses the default min budget of 64. With the Molmo2 processor (378 crops, 2x2 pooling, overlap margins, column tokens) the smallest image span is about 410 tokens, so the budgets below that never hit and also push the inferred max_batch_size to 64. Could you override the budget range with a min derived from the processor config (with a short comment on the math) and keep the default max?
```

**C3** `tests/models/multimodal/generation/test_vit_cudagraph.py:620-637` — ⚠️ comment

```text
This config only goes through `test_vit_cudagraph_image`, which checks that the output is non-empty, so it would still pass if no graph is replayed (two ~1000-token test images scheduled together already exceed the [1024] budget). The multi-image indexing bug fixed in e13f336 would not be caught in CI either. Could you add an encoder-only check like `test_nemotron_vl_eonly_cudagraph_outputs` (#72039), comparing `manager.execute` with `embed_multimodal` for a single image, two images with different crop counts in one batch, and an over-budget fallback, with hit/miss assertions?
```

**C4** `vllm/model_executor/models/molmo2.py:2449-2450` — ⚠️ comment

```text
This method is not needed: the manager on main only reads `EncoderCudaGraphConfig.max_frames_per_video` and never calls `get_max_frames_per_video()`. Videos already fall back to eager because `modalities=["image"]`. Could you remove it and update the PR description accordingly?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the Molmo2 integration. Putting the full image-span embedding into the graph keeps the default scatter path, and the padding, NaN guard and token_pooling rebasing match the eager path. Before merge: the crop capacity of the capture buffer does not scale with the token budget, so with default settings every replay runs the ViT on 128 crops; please derive it from the per-crop token count and override the min budget. Please also add an encoder-only graph-vs-eager test with multi-image batches, re-measure with hit/miss stats and configs, and drop get_max_frames_per_video. Changes needed before merge.
```
