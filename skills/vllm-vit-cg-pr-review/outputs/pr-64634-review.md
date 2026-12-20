---
pr: 64634
repo: vllm-project/vllm
head_sha: b1ef8affba9c77242a924921dd6d7ef6f061eb5c
verdict: lgtm
reviewed_at: 2026-12-20T02:07:08Z
skill: vllm-vit-cg-pr-review
main_sha: 4ad0b8659f
---

# PR #64634: [MM][CG] Support ViT full CUDA graph for Intern-S1

> **Author**: @Baiiiiiiiiii | **State**: OPEN（非 draft，上游 CI 未触发） | **Date**: 2026-10-30（最近提交 2026-12-18）
> **Branch**: `interns1-vit-cudagraph` → `main` | **Labels**: documentation, multi-modality, nvidia
> **Changes**: +273 -4 lines across 4 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `4ad0b8659f`）。本次为第三轮复审：上一版报告针对 head `3759435`，本次针对 head `b1ef8af`（merge main + 1 个适配提交）。

---

## 1. 总结 (Summary)

本 PR 让 `InternS1ForConditionalGeneration`（Intern-S1 / Intern-S1-mini，以及注册到同一个类的 HF 格式 InternVL3 `InternVLForConditionalGeneration`）实现 `SupportsEncoderCudaGraph`，图片和视频都能走 encoder CUDA graph。Intern-S1 的 vision tower 处理固定 448×448 的 tile，用普通 ViT attention 和绝对位置编码，没有 RoPE，也没有 varlen 元数据。因此整个 `extract_feature()`（vision tower + pixel shuffle + projector）都放进 graph，只录制 `pixel_values` 一个 buffer，视频帧也复用这个 buffer。新的两个提交处理了上一轮 review 的三条主要意见：默认 path 设置了 `min_token_budget=num_image_token`，budget 改为整 tile 倍数（5120 上限下从 28 张图减到 18 张）；在 A100 上用当前 main 重测了性能（1 tile 快 1.98×，2 tile 快 1.20×，3 tile 及以上基本持平）；在 CI 中新增 encoder-only 的 graph-vs-eager 对比测试。最新一轮（12-18）merge 了 main，并适配 #72993：Intern-S1 的输入归一化移到了 GPU 上（`mm_device_do_normalize` 默认开启，`pixel_values` 以原始 uint8 到达），所以捕获时的 `pixel_values` buffer 改用 `self.input_norm.input_dtype or dtype`，CI 测试也改为输入 uint8 像素。这与 main 上 InternVL 的写法完全一致。实现正确，证据充分，剩下的只有测试补强和描述细节等小问题，可以合入。

## 2. 背景与动机 (Background & Motivation)

这是 ViT full CUDA graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成任务，作者在 tracker 中认领了 Intern-S1。改动前 `InternS1ForConditionalGeneration` 没有实现协议，V2 runner 的门控 `supports_encoder_cudagraph(model)` 为假，所以即使打开 `cudagraph_mm_encoder`，也不会构建 manager，encoder 一直以 eager 方式运行，而且没有 warning。

Intern-S1 的 `extract_feature()` 与 InternVL 同构（vision tower → 去掉 CLS → pixel shuffle → projector），实现照搬已合入的 InternVL 集成（#41759）。区别只有三处：mm_kwargs 的 key 名（`pixel_values` / `pixel_values_videos`）、`vision_config.image_size` 是 `[h, w]` 列表、按视频 key 判断模态。

本轮更新（11-26 ~ 11-28，基于 main `955f85be04`）：

- `3cfce8c79a`：默认 path 设置 `EncoderCudaGraphPathConfig(min_token_budget=self.num_image_token)`，manager 改用 `_item_multiple_budgets`，即 1–16 tile 每个数量各一张图，之后按 1/8 倍频程增长。
- `375943582f`：新增 `test_interns1_encoder_cudagraph_matches_eager`，它是 encoder-only 测试，用 dummy 权重，对比 graph 与 eager 输出并断言 hit/miss 次数。
- 描述重写：A100 上的逐 tile 延迟、`vllm bench mm-processor` random-mm、`vllm bench serve` TTFT 都真正送了 448×448 图片。作者说明旧版的 0.68–0.76× 是计时脚本手工设定的 2 的幂 budget 造成的。MMStar（graph 64.87% vs eager 64.00%，另有 eager 噪声对照组）、Model Runner V1 parity、InternVL3-1B-hf 和变异测试结果来自更早的 L40S 运行，没有在新提交上重跑。

第三轮更新（12-18）：

- `c09a154c8e`：merge main（到 `c44f881065`），解决 mergify 报告的冲突。
- `b1ef8affba`：适配 #72993（`[MM] Support mm_device_do_normalize for InternS1 and InternVLForConditionalGeneration`，12-18 合入）。该 PR 给 Intern-S1 加了 `self.input_norm = build_mm_input_norm(..., layout="bchw")`，并在 `extract_feature()` 开头做设备侧归一化。本提交把捕获用的 dummy buffer 从 `torch.randn(..., dtype=dtype)` 改成 `torch.zeros(..., dtype=self.input_norm.input_dtype or dtype)`，CI 测试改为喂 `torch.randint(0, 256, ..., dtype=torch.uint8)`。描述中的 Validation 一节没有更新，性能与精度数字仍是 #72993 之前（CPU 侧归一化）测得的。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/model_executor/models/interns1.py` (+176 -3) | 类继承 `SupportsEncoderCudaGraph`；新增 9 个协议方法和 2 个私有 helper（`_get_encoder_cudagraph_keys`、`_get_num_patches_list`）；config 中 `paths={"default": EncoderCudaGraphPathConfig(min_token_budget=num_image_token)}` |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+94) | `MODEL_CONFIGS["interns1"]`（Intern-S1-mini、dummy 权重 + `dummy_hf_overrides`、image + 8 帧 video、`core_model`）；新增 `_check_interns1_encoder_outputs` + `test_interns1_encoder_cudagraph_matches_eager`（`mm_encoder_only=True`，budgets 断言为 `[256, 512, 768, 1024]`，5 个 batch：1 tile、3 tile、2+1 tile、4 帧视频、5 tile 回退） |
| `docs/design/cuda_graphs_multimodal.md` (+2) | 支持表新增 `InternS1ForConditionalGeneration` 与 `InternVLForConditionalGeneration`（HF 格式 InternVL3）两行 |
| `examples/generate/multimodal/vision_language_offline.py` (+1 -1) | `MODELS_SUPPORT_VIT_CUDA_GRAPH` 加入 `interns1`；`run_interns1` 删除 `enforce_eager=True` |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[mm_kwargs: pixel_values 或 pixel_values_videos<br/>+ image/video_num_patches] --> B[get_encoder_cudagraph_item_specs<br/>每个 item: input_size=n tile, output_tokens=n×256]
    B --> C{item 数 ≤ max_batch_size 且<br/>总 token ≤ 最大 budget?}
    C -- 否 --> E[encoder_eager_forward<br/>extract_feature 整批 eager]
    C -- 是 --> F[在整 tile 倍数 budget 中<br/>选最小可容纳的一档]
    F --> G[select_encoder_cudagraph_items<br/>按 token 数从大到小排序<br/>按累计 tile 偏移切片拼接]
    G --> H[prepare_encoder_cudagraph_replay_buffers<br/>pixel_values ← 图片或视频像素]
    H --> I[manager 拷贝进共享前缀 buffer<br/>≤16 tile 时恰好填满, 无 padding]
    I --> J[graph.replay<br/>vision tower → pixel shuffle → projector]
    J --> K[默认 postprocess_encoder_output<br/>scatter_output_slices 按 n×256 切分并 clone]
    E --> K
```

```mermaid
graph LR
    subgraph 启动时捕获["启动时捕获（largest-first, 共享前缀 buffer）"]
      cap1[通用网格 token_budgets<br/>256..5120 共 28 档] -->|只取最大值 5120| cap2[_item_multiple_budgets 256, 5120<br/>1..16 tile + 18, 20 tile = 18 档]
      cap2 --> cap3[prepare_encoder_cudagraph_capture_inputs<br/>total_tiles = budget // 256]
      cap3 --> cap4[encoder_cudagraph_forward 录制]
    end
```

### 3.3 关键实现细节

- **`get_encoder_cudagraph_config`**（interns1.py:873–893）：`modalities=["image","video"]`，`buffer_keys=["pixel_values"]`，`out_hidden_size=text_config.hidden_size`，默认 path 的 `min_token_budget=num_image_token`（256）。manager 中 `max_budget = self.token_budgets[-1]`，path budget 由 `_item_multiple_budgets(256, max_budget)` 生成。
- **budget range**（:912–922）：`(num_image_token, min(max_num_batched_tokens, max_model_len))`。这里的 min 仍然有用：它决定 `max_batch_size = min(max//min, min(token_budgets))`，5120 上限时为 20。如果用协议默认的 64，`max_batch_size` 会变成 64。
- **capture**（:973–1002）：`total_tiles = max(token_budget // 256, 1)`。因为 budget 都是 256 的整数倍，floor 与 ceil 结果相同，容量恰好等于 budget。buffer 为全零，dtype 取 `self.input_norm.input_dtype or dtype`：`mm_device_do_normalize` 开启（默认）且处理器有 mean/std 时，`input_norm` 是 `FusedMMInputNorm`，buffer 为 uint8；关闭时是 `IdentityInputNorm`（`input_dtype=None`），buffer 回到模型 dtype。归一化 kernel 位于 `extract_feature()` 开头，因此也被录进 graph。
- **replay**（:1004–1020）：把当批像素放进 `values["pixel_values"]`，由 manager 补零后拷进共享 buffer。图片与视频共用同一个 key 是安全的，因为每个 tile/帧形状相同，每次 replay 都会提供这个共享 key。
- **forward**（:1022–1037）：graph 路径与 eager 路径都直接调用同一个 `extract_feature()`，graph 内没有 host 同步（作者用 `VLLM_GPU_SYNC_CHECK=error` 检查过）。
- **新 CI 测试**：显式 `encoder_cudagraph_token_budgets=[1024]` + `max_vision_items_per_batch=2`，在 `min_token_budget` 作用下被替换为 `[256, 512, 768, 1024]`。测试对每个 batch 比较 `manager.execute` 与 `embed_multimodal` 的输出（`rtol=atol=0.016`，与同文件 eonly 测试的容差一致），并断言新增 hit/miss 数。这个写法与 `test_deepseek_ocr2_encoder_cudagraph_paths` 一致。

## 4. 涉及的技术原理 (Technical Principles)

**InternViT 的 tile 化输入。** InternVL 系把图片切成若干 448×448 tile（Intern-S1-mini 处理器默认 `crop_to_patches=false`，所以每张图只有 1 个 tile）。每个 tile 独立通过 ViT：patch14 → 32×32=1024 个 patch，再加一个 CLS。去掉 CLS 后做 pixel shuffle（0.5），每个 tile 输出 256 个 token。tile 之间没有交互，attention 是普通 batched attention，没有 `cu_seqlens`，所以 encoder 的动态性只在 batch 维的 tile 数上。padding 出来的 tile 是独立的 batch 元素，不会污染有效输出，后处理只取前 n×256 个 token。

**整 item 倍数 budget。** main 的通用网格是：1024 以下按四分之一倍频程，1024–2560 每 128 一档，之后按 1/8 倍频程。这个网格适合 token 数连续变化的 Qwen 系 encoder。对于每个 item 固定 256 token 的模型，320、384 这类 budget 能装下的 tile 数与相邻的 256 倍数相同，永远不会被选中。`EncoderCudaGraphPathConfig.min_token_budget`（#65227，最早用于 DeepSeek-OCR global path）让该 path 改用 `_item_multiple_budgets`：1–16 个 item 每个数量一档，之后按 1/8 倍频程。Intern-S1 在默认 5120 上限下得到 18 档：1–16 tile 精确命中，17、19 tile 各 pad 1 个 tile。

**共享前缀 buffer。** 捕获按 budget 从大到小进行，同一 path 的所有 budget 共享一块最大尺寸的输入/输出 buffer，小 budget 录制的是它的前缀 view。replay 必须提供每个共享 key，否则 manager 会 raise。本 PR 只有一个 key 且每次都提供，满足约束。

**设备侧归一化与 graph 输入 dtype。** #72993 之后，Intern-S1 默认在 CPU 上只做 resize，像素以 uint8 传到 GPU，再由 `FusedMMInputNorm`（Triton kernel，fp32 计算、直接写出视觉 dtype）完成 rescale + normalize。这个 kernel 是 `extract_feature()` 的第一步，所以也在 graph 内。graph 的输入 buffer 因此应该是 uint8：manager 用 `copy_` 把当批像素拷进 buffer，若 buffer 是 bf16，uint8 会被隐式转换（0–255 在 bf16 中可精确表示，数值上仍正确），但 buffer 大一倍、多一次类型转换，也与 eager 输入 dtype 不一致。PR 用 `input_norm.input_dtype or dtype` 选 dtype，与 main 上 InternVL（internvl.py:1052–1059）和 DeepSeek-OCR2 测试的写法相同。padding tile 是全零 uint8，归一化后是常数，仍只影响被丢弃的输出。

**launch-bound 与 compute-bound。** graph 只省掉 host 侧的 kernel launch 时间。在 A100 上，1–3 tile 时 eager 约 14.5–14.9 ms，基本不随 tile 数变化，说明受 launch 限制，graph 在 1 tile 时收益最大（7.30 ms）。从 4 tile 开始 eager 时间随 tile 数线性增长，进入 GPU-bound，graph 与 eager 持平（0.99–1.02×）。这与设计文档 "A graph only saves eager's host launch time" 的原理一致。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@shen-shanshan review（11-26，针对 `5aa1d76`）**：认可实现正确，要求两项修改：设置 `min_token_budget`、在当前 main 上重测性能；并建议把 parity 测试放进 CI，"LGTM once these are addressed"。作者在 11-29 回复三项都已完成（对应 `3cfce8c79a`、新的 A100 表格、`375943582f`）。
- **第三方复现**（@seansie0830，11-14）：在 RTX 5060 8GB 上用 `OpenGVLab/InternVL3-1B-hf` 跑作者的本地 parity 测试，padding case 都是 `bit_exact_vs_same_batch=True`，佐证了文档中 HF InternVL3 一行。
- **作者 11-23**：merge main 后 budget 网格变为 #65227 的细分网格（26 张图），并承认旧数字过时。这个问题在本轮已经解决。
- **TTFT 结果如实报告**：并发 1 时 median TTFT 降低 6%；10 req/s 时 median 降低 1–2%，但 P99 两次分别高出 4% 和 9%（作者说明 P99 是 400 个样本中第 4 大的值，波动较大）。
- **12-10、12-18 mergify 两次提示冲突**：作者在 12-18 merge main（`c09a154c8e`）并推送 `b1ef8affba` 适配 #72993。当前 head 与 main `4ad0b8659f` 三方合并无冲突。作者没有在评论区说明这次改动，也没有更新描述。
- maintainer 中还没有 @Isotr0py 的意见；claude[bot] 因 fork 未运行。CI 状态：`pre-run-check` 失败是缺 `ready` 标签的门禁，`docs/readthedocs.org:vllm` 失败从 diff 看（只加了两行表格）应与代码无关，上游功能 CI 尚未触发。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 不等价 | Low | 两条路径共用 `extract_feature()`；padding tile 是独立 batch 元素；本地 bit-exact、CI 容差对比、logprobs、变异测试都已覆盖 |
| 性能：高负载 P99 TTFT | Low | 10 req/s 下 P99 两次都偏高 4–9%，样本少、方差大；主场景（1 tile/图）encoder 有明确收益 |
| 测试覆盖：CI 未测输出所有权与重排 | Low | 见「CI 测试可补输出所有权与重排两种情形」 |
| 可维护性：与 InternVL 孪生实现，且已出现分歧 | Low | 见「与 InternVL 的孪生实现：InternVL 尚未使用整 tile budget」 |
| 兼容性：完整 Intern-S1（InternViT-6B + qk-norm）、TP>1、ROCm 未测 | Low | 代码路径相同、vision tower 不切 TP；新测试在 ROCm 上 skip，与 DeepSeek-OCR2 用例一致 |
| 正确性：设备侧归一化下的 graph 输入 dtype | Low | 已由 `b1ef8affba` 处理，capture buffer 与 eager 输入同为 uint8，写法与 InternVL 一致 |
| 文档/描述准确性 | Low | 见「描述需要更新：验证数据早于设备侧归一化，另有两处表述过时」 |

---

## 7. Review 意见 (Findings)

对照 vllm main `4ad0b8659f`。PR head `b1ef8af` 已 merge 到 main `c44f881065`，只落后 21 个提交，与当前 main 三方合并无冲突。这 21 个提交没有改动 `interns1.py`、`internvl.py`、encoder CG 的 manager / defs / interfaces、`mm_input_norm.py`、文档表和 example；只有 `test_vit_cudagraph.py` 里 DeepSeek-OCR2 用例改为按 `input_norm.input_dtype` 准备像素，与本 PR 新测试的 uint8 写法一致，互不冲突。

**复审：上一版意见的处理情况**（上一版报告针对 `3759435`，对照 main `8aceb970`）

| 上一版意见 | 级别 | 本轮状态 | 说明 |
|---|---|---|---|
| CI 测试可补输出所有权与重排两种情形 | 📝 | ➖ 未处理 | `_check_interns1_encoder_outputs` 仍在 `execute` 后立即 `clone`（test_vit_cudagraph.py:982），多 item case 仍只有 `[2, 1]`（:1004） |
| 与 InternVL 的孪生实现：InternVL 尚未使用整 tile budget | 📝 | ➖ 未处理 | main 上 `InternVLChatModel.get_encoder_cudagraph_config()`（internvl.py:944–954）仍未设 `min_token_budget`；不过两份实现在设备侧归一化 dtype 上重新对齐了 |
| 协议方法里的局部 import 可移到模块顶部 | 📝 | ➖ 未处理 | 局部 import 仍在 interns1.py:874、:939、:983、:1011 |
| 描述中两处表述需要更新（"no tile count is padded"、`image_embeds` 崩溃） | 📝 | ➖ 未处理 | 描述未改动；本轮又多了一处过时内容，合并进下面的描述类备注 |
| （本轮新增变化）适配 #72993 设备侧归一化 | — | ✅ 已正确处理 | `b1ef8affba` 把 capture buffer 改为 `input_norm.input_dtype or dtype`，CI 测试喂 uint8；见下方说明 |

**本轮新增改动的核查** `[已验证]`：#72993 在 12-18 合入后，`mm_device_do_normalize` 默认开启，Intern-S1 的 `pixel_values` / `pixel_values_videos` 以 uint8 到达，`extract_feature()` 先调用 `self.input_norm`。`b1ef8affba` 的改动是正确的，理由如下：

- `FusedMMInputNorm.input_dtype` 恒为 `torch.uint8`，`IdentityInputNorm.input_dtype` 为 `None`（开关关闭或处理器参数等价于恒等变换时），此时回退到模型 dtype，两种配置下 capture buffer 都与 eager 输入同 dtype。
- dummy buffer 从 `randn` 改为 `zeros` 是必要的（`randn` 不支持整数 dtype），capture 只关心形状与 dtype，不影响录制结果。
- 视频帧走同一处理器路径，同样是 uint8，共享 `pixel_values` key 的前提不变。
- 写法与 main 上已合入的 InternVL（internvl.py:1052–1059）逐字一致；CI 测试的 `torch.randint(0, 256, ..., dtype=torch.uint8)` 与同文件 :1231 的既有写法一致。
- 即使不做这个改动，uint8 拷进 bf16 buffer 在数值上也是精确的，所以这次改动主要是让 dtype 与 eager 一致并把输入 buffer 减半，没有隐藏的正确性回归。

**集成清单**

| 项 | 状态 | 说明 |
|---|---|---|
| 协议实现（与 main 签名一致：`path` / `axis_keys` / `values`） | ✅ | 无废弃接口；视频模型覆写 `get_input_modality` 是必要的 |
| 固定尺寸 item 的 budget（`min_token_budget`） | ✅ | |
| 设备侧归一化下的输入 dtype | ✅ | 本轮新增，与 InternVL 一致 |
| 文档支持表 | ✅ | 字母序、✅︎/❌︎、5 列格式均正确 |
| example 注册 | ✅ | `interns1` 已加入；删除 `enforce_eager=True` 有依据 |
| `test_vit_cudagraph.py` case | ✅ | image/video smoke + graph-vs-eager 对比（已改为 uint8 输入） |
| 单测 | — | 无框架改动，不需要 |
| benchmark（真正送图） | ⚠️ | A100 数据真实送图，但测于 #72993 之前（CPU 归一化），描述未说明 |
| 精度 | ✅ | MMStar 有噪声对照组；设备侧归一化与 CPU 归一化数学等价，由 #72993 自身的 PPL 测试覆盖 |

| 意见类型 | 数量 |
|---|---|
| 【测试】 | 1 |
| 【可维护性】 | 2 |
| 【注释/文档】 | 1 |

### 📝 建议 / 备注

**📝【测试】CI 测试可补输出所有权与重排两种情形** `[已验证]`（沿用上一版，未处理）
- **问题**：`test_vit_cudagraph.py:982` 在调用 `manager.execute(kwargs)` 后立刻 `.clone()` 每个输出。同文件的 `_check_eonly_encoder_outputs`（:827 起）则会保留上一批的原始输出，在后续 replay 后用 `rtol=0, atol=0` 校验它们没有被覆盖，以检查输出是否别名到 graph 输出 buffer。另外，多 item 的 case 只有 `[2, 1]`（:1004）。manager 的 `_execute_local` 会按 token 数从大到小排序，`[2, 1]` 排序后顺序不变，所以 `select_encoder_cudagraph_items` 的重排切片和 `postprocess_encoder_output` 回填原顺序的逻辑都没有被覆盖。
- **影响**：目前用的是框架默认的 `scatter_output_slices(clone=True)`，本身没有问题。但以后如果该模型改写后处理，或者切片逻辑出错（例如只在重排时才出现的偏移错误），这个 CI 用例发现不了。
- **行动**：建议作者去掉立即 `clone`，参照 eonly helper 保留输出并在后续 batch 后做零容差快照比较；再加一个 `[1, 2]` 的 image batch（仍是 768 token，不改变 budget 断言），覆盖重排路径。

**📝【可维护性】与 InternVL 的孪生实现：InternVL 尚未使用整 tile budget** `[已验证]`（沿用上一版，未处理）
- **问题**：`interns1.py:870-1037` 与 main 上的 `internvl.py:942-1107` 结构几乎逐行相同，本轮的 dtype 适配也是照搬 InternVL。本 PR 给 Intern-S1 加了 `min_token_budget`，而 main 上的 `InternVLChatModel.get_encoder_cudagraph_config()`（internvl.py:944–954）仍然没有设置。结果是 HF 格式的 InternVL3（走本类）使用整 tile budget，而 `InternVLChatModel` 格式的同一模型仍会捕获冗余图并 padding。
- **影响**：同一 tower 家族的两份实现已经分歧；#72993 这类上游变化需要在两处同步修改，这一轮就是一个实例。
- **行动**：建议 review 时请 maintainer 决定是否在 follow-up 中给 `InternVLChatModel` 同样加上 `min_token_budget`，或者抽出按 key 名参数化的 InternVL 风格 tile mixin。不阻塞本 PR。

**📝【可维护性】协议方法里的局部 import 可移到模块顶部** `[已验证]`（沿用上一版，未处理）
- **问题**：`interns1.py:874`、`:939`、`:983`、`:1011` 在函数体内从 `vllm.v1.worker.encoder_cudagraph_defs` 导入。main 上 `deepseek_ocr.py:65`、`dots_ocr.py:67`、`encoder_cudagraph_utils.py:11` 等都在模块顶部导入同一模块，说明不存在循环依赖。
- **影响**：只影响可读性；`get_encoder_cudagraph_config`、`get_encoder_cudagraph_item_specs` 等方法也缺少返回类型注解。
- **行动**：建议作者把这些导入统一放到文件顶部，并补上返回类型注解（`EncoderCudaGraphConfig`、`list[EncoderItemSpec]` 等）。这是可选的 nit，InternVL 原实现也是同样写法。

**📝【注释/文档】描述需要更新：验证数据早于设备侧归一化，另有两处表述过时** `[已验证]`（①② 沿用上一版，③ 本轮新增）
- **问题**：① Claims 写 "no tile count is padded"。按 `_item_multiple_budgets(256, 5120)` 计算，18 档是 1–16、18、20 tile，所以 17 和 19 tile 仍会各 pad 1 个 tile。② Details 仍写 "`cudagraph_mm_encoder` + `--enable-mm-embeds` 时预计算 embeddings 会让引擎崩溃"。main 上 V2 `encoder_runner.py:200` 调用 `cg_manager.supports_batch(modality, mm_kwargs_batch)`，`encoder_cudagraph.py:304-315` 对含 `<modality>_embeds` 的 batch 返回 `False`，这类 batch 直接走 `embed_multimodal`，不经过 manager，这条描述很可能已经过时（未实际复测，结论基于代码）。③ Validation 写的代码基线仍是 main `955f85be04` + `3cfce8c79a` / `375943582f`，没有提到 `b1ef8affba` 和 #72993。当前 head 上 eager 与 graph 都多了一个设备侧归一化 kernel，`encoder_forward_ms`、逐 tile 延迟和 TTFT 都是在 CPU 归一化下测得的。另外，文档表把完整 `Intern-S1` 列为支持，但只验证了 mini。
- **影响**：maintainer 无法从描述判断当前 head 是否跑过测试；过时的已知问题可能引出无效 issue。数字方向大概率不变（归一化 kernel 对 eager 和 graph 是同一份开销，graph 还能省掉它的 launch），但这只是推断。
- **行动**：建议作者在当前 head 上至少重跑 `-k interns1` 的 CI 用例，在 Validation 中写明 `b1ef8affba` 适配了 #72993，并说明性能数字测于设备侧归一化之前（有条件可补一次 1 tile 的逐 tile 延迟）；把 padding 表述改为"≤16 tile"；复测或删除 `image_embeds` 一条；注明完整 Intern-S1 / TP>1 未测。

## 8. 结论 (Verdict)

✅ **LGTM**：本轮只有 merge main 和一个适配 #72993 的小改动，capture buffer 改用 `input_norm.input_dtype or dtype`，与 main 上的 InternVL 写法一致，没有引入正确性、capture 安全或输出别名问题。上一版的四条备注都没有处理，但都是可选的测试补强、follow-up 和描述修正；描述中的验证数据需要注明早于设备侧归一化。整体不阻塞合入。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/models/interns1.py:991-998` — 📝 comment

```text
Thanks for adapting this to #72993 so quickly. Using `self.input_norm.input_dtype or dtype` matches InternVL, and the graph now records the same uint8 input that the eager path gets. Since the numbers in the description were measured before device-side normalization, could you rerun `-k interns1` on this head and note in the Validation section that this commit adapts to #72993? A quick 1-tile latency check would also help. While at it, 17 and 19 tiles still pad by one tile, so "no padding up to 16 tiles" is more precise, and I suppose the `image_embeds` note is stale since `supports_batch()` now sends embeddings batches to `embed_multimodal`.
```

**C2** `tests/models/multimodal/generation/test_vit_cudagraph.py:982` — 📝 comment

```text
Nice test. Two small suggestions to make it catch more. Cloning the outputs right after `manager.execute()` hides any aliasing of the graph output buffer; `_check_eonly_encoder_outputs` keeps the raw outputs and checks them against snapshots after later replays, maybe we can do the same here. Also, `[2, 1]` is already in largest-first order, so the reordering in `select_encoder_cudagraph_items` and the scatter back to the original order are never exercised; adding an `("image", [1, 2], (2, 0))` batch would cover it without changing the budget assertion.
```

**C3** `vllm/model_executor/models/interns1.py:886-892` — 📝 comment

```text
FYI, `InternVLChatModel` on main still uses the subdivided budget grid, so original-format InternVL checkpoints keep the redundant graphs while HF-format InternVL3 (which maps to this class) gets whole-tile budgets. This round also shows the cost of the twin implementations: #72993 needed the same dtype change in both files. Could we apply `min_token_budget` to internvl.py in a follow-up, or share these methods in a small InternVL-style tile mixin as you offered? Not blocking.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for keeping this up to date. The new commit adapts the capture buffer to device-side normalization from #72993 exactly as InternVL does, so the graph records the same uint8 input as the eager path, and the CI parity test now feeds raw pixels. I see no correctness concerns. Please rerun the Intern-S1 tests on this head and note in the description that the performance numbers predate device-side normalization. Optional follow-ups: check output ownership and a reordered batch in the test, and apply min_token_budget to InternVLChatModel. LGTM.
```
