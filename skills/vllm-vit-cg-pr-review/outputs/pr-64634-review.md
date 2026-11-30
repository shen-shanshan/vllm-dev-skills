---
pr: 64634
repo: vllm-project/vllm
head_sha: 375943582fd52941889257efaf3d96e6a54d0480
verdict: lgtm
reviewed_at: 2026-11-30T04:16:52Z
skill: vllm-vit-cg-pr-review
main_sha: 8aceb970
---

# PR #64634: [MM][CG] Support ViT full CUDA graph for Intern-S1

> **Author**: @Baiiiiiiiiii | **State**: OPEN（非 draft，上游 CI 未触发） | **Date**: 2026-10-30（最近提交 2026-11-28）
> **Branch**: `interns1-vit-cudagraph` → `main` | **Labels**: documentation, multi-modality, nvidia
> **Changes**: +265 -4 lines across 4 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `8aceb970`）。本次为复审：上一版报告针对 head `5aa1d76`，本次针对 head `3759435`。

---

## 1. 总结 (Summary)

本 PR 让 `InternS1ForConditionalGeneration`（Intern-S1 / Intern-S1-mini，以及注册到同一个类的 HF 格式 InternVL3 `InternVLForConditionalGeneration`）实现 `SupportsEncoderCudaGraph`，图片和视频都能走 encoder CUDA graph。Intern-S1 的 vision tower 处理固定 448×448 的 tile，用普通 ViT attention 和绝对位置编码，没有 RoPE，也没有 varlen 元数据。因此整个 `extract_feature()`（vision tower + pixel shuffle + projector）都放进 graph，只录制 `pixel_values` 一个 buffer，视频帧也复用这个 buffer。新的两个提交处理了上一轮 review 的三条主要意见：默认 path 设置了 `min_token_budget=num_image_token`，budget 改为整 tile 倍数（5120 上限下从 28 张图减到 18 张）；在 A100 上用当前 main 重测了性能（1 tile 快 1.98×，2 tile 快 1.20×，3 tile 及以上基本持平）；在 CI 中新增 encoder-only 的 graph-vs-eager 对比测试。实现正确，证据充分，剩下的只有测试补强和描述细节等小问题，可以合入。

## 2. 背景与动机 (Background & Motivation)

这是 ViT full CUDA graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成任务，作者在 tracker 中认领了 Intern-S1。改动前 `InternS1ForConditionalGeneration` 没有实现协议，V2 runner 的门控 `supports_encoder_cudagraph(model)` 为假，所以即使打开 `cudagraph_mm_encoder`，也不会构建 manager，encoder 一直以 eager 方式运行，而且没有 warning。

Intern-S1 的 `extract_feature()` 与 InternVL 同构（vision tower → 去掉 CLS → pixel shuffle → projector），实现照搬已合入的 InternVL 集成（#41759）。区别只有三处：mm_kwargs 的 key 名（`pixel_values` / `pixel_values_videos`）、`vision_config.image_size` 是 `[h, w]` 列表、按视频 key 判断模态。

本轮更新（11-26 ~ 11-28，基于 main `955f85be04`）：

- `3cfce8c79a`：默认 path 设置 `EncoderCudaGraphPathConfig(min_token_budget=self.num_image_token)`，manager 改用 `_item_multiple_budgets`，即 1–16 tile 每个数量各一张图，之后按 1/8 倍频程增长。
- `375943582f`：新增 `test_interns1_encoder_cudagraph_matches_eager`，它是 encoder-only 测试，用 dummy 权重，对比 graph 与 eager 输出并断言 hit/miss 次数。
- 描述重写：A100 上的逐 tile 延迟、`vllm bench mm-processor` random-mm、`vllm bench serve` TTFT 都真正送了 448×448 图片。作者说明旧版的 0.68–0.76× 是计时脚本手工设定的 2 的幂 budget 造成的。MMStar（graph 64.87% vs eager 64.00%，另有 eager 噪声对照组）、Model Runner V1 parity、InternVL3-1B-hf 和变异测试结果来自更早的 L40S 运行，没有在新提交上重跑。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/model_executor/models/interns1.py` (+171 -3) | 类继承 `SupportsEncoderCudaGraph`；新增 9 个协议方法和 2 个私有 helper（`_get_encoder_cudagraph_keys`、`_get_num_patches_list`）；config 中 `paths={"default": EncoderCudaGraphPathConfig(min_token_budget=num_image_token)}` |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+91) | `MODEL_CONFIGS["interns1"]`（Intern-S1-mini、dummy 权重 + `dummy_hf_overrides`、image + 8 帧 video、`core_model`）；新增 `_check_interns1_encoder_outputs` + `test_interns1_encoder_cudagraph_matches_eager`（`mm_encoder_only=True`，budgets 断言为 `[256, 512, 768, 1024]`，5 个 batch：1 tile、3 tile、2+1 tile、4 帧视频、5 tile 回退） |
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

- **`get_encoder_cudagraph_config`**（interns1.py:867–886）：`modalities=["image","video"]`，`buffer_keys=["pixel_values"]`，`out_hidden_size=text_config.hidden_size`，默认 path 的 `min_token_budget=num_image_token`（256）。manager 中 `max_budget = self.token_budgets[-1]`，path budget 由 `_item_multiple_budgets(256, max_budget)` 生成。
- **budget range**（:904–915）：`(num_image_token, min(max_num_batched_tokens, max_model_len))`。这里的 min 仍然有用：它决定 `max_batch_size = min(max//min, min(token_budgets))`，5120 上限时为 20。如果用协议默认的 64，`max_batch_size` 会变成 64。
- **capture**（:967–988）：`total_tiles = max(token_budget // 256, 1)`。因为 budget 都是 256 的整数倍，floor 与 ceil 结果相同，容量恰好等于 budget。
- **replay**（:990–1006）：把当批像素放进 `values["pixel_values"]`，由 manager 补零后拷进共享 buffer。图片与视频共用同一个 key 是安全的，因为每个 tile/帧形状相同，每次 replay 都会提供这个共享 key。
- **forward**（:1008–1026）：graph 路径与 eager 路径都直接调用同一个 `extract_feature()`，graph 内没有 host 同步（作者用 `VLLM_GPU_SYNC_CHECK=error` 检查过）。
- **新 CI 测试**：显式 `encoder_cudagraph_token_budgets=[1024]` + `max_vision_items_per_batch=2`，在 `min_token_budget` 作用下被替换为 `[256, 512, 768, 1024]`。测试对每个 batch 比较 `manager.execute` 与 `embed_multimodal` 的输出（`rtol=atol=0.016`，与同文件 eonly 测试的容差一致），并断言新增 hit/miss 数。这个写法与 `test_deepseek_ocr2_encoder_cudagraph_paths` 一致。

## 4. 涉及的技术原理 (Technical Principles)

**InternViT 的 tile 化输入。** InternVL 系把图片切成若干 448×448 tile（Intern-S1-mini 处理器默认 `crop_to_patches=false`，所以每张图只有 1 个 tile）。每个 tile 独立通过 ViT：patch14 → 32×32=1024 个 patch，再加一个 CLS。去掉 CLS 后做 pixel shuffle（0.5），每个 tile 输出 256 个 token。tile 之间没有交互，attention 是普通 batched attention，没有 `cu_seqlens`，所以 encoder 的动态性只在 batch 维的 tile 数上。padding 出来的 tile 是独立的 batch 元素，不会污染有效输出，后处理只取前 n×256 个 token。

**整 item 倍数 budget。** main 的通用网格是：1024 以下按四分之一倍频程，1024–2560 每 128 一档，之后按 1/8 倍频程。这个网格适合 token 数连续变化的 Qwen 系 encoder。对于每个 item 固定 256 token 的模型，320、384 这类 budget 能装下的 tile 数与相邻的 256 倍数相同，永远不会被选中。`EncoderCudaGraphPathConfig.min_token_budget`（#65227，最早用于 DeepSeek-OCR global path）让该 path 改用 `_item_multiple_budgets`：1–16 个 item 每个数量一档，之后按 1/8 倍频程。Intern-S1 在默认 5120 上限下得到 18 档：1–16 tile 精确命中，17、19 tile 各 pad 1 个 tile。

**共享前缀 buffer。** 捕获按 budget 从大到小进行，同一 path 的所有 budget 共享一块最大尺寸的输入/输出 buffer，小 budget 录制的是它的前缀 view。replay 必须提供每个共享 key，否则 manager 会 raise。本 PR 只有一个 key 且每次都提供，满足约束。

**launch-bound 与 compute-bound。** graph 只省掉 host 侧的 kernel launch 时间。在 A100 上，1–3 tile 时 eager 约 14.5–14.9 ms，基本不随 tile 数变化，说明受 launch 限制，graph 在 1 tile 时收益最大（7.30 ms）。从 4 tile 开始 eager 时间随 tile 数线性增长，进入 GPU-bound，graph 与 eager 持平（0.99–1.02×）。这与设计文档 "A graph only saves eager's host launch time" 的原理一致。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@shen-shanshan review（11-26，针对 `5aa1d76`）**：认可实现正确，要求两项修改：设置 `min_token_budget`、在当前 main 上重测性能；并建议把 parity 测试放进 CI，"LGTM once these are addressed"。作者在 11-29 回复三项都已完成（对应 `3cfce8c79a`、新的 A100 表格、`375943582f`）。
- **第三方复现**（@seansie0830，11-14）：在 RTX 5060 8GB 上用 `OpenGVLab/InternVL3-1B-hf` 跑作者的本地 parity 测试，padding case 都是 `bit_exact_vs_same_batch=True`，佐证了文档中 HF InternVL3 一行。
- **作者 11-23**：merge main 后 budget 网格变为 #65227 的细分网格（26 张图），并承认旧数字过时。这个问题在本轮已经解决。
- **TTFT 结果如实报告**：并发 1 时 median TTFT 降低 6%；10 req/s 时 median 降低 1–2%，但 P99 两次分别高出 4% 和 9%（作者说明 P99 是 400 个样本中第 4 大的值，波动较大）。
- maintainer 中还没有 @Isotr0py 的意见；claude[bot] 因 fork 未运行。CI 状态：`pre-run-check` 失败是缺 `ready` 标签的门禁，`docs/readthedocs.org:vllm` 失败从 diff 看（只加了两行表格）应与代码无关，上游功能 CI 尚未触发。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：graph 与 eager 不等价 | Low | 两条路径共用 `extract_feature()`；padding tile 是独立 batch 元素；本地 bit-exact、CI 容差对比、logprobs、变异测试都已覆盖 |
| 性能：高负载 P99 TTFT | Low | 10 req/s 下 P99 两次都偏高 4–9%，样本少、方差大；主场景（1 tile/图）encoder 有明确收益 |
| 测试覆盖：CI 未测输出所有权与重排 | Low | 见「CI 测试可补输出所有权与重排两种情形」 |
| 可维护性：与 InternVL 孪生实现，且已出现分歧 | Low | 见「与 InternVL 的孪生实现：InternVL 尚未使用整 tile budget」 |
| 兼容性：完整 Intern-S1（InternViT-6B + qk-norm）、TP>1、ROCm 未测 | Low | 代码路径相同、vision tower 不切 TP；新测试在 ROCm 上 skip，与 DeepSeek-OCR2 用例一致 |
| 文档/描述准确性 | Low | 见「描述中两处表述需要更新」 |

---

## 7. Review 意见 (Findings)

对照 vllm main `8aceb970`。PR head `3759435` 基于 main `955f85be04`，落后 132 个提交，与 main 无冲突，其间协议、manager、defs 和测试文件都没有变化（只有 #69975 删除了 `interns1.py` 中无用的 `video_context_token_id`，graph 路径不依赖它）。

**上一轮意见的处理情况**（上一版报告针对 `5aa1d76`）：
- ✅ 固定 256-token tile 应使用整 tile 倍数 budget：`3cfce8c79a` 已设置 `min_token_budget`，冗余图从 28 减到 18，≤16 tile 不再 padding。
- ✅ 性能数字基于旧网格：已在 A100 / main `955f85be04` 上用默认 budget 重测逐 tile 延迟、`mm-processor` 和 TTFT，并解释了旧的 0.68–0.76× 的来源。
- ✅ CI 只验证非空输出：`375943582f` 新增 encoder-only 的 graph-vs-eager + hit/miss + eager 回退测试。
- ➖ 与 InternVL 的重复实现：未改动，作者在描述中说明了保留拷贝的理由。仍作为备注保留（见下），并补充说明现在出现了实际分歧。
- ➖ 完整 Intern-S1 未测、`image_embeds` 崩溃描述可能过时：描述未更新，合并到下面的描述类备注。
- 删除 example 中的 `enforce_eager=True`：上一轮已确认这是必要改动，本轮不再列出。

**集成清单**

| 项 | 状态 | 说明 |
|---|---|---|
| 协议实现（与 main 签名一致：`path` / `axis_keys` / `values`） | ✅ | 无废弃接口；视频模型覆写 `get_input_modality` 是必要的 |
| 固定尺寸 item 的 budget（`min_token_budget`） | ✅ | 本轮新增 |
| 文档支持表 | ✅ | 字母序、✅︎/❌︎、5 列格式均正确 |
| example 注册 | ✅ | `interns1` 已加入；删除 `enforce_eager=True` 有依据 |
| `test_vit_cudagraph.py` case | ✅ | image/video smoke + 新的 graph-vs-eager 对比 |
| 单测 | — | 无框架改动，不需要 |
| benchmark（真正送图） | ✅ | A100 + 当前 main，覆盖 1–16 tile、1/4 图每请求、TTFT |
| 精度 | ✅ | MMStar 有噪声对照组（在 `min_token_budget` 之前测量，该改动只影响选哪些 budget） |

| 意见类型 | 数量 |
|---|---|
| 【测试】 | 1 |
| 【可维护性】 | 2 |
| 【注释/文档】 | 1 |

### 📝 建议 / 备注

**📝【测试】CI 测试可补输出所有权与重排两种情形** `[已验证]`
- **问题**：`test_vit_cudagraph.py:883` 在调用 `manager.execute(kwargs)` 后立刻 `.clone()` 每个输出。同文件的 `_check_eonly_encoder_outputs`（:733–768）则会保留上一批的原始输出，在后续 replay 后用 `rtol=0, atol=0` 校验它们没有被覆盖，以检查输出是否别名到 graph 输出 buffer。另外，多 item 的 case 只有 `[2, 1]`（:905）。manager 的 `_execute_local` 会按 token 数从大到小排序，`[2, 1]` 排序后顺序不变，所以 `select_encoder_cudagraph_items` 的重排切片和 `postprocess_encoder_output` 回填原顺序的逻辑都没有被覆盖。
- **影响**：目前用的是框架默认的 `scatter_output_slices(clone=True)`，本身没有问题。但以后如果该模型改写后处理，或者切片逻辑出错（例如只在重排时才出现的偏移错误），这个 CI 用例发现不了。
- **行动**：建议作者去掉立即 `clone`，参照 eonly helper 保留输出并在后续 batch 后做零容差快照比较；再加一个 `[1, 2]` 的 image batch（仍是 768 token，不改变 budget 断言），覆盖重排路径。

**📝【可维护性】与 InternVL 的孪生实现：InternVL 尚未使用整 tile budget** `[已验证]`
- **问题**：`interns1.py:865-1026` 与 main 上的 `internvl.py:915-1077` 结构几乎逐行相同。本 PR 给 Intern-S1 加了 `min_token_budget`，而 main 上的 `InternVLChatModel.get_encoder_cudagraph_config()`（internvl.py:917–927）仍然没有设置。结果是 HF 格式的 InternVL3（走本类）使用整 tile budget，而 `InternVLChatModel` 格式的同一模型仍会捕获冗余图并 padding。
- **影响**：同一 tower 家族的两份实现已经开始分歧，以后的接口调整需要改两处。
- **行动**：作者已在描述中解释保留拷贝的理由（`interns1.py` 本来就是 InternVL 的独立拷贝，Qwen 系也各有一份）。建议 review 时请 maintainer 决定是否在 follow-up 中给 `InternVLChatModel` 同样加上 `min_token_budget`，或者抽出按 key 名参数化的 InternVL 风格 tile mixin。不阻塞本 PR。

**📝【可维护性】协议方法里的局部 import 可移到模块顶部** `[已验证]`
- **问题**：`interns1.py:868`、`:933`、`:977`、`:1000` 在函数体内从 `vllm.v1.worker.encoder_cudagraph_defs` 导入。main 上 `deepseek_ocr.py:61` 和 `encoder_cudagraph_utils.py:11` 都在模块顶部导入同一模块，说明不存在循环依赖。
- **影响**：只影响可读性；`get_encoder_cudagraph_config`、`get_encoder_cudagraph_item_specs` 等方法也缺少返回类型注解。
- **行动**：建议作者把这些导入统一放到文件顶部，并补上返回类型注解（`EncoderCudaGraphConfig`、`list[EncoderItemSpec]` 等）。这是可选的 nit，InternVL 原实现也是同样写法。

**📝【注释/文档】描述中两处表述需要更新** `[推测]`
- **问题**：① Claims 写 "no tile count is padded"。按 `_item_multiple_budgets(256, 5120)` 计算，18 档是 1–16、18、20 tile，所以 17 和 19 tile 仍会各 pad 1 个 tile。严格地说，应写成"16 tile 以内不 padding"。② Details 写 "`cudagraph_mm_encoder` + `--enable-mm-embeds` 时预计算 embeddings 会让引擎崩溃，InternVL3-1B 在当前 main 上也一样"。但 #65535（11-12 合入，已包含在 PR 基线 `955f85be04` 中）在 V2 `encoder_runner.execute_mm_encoder` 中加了 `cg_manager.supports_batch(modality, mm_kwargs_batch)`，含 `<modality>_embeds` 的 batch 会直接走 `embed_multimodal`，不经过 manager。这条描述可能来自更早的 L40S 运行。另外，文档表把完整 `Intern-S1` 列为支持，但只验证了 mini。
- **影响**：描述可能保留了一个已不存在的已知问题，误导 maintainer 去开无效 issue；用户也可能以为完整模型已经验证过。
- **行动**：建议作者在当前 main 上复测 `image_embeds` 场景，确认后更新或删除这一条；把 padding 表述改为"≤16 tile"；在描述中注明完整 Intern-S1 / TP>1 未测（代码路径相同，风险低）。

## 8. 结论 (Verdict)

✅ **LGTM**：上一轮的三条主要意见（整 tile budget、在当前 main 重测、graph-vs-eager 进 CI）都已处理，并有新的 A100 数据和 CI 用例支撑。graph 与 eager 共用 `extract_feature()`，padding tile 互相独立，没有发现正确性、capture 安全或输出别名问题。剩下的四条都是可选的测试补强、follow-up 和描述修正，不阻塞合入。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/models/multimodal/generation/test_vit_cudagraph.py:883` — 📝 comment

```text
Nice test, thanks for moving the parity check into CI. Two small suggestions to make it catch more. Cloning the outputs right after `manager.execute()` hides any aliasing of the graph output buffer; `_check_eonly_encoder_outputs` keeps the raw outputs and checks them against snapshots after later replays, maybe we can do the same here. Also, `[2, 1]` is already in largest-first order, so the reordering in `select_encoder_cudagraph_items` and the scatter back to the original order are never exercised; adding an `("image", [1, 2], (2, 0))` batch would cover it without changing the budget assertion.
```

**C2** `vllm/model_executor/models/interns1.py:882-886` — 📝 comment

```text
`min_token_budget` here looks good: with the default 5120 cap the manager captures 18 whole-tile graphs and every count up to 16 tiles fits exactly. FYI, `InternVLChatModel` on main still uses the subdivided grid, so the original-format InternVL checkpoints keep the redundant graphs while the HF-format InternVL3 (which maps to this class) gets whole-tile budgets. Could we apply the same one-line change to internvl.py in a follow-up, or share these methods in a small InternVL-style tile mixin as you offered? Also a nit for the description: 17 and 19 tiles still pad by one tile, so "no padding up to 16 tiles" is more precise.
```

**C3** `vllm/model_executor/models/interns1.py:868-871` — 📝 comment

```text
Nit: `vllm.v1.worker.encoder_cudagraph_defs` is imported at module level in deepseek_ocr.py and encoder_cudagraph_utils.py, so I suppose there is no circular import here. Maybe it's better to move these function-local imports to the top of the file and add return type annotations (`EncoderCudaGraphConfig`, `list[EncoderItemSpec]`, ...) to the protocol methods. Not blocking.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for addressing the previous review. Setting min_token_budget gives exact whole-tile budgets, the A100 numbers on current main are measured with real images, and the new encoder-only test checks graph against eager, hit counts and the eager fallback in CI. Graph and eager share extract_feature, so I see no correctness concerns. Optional follow-ups: check output ownership and a reordered batch in the new test, apply the same min_token_budget change to InternVLChatModel, and recheck the image_embeds note in the description. LGTM.
```
