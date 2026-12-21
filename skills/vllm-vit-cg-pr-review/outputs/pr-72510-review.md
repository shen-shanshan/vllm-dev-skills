---
pr: 72510
repo: vllm-project/vllm
head_sha: 221c7405eaad700187c89b20f8ef2912041ea722
verdict: needs-work
reviewed_at: 2026-12-21T07:41:28Z
skill: vllm-vit-cg-pr-review
main_sha: c87c644b40
---

# PR #72510: [MM] Add encoder CUDA graph support for Molmo2

> **Author**: @VivaMelos | **State**: OPEN（非 draft，fork PR，未触发 buildkite CI） | **Date**: 2026-12-07（最近更新 2026-12-21）
> **Branch**: `molmo2-encoder-cudagraph` → `main` | **Labels**: documentation, multi-modality, nvidia
> **Changes**: +328 -18 lines across 3 files | **ViT CG 相关性**: 完全相关 | **类型**: 模型集成
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `c87c644b40`）。本次为增量复审（上次 head `2c0c3e410b`）。

---

## 复审说明

**自上次 review（head `2c0c3e410b`，main `4ad0b8659f`）以来的变化**：新增 1 个提交 `221c7405ea`（"Size Molmo2 encoder CUDA graphs from feasible image tilings"，molmo2.py +40/-26，test_vit_cudagraph.py +34），回应了 @shen-shanshan 12-20 的 3 条 inline 评论（crop 容量、min budget、`get_max_frames_per_video`）。作者没有在线程里回复，而是改了代码并重写了 PR 描述（新增 graph vs eager 9 hits / 0 misses / 最大误差 0 的本地对比和新的 TTFT 表）。

- crop 容量改为由 processor 的合法 tiling 推导：`_min_tokens_by_crop_count` 用动态规划算出"≤B 张图凑出恰好 c 个 crop 的最少 span token 数"，capture 时取 `costs <= token_budget` 的最大 c（`molmo2.py:1307-1321`、`:2552-2554`）。
- 覆盖 `get_encoder_cudagraph_budget_range()`，min budget 取最小 tiling 的 span 长度（Molmo2-4B 为 410），max 沿用默认（`:2470-2475`）。
- 删除 `get_max_frames_per_video()` 与 `_get_max_crops_per_item()`，tiling 表用 `cached_property` 缓存（`:2464-2468`）；`get_image_size_with_most_features` 重构为基于新的 `iter_image_tilings()`，行为不变。
- 新增 `test_molmo2_encoder_cudagraph_budgets`：meta device 上构造模型，断言 min budget = 410 和若干 budget 下的 crop 容量（`test_vit_cudagraph.py:641-672`）。
- main 从 `4ad0b8659f` 前进到 `c87c644b40`：同一文档表格和测试文件新增了 Intern-S1（#64634）的条目，`compile_mm_encoder` 被弃用（#74909）；框架接口无变化，PR 与 main 文本合并无冲突（已用 `git merge-tree` 核对）。

**上次意见的处理情况**

| # | 上次意见 | 状态 | 新 head 依据 |
|---|---------|------|-------------|
| 1 | ⚠️ crop 容量与 budget 脱钩（每次 replay 128 crop） | ✅ 已解决 | `molmo2.py:2552-2554` 容量 = 该 budget 内可达的最大 crop 数，与 budget 和 B 同时相关；测试断言 410→2、768→5、1024→7、1189→9 |
| 2 | ⚠️ 沿用默认 min budget 64 | ✅ 已解决 | `molmo2.py:2470-2475` min = 最小 tiling span（410），max 仍取默认 |
| 3 | ⚠️ CI case 只检查输出非空，graph vs eager / 多图对比不在 CI | 🟡 部分解决 | 新增容量单测（`test_vit_cudagraph.py:641-672`），但 CI 中仍无 graph vs eager 数值对比和多图 rebasing 回归；e2e 配置仍固定 `[1024]`（`:626`） |
| 4 | ⚠️ TTFT 数据无法证明 graph 被命中 | 🟡 部分解决 | 描述给出完整 LLM 配置和每组 60 hits / 0 misses；但仍只在 Laptop GPU 上测单请求，graph 与 eager 的差距和 repeat 间的波动同量级 |
| 5 | ⚠️ `get_max_frames_per_video()` 是死代码 | ✅ 已解决 | 方法已删除，描述改为"Only images are advertised… Video stays eager" |
| 6 | 📝 replay 时 `nonzero` 仍会触发 host sync | ❌ 未解决 | `molmo2.py:2592-2597` 未变；描述改为"Compute patch positions before the asynchronous device transfer"，仍暗示没有 sync |
| 7 | 📝 pooling 宽度硬编码 4；每次 capture 重新取 processor | 🟡 部分解决 | processor 只在 `_encoder_tilings`（`:2464-2468`）取一次；`(token_budget, 4)` 仍硬编码（`:2564-2566`） |
| 8 | 📝 example 未注册 `molmo2` | ❌ 未解决 | `MODELS_SUPPORT_VIT_CUDA_GRAPH` 中仍无 `"molmo2"` |
| 9 | 📝 `select_encoder_cudagraph_items` 不幂等（未来 DP 会重复 rebase） | ❌ 未解决（低优先级） | `molmo2.py:2493-2533` 未变；Molmo2 仍未声明 encoder DP，目前走不到 |

---

## 1. 总结 (Summary)

本 PR 让 Molmo2（`Molmo2ForConditionalGeneration`）实现 `SupportsEncoderCudaGraph`，仅支持图片。进入 graph 的是整条图片编码链路：SigLIP ViT（全部 crop）、2×2 attention pooling、image projector，再加上 LM 的 `embed_input_ids`（生成 `<im_start>` / 列分隔符等特殊 token 的 embedding），最后用 `index_add` 把图片特征写到 `<im_patch>` 位置。graph 输出是完整的图片 span embedding，因此直接使用默认的 `postprocess_encoder_output`。`token_pooling` 用 `-1` 补齐，全 padding 行改为 attend 全部位置以避免 NaN；视频和 dynamic-scale FP8 ViT attention 走 eager。最新提交解决了上次的主要性能问题：capture buffer 的 crop 容量现在由 processor 的合法 tiling 通过动态规划精确推导（每个 budget 只分配该 budget 内可能出现的最大 crop 数），min budget 也改为最小图片 span（410）。接口与 main 一致，capture / replay / eager 三条路径的数值等价性没有发现问题。剩下的主要缺口是 CI：新增的测试只检查容量，graph vs eager（含多图 rebasing）的数值对比仍只在本地做过。此外还有几处小的描述、魔法常数和 example 注册问题。

## 2. 背景与动机 (Background & Motivation)

属于 ViT Full CUDA Graph tracker [#38175](https://github.com/vllm-project/vllm/issues/38175) 的模型集成项。Molmo2 的图片 span 和 Qwen 系不同，不是纯 placeholder：span 中 `<im_patch>` 与 `<im_start>`/`<im_end>`/列 token 交错，eager 路径（`_process_image_input`）本来就在 encoder 侧生成完整 span 的 embedding。所以作者把 `embed_input_ids` + `index_add` 也放进 graph，这一点和多数 sibling（只录 ViT + merger）不同。

作者在新 head 上的验证（描述，RTX 5070 Ti Laptop，真实 `allenai/Molmo2-4B` 权重 + 在线 FP8）：
- 4096 token 上限下 budget 410/768/1280 的容量为 2/5/9；对默认 processor 的 20 种 tiling，在 batch 上限 1–9、budget 1–4096 共 36,864 种组合上与独立枚举一致。
- graph 输出与 `embed_multimodal` 对比：单图、同 prompt 两张不同尺寸图、两个单图请求同 batch、两组同尺寸图对（5 或 9 crop），**9 hits / 0 misses，最大绝对误差 0**。
- 三种尺寸下前 16 个 greedy token 与 eager 一致。
- TTFT（`LLM.generate`，`max_tokens=1`，单请求，`max_model_len=max_num_batched_tokens=1536`）：旧版本 515–665 ms（比 eager 慢 5–6 倍，印证了上次的容量问题），新版本 79.6/140.8/247.9 ms，eager 83.9/154.3/270.5 ms；repeat 中两者差距缩小，作者也承认收益受运行顺序影响。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/model_executor/models/molmo2.py` (+~300) | `_prepare_molmo2_pooling`：全 `-1` 行改为 attend 全部，输出 `row_valid`；`Molmo2VisionBackbone.forward` 新增 `filter_valid`；新增模块级 `_min_tokens_by_crop_count`（DP + `lru_cache`）；`Molmo2ProcessingInfo.iter_image_tilings()`（产出 尺寸 / crop 数 / span token 数），`get_image_size_with_most_features` 改为基于它；`Molmo2ForConditionalGeneration` 实现协议方法 + `get_encoder_cudagraph_budget_range` 覆盖 + `_encoder_tilings` 缓存 |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+52) | `molmo2` e2e 配置（dummy 权重、仅图片、`[1024]`）；新增 `test_molmo2_encoder_cudagraph_budgets`（meta device 容量断言） |
| `docs/design/cuda_graphs_multimodal.md` (+1) | 支持表新增 Molmo2 行（Image ✅︎ / Video ❌︎ / Multi-Path ❌︎） |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[图片 batch mm_kwargs<br/>pixel_values 按 crop 拼接<br/>image_token_pooling 每图局部索引] --> S[select_encoder_cudagraph_items<br/>按 output_tokens 降序<br/>token_pooling 重定位到所选 crop 拼接]
    S --> B{item 数 ≤ max_batch_size<br/>且 span token 总数 ≤ 某个 budget?}
    B -- 否 --> E[encoder_eager_forward<br/>_process_image_input]
    B -- 是 --> R[prepare_encoder_cudagraph_replay_buffers<br/>patch_positions = nonzero image_tokens==im_patch]
    R --> X{crop 数 ≤ 该 budget 的容量?}
    X -- 否 --> E
    X -- 是 --> C[拷贝进共享前缀 buffer<br/>token_pooling 补 -1，其余补零]
    C --> G[graph.replay]
    subgraph G1[CUDA graph 内]
      V[ViT: 容量个 crop × 729 patch] --> P[2x2 attention pooling<br/>token_budget 行]
      P --> J[image_projector<br/>无效行 × 0]
      T[LM embed_input_ids image_tokens] --> I[index_add 到 patch_positions]
      J --> I
    end
    G --> G1
    I --> O[默认 scatter_output_slices]
```

```mermaid
graph LR
    T0["processor 合法 tiling<br/>(crop 数 = 1 + h·w, span token 数)"] --> DP["_min_tokens_by_crop_count<br/>costs[c] = ≤B 张图凑出 c 个 crop 的最少 token"]
    DP --> CAP["容量 = max c 使 costs[c] ≤ budget<br/>(至少 1)"]
    T0 --> MB["min budget = 最小 span (410)"]
    CAP --> K1["pixel_values: 容量 × 729 × 588"]
    MB --> BG["budget 网格 410, 512, 640, ... ≤ max"]
```

### 3.3 关键实现细节

- **容量推导**：`_min_tokens_by_crop_count(tilings, B)` 做的是"每步最多加一张图"的背包 DP，`costs[c]` 是用不超过 B 张图恰好凑出 c 个 crop 的最少 span token 数。任何 token 总数 ≤ budget、图片数 ≤ B 的 batch，其 crop 数 c 都满足 `costs[c] ≤ budget`，所以取满足条件的最大 c 作为容量，既是上界也是可达的（紧的）。budget 小于最小图片时保留 1 个 crop 的占位 buffer。数组规模为 `B·max_crops+1`，`lru_cache` 按 (tilings, B) 缓存，replay 时不会重建。
- **对 tiling 表的依赖**：表来自 `iter_image_tilings()`，用 `1 + h·w` 作为 crop 数，用 `get_num_image_tokens` 作为 span 长度；构造的尺寸经 `select_tiling` 会映射回同一 tiling（缩放比恰为 1 时 argmin 取乘积最小的候选）。如果某个请求通过 per-request `mm_processor_kwargs` 改了 `max_crops`，实际 crop 数可能超出表，此时由 manager 的 `_replay_exceeds_capture` 回退 eager，不会越界。
- **budget 与 B**：自动推断时 `max_batch_size = min(max_budget // 410, 410)`，例如 `max_num_batched_tokens=8192` 时 B=19，远小于原来的 64。
- **输出即 LM embedding / NaN 防护 / token_pooling rebasing**：与上次相同，已核对与 eager 等价（padding 行置零后 `index_add` 加 0；全 `-1` 行 attend 全部值为 0 的 key，避免 NaN；rebasing 与 eager 的 `accum_patches` 约定一致）。

## 4. 涉及的技术原理 (Technical Principles)

**Molmo2 视觉编码器**：SigLIP（378×378 输入，patch 14 → 每 crop 27×27=729 patch，取第 -3/-9 层特征拼接，ViT 截断到 25 层）。图片做 overlap tiling：最多 `max_crops=8` 个高分辨率 crop（每边 overlap margin 4 patch）加 1 个 overview crop。随后按 `token_pooling` 为每个输出 token 取 2×2 个 patch，经 attention pooling 和 MLP projector 得到 LM 维度特征。span 长度 = overview 网格 + 高分辨率网格 + 每行一个列 token + 4 个起止 token；最小图（1×1 tiling）为 410 token、2 个 crop，最大约 1189 token、9 个 crop。

**为什么 graph 要包含 LM embedding**：Molmo2 的 placeholder span 中特殊 token 与 patch token 交错，`embed_multimodal` 返回的是整段 span 的 embedding。把 `embed_input_ids` + `index_add` 放进 graph，graph 输出就能和 eager 逐元素对齐，默认 scatter 也不用改。代价是 `patch_positions` 依赖数据，需要在 replay 前计算。

**Budget 与 padding 成本**：manager 每个 batch 只 replay 一次能装下它的最小 budget graph。Molmo2 的 ViT 计算量与 crop 数成正比，而 crop 数与 span token 数并不成比例（2 crop/410 token 对比 9 crop/1189 token）。所以 crop 容量不能简单按 `budget / 常数` 估算：按"每 crop 最少 token"估算会偏大（作者的 ratio 原型在描述的配置下得到 4/6/10），精确 DP 得到 2/5/9。新版本让每个 budget 的 ViT padding 只来自 token 网格的步长，不再来自 crop 容量。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@paolo-perrone** 早期发现了多图 `image_token_pooling` rebasing 的静默错误，作者在 e13f336 修复（上次已核对）。
- **@shen-shanshan（12-20）** 提了 3 条 inline 评论：crop 容量恒为 128、min budget 应按模型推导、删除 `get_max_frames_per_video`。作者在 `221c7405ea` 中全部采纳，并且在 PR 描述中用链接逐条对应。容量方案比建议的 `ceil(budget / min_tokens_per_crop)` 更紧（描述里给了 ratio 原型的对比数据），并用旧 head 上会失败的断言（`assert 64 == 410`、`assert 4 == 2`）说明新测试确实能抓到回归。作者没有在线程里文字回复。
- 上次 review 中的测试（graph vs eager 进 CI）、`nonzero` 描述、example 注册、pooling 宽度这几项没有 maintainer inline 评论，本次提交也没有处理。
- CI：fork PR，仍只有 DCO / docs 等轻量检查通过，buildkite 未触发。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 测试覆盖：graph vs eager 未进 CI | 中 | 见「CI 仍没有 graph vs eager 数值对比」；多图 rebasing 这类静默错误只靠本地验证 |
| 性能证据 | 低 | 已有配置与 hit/miss，但只有 Laptop 单请求，收益与运行间波动同量级 |
| 性能：capture 容量 | 低 | 已改为精确推导；per-request 修改 `max_crops` 时回退 eager |
| 正确性：graph vs eager | 低 | 输出为完整 span，padding 置零、NaN 防护、rebasing 已核对；作者本地 9 hits 最大误差 0 |
| 兼容性：DP / 视频 / FP8 | 低 | 未声明 encoder DP；视频与动态 FP8 走 eager |
| 可维护性 | 低 | pooling 宽度硬编码 4；`nonzero` 的描述不准确；`select_encoder_cudagraph_items` 不幂等；example 未注册 |

---

## 7. Review 意见 (Findings)

对照 vllm main `c87c644b40`（PR 基线 `12ce625362`，落后 932 个提交，与 main 文本合并无冲突；期间框架接口无变化，molmo2.py 只有 #72380 的 prefix 修复）。

**集成清单**

| 项 | 状态 |
|----|------|
| 协议实现（签名与 main 一致） | ✅ |
| capture / replay / eager 数值等价（静态核对） | ✅ |
| 冗余 / 已失效接口 | ✅ `get_max_frames_per_video()` 已删除 |
| budget / capture 容量 | ✅ min budget 与 crop 容量均由 processor tiling 推导 |
| 文档支持表（字母序、✅︎/❌︎、列数） | ✅ |
| example `MODELS_SUPPORT_VIT_CUDA_GRAPH` | ❌ 未注册 |
| `test_vit_cudagraph.py` case | ⚠️ e2e 只检查输出非空；新增容量单测 |
| graph vs eager 对比测试（CI） | ❌ 仍只在本地做过 |
| benchmark | ⚠️ Laptop 单请求 TTFT，已给配置与 hit/miss |
| 精度 | ⚠️ 只有 greedy token 对比，无任务级精度 |

| 意见类型 | 数量 |
|---------|------|
| 【测试】 | 2 |
| 【性能】 | 1 |
| 【注释/文档】 | 2 |
| 【可维护性】 | 2 |

### ⚠️ 建议修复

**⚠️【测试】CI 仍没有 graph vs eager 数值对比，多图 rebasing 只靠本地验证**（上次意见 3，部分解决） `[已验证]`
- **问题**：新增的 `test_molmo2_encoder_cudagraph_budgets`（`test_vit_cudagraph.py:641-672`）只断言 min budget 与 capture 容量，不跑 graph。e2e 的 `molmo2` 配置（`:620-637`）只走 `test_vit_cudagraph_image`，该测试只检查输出非空。作者描述中的"9 hits / 0 misses / 最大误差 0"（单图、两张不同尺寸图、两个请求同 batch）没有进入 CI。
- **影响**：e13f336 修复的那类多图索引错误不会报错、只会输出错误结果，以后有人改 `select_encoder_cudagraph_items`、`_prepare_molmo2_pooling` 或 `filter_valid` 时，CI 仍无法发现。
- **行动**：建议作者把本地的对比脚本改成参照 main 上 `test_nemotron_vl_eonly_cudagraph_outputs`（#72039）的 encoder-only 用例：通过 `collective_rpc` 比较 `manager.execute` 与 `embed_multimodal`，覆盖单图、两张不同 crop 数的图同 batch、超出 budget 回退，并断言 hit/miss 变化。e2e 配置中的 `encoder_cudagraph_token_budgets=[1024]` 现在可以去掉，让 budget 按新的 min budget 自动推导，更贴近默认用法（固定 `[1024]` 时容量只有 7 个 crop，9-crop 的图会走 eager，测试图是否命中 graph 未经核实 `[推测]`）。

### 📝 建议 / 备注

**📝【性能】性能证据已能证明 graph 被命中，但收益在噪声范围内**（上次意见 4，部分解决） `[已验证]`
- **问题**：新 TTFT 表给出了完整 LLM 配置和 60 hits / 0 misses，旧版本比 eager 慢 5–6 倍、新版本与 eager 持平或略快，这证明了容量修复的效果。但数据仍是 RTX 5070 Ti Laptop 上的单请求 `max_tokens=1`，graph 与 eager 的差距（如 79.6 vs 83.9 ms、repeat 82.7 vs 92.2 ms）与两次运行之间的差异同量级。
- **影响**：不影响合入（与其它模型的初始支持标准一致），但无法据此判断数据中心 GPU 上多图并发时的收益。
- **行动**：建议作者在条件允许时补一组数据中心 GPU 上 `vllm bench mm-processor --dataset-name random-mm` 的 encoder 耗时（graph on/off，小图 / 典型图 / 多图）。

**📝【测试】容量单测没有把 tiling 表与真实 processor 的 crop 数联系起来** `[已验证]`
- **问题**：DP 依赖 `iter_image_tilings()` 中 `crop 数 = 1 + h·w`（`molmo2.py:1645`）和 `get_num_image_tokens` 的 span 长度。新测试的断言值（410 / 752 / 1189 与对应容量）都由这张表算出，没有检查真实 processor 对某个尺寸输出的 `image_num_crops` / `num_image_tokens` 是否与表一致。作者描述中的"独立枚举"也是对同一张表做的。
- **影响**：如果 processor 的 crop 规则与表不一致，运行时仍安全（超出容量的 batch 由 `_replay_exceeds_capture` 回退 eager），但会出现无提示的 graph miss，测试也照样通过。
- **行动**：建议作者在测试中对一两个 tiling 尺寸实际跑一次 processor，断言 `image_num_crops == 1 + h·w`、`num_image_tokens` 等于表中的 span 长度。

**📝【注释/文档】replay 时 `patch_positions` 的 `nonzero` 仍会触发 host 同步，新描述仍暗示没有**（上次意见 6，未解决） `[已验证]`
- **问题**：`molmo2.py:2592-2597` 对 `mm_kwargs["image_tokens"]` 做 `nonzero`，再 `.to(device)`。`image_tokens` 是 `flat_from_sizes` 字段，没有 `keep_on_cpu`（`:2052-2054`），V2 `encoder_runner` 调用 `group_and_batch_mm_kwargs(..., device=self.device)` 后它已在 GPU 上，所以 `nonzero` 每次 replay 都会同步一次，后面的 `.to` 是 no-op。描述改成了"Compute patch positions before the asynchronous device transfer"，读者仍会以为避免了同步。
- **影响**：正确性不受影响，eager 路径本来也有同样的同步；但描述不准确，启用 GPU sync 检查时会被报告。
- **行动**：建议作者修正描述；如需真正去掉同步，可以把 `image_tokens` 标为 `keep_on_cpu` 并评估对 eager 的影响，或在 host 侧由 span 结构推出位置。

**📝【可维护性】pooling 宽度仍硬编码为 4**（上次意见 7，部分解决） `[已验证]`
- **问题**：processor 现在只在 `_encoder_tilings`（`molmo2.py:2464-2468`）中取一次，这部分已解决；但 `token_pooling` buffer 仍是 `(token_budget, 4)`（`:2564-2566`），而真实值来自 `image_processor.pooling_size`。
- **影响**：如果 checkpoint 使用其它 pooling 尺寸，replay 时 `dst[: n].copy_(src)` 会因列数不匹配报错。
- **行动**：建议作者在 `_encoder_tilings` 旁边用同样的方式缓存 `pooling_size`，用 `pool_h * pool_w` 代替 4。

**📝【注释/文档】example 仍未注册 `molmo2`**（上次意见 8，未解决） `[已验证]`
- **问题**：`examples/generate/multimodal/vision_language_offline.py` 已有 `run_molmo2`，但 `MODELS_SUPPORT_VIT_CUDA_GRAPH` 中没有 `"molmo2"`（main 刚加了 `"interns1"`，可参照）。
- **影响**：`--enable-vit-cuda-graph` 对 Molmo2 不生效，用户无法用 example 对比 eager 与 graph。
- **行动**：建议作者把 `"molmo2"` 加入该列表，并贴一次 `-m molmo2 --modality image` 加/不加 `--enable-vit-cuda-graph` 的输出对比。

**📝【可维护性】`select_encoder_cudagraph_items` 不幂等**（上次意见 9，未解决，低优先级） `[已验证]`
- **问题**：`molmo2.py:2493-2533` 假设输入的 `image_token_pooling` 是每图局部索引；main 的 `_dp_shard` 与 `_execute_local` 各 select 一次，第二次会在已 rebase 的索引上再加偏移。Molmo2 目前没有声明 encoder DP，这条路径走不到。
- **影响**：以后给 Molmo2 打开 encoder DP 时，graph 路径会静默读错 crop。
- **行动**：建议作者在 docstring 中注明"输入必须是原始的每图局部索引"。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**（接近 LGTM）：上次的两条性能主问题已解决，crop 容量和 min budget 现在由 processor tiling 精确推导，并有容量回归单测；`get_max_frames_per_video` 已删除；接口与 main 一致，未发现会导致错误输出的问题。合入前主要还需要把作者本地已做过的 graph vs eager（含多图）对比放进 CI；`nonzero` 描述、pooling 宽度和 example 注册是顺手可改的小问题。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/models/multimodal/generation/test_vit_cudagraph.py:641-672` — ⚠️ comment

```text
Thanks, the capacity test is a good regression guard, but CI still never compares graph output with eager. Could you turn your local check (single image, two images with different crop counts in one batch, over-budget fallback) into an encoder-only test like `test_nemotron_vl_eonly_cudagraph_outputs` (#72039), with hit/miss assertions?
```

**C2** `vllm/model_executor/models/molmo2.py:2564-2566` — 📝 comment

```text
Now that the processor is read once in `_encoder_tilings`, can we also take `pooling_size` from it instead of hardcoding 4 here? A checkpoint with a different pooling size would otherwise fail on the replay copy.
```

**C3** `vllm/model_executor/models/molmo2.py:2592-2597` — 📝 comment

```text
`image_tokens` is not `keep_on_cpu`, so it is already on the GPU here and this `nonzero` still syncs on every replay. It is fine for correctness, but could you adjust the PR description so it does not suggest the sync is avoided?
```

**C4** `docs/design/cuda_graphs_multimodal.md:30` — 📝 comment（example 文件不在 diff 中，锚定在文档表格新增行）

```text
Could you also add "molmo2" to `MODELS_SUPPORT_VIT_CUDA_GRAPH` in `examples/generate/multimodal/vision_language_offline.py`? `run_molmo2` already exists, so `--enable-vit-cuda-graph` would then work for comparing graph and eager outputs.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the quick update. Deriving the min budget and the per-budget crop capacity from the processor tilings fixes the main performance issue, and the capacity test plus the hit/miss numbers make the change easy to verify. The remaining ask before merge is to add an encoder-only graph-vs-eager test with multi-image batches to CI, since the earlier pooling index bug would not be caught today. Small follow-ups: take the pooling size from the processor, fix the description about the nonzero sync, and register molmo2 in the example. Close to ready.
```
