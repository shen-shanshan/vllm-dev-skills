---
pr: 72023
repo: vllm-project/vllm
head_sha: a3b729b59f746a2bf918aec49d263b5a2686f29b
verdict: needs-work
reviewed_at: 2026-12-08T07:08:25Z
skill: vllm-rocm-pr-review
---

# PR #72023: [ROCm][Perf][DSv4.1] Faster DSv4.1 mono decode: fp8_e4m3 KV, merged K2+K1, K2 seam, DSpark draft fusions, step glue and fused LM head

> **Author**: @Fangzhou-Ai | **State**: OPEN | **Date**: 2026-12-05
> **Branch**: `Fangzhou-Ai:dsv41f-mono-final` → `main` | **Labels**: rocm, speculative-decoding, ci/build, deepseek, mrv2, verified, dflash
> **Changes**: +4569 -382 lines across 35 files | **ROCm 相关性**: 完全相关（gfx950 `--monokernel` 专属路径，代码全部位于 `vllm/models/deepseek_v41/amd/`）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

本 PR 是 DeepSeek-V4.1 mono decode（`--monokernel`，gfx950/MI355X）的一轮综合性能优化，按三条线展开：
- **层内 kernel**：
  - 让 #67560 的 per-tensor `fp8_e4m3` KV 也能走合并的 K2(L)+K1(L+1) 单次 launch。
  - 把 `tuned` K1/K2 build 扩到 TP4/TP8。
  - MoE down stage 改为按 queue unit 执行。
  - K2 seam 做了提前加载和 LDS 布局调整，结果与改动前 bit-exact。
- **DSpark draft 与 index 层的胶水融合**：
  - greedy draft 的 Markov head 按 vocab 分片，在一次 launch 中完成。
  - context KV 的 3 个 GEMM 合成 1 个，并有 norm + RoPE + insert 融合 kernel。
  - embedding 改为 peer-memory 收集。
  - index 层的 query 链放到侧流并行。
- **step 胶水与 fused LM head**：
  - 新增模型自带的 `DeepseekV41RocmModelState`。
  - 所有 SWA group 的 decode 元数据一次 launch 写完。
  - fused LM head 把本地 shard GEMM、采样和 verify 串成几个 kernel，替代 vLLM 的 logits all-gather 加 sampler。

作者报告：
- 相对旧 base 每步 decode 快 5–8%（TP4/TP2）。
- AgentX 一小时回放的交互性比 CI 基线高 16–18%。这组数字在较早的版本上测得，KV 格式也不同，见 §7。

## 2. 背景与动机 (Background & Motivation)

DSv4.1 mono decode 把一层 decoder 拆成两个持久化 FlyDSL kernel：K1 是 attention 前半，K2 是 attention 后半加 FFN，TP 归约在 kernel 内完成（#60397/#61082/#62131/#64101）。#67560 为它加了 per-tensor `fp8_e4m3` KV cache，也就是 DSv4.1 CI recipe 计划使用的格式。作者指出 MI355X 上还有三处瓶颈：

1. `fp8_e4m3` 路径被挡在合并 launch 之外（`runner.merges` 和 `build_mono_k2k1` 的 assert）。`tuned` build 也只有 TP2 有。
2. 层内还有可省的时间：
   - 多数宽度下 K2 和下一层 K1 分开 launch。
   - MoE down 要等逐 slot 的 flag。
   - K2 开头要先等 epoch/peer 往返，才能开始加载。
3. 层外小 kernel 开销大。TP8 c1 时：
   - DSpark draft step 由 50 个 kernel 组成，共 502 µs。
   - index 层的 compressor/projection 每步 188 µs。
   - 每步共 273 个 kernel，其中 57 个是 target graph 前后的 eager launch。

PR 先后经历了 okorzh-amd 的十点 review 和 ZhengGong-amd 的拆分建议，期间做了多次收缩：
- 两个 runner hook（step inputs、draft 计数）移出本 PR，step-input hook 另开 #72586。
- 8 个 `VLLM_DSV41_MONO_*` 环境变量全部删除。
- `main_x` 量化缓存（stash）和运行时替换函数的 `skip_builders_launch` 在 head 提交 a3b729b5 中移除。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `amd/mono/layer.py` (+107/-31)、`runner.py` (+66/-15) | `TUNED_RATIOS` 扩到 TP4/TP8 及 draft 路由；`_back_key` 新增 `fuse`（只有窗口的层不再需要 combine）；K2 "ahead" 提前加载 + `_Once` 延迟读 epoch；`ug_groups_at` 按 TP/宽度选 FP4 组数；scratch 新增 `qx8b` 区域，并作为 `index_qx` 视图交给 indexer；取消对 plain fp8 合并的屏蔽 |
| `amd/mono/attention/back.py` (+284/-78)、`front.py` (+11)、`plan.py` (+6) | K2 的 split 提前加载（`split_head`/`split_rows`），fused window split；K1 写出 MXFP8 qr 的 E8M0 scale（QX8B） |
| `amd/mono/stages/moe.py` (+424/-19)、`moe_plan.py` (+10)、`moe_shape.py` (+5)、`seam.py` (+44/-18)、`common/sync.py` (+27/-4) | `run_down_y`：down stage 按 queue unit 执行，MID/DY 用带 tag 的 pair 传递；新增计数器 `dnq`；`Mailbox.poll(between=...)` 在第一次轮询后穿插加载；`rl`/`fl` 行距 129 floats，避免 bank conflict |
| `amd/mono_decode.py` (+23/-26) | `MERGE_WIDTHS` 覆盖 1–8 个请求（target 6..48 行，draft 5..40 行）；`_select` 改为委托 `index_select.select` |
| `amd/index_select.py`（新增 107） | index 层的 key 链和 query 链在 FULL graph capture 时分到侧流；wq_b 直接接收 K1 的 MXFP8 qr |
| `amd/dspark.py` (+111/-19)、`mono/draft_ctx.py`（新 260）、`draft_embed.py`（新 208）、`draft_head.py`（新 438）、`ops/fused_markov.py` (+10/-3) | 由 `fused_glue` 控制：draft embedding 用 peer gather；context KV 用 stacked GEMM + `finish_plain`（仅 plain fp8_e4m3 且单位 scale）；尾部 mHC post + collapse + norm 融合；greedy draft 用分片 Markov head（跨 rank 用 tagged mailbox 求 argmax） |
| `amd/model_state.py`（新 174）、`model.py` (+42/-9)、`vl_model.py` (+2/-2)、`rocm.py` (+2) | `DeepseekV41RocmModelState`：`_build_attn_metadata` 预先下发 SWA 元数据；`_upload_replay_start` 在无 replay 时跳过 H2D 拷贝；`custom_sampler`/`compute_sample_logits` 接入 fused LM head；model 侧融合 Engram mask、延迟 aux mean、vocab-shard embedding |
| `amd/mono/swa_group_meta.py`（新 290）、`ops/swa_decode_meta.py` (+19/-18) | 多个 SWA group 的 causal decode 元数据合成一个 Triton launch；builder 设置 `decode_meta_prelaunched` 后跳过自己的 launch |
| `amd/mono/lm_head/{head,kernels,sampler}.py`（新 329/586/56） | `MonoLmHead`：本地 shard GEMM，`local_pick`（greedy / Gumbel / top-p 竞争抽样 + min_tokens stop id），一次 all-gather 每行的 word，`verify`（含 synthetic acceptance）；`MonoSampler`/`MonoRejectionSampler` 包装 vLLM sampler；启动时 `warm_up` |
| `amd/mono/glue.py`（新 226） | `step_glue_on()`，以及 `engram_masks` / `mean_hc` / `embed_ids` / `fused_embedding` 四个 Triton kernel |
| `tests/models/test_dsv41_mono_{decode,layers,numerics}.py` (+633/-129)、`test_deepseek_v41_pcp.py`、`test_dspark_mla.py` | 新路径用例；layers 测试的容差按 KV 格式分开设置，并把 flip 豁免改为回放 routing 验证；两个已有测试的 stub 适配新参数 |
| `.buildkite/test_areas/monokernels.yaml` (+6/-3) | TP8 step 加入 `[fp8_e4m3-8-8]`、`[fp8_e4m3-8-28]`，并更新 test id |

### 3.2 架构 / 流程图

**一个 decode step 中新增的融合点（gfx950 + `--monokernel`）：**

```mermaid
flowchart TD
    A[GPUModelRunner.execute_model] --> B[ModelState.prepare_attn]
    B --> C{step_glue_on 且纯 decode 且 行数 ≤ 32}
    C -- 是 --> D[swa_group_meta.prelaunch_swa<br/>一次写所有 SWA group 的元数据]
    D --> E[builder.decode_meta_prelaunched = True]
    C -- 否 --> F[各 builder 自己 launch]
    E --> G[super()._build_attn_metadata<br/>builder 跳过 causal launch]
    F --> G
    G --> H[model.forward]
    H --> H1[glue.fused_embedding / engram_masks]
    H1 --> H2[mono 层: K1 → index_select 侧流 → K2<br/>合并 K2(L)+K1(L+1)]
    H2 --> H3[glue.mean_hc 延迟 aux mean]
    H3 --> I[sample: compute_sample_logits]
    I --> J{MonoLmHead.eligible?}
    J -- 是 --> K[本地 shard GEMM → local_pick<br/>→ all_gather words → verify]
    K --> L[返回 N×0 空 logits<br/>MonoSampler.take 取 Served]
    J -- 否 --> M[model.compute_logits → vLLM sampler]
    L --> N[DSpark propose]
    M --> N
    N --> O{greedy draft?}
    O -- 是 --> P[draft_head 分片 Markov<br/>tagged mailbox 跨 rank argmax]
    O -- 否 --> Q[fused_markov + sampled_rows]
```

**fused LM head 的服务判定：**

```mermaid
flowchart LR
    S[custom_sampler] --> T{_mono_head_unsupported}
    T -- TP<2 / PP/DP/PCP/DCP / batch-sharded / watermark / trace replay / fp64 gumbel / NaN 计数 / adaptive / fly / scale / soft-cap --> U[vLLM 默认 sampler]
    T -- 通过 --> V[MonoLmHead + warm_up]
    V --> W{每步 ineligible}
    W -- masked ids / 结构化输出 / prefill / >48 行 / custom processor / 请求含 logprobs·seed·penalty·top_k·min_p·bias·thinking budget --> U
    W -- 温度行 且 非 sample_ok --> U
    W -- 通过 --> X[fused 路径]
    Y["sample_ok = synthetic 或 (非 probabilistic draft 且 非 block rejection)"] -.-> W
```

### 3.3 关键实现细节

- **合并 launch 扩到 plain fp8**：`runner.merges` 去掉了 `self.plain_fp8_kv` 的拒绝条件；`build_mono_k2k1` 的 assert 改为要求两层 KV 格式一致。`MERGE_WIDTHS` 由 `_merge_widths` 生成：target 6,7,12,14,18..48，draft 5,6,10,12,15..40，TP4/TP8 都覆盖。
- **K2 提前加载**：在 TP4/TP8 上，K2 先发出 split unit 的首批加载（key table、q、key 行），再读 epoch 和 peer table，epoch mark 移到 back stage 之后。`_Once` 保证 epoch 只读一次。gfx942 保留原来的内联首批加载（作者确认 gfx942 ISA 逐字节一致）。
- **down stage 按 unit 执行**：`moe_plan.down_y(tp, tokens, experts)` 决定是否启用。target 在 TP2 时所有宽度都启用，TP4 ≤24 行启用，TP8 ≤12 行启用。这个判定是 build key 的一部分；新增计数器 `dnq` 每次都会清零。
- **index 层**：K1 额外写出 qr 的 E8M0 scale（`qx8b`），`runner.index_qx` 把 scratch 的两个视图包装成 `QuantizedActivation` 交给 `indexer.wq_b`，省掉一次量化 launch。只有 MXFP4 indexer 会在 graph capture 中走 `execute_in_parallel` 侧流。
- **SWA 元数据预下发**：
  - 条件是纯 decode、无 padding、≤32 行、多于 1 个 group，且各 group 的窗口和 shape 相同。
  - 一个 program 处理一个 group，参数表 `_tables` 按数据指针缓存。
  - builder 的 `decode_meta_prelaunched` 由 model state 在 `try/finally` 中置位和清除，noncausal（DSpark）仍由 builder 自己 launch。
- **fused LM head**：
  - `compute_sample_logits` 在服务成功时返回 `[N, 0]` 的空 logits。
  - `MonoSampler.__call__` 通过 `served.input_batch is input_batch` 取回结果。
  - 请求级限制（seed / logprobs / structured outputs / min_p / top_k / top_p<0.8 / bias / penalty / bad words / thinking budget）在 `add_request` 时缓存成布尔值。
  - 批次级限制在 `ineligible()` 中检查，只使用 host 数组，保证各 TP rank 判定一致，否则 all-gather 会挂。
- **分片 Markov head（greedy draft）**：
  - 每个 CTA 把带 tag 的最佳 word 推给所有 rank，再轮询收齐 `tp*T` 个 word，最多轮询 `1<<22` 次。
  - 超时后用当时邮箱里的值继续，作者称会产生"垃圾 draft"，由 target 拒绝。错误标志 `err_ptr` 已按 review 删除。
- **draft context**：
  - 只有三层都是 per-tensor `fp8_e4m3`、单位 KV scale 时，才走 stacked GEMM + `_finish_plain_kernel`（RMSNorm + RoPE fma + e4m3 写入）。
  - 其他情况回到 main 的 `context_wkv_proj` + `_insert_context_kv`。
  - head a3b729b5 中 `main_x` 由 `precompute_and_store_context_kv` 自己量化一次，`combine_hidden_states` 恢复为 main 的实现。

## 4. 涉及的技术原理 (Technical Principles)

- **持久化 kernel 与 tagged mailbox**：mono kernel 让每个 CTA 常驻，通过"值 + tag（epoch 派生）"的 pair 在 CTA 之间和 GPU 之间交接数据。消费方轮询直到 tag 匹配，不需要额外的 flag 复位。tag 按 epoch 递增，所以 graph replay 之间不会读到上一轮的旧值。前提是：所有 CTA 必须同时驻留，所有 rank 的 epoch 必须同步前进。
- **合并 K2(L)+K1(L+1)**：把一层的后半和下一层的前半放进同一次 launch，省掉 launch 间隙，并让 K1 的 prologue 和 K2 的尾部重叠。前提是两层的 build key 兼容（tuned、KV 格式、路由形状都相同），并且双缓冲的 K1 参数集（`par = layer_id & 1`）互不覆盖。
- **per-tensor fp8_e4m3 KV（#67560）**：q 按 `q_scale_inv` 量化到 e4m3，QK/PV 用 f8f6f4 MFMA，P 也量化到 e4m3（`P_SHIFT`）。它与 `fp8_ds_mla`（584 B record，含 bf16 rope 部分）是两种 cache 布局，数值有预期内的差异。本 PR 宣称 `fp8_ds_mla` 与 main bit-identical，`fp8_e4m3` 跟随 #67560。
- **fused 采样与 verify**：logits 不做 all-gather。每个 rank 在自己的 vocab shard 上求局部最优：greedy 取 argmax，温度采样用 Gumbel-max（复现 vLLM `gumbel_sample` 的 keyed noise），top-p 用 R=8 路竞争抽样加 mass 校正。打包成 word 后 all-gather，再由 verify kernel 做 draft 接受判定（含 synthetic acceptance）。这样省掉每步 `[rows, vocab]` 的 gather 和 vLLM sampler 的多个 launch，代价是采样语义要和 vLLM 保持同步。
- **DSpark draft**：draft 是 3 层非因果 block attention 加 Markov 头。greedy draft 下，每个位置的 argmax 只需要各 rank 局部最优的比较，所以可以 vocab 分片后跨 rank 做 argmax。probabilistic draft 需要完整分布，继续走 `fused_markov`。

## 5. 评论区讨论亮点 (Discussion Highlights)

**okorzh-amd 第一轮 review（十点，2026-12-07，基于 08952cbe）**，作者在 12-07 23:54 逐条回复，并在后续提交中修复：
- **CI 红是本 PR 导致的**：`test_deepseek_v41_pcp.py` 的 `_run_layers` stub 不接受 `defer_aux_mean=`，`test_dspark_mla.py` 的 namespace 缺 `_main_x_q`。MI355 上 9 例失败，H200 MIG 上 8 例失败，`Check every test ran` 连带失败。已在 92179b61 修复。
- **draft context 的死 GEMM**：在 `fp8_ds_mla` 上会多跑 3 个 `fused_wqa_wkv` GEMM 加一次量化，结果却不使用。a5a85583 改为先检查 `plain_layers`。
- **合并宽度没有测试**：新增的 5-draft 宽度（target 6/12、draft 5/10）没有任何合并用例；draft 宽度到 45 行与描述（40）不一致；`[fp8_e4m3-8-28]` 不在任何 CI step 里。d22f0742 全部修复，draft 合并宽度收到 8 个请求。
- **fused LM head 首次请求编译**：只预热了 greedy 变体，温度、top-p、min_tokens 请求会在 step 中途编译。5279a50c/a3dd8eba 在 head 构建时用 `warmup` 编译全部变体，min_tokens stop id 宽度到 16，冷缓存约 11 s/worker。
- **容差放宽波及 `auto`**：layer-0 误差上限从 0.03 放到 0.0375、tie band 从 1e-2 放到 2e-2，也作用到了已有的 `[auto-*]`。bd52c50e 把 `auto` 恢复为 0.03 和 1e-2，只有 `fp8_e4m3` 用宽松值。
- **sharded Markov 的错误标志无人读取**：49ca82d4 直接删除，理由是"读它要 host sync"。
- **runner hook 用 `getattr` 查找**：方法没有声明在 `ModelState` 契约上；计数 kernel 的收益也没有单独测过。e3bbc41a 移除两个 hook，`vllm/v1/` 恢复为 main，step-input hook 转到 #72586，以声明方法的形式提出。
- **8 个未注册的 `VLLM_DSV41_MONO_*` 环境变量**：其中 `DOWN_Y` 不在 build key 里，会导致 kernel 缓存键与 scratch 布局不一致。ceb9a6f3 全部删除。
- **长注释**：567543a8 统一精简（AST 不变）。

**ZhengGong-amd（12-08）**：
- 建议把 PR 拆成三份：bit-exact 的层内 kernel 先合，draft 融合和 fused LM head 各自跟进。作者拒绝，理由是每份都要重做数小时的精度评测，而且各部分是一起验证的。
- `skip_builders_launch` 在运行时替换函数：a3b729b5 改为 builder 上的 `decode_meta_prelaunched` 标志。
- `_main_x_q` 只按 shape 匹配就复用：作者解释 speculator 会拷贝 buffer，所以 `is` 判断用不上，于是删除了 stash，收益在噪声范围内。

**其他**：
- 作者在 12-07 贴出完整精度报告：GPQA-D / AIME25 / RULER NIAH 与 #60397 的数字在噪声内一致。
- 这些精度运行用的是 image twin，不是 head 本身：
  - `amd_kernels` routes 关闭。
  - 包装层文件保留的是 image 的版本。
  - 使用的是 070d0b6a 时的代码（当时还带 runner hook）。
- mergify 在 12-08 05:41 再次提示 pre-commit 失败，见 §7。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 默认配置（amd_kernels routes 开启）未验证 | High | 所有精度、性能和层测试都在 routes 关闭下进行，见 §7 第 1 条 |
| 性能数字来源链过长 | Medium | 当前 head 没有与 main 在相同 KV 格式下的直接 A/B，见 §7 第 2 条 |
| fused LM head 用排除式名单复制 vLLM 采样语义 | Medium | 新的采样特性可能被静默忽略，见 §7 第 3 条 |
| CI 覆盖缺口 | Medium | fused head 的温度/top-p/verify 与多 group SWA 元数据 kernel 没有 in-tree 用例，见 §7 第 4 条 |
| 持久化 kernel 跨 CTA/跨 GPU 同步 | Medium | 新的 down-by-unit tagged pair、K2 提前加载、分片 Markov mailbox 都依赖驻留和 epoch 同步；作者给出 10 万次 replay 压测（out-of-tree） |
| gfx942 回退 | Low | 作者用 CPU 编译证明 gfx942 ISA 逐字节一致；MI300 CI step 会因 `vllm/models/deepseek_v41/amd/` 变更被触发，可作为硬件兜底 |
| PR 体量（+4.6k，三条独立功能线） | Medium | 不利于 review 与回滚，见 §7 第 5 条 |
| `fp8_ds_mla` 数值 | Low | 作者给出 TP2/TP4/TP8 golden hash 全部一致 |

---

## 7. Review 意见 (Findings)

| 意见类型 | 🔴 | ⚠️ | 📝 |
|---|---|---|---|
| 测试 | 0 | 2 | 0 |
| 性能 | 0 | 1 | 0 |
| 设计 | 0 | 1 | 1 |
| 可维护性 | 0 | 0 | 1 |
| 注释/文档 | 0 | 0 | 1 |
| CI | 0 | 0 | 1 |
| **合计** | **0** | **4** | **4** |

**⚠️【测试】全部验证都在 amd_kernels routes 关闭下进行，而 routes 在 gfx950 上默认开启** `[已验证]`
- **问题**:
  - PR 描述的 AgentX 回放、Result 2 的 step probe、GSM8K、GPQA/AIME/NIAH 精度运行和 Result 5 的测试，都明确使用 `--kernel-config '{"amd_kernels":{"enabled":false}}'`，或注明"`amd_kernels` routes off as in the CI recipes"。精度报告还写明 "#69415's own `akr_*` hunks are not ported"。
  - routes 自 #69415 起是 ROCm gfx950 的默认配置。
  - 本 PR 修改的几处恰好与 routes 交汇：
    - `dspark.py` 中 draft 的 `compute_logits` 改用 `head_norm` 后交给 `akr_draft.lm_head_logits`。
    - `model.py` 的延迟 aux mean 需要兼容 akr mHC seam 已经求过的均值（只有一个 CPU 单测）。
    - mono 的 index select 被重构为 `index_select.select`，而它仍然直接调用 `indexer.indexer_op`。
- **影响**:
  - #72621 刚证明 routes 开启加 `--monokernel` 时，mono select 会读到被 route 遗留的 `skip_decode`，导致长上下文质量下降，而且不报错、不出 NaN。
  - 本 PR 在相同组合下没有任何端到端证据。默认配置的用户正是这个组合。
- **行动**: 建议作者补一次 routes 开启（默认 kernel config）的验证：至少 layers 测试的一个 TP4 用例和一次短的 GSM8K / NIAH 抽查。同时在描述中说明与 #72621 的合并顺序和相互影响（本 PR 改动了 #72621 所修路径的调用方 `_select`）。

**⚠️【性能】当前 head 没有与 main 在同一 KV 格式下的直接 A/B，头条数字来自旧版本或不同的基线** `[已验证]`
- **问题**: 各项数字来源分散：
  - **Result 1**（交互性 +16–18%、ITL −14–16%）：
    - 在较早的 2a69308f7e 上测得。那个版本带两个 runner hook，还改了共享 compressor；作者测得当前版本在 TP8 上比它慢 +0.5..+1.5%。
    - 对比对象是 CI 上的 `fp8_ds_mla` 结果，而 PR 一侧用 `fp8_e4m3`。
    - 每个点只跑一次。
  - **Result 2 的 −5..−8%**：对比 base 3e6fccd，那是 #67560 进入 main 之前的旧 base。
  - **当前 head 的测量**：只有相对上一版本 079d2e72 的 ±1% 链式比较。
  - 因此，在 main 已有 #67560 的前提下，本 PR 本身带来多少收益，没有被直接测量过。
  - 另外，`MonoLmHead.sample_ok`（`mono/lm_head/head.py:125-133`）只在 synthetic acceptance、或"非 probabilistic draft 且非 block rejection"时才服务温度行。所有性能测量都用 `synthetic_acceptance_length=3.51`，所以 fused head 在 benchmark 中服务了温度行；而真实服务配置（probabilistic draft + block rejection，即精度运行所用的配置）下，温度行会回落到 vLLM sampler。
- **影响**:
  - Result 1 的提升混入了 KV 格式切换的收益（#67560，已在 main）和旧版本已移除部分的收益。
  - step glue 加 fused head 那一项（TP8 c1 −0.139 ms）在真实 block rejection、temperature > 0 的流量中拿不到。
  - 读者容易把 +16–18% 理解为本 PR 相对 main 的增益。
- **行动**: 建议作者在当前 head 上补一组 head 对 main 的 A/B（同为 `fp8_e4m3`、同一节点、交替运行），作为头条数字；Result 1 明确标注"含 #67560 的 KV 切换收益、在旧版本上测得"；并说明 fused head 在 block rejection + 温度采样下不生效，最好给一组 block rejection 下的 step 时间。

**⚠️【设计】fused LM head 用排除式名单复制 vLLM 的采样语义，新增采样特性会被静默绕过** `[已验证]`
- **问题**:
  - `mono/lm_head/head.py:55-87` 的 `unsupported_reason` 和 `ineligible()` 逐项列出"不支持"的特性：seed、logprobs、structured outputs、min_p、top_k、top_p<0.8、bias、penalty、bad words、thinking budget、custom processor。
  - 列表之外的请求一律走 fused 路径，用自己的 Triton kernel 重做 Gumbel/top-p/min_tokens/verify。
  - `model_state.py:162-174` 服务成功后向 runner 返回 `[N, 0]` 的空 logits，`MonoSampler` 通过 `served.input_batch is input_batch` 的对象同一性取回结果。
- **影响**:
  - vLLM `Sampler` 或 `SamplingParams` 以后新增的任何逐请求特性（例如一种新的 logits 状态），都不会进入这个排除名单，fused head 会静默忽略它，输出与 vLLM 不一致，而且只在 gfx950 + `--monokernel` 上出现。
  - 若 runner 以后在 `prepare_attn` 和 `sample` 之间换了 `InputBatch` 对象，`take()` 会落空，vLLM sampler 收到 0 宽的 logits，会直接崩溃或采到错误 token。这一点当前不触发，属于潜在风险。
- **行动**: 建议作者把请求判定改为基于 `SamplingParams` 字段的白名单（只放行已知字段为默认值的请求），并加一个守护测试：枚举 `Sampler.logits_processors` 的类型和 `SamplingParams` 的字段，有新字段就让测试失败；同时在 `MonoSampler.__call__` 中，若 `logits.shape[-1] == 0` 而 `take()` 返回 None，就明确报错，不要交给 vLLM sampler。

**⚠️【测试】新的采样/verify kernel 与多 group SWA 元数据 kernel 在 CI 中没有元素级用例** `[已验证]`
- **问题**:
  - 作者在描述的 "Not covered by CI" 中自行列出了以下缺口：
    - fused LM head 的温度、top-p、min_tokens、synthetic acceptance 模式。
    - probabilistic draft 的免 gather 行（`sampled_rows`）。
    - `swa_group_meta._decode_swa_meta_groups_kernel` 的元素级测试。
    - draft context 的 stacked-KV GEMM：测试模型上返回 None。
  - draft head、context、embedding、glue 和 fused head 的单测都在 out-of-tree harness 中。
  - in-tree 的 `test_dsv41_mono_decode.py` 只覆盖 fused head 的"哪些引擎回落"判定。
- **影响**:
  - fused head 在所有符合条件的 decode step 上替代 vLLM sampler，其中 greedy 是 vLLM 的默认 draft 方式。
  - 多 group 元数据 kernel 替代 builder 自己的 launch，任何回归都会表现为静默的采样分布偏差或 SWA 索引错误。
  - layers 测试只在参考侧使用 builder 的元数据，无法定位这类错误。
- **行动**: 建议作者把 out-of-tree 的 fused head 单测（与 vLLM sampler 对比：greedy 完全相等，温度 / top-p 在固定 seed 下复现 `gumbel_sample`，min_tokens 屏蔽 stop id）和多 group 元数据与逐 group `launch` 的逐元素对比搬进 `tests/models/test_dsv41_mono_decode.py`，并纳入 MI355 step。

**📝【设计】PR 混合三条独立功能线（+4.6k 行）** `[已验证]`
- **问题**: 层内 kernel（bit-exact、只涉及 `mono/`）、DSpark draft 融合、step glue 加 fused LM head 三部分之间没有 import 依赖。ZhengGong-amd 建议拆分，作者以"精度评测成本高"为由拒绝。
- **影响**: 一旦 fused head 或 draft 融合出现回归，只能整体回退，连带层内 kernel 收益一起丢掉；review 负担也集中在一个 PR 上。
- **行动**: 建议 review 时与 maintainer 确认是否接受单 PR 合入；若接受，至少在描述中按功能线给出独立的回退方式（例如 `--monokernel` 之外的细粒度开关，或明确的 revert 边界）。

**📝【可维护性】分片 Markov head 超时后静默产出垃圾 draft，没有任何可观测信号** `[推测]`
- **问题**:
  - `mono/draft_head.py:200-205` 最多轮询 `1<<22` 次，超时后用邮箱中残留的 word 继续。错误标志已按 review 删除。
  - tag 由各 rank 本地的 `epoch` 派生，每次 launch 由最后一个 CTA 推进。
  - 依赖条件：所有 CTA 同时驻留，且各 rank 的 launch 次数一致。
- **影响**:
  - 若某个 rank 因 CU 被其他工作占用导致 CTA 不能同时驻留，或某次 launch 只在部分 rank 上执行而使 epoch 失步，此后每一步都会等满超时（秒级），并产出被拒绝的 draft。
  - 外部看到的只是接受率和延迟悄悄恶化，没有日志可以定位。
- **行动**: 建议作者保留一个无需 host sync 的设备侧计数器（例如累计超时次数），在 metrics 或周期日志中输出；并在描述中写明 epoch 跨 rank 一致的前提。

**📝【注释/文档】PR 描述未随 a3b729b5 更新** `[已验证]`
- **问题**: head a3b729b5 已删除 `main_norm` + 量化的融合 kernel 和 `_main_x_q` stash，并把 SWA 预下发改为 builder 标志。但描述多处仍按旧实现书写：
  - Modifications 中 DSpark draft 小节写着 "`main_norm` + MXFP8 quantization of `main_x` in one kernel"、"runs inside `combine_hidden_states` ... keeps the quantization"。
  - 同一小节写着 "runs the fused `main_norm` + quantization on whichever projection it gets"。
  - Step glue 小节写着 "their own `swa_decode_meta.launch` returns for those groups"。
  - Tests / CI 的覆盖清单写着 "context tail and `main_norm` + quantization"。
- **影响**: 读者会按已不存在的代码去 review，也会误读 per-item 收益。
- **行动**: 建议作者按 a3b729b5 更新上述段落，并在 "Review round 2" 后补一行说明 a3b729b5 的改动和测量。

**📝【CI】head 尚未有 Buildkite 结果；pre-commit 失败在 PR 未改动的文件上** `[已验证]`
- **问题**:
  - head a3b729b5 的 `pre-commit` 失败，原因是 `ty` 报 `vllm/config/model.py:960:55 invalid-argument-type`。该文件不在本 PR diff 中，可能随 e75b133f 合入 main 时带入，或是 main 自身的问题。
  - 最近一次 Buildkite（#108928）跑在 e75b133f 上，head 之后没有触发新的 `/ci run`。
  - 上一次 #108696 的红灯已确认是 PR 造成，并已修复。
- **影响**: 无法确认 head 的 MI355/MI300 monokernel step 是否全绿。MI300 step 由 `vllm/models/deepseek_v41/amd/` 触发，是 gfx942 唯一的硬件验证。
- **行动**: 建议作者确认 main 上 `ty` 是否同样失败（若是，rebase 即可），并在 head 上重新触发 `/ci run`，贴出 monokernel 各 step 的结果。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

层内 kernel 部分（合并 launch、tuned TP4/TP8、K2 seam、down-by-unit）有 golden hash、合并与两次 launch 的逐位对比和 10 万次 replay 压测支撑，`fp8_ds_mla` 与 main bit-identical，质量较高；对第一轮十点 review 的落实也很彻底。合并前仍需要：
1. 在默认的 amd_kernels routes 开启配置下补验证（结合 #72621）。
2. 补一组当前 head 对 main 的同 KV 格式 A/B，替代链式和旧版本数字。
3. 收紧 fused LM head 的请求放行方式，并把它的采样/verify 单测和多 group SWA 元数据测试纳入 CI。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/models/deepseek_v41/amd/index_select.py:105-107` — ⚠️ comment

```text
Every validation in the description (AgentX replays, step probes, GSM8K, GPQA/AIME/NIAH, the GPU test runs) used `"amd_kernels": {"enabled": false}`, but the routes are the gfx950 default since #69415. This PR touches the code where routes and mono meet: the mono index select moves here and still calls `indexer.indexer_op` directly, the draft `compute_logits` hands `head_norm` output to `akr_draft.lm_head_logits`, and the deferred aux means must accept an akr seam's means. #72621 just showed that routes on + `--monokernel` silently skips the decode top-k in this exact select path. Could you add one routes-on run (default kernel config: a TP4 layers case plus a short GSM8K/NIAH check) and note how this PR and #72621 should be ordered?
```

**C2** `vllm/models/deepseek_v41/amd/mono/lm_head/head.py:125-133` — ⚠️ comment

```text
`sample_ok` lets the fused head serve temperature rows only with synthetic acceptance or with non-probabilistic drafts and non-block rejection. All step-time and AgentX measurements use `synthetic_acceptance_length=3.51`, so the fused head serves temperature rows there, while a real deployment with probabilistic drafts and block rejection falls back to vLLM's sampler for those rows. Also, Result 1 was measured on 2a69308f7e against CI rows with fp8_ds_mla KV, and Result 2's -5..-8% is against a base that predates #67560. Could you add a direct A/B of this head against current main (both fp8_e4m3, same node, interleaved) as the headline number, and state that the fused-head gain does not apply to temperature rows under block rejection?
```

**C3** `vllm/models/deepseek_v41/amd/mono/lm_head/head.py:55-87` — ⚠️ comment

```text
The fused head decides support by a deny-list (seed, logprobs, structured outputs, min_p, top_k, top_p < 0.8, bias, penalties, bad words, thinking budget, custom processors) and serves everything else with its own Gumbel/top-p/verify kernels. Any per-request sampling feature that vLLM adds later will be silently ignored on gfx950 with --monokernel. Could you switch to an allow-list over `SamplingParams` fields (serve only when every other field is at its default) and add a guard test that fails when the sampler gains a new processor or field? Separately, since `compute_sample_logits` returns `[N, 0]` logits when it serves, `MonoSampler.__call__` should raise if `take()` misses rather than pass empty logits to vLLM's sampler.
```

**C4** `vllm/models/deepseek_v41/amd/mono/swa_group_meta.py:180-221` — ⚠️ comment

```text
This kernel replaces the builders' own causal launch for every multi-group decode step, and the fused head replaces vLLM's sampler on every eligible decode step, but neither has an element-level test in tree (the description lists the group metadata, the head's temperature / top-p / min_tokens / synthetic modes and the gather-free draft rows under "Not covered by CI"; the head and draft unit tests live in the out-of-tree harness). The layers test only uses the builders' metadata on the reference side, so it would not localize a wrong index here. Could you move those unit tests into tests/models/test_dsv41_mono_decode.py (group metadata vs per-group `launch`, element by element; fused head vs vLLM's sampler with fixed seeds) so the MI355 step runs them?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the thorough work. The in-layer kernel path is well supported: fp8_ds_mla goldens stay bit-identical to main, and merged launches match two launches bit for bit. Before merging I think three things are needed: a validation run with the default amd_kernels routes on, given #72621 hit this mono select path; a direct A/B of this head against current main with fp8_e4m3 KV, since the headline numbers come from older trees or a different KV format; and an allow-list plus in-tree tests for the fused LM head and the grouped SWA metadata. Changes requested for now.
```
