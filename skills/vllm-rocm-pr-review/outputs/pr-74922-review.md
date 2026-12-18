---
pr: 74922
repo: vllm-project/vllm
head_sha: 55c7bc8cbe31826d53a1fe55737b84f888e696d2
verdict: lgtm
reviewed_at: 2026-12-18T06:46:32Z
skill: vllm-rocm-pr-review
---

# PR #74922: [ROCm][Perf][DSv4.1] Mono: faster TP8 decode layer on gfx942 (MI300X)

> **Author**: @amd-tianlwan | **State**: OPEN | **Date**: 2026-12-16
> **Branch**: `perf/dsv41-mono-gfx942-tp8` → `main` | **Labels**: rocm, ready, deepseek, verified
> **Changes**: +6272 -285 lines across 20 files | **ROCm 相关性**: 完全相关（只改 `vllm/models/deepseek_v41/amd/` 和对应测试；新路径只在 gfx942 + TP8 + MI300X 上启用）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
> Review 基于 head `a5215fce34`（CI bot 把 main 合入作者提交 `c681fa6fa9` 后的 merge commit）。作者改动按 `c4cfd879a3..c681fa6fa9` 读取；merge 端（`d3f741338c..a5215fce34`）对这 20 个文件的 diff 与作者提交完全一致。静态审查，未运行 PR 代码。
> **复审（2026-12-18）**：新 head `55c7bc8cbe`（CI bot 合入 main）。作者在上轮 head 之上追加两个提交 `4bfedf1ba9`（fold bases 独立成 tensor）与 `aa3ec23371`（README 记录 8 卡 TP8 本地检查），没有 force-push。上轮两条已验证的 ⚠️ 均已处理，结论改为 ✅ LGTM，见 §5 复审表与 §8。

---

## 1. 总结 (Summary)

DeepSeek-V4.1-Flash 在 `--monokernel` 下的 decode 层由两个持久化 launch（K1、K2）组成。gfx942 上 K2 目前固定 256 个 CTA，而 MI300X 有 304 个 CU；main 上的 tuned 路径（`MonoBuild.tuned_front` / `tuned_seam`）也只在 gfx950 打开。本 PR 为 gfx942 + TP8 + 全部 GPU 为 MI300X 的部署新增一个 "fast build"：K2 用 304 个 CTA（每个 CU 一个），多出来的 48 个 CTA 负责 attention all-reduce 的 reduce-scatter owner 求和，并承担部分 MoE 任务；K1 和 K2 在这个 grid 上打开 tuned 路径，另外新增大量按新 grid 排布的 stage（split norm、split qkv、fast back、fast route、fast down）；MoE 的 w13 改为 "fold 编码" 副本，并让 large-step MoE 的第一阶段能读这个副本。作者称输出与 main 逐位一致（240 万个 digest 0 差异），6 行 step 从 6.01 ms 降到 4.76 ms，AgentX c1 P90 交互性 +23%。

## 2. 背景与动机 (Background & Motivation)

- DSv4.1-Flash + DSpark（5 个 draft token）在 8×MI300X TP8 上低并发时受延迟限制：一个请求的 step（6 行）约 6 ms，主要花在 40 个整层的 K1/K2 上。
- main 上 gfx942 的 mono kernel 走 generic schedule，256 CTA 留出 48 个 CU 空闲；#71505 等 tuned 路径只在 gfx950 启用。
- 本 PR 只针对 MI300X TP8。reviewer @ChuanLi1101 指出 MI325X 同为 gfx942、304 CU 但没有数据，作者随后在 `c681fa6fa9` 把选择条件收窄为 "TP 组内所有 GPU 的设备名都是 `AMD_Instinct_MI300X`"。
- 与两个 open PR 冲突：#73472（原地加速 256-CTA gfx942 kernel，TP4/TP8）需要 rebase；#69290（让 vLLM 自己的 MoE 读 mono 权重副本，从而只保留一份 routed experts）不能读到 fold 编码副本，两者需要互斥，作者计划用 `weights942.is_folded` 区分。
- 已知问题（作者列出）：SIGTERM 关停 hang（#75114，main 也有，本 PR 让窗口更容易命中）；NaN 位模式与 main 不同（数值不变）；全零权重块的 fold 边界情况（发布的 checkpoint 中没有）；peer buffer 33.75 MiB（main 30）、scratch 127.2 MiB（main 63.3）；server 启动 260 s（main 240）；draft FFN launch 每次多 2–5 µs，原因未查明；TP8 用例只在本地 8 卡上跑过。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 文件 | 改动 |
|------|------|------|
| 选择条件 | `mono/common/plan.py` (+42) | `FAST_CTAS = 304`、`FAST_DEVICE = "AMD_Instinct_MI300X"`、`one_cta_a_cu(tp)`（`functools.cache`） |
| | `mono/common/arch.py` (+9) | `k2_ctas(tp)`：`FAST_CTAS if GFX942 and one_cta_a_cu(tp) else BLOCKS` |
| 构建键 / 布局 | `mono/layer.py` (+460/−46) | `MonoBuild.ctas`（默认 0，`__post_init__` 填成 `k2_ctas` 或 FFN launch 的 BLOCKS）、`fast` / `back_fast` 属性、`tuned_front` 在 gfx942 fast 时为真；scratch 新增 `nsq`/`rlogit`/`qx8p`/`qx8sp` 区域；peer buffer 加两份奇偶 RS/AG 区域（`rsag_bytes`/`rsag_shift`）；K1 split norm、K2 sq seam、RS owner；`DUAL = not GFX942`；K2 `grid=(key.ctas,)` |
| attention | `mono/attention/back.py` (+978/−18) | `BackBuild.fast` → `run_back_fast`（split/combine/wo_a/wo_b 按新 grid 排布，`yb` bf16 中间结果）；`epoch_end` 支持 `ctas`；kernarg 预取与 split 预加载 |
| | `mono/attention/front.py` (+421/−22) | K1 一个 token tile 时 norm 拆给 3 个 CTA，qkv 拆为 q 半和 kv 半；`split_flag` 把第 3 块的 XRDY 放进 QRDY 行的空闲 pair |
| | `mono/attention/gemv.py` (+89/−24)、`plan.py` (+30/−8) | `vscale`/`prefetch` 选项（默认关）；`back_scratch(fast=...)`、`flag_copy` 支持 `copies` |
| seam | `mono/stages/seam.py` (+564/−15) | `stage_rs_owner`（RS owner 求和后 AG 推给所有 rank）、`stage_reduce_slice_sq`、`stage_norm_part`、`stage_gate_k1` 等 |
| MoE | `mono/stages/moe.py` (+1467/−32) | `core_task` / `launch_task`（BLOCKS 之后的 CTA 不跑按 BLOCKS 排布的 stage）、`stage_route_fast`、`gemv_fp4_pair_fast`（读 fold 副本）、`fp4_mfma_fast`、router sq 任务 |
| | `mono/stages/moe_shape.py` (+12/−2) | `MoeBuild.ctas`、`RouteShape.fast` |
| 权重 | `mono/weights942.py` (+120/−5) | `fold_copy` / `fold_bases` / `fp4_fold_encode`、`folded()` / `fold_tail()` / `is_folded()`；`moe_copies(..., fold=)` |
| | `mono/common/gfx942.py` (+67) | `FOLD_T0/T1`、`fp4x8_lut`（v_perm 查表把 fold 编码转成 FNUZ）、`fold_tables`、`byte_exp2` |
| 加载 / runner | `mono_decode.py` (+15/−12) | 整层（非 `ffn_only`）在 `one_cta_a_cu` 为真时生成 fold 副本 |
| | `mono/runner.py` (+42/−12) | TP 组 agreement（不一致则 `MonoUnsupported`）；`tl2` 按 ctas 分配；scratch 键加入 ctas；FFN launch 固定 `ctas=BLOCKS`；`check_942` 接受 fold 尾部 |
| large-step | `largestep/moe.py` (+6/−1)、`moe_ug.py` (+27/−6) | 用 `is_folded` 判断副本类型，`build_moe_ug(tp, fold=True)` 用 `FOLD_T0/T1` 表、指数偏移 121 |
| 文档 | `mono/README.md` (+12) | fast build 说明 |
| 测试 | `tests/kernels/models/amd/test_dsv41_mono_gfx942.py` (+1405/−43)、`test_dsv41_largestep_moe.py` (+51/−4)、`tests/models/test_dsv41_mono_numerics.py` (+455/−35) | 单卡逐位比较测试、选择条件测试、8 卡 bit-exact digest 测试 |

### 3.2 架构 / 流程图

选择条件与权重副本的决策链：

```mermaid
flowchart TD
    A["加载权重: _capture_plain_experts"] --> B{"ffn_only 层?"}
    B -- 是 --> P["moe_copies(plain): 原有 tile-major 副本"]
    B -- 否 --> C{"one_cta_a_cu(tp)?"}
    C -- "否 (gfx950 / TP4 / MI325X / 混合 / BATCH_INVARIANT / 取名失败)" --> P
    C -- 是 --> F["moe_copies(fold=True): fold 编码 w13 + 尾部 bases"]
    D["DSV41MonoLayer.__init__"] --> E{"GFX942 且 TP8?"}
    E -- 是 --> G{"tp_agree(fast) 或 tp_agree(not fast)?"}
    G -- 否 --> X["raise MonoUnsupported（启动失败）"]
    G -- 是 --> H["k2_ctas = 304 或 256"]
    E -- 否 --> H
    H --> I["MonoBuild.ctas → JIT 键 / scratch 键 / peer buffer 大小"]
    F --> L["LargeStepMoE: is_folded → build_moe_ug(fold=True)"]
```

`one_cta_a_cu(8)` 的判断：`get_cdna_version() == 3` → 有 GPU → 当前设备 `num_compute_units == 304` → 进程被分配的所有 GPU（`get_assigned_physical_gpu_ids()`，否则 `device_count()`）的 `get_device_name` 集合恰好是 `{"AMD_Instinct_MI300X"}`。

K2 fast build 的 CTA 分工与 attention all-reduce：

```mermaid
sequenceDiagram
    participant C0 as CTA 0..255（每个 rank）
    participant CO as CTA 256..303（owner）
    participant Peer as owner rank 的 RS 区
    participant AG as 各 rank 的 AG 区
    C0->>C0: run_back（split / combine / wo_a / wo_b）
    C0->>Peer: wo_b 任务 w 的 bf16 partial 只推给 owner = w % tp（RS）
    CO->>Peer: poll tp 个 rank 的 partial（带 tag 的 pair）
    CO->>CO: 按 rank 顺序 fp32 求和 → bf16（与 main 相同顺序）
    CO->>AG: 求和结果推给每个 rank 的 AG 区
    C0->>AG: FFN seam 的 slice 任务 poll AG（唯一来源）
    CO->>CO: route / gate（sq 路径）、MoE ug / down 的额外任务
    C0->>C0: epoch_end：CTA 0 检查 304 个 CTA 的 mark
```

### 3.3 关键实现细节

- **构建键**：`MonoBuild.ctas` 进入 `key_tuple`，因此进入 JIT 缓存键；kernel symbol 名不含 ctas（与 main 上 tuned/generic 共用 symbol 的做法一致）。gfx950 上 `k2_ctas` 恒为 BLOCKS，`tuned_front` 的新分支在非 gfx942 时退化为原表达式；`back_scratch` 的 `ardy`/`crdy` 公式在 `fast=False` 时与原公式等价（逐项展开核对过）。
- **BLOCKS 之后的 CTA**：原 `first_task(bid, base)` 以 256 取模，CTA 256+k 会与 CTA k 拿到同一任务。PR 在 FFN seam（`_seam_task`）、MoE（`core_task`）、attention back（`bid < BLOCKS` 才 `run_back`）处屏蔽；key table 的 `stage_kt` 循环起点算出来对 bid ≥ 256 为空。ug/down 改用 `launch_task(bid, base, ctas)`，down 的第二任务用 `ctas + rank`。`run_down_y` 分支仍用 `BLOCKS + rank`，但 `down_y` 在 gfx942 上恒为 False，不会走到。
- **epoch**：`EPOCH_COUNTERS` 原本为 256 个 mark 预留的空间按 64 对齐，加了 `assert EPOCH_MARKS + FAST_CTAS <= EPOCH_COUNTERS`；`epoch_end` 用线程 u 检查 CTA u 的 mark，`assert ctas <= THREADS(512)`。
- **RS/AG 区域**：每个奇偶各一份（`rsag_shift` 按 `ep & 1` 偏移），使用带 tag 的 pair，tag 由 epoch 派生，与 main 原有的 tagged-half 复用方式一致。`assert key.ctas - BLOCKS >= RS_TASKS // tp`（48 ≥ 40）。
- **fold 编码**：每个 w13 行分两个 K 半，各取一个 base（含非零值的块的最小 code）；块 code − base ≤ 11 时折进 FP4→FNUZ 的 v_perm 查表，整行只乘一次 2^(base−121)；超出范围或 base > 248 的行半记为 `FOLD_NONE`，由 "exact path" 处理；全零块的 code 被替换为 base。fold 副本**替代**plain 副本（`moe_copies` 只返回一组），不会双份占用 HBM。
- **w13_s 布局**：`fold_copy` 返回的 scale 字节是 "全部行的 codes（与 plain 相同的 `codes_tile_rounds` 顺序）+ 全部 tile 的 bases"，再 `.view(E, rows, K/32 + 2)`。kernel 按扁平偏移读取，因此 codes 区与 plain 副本偏移相同，large-step 的 `moe_ug` 只需切换查表和指数偏移。
- **加载与 agreement**：每个 rank 在加载时按本地 `one_cta_a_cu` 决定是否 fold；runner 构造时用两次 gloo all-reduce 检查所有 rank 一致，不一致直接 `MonoUnsupported`（`_mono_runner` 不捕获，即启动失败）。
- **K1 split**：仅在 `split_fits`（一个 token tile、CTA 数够）时启用；第 3 块 XRDY 放进 QRDY copy 行的空闲 pair，有 `assert 2 * s <= flag_stride(s)` 保护。
- **DUAL**：per-IOD 双副本 mailbox 改为只在非 gfx942 启用。main 上 gfx942 的 `tuned_seam` 恒为 False，所以 gfx942 原有路径不受影响。

## 4. 涉及的技术原理 (Technical Principles)

- **持久化 kernel 与常驻假设**：mono kernel 的 CTA 之间通过 global memory 上的 flag/mailbox 自旋等待，前提是一个 launch 的所有 CTA 同时驻留（README："Grid = 256 CTAs (one a CU, all resident)"；`mono_decode.py` 在 CU 数少于 BLOCKS 时拒绝启用，注释写明 "a partitioned GPU deadlocks"）。fast build 把 K2 的 CTA 数提到与 CU 数相等。
- **all-reduce 分解**：all-to-all push 中每条链路要承载全部 partial；reduce-scatter + all-gather 让每条链路只承载 1/tp 的数据，代价是多一跳。只要 owner 端的求和顺序（rank 顺序、fp32、最后一次 bf16 舍入）与 main 的 `reduce_slice_quad` 相同，结果就逐位一致。
- **MXFP4（e2m1 + E8M0）在 gfx942 上的计算**：gfx942 没有原生 FP4 MFMA，需要把 e2m1 转成 FNUZ e4m3 再做 FP8 MFMA，并用 E8M0 code 构造 2 的幂缩放。fold 编码把 "块 code − 行 base" 直接加到查表结果的指数上，转换和缩放合成一次 v_perm，每行只做一次浮点缩放。
- **bit-exact 论证**：PR 的正确性主要依赖 "与 main 的 256-CTA kernel 逐位一致"：单卡测试覆盖每个新函数（含全部 bf16/f32/FNUZ 位模式），8 卡测试在 29 种 step 形状 × 300 组随机输入上比较全部输出和 scratch 的 digest。eval 表格只作交叉验证。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@ChuanLi1101**（review）：① #73472 改同一批文件，后合入的一方 rebase；② #69290 让 vLLM MoE 读 mono 权重副本，与 fold 编码不能同时开启；③ MI325X 也是 gfx942、304 CU，会被选中但没有数据，要么关掉要么写明只支持 MI300X；④ 精度证据应是 240 万 bit-exact digest，eval 表格不决定结论。
- **@amd-tianlwan** 回复：同意 #73472 由后合入方 rebase，并重跑 bit-exact；同意与 #69290 互斥，当前 mono 权重副本的读者只有 mono runner 和 large-step MoE，二者都能识别 fold 副本（我在 main 上 grep `mono942` 确认读者只有这两处和测试）；在 `c681fa6fa9` 中把条件收窄为全组 MI300X，MI325X、混合组和无法取名的 GPU 都走 main 的 kernel，并用替换平台返回值的方式测试（没有 MI325X 硬件）。
- **CI**：作者 `/ci run` 触发 Buildkite #111615，71 个检查通过（1 个 skipping 为 Check format）。我从公开日志确认 `(MI300) DeepSeek-V4.1 gfx942 Mono Decode Kernels` 在 MI300X 上运行了新增的单卡测试（`test_fast_*`、`test_moe_up_gate_on_the_folded_copy`、`test_block_on_the_folded_copy_is_bit_exact` 等均 PASSED，汇总 `422 passed, 10 skipped`，与 PR 描述一致）。MI355 的 TP4 和 TP8 numerics 步骤也通过，可作为 gfx950 路径未回归的佐证。

**复审：上轮意见处理情况**（上轮 head `a5215fce34`，我们在 12-18 03:21 发出 C1、C2 两条行内评论）

| 上轮意见 | 本轮状态 | 说明 |
|---|---|---|
| ⚠️ fold 副本 `w13_s` 的 shape 与布局不符 | 已解决 | `4bfedf1ba9`：`fold_copy` 返回 codes `[E, rows, K/32]`（与 plain 副本相同，`w13_s[e]` 即专家 e）和 bases `[E, rows/16, 2, 16]` 两个 view，二者是同一 buffer、bases 紧接 codes 之后，kernel 不变（作者称 1,842/1,842 build key 字节相同）。`is_folded` / `FOLD_TAIL` / `fold_tail` 删除，是否 fold 改由 `mono942` 是否有第 5 个 tensor 决定；新增 `check_fold_bases` 校验 shape、dtype、连续性和 `data_ptr == codes 末尾`，`check_942` 和 large-step MoE 都调用。我核对了所有 `mono942` 读者（`mono_decode.py:717`、`largestep/moe.py:77`、`largestep/gate.py` 只判 None）都已用 `*bases` 解包；reload 的 `_keep_copies` 用 `zip(strict=True)` 逐个原地 `copy_`，两个 view 各自写回同一 buffer，CUDA graph 地址不变。新增两个无 GPU 测试覆盖布局与 reload。#69290 若按 4 元组解包，会在 fold 层上直接报错，不会静默读错。 |
| ⚠️ TP8 跨 rank 协议没有 CI 覆盖 | 已处理（文档化） | `aa3ec23371`：CI 没有 8 卡 MI300 池，作者选择上轮建议的第二种方案——mono README 新增 "gfx942 at TP8: the cases that need eight MI300X" 一节，列出 4 卡步骤会跳过的 11 个用例、各自覆盖内容、命令与预期计数，并要求修改该目录前在 8×MI300X 上跑；`monokernels.yaml` 的 MI300 layers 步骤加注释指向它。作者在新 head 上本地重跑：numerics `11 passed, 8 skipped`、layers `12 passed, 12 skipped`、bit-exact `2,404,800 digests, 0 different`、kernel `422 passed`。残余风险：仍依赖人工执行。 |
| ⚠️ 304 CTA 常驻余量（推测） | 降为 📝 | 作者确认 "each rank's K2 keeps a CTA on every one of the 304 CUs for the whole launch"，即确实依赖全部 CU 常驻；这与 main 的持久化 kernel 在 CU 少于 BLOCKS 时拒绝启用是同一类假设，CU mask 下是否挂住仍无法静态确认，且只影响刻意限制 CU 的部署，因此降为备注。 |
| 📝 性能数字 / scratch / 回退日志 | 未处理 | 均为建议，不阻塞 |

**CI**：新 head 的 Buildkite #111812 于 06:04 触发，复审时 11 项通过、58 项运行中（含 MI300 gfx942 Mono Decode Kernels / Layers 与 MI355 Numerics TP8）。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| TP8 fast 路径（跨 rank RS/AG、304 CTA 分工）没有 CI 覆盖 | Low（复审） | 已在 README 文档化 8 卡本地检查；仍依赖人工执行 |
| 304 CTA 占满全部 CU，常驻余量从 48 个 CU 变为 0 | Low | 见 §7 📝【兼容性】（推测） |
| fold 副本 `w13_s` 的 shape 与实际内存布局不符 | 已解决 | `4bfedf1ba9` 拆出 bases 并加 `check_fold_bases` |
| 与 #73472 / #69290 的合入顺序 | Medium | 后合入方要 rebase 并重跑 8 卡 bit-exact；需要有人负责 |
| 性能数字无原始结果 | Low | 见 §7 📝【性能】 |
| scratch 翻倍、启动 +20 s | Low | 见 §7 📝【资源】 |
| 选择条件静默回退 | Low | 见 §7 📝【可维护性】 |
| gfx950 / TP4 / 非 MI300X 回归 | Low | 新字段默认值与新分支都受 `GFX942` + `tp == 8` + `ctas == 304` 门控；改到的共享代码（`back_scratch`、`flag_copy`、`tuned_front`、`gemv` 选项）逐项核对与原逻辑等价；MI355 TP4/TP8 CI 通过 |
| 可维护性：+6k 行 FlyDSL kernel，大量位级技巧 | Medium | 代码注释详尽且有逐位测试，但后续修改者门槛很高；`first_task` 以 BLOCKS 取模的约定在 304 CTA 下容易被新 stage 误用（目前三处屏蔽） |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 测试 | — | ~~1~~ 已处理 | — |
| 兼容性 | — | — | 1（由 ⚠️ 降级） |
| 可维护性 | — | ~~1~~ 已解决 | 1 |
| 性能 | — | — | 1 |
| 资源 | — | — | 1 |

另外核对过、**没有问题**的点（不单列 finding）：

- 选择条件的跨 rank 一致性：multiproc executor 在 worker 启动早期调用 `set_assigned_physical_gpu_ids`，`one_cta_a_cu` 取的是整个 engine 的 GPU 列表，同一 TP 组内各 rank 结论相同；不一致时 runner 先做 agreement，再分配 peer buffer（peer buffer 大小取决于 `k2_ctas`，因此必须先一致）。
- 分区模式：MI300X 的 DPX/QPX/CPX 分区每个设备 CU 数不是 304（CI 的 `mi300_dpx` 池就是这种情况），`num_compute_units != 304` 会回退。
- `VLLM_BATCH_INVARIANT`：在选择条件里检查，权重是否 fold 也由同一个条件决定，前后一致。
- 权重内存：fold 副本替代 plain 副本，不是并存；weight reload（`_keep_copies` 原地 `copy_`）按扁平字节复制，与 fold 副本兼容。
- 未新增环境变量/CLI；`DSV41_MONO_EXACT_INPUTS` / `DSV41_MONO_EXACT_DIR` 只在测试里使用。

---

**✅（已处理）⚠️【测试】TP8 fast 路径的跨 rank 协议没有任何 CI 覆盖，PR 的主要正确性证据只能在本地复现** `[已验证]`

> 复审：`aa3ec23371` 在 mono README 中文档化 8 卡本地检查，并在 `monokernels.yaml` 加注释指向它（见 §5 复审表）。以下为上轮原文。

- **问题**: `tests/models/test_dsv41_mono_numerics.py:1371-1402` 的 `test_mono_fast_build_matches_main_942` 在少于 8 张 GPU 时 `pytest.skip("needs 8 GPUs")`。`.buildkite/test_areas/monokernels.yaml` 中 MI300 的步骤只有 `mi300_1`（Kernels）和 `mi300_4`（Layers），仓库里所有 MI300 池只有 `mi300_1/2/4` 和 `mi300_dpx*`，没有 8 卡池。单卡测试逐位覆盖了每个新函数（我在 CI 日志中确认它们确实运行并通过），但新增的 attention reduce-scatter/all-gather（`seam.stage_rs_owner`、`layer.py:1451-1462`）、CTA 256..303 的分工（`_seam_task`、`core_task`、`route_first`）、304 个 epoch mark 和 RS/AG 奇偶区复用，只有在 TP8 多 rank 下才会执行。
- **影响**: 这些路径一旦回归（例如 #73472 合入后 rebase、或以后有人改了 `first_task`/scratch 布局/epoch），CI 全绿也发现不了；结果可能是 MI300X TP8 上静默错值或 hang，第一个发现的是用户。PR 自己的 bit-exact digest 结论目前只能靠作者本地 8 卡运行。
- **行动**: 建议作者 ① 与 CI 维护者确认能否增加一个 `mi300_8`（或 nightly/optional）步骤，只跑 `test_mono_fast_build_matches_main_942`（可以用默认的 `DSV41_MONO_EXACT_INPUTS=4` 控制时长）；② 如果暂时没有 8 卡池，在 PR 描述或 README 中写明 "改动 mono 的 gfx942 TP8 路径时必须本地跑这个测试"，并在与 #73472 的 rebase 中执行。建议 review 时追问 #73472 与本 PR 合入后由谁重跑 8 卡 digest。

**✅（已解决）⚠️【可维护性】fold 副本的 `w13_s` 的 shape `[E, rows, K/32 + 2]` 与它的内存布局不符，按专家或按行切片会静默读错字节** `[已验证]`

> 复审：`4bfedf1ba9` 把 bases 拆成独立的 view，`w13_s` 恢复 `[E, rows, K/32]`，并新增 `check_fold_bases`（见 §5 复审表）。以下为上轮原文。

- **问题**: `weights942.py:180-191` 的 `fold_copy` 先把**所有**行的 codes 拼在一起，再在末尾追加**所有** tile 的 bases（`torch.cat([codes_tile_rounds(codes).reshape(-1), tiles])`），然后 `.view(e, rows, kc + FOLD_TAIL)`。因此 `w13_s[e]` 对 e ≥ 1 并不是专家 e 的数据（偏移是 `e·rows·(kc+2)`，而真实的 codes 在 `e·rows·kc`），`w13_s[..., :kc]` 也不是各行的 codes。kernel 只用 `data_ptr()` 按扁平偏移读取，所以当前结果正确；但 `runner.py:225-230` 的 `check_942` 和 `is_folded`（`weights942.py:61-70`）都按这个 shape 做校验或判断，看起来像是 "每行 2 个尾部字节" 的布局。
- **影响**: 当前读者只有 mono runner 和 large-step MoE（我在 main 上 grep `mono942` 确认），所以现在不会出错。但 #69290 正是要让 vLLM 的 MoE 读这份副本；以后任何按专家切片的使用者（调试/导出工具、EPLB 式的专家搬移、#69290 的变体）都会拿到错位的 scale 而不报错。作者计划用 `is_folded` 让两者互斥，可它本身也依赖这个 shape。
- **行动**: 建议作者让 tensor 的 shape 反映布局：例如把 bases 作为单独的 tensor 存放（`mono942` 多一个元素，或 `w13_s` 保持 `[E, rows, K/32]`、另设 `w13_fold_bases`），或者至少把 scale 存成 1-D 并用显式标记判断是否 fold；同时在 `fold_copy` 的 docstring 中明确写出 "按专家切片无效"。

**📝【兼容性】fast build 的 K2 需要全部 304 个 CU 同时常驻，main 原有的 48 个 CU 余量消失** `[推测]`（复审：由 ⚠️ 降为 📝，理由见 §5 复审表）

- **问题**: mono kernel 依赖 "一个 launch 的 CTA 全部常驻"（README 第 95 行；`mono_decode.py` 中 CU 少于 BLOCKS 时拒绝启用，注释 "a partitioned GPU deadlocks"）。fast build 中 CTA 0..255 的 FFN seam slice 任务会自旋等待 CTA 256..303 写入的 AG 求和（`layer.py:1451-1462`），route 也放在 `bid >= BLOCKS` 的 CTA 上（`moe.py:4591`），因此 K2 要求 304 个 CTA 同时驻留。选择条件只检查设备属性报告的 CU 数（`num_compute_units == 304`）。
- **影响**: main 的 256 CTA 在有少量 CU 被占用时仍能全部驻留；fast build 下，只要有任何 CU 不可用，K2 就必须等。具体来说，若 CU mask（例如 `HSA_CU_MASK`）让可用 CU 在 256 到 303 之间而设备属性仍报告 304，main 可以运行，本 PR 会永久挂住；若同一 GPU 上有其他进程或其他 stream 的 kernel 在跑，至少会出现明显的延迟抖动。是否 hang 取决于 K2 每个 CU 能否容纳 2 个 CTA（LDS/寄存器占用），我无法静态确认，因此标为推测。作者提到的 SIGTERM 关停 hang（#75114）在更短的 step 下更容易命中，也和这种跨 CTA 自旋有关。
- **行动**: 建议 review 时追问作者：K2 fast build 每个 CU 的最大驻留 CTA 数是多少；若为 1，是否考虑在选择条件里检测 CU mask 类环境变量（`HSA_CU_MASK` / `ROC_GLOBAL_CU_MASK`）并回退到 256 CTA，并在 README 的执行模型一节中写明 "fast build 需要全部 CU 空闲"。

**📝【性能】性能数字无法追溯，且 headline 用的是非 recipe 配置** `[已验证]`

- **问题**: AgentX、`vllm bench forward`、单 launch 时间等数字都来自作者本地运行，PR 没有附原始结果文件或日志，本 review 视为 `[unverified]`。描述开头的 "+23.1% P90 at c1" 来自 `--max-num-seqs 1` 的 server；按 recipe server（`--max-num-seqs 128`）测得的 c1 P90 是 +11.32%，95% 区间 +0.95 … +33.23，作者也解释了原因（P90 落在与 subagent 请求重叠的那一组边缘）。另外只报告了交互性，没有报告 engine 总吞吐。
- **影响**: 读者容易把 +23% 当成生产配置下的收益；c2–c8 的提升看起来稳定（+15.6% … +27.3%），但缺少吞吐数字，无法判断高并发下 TCO 曲线的变化。
- **行动**: 建议作者把 recipe server 的 c1 行和 c2–c8 行放在 headline，补充各行的 engine 总吞吐，并附上原始 benchmark 结果（或 gist）以便复现。

**📝【资源】scratch 翻倍，因为 FFN launch 不再与整层共用 scratch；draft FFN launch 变慢可能也与此有关** `[已验证]`（变慢原因为 `[推测]`）

- **问题**: scratch 按 `(tokens, tuned, front, ug, ctas)` 缓存（`runner.py:428-429`）。main 在 gfx942 上整层用 `(M, False, False, ug_of(M))`、FFN launch 用 `(M, False, False, 2)`，`ug_of(M) == 2` 时两者共用一块；fast build 下整层是 `(M, False, True, ug, 304)`，FFN launch 是 `(M, False, False, 2, 256)`（`runner.py:843`），每个 graph 宽度都多一块 scratch，这与描述中 63.3 → 127.2 MiB 吻合。
- **影响**: 每个 rank 多约 64 MiB，规模上可以接受。作者未查明的 "draft FFN launch 每次多 2–5 µs" 可能与此相关：FFN launch 现在使用一块每个 step 只被它访问 3 次的独立 scratch，flag/counter 所在的 cache line 和 TLB 不再被整层的 launch 预热。
- **行动**: 建议作者验证一下这个假设（例如让 FFN launch 临时借用整层的 fast scratch，或对比两者的 L2/TLB miss），并在 Known issues 中说明 scratch 翻倍的来源。

**📝【可维护性】`one_cta_a_cu` 在 MI300X 上回退时没有任何日志** `[已验证]`

- **问题**: `common/plan.py:35-66` 中 `get_device_name` 的任何异常都被 `except Exception: return False` 吞掉；CU 数、TP、`VLLM_BATCH_INVARIANT`、混合 GPU 等条件不满足时同样静默返回 False。只有选中 fast build 时 runner 才打印 `info_once`（`runner.py:271-292`）。
- **影响**: MI300X 用户若因为 amdsmi 查询失败（容器权限）、`MI300X_HF` 设备名或 `CUDA_VISIBLE_DEVICES` 包含其他 GPU 而没有拿到 fast build，日志里看不出原因，只会觉得性能比 PR 描述低约 20%。
- **行动**: 建议作者在 CDNA3 + TP8 但最终回退时打一条 `logger.info_once`，写明是哪一个条件不满足（异常时附上异常信息）。

## 8. 结论 (Verdict)

**✅ LGTM**（复审，head `55c7bc8cbe`）

上轮两条已验证的 ⚠️ 都已处理：fold 副本的 bases 拆成独立 tensor，`w13_s` 的 shape 与布局一致，并有 `check_fold_bases` 兜底，所有读者和 reload 路径都已同步；TP8 跨 rank 路径无法进 CI，作者按上轮建议在 README 中写明 8 卡本地检查，并在新 head 上重跑了全部 8 卡测试。剩余均为备注（304 CU 常驻余量、性能数字口径、scratch 来源、回退日志）。合入前建议等 Buildkite #111812 跑完，并按作者承诺处理与 #73472 / #69290 的合入顺序。

> 上轮结论（head `a5215fce34`）：⚠️ NEEDS WORK——fold 副本 `w13_s` 的 shape 与布局不符；TP8 跨 rank 协议需要持续执行的 8 卡验证方案。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

> 复审：C1、C2 已于 2026-12-18 发到 PR 上（review 6404204288），作者均已处理并在行内回复；本轮无需新增评论。以下保留上轮原文。

**C1** `tests/models/test_dsv41_mono_numerics.py:1401-1402` — ⚠️ comment（已处理）

```text
This 8-GPU digest test is the main evidence for the fast build, but it can never run in CI: the MI300 pools in .buildkite are mi300_1/2/4 and mi300_dpx only, so it always skips. The single-GPU tests do run (I checked the MI300 kernels step log: 422 passed), but the cross-rank parts only execute at TP8: the reduce-scatter/all-gather in stage_rs_owner, the work of CTAs 256..303 (_seam_task, core_task, the route on bid >= BLOCKS) and the 304 epoch marks. A later change to first_task, the scratch layout or the epoch could break them with CI green. Could you ask for an optional or nightly 8-GPU MI300 step that runs just this test, or at least state in the README that it must be run locally (including on the #73472 rebase)?
```

**C2** `vllm/models/deepseek_v41/amd/mono/weights942.py:180-191` — ⚠️ comment（已解决）

```text
The folded w13_s is laid out as all rows' codes followed by all tiles' bases, but it is returned as .view(E, rows, K/32 + 2). So w13_s[e] for e >= 1 is not expert e (it starts at e*rows*(kc+2), the codes start at e*rows*kc), and w13_s[..., :kc] is not each row's codes. The kernels only use data_ptr(), so the results are correct today, but check_942 and is_folded validate this shape as if each row had a 2-byte tail. #69290 is about to read this copy, and anything that slices per expert would get misplaced scales without an error. Could you keep the bases in a separate tensor (or store the scales 1-D with an explicit folded marker), so that the shape matches the layout?
```

**C3** `vllm/models/deepseek_v41/amd/mono/common/plan.py:63-66` — 📝 nit

```text
When the predicate falls back on CDNA3 at TP8, nothing is logged: a failing get_device_name is swallowed by `except Exception: return False`, and the CU-count, batch-invariant and mixed-GPU checks return False silently too. Only the success path logs, in the runner. An MI300X user who misses the fast build (amdsmi permissions in a container, an MI300X_HF name, extra GPUs in CUDA_VISIBLE_DEVICES) cannot tell why. Consider a logger.info_once naming the failed condition, including the exception text.
```

**C4** `vllm/models/deepseek_v41/amd/mono/runner.py:428-429` — 📝 nit

```text
With ctas in the scratch key, the FFN launch (ctas=BLOCKS, front=False) no longer shares a width's scratch with the whole layer (ctas=304, front=True), which matches the 63 -> 127 MiB in the description. This may also explain the unexplained +2-5 us on the draft FFN launch: its scratch is now touched only three times a step, so its flag and counter lines and TLB entries are no longer warmed by the whole-layer launches. Could you try letting the FFN launch use the whole layer's scratch, or compare L2/TLB misses, and mention where the extra scratch comes from under Known issues?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the quick follow-up. The fold bases are now their own view with check_fold_bases guarding both readers, so w13_s slices by expert correctly and #69290 would fail loudly instead of misreading. The README's eight-MI300X section is a reasonable answer to the missing CI pool. LGTM once the current CI run is green.
```
