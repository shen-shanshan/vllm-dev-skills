---
pr: 109
repo: Inferact/amd-kernels
head_sha: c72d7aed4c1442ed7a20b92a4da72f67990c5c5d
verdict: needs-work
reviewed_at: 2026-12-31T09:20:56Z
skill: amd-kernels-pr-review
---

# PR #109: [MoE] router_sigmoid_bias_top8_e256_h6144: gate GEMM, top-8, expert sort and MXFP8 rows in one launch for a rank that holds all 256 experts (GLM-5.4 TP8 decode)

> **Author**: @chao-xu-spec | **State**: OPEN | **Date**: 2026-12-24
> **Branch**: `glm54-router-e256-h6144-pr` → `main` (base 3b70bbef) | **Changes**: +1206 -28 lines across 14 files
> **PR 类型**: 新增 shape 包（A 类，挂到已有 op `expert_routing`）+ family 路由改动（D 类：`Rows` 按 hidden 拆表、blocker / prepare 新增拒绝条件）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 review 意见。静态 review：未跑 GPU 测试、未 dump ISA（GPU 与其他容器共享）。

## 1. 总结 (Summary)

新增 shape 包 `moe/router_sigmoid_bias_top8_e256_h6144`，在**一次 launch** 内完成 GLM-5.4 TP8 decode（rank 持有全部 256 个 expert）中 FFN norm 与 routed experts 之间的全部工作：bf16 gate GEMM（fp32 累加）→ sigmoid + correction bias → top-8 与归一化权重 → 按 expert 排序（16 / 32 行 block）→ MXFP8 量化（e4m3 + 每 32 列 e8m0，行主序 + 按排序后 32 行 tile 的 scale 布局）→ 可选地把 experts 的 bf16 累加 buffer 清零。服务 1–64 行（4 个 16 行 tier）。GEMM、parity 标记的 workgroup 间 hand-off、top-8 沿用同 family 的 `router_sigmoid_bias_top8_e256_h8192` decode launch；新增的是 256 expert 全排序、sorted scales 与清零。family `expert_routing_common` 改为按 route 查函数名、`Rows` 按 hidden 分表，并在 `prepare_expert_routing` 原地 permute gate 之前就对非法 gate / bias 返回原因。

## 2. 背景与动机 (Background & Motivation)

- vLLM 在 GLM-5.4 TP8 decode 的每个 MoE 层上跑 4 个 launch：fp32 router GEMM（`fp32_router_gemm_dispatch_impl`）、top-k（`rocm_aiter_ops.biased_grouped_topk`，1 行时走 vLLM 自己的 `sigmoid_bias_flat_topk`，本地 vLLM 源码已确认该分派存在）、AITER `moe_sorting`、`fused_dynamic_mxfp8_quant_moe_sort`。PR body 称 TP8、并发 4 的 profile 中这 4 个 launch 每层 23.0 us、每 step 106 次层调用 `[unverified]`（无 profile 产物）。
- 本 kernel 把 4 个 launch 合成 1 个，并把 gate 从 fp32 读改为 bf16 读（checkpoint 中 gate 本就是 bf16，读的字节减半）。
- **调用方尚未接入**：AITER `fused_moe` 没有公开接口接收"已排序 + 已量化"的输入，vLLM 侧 router 也需改造；两者都不在本 PR 内。PR 内与 served path 的对比是在测试进程里 monkeypatch 两个 AITER 函数完成的。
- 相关 PR：#111 叠在本 PR 之上（不排序模式，用于 EP rank）；#67 修改 H 8192 的 no-sort 行范围，与本 PR 的 `ROWS` 字典化在同一处冲突；#98 为 CU 少于 256 的 GPU 增加 `RESIDENT` 拒绝机制，未列入本包。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的文件

| 分组 | 文件 | 说明 |
|---|---|---|
| kernel | `amd_kernels/moe/router_sigmoid_bias_top8_e256_h6144/kernel.py` (+494) | `compile_route(mt, block_m, zero)`：split-K GEMM、parity hand-off、top-8、单 workgroup 排序、MXFP8 量化、sorted scale scatter、清零 |
| host | `.../host.py` (+130) | `Routing` dataclass、`make_routing`、per-(device, tier) workspace、`_route`、`@entry` 包装（mode = (block_m, 是否清零)，sizes = 16/32/48/64） |
| reference | `.../reference.py` (+107) | logits / sigmoid / top-8 / sort / MXFP8 / `scale_index` / gate shuffle 的 torch 契约 |
| 包文档 | `.../README.md` (+35)、`__init__.py` (+5) | 四节 README；包导出 |
| family | `amd_kernels/moe/expert_routing_common/host.py` (+54 -25) | 新增 Routes key；`ROWS` / `ROWS_NO_SORT` 改为按 hidden 的 dict；`_entry` 按包名取函数；`_blocker`、`_gate_blocker`；blocker 新增 `expert_offset`、`block_m` 参数 |
| family 文档 | `expert_routing_common/README.md` (+2 -1)、`amd_kernels/README.md` (+3) | family 说明与索引行 |
| tests | `tests/moe/router_sigmoid_bias_top8_e256_h6144/test_router.py` (+197)、`test_entry_warm_up.py` (+52) | 契约、padding / tie / NaN、tier 内行数变化、graph replay、prepared handle、warm-up |
| tests | `tests/moe/expert_routing_common/test_entry.py` (+29 -1)、`tests/test_op_entries.py` (+4 -1) | host-only 路由与拒绝原因 |
| benchmark | `benchmarks/moe/router_sigmoid_bias_top8_e256_h6144/benchmark_router.py` (+92) | 106 份 gate 拷贝（> MALL）的 graph replay，对比 vLLM 的 4 个 launch |

### 3.2 架构 / 流程图

入口与路由：

```mermaid
flowchart TB
    C["调用方: amd_kernels.moe.expert_routing / prepare_expert_routing"]
    B["expert_routing_blocker<br/>_blocker: Routes key / sort / expert_offset<br/>x bf16 连续 / block_m in 16,32 (仅 6144)<br/>_gate_blocker: gate bf16 连续, bias fp32 [E] 同设备"]
    R["ROWS[hidden].blocker<br/>8192: (1,448),(1025,32768)<br/>6144: (1,64)"]
    E["_entry(key): 按包名取路由函数"]
    P1["router_sigmoid_bias_top8_e256_h8192（不变）"]
    P2["router_sigmoid_bias_top8_e256_h6144（新增）"]
    C --> B --> R --> E
    E -- "(8192,256,8)" --> P1
    E -- "(6144,256,8)" --> P2
```

kernel 内各 workgroup 的数据流（G = 4 tile × 16 K 切片 × MS 行切分 = 64 / 128 / 256 / 256）：

```mermaid
flowchart LR
    X["x 行: HBM -> LDS<br/>(buffer_load ... lds, XOR swizzle)"]
    W["gate: HBM -> 寄存器<br/>(nontemporal, 64 expert x K 切片)"]
    M["MFMA 16x16x32 bf16<br/>fp32 partial"]
    S["partial slab<br/>(最低尾数位 = parity)"]
    T["tile 0-2: 每 wave 一个 token<br/>轮询 parity -> 按切片顺序求和<br/>sigmoid + bias -> DPP top-8"]
    PUB["发布 routes<br/>(id | parity<<31, weight)"]
    SW["SORT_WG (bid 3)<br/>轮询 routes -> ballot 计数 -> scan<br/>写 ids / weights / block_experts / num_valid"]
    ROWS["发布每条 route 的排序行<br/>(row | parity<<31)"]
    Q["tile 3: 从 LDS 量化 MXFP8<br/>+ 清零累加 buffer"]
    SS["tile 3: 轮询排序行<br/>写 sorted_scales"]
    X --> M
    W --> M
    M --> S --> T --> PUB --> SW --> ROWS --> SS
    X --> Q --> SS
```

### 3.3 关键实现细节

- **tier 与 grid**：`mt = ceil(M/16)`；`config(mt)` 取 K 切片 `CONFIG[mt] = 16`（96 个 64-K block 每片 6 个），行切分 `MS = 2^ceil(log2 mt)`，所以 mt=3（33–48 行）也是 4 个行切分、256 个 workgroup（`kernel.py:47-58`）。
- **hand-off**：每个 workgroup 读自己的 epoch 字 `flags[bid]`，`tag = flags + 1`，`par = tag & 1`，并把 tag 写回；partial 的每个 fp32 字最低尾数位换成 parity（`kernel.py:200, 245-249`）。消费者逐字检查 parity，无需 fence。超过 M 的行重复最后一行，所以每次调用都覆写所有会被轮询的字（slab、发布的 routes、发布的排序行都覆盖整个 tier）。
- **top-8**（`kernel.py:438-483`）：lane l 持有 expert 4l..4l+3；8 轮"lane 内最优（相等取小 j）→ 6 步 DPP 树求 max → `cttz(ballot)` 取最低 lane"，因此相等时取较小 id；权重 `s * (scale / sum)`，sum 按 slot 顺序。
- **排序**（`kernel.py:287-385`）：单个 workgroup 对 `M*8 ≤ 512` 条 route 做 8 次 key-bit ballot 求同 key 掩码，每 (wave, chunk, expert) 计数写 LDS 表，按 expert 做 exclusive scan，wave 内 DPP inclusive scan + 跨 wave 前缀得到每个 expert 的起始行；padding 行写 `M | 8<<24`、权重 0。
- **MXFP8**（`kernel.py:251-286`）：tile-3 workgroup 直接读 GEMM 已在 LDS 里的 bf16 行，bf16 幅值 packed umax + `shuffle_xor` 得到每 32 列 amax，e8m0 = ceil_pow2(amax/448)（下限 1，255 不进位），`v_cvt_scalef32_pk_fp8_bf16` 转换；同一位置顺带写清零的 bf16 累加 buffer（`zero` 为编译期开关）。
- **sorted scales**（`kernel.py:387-413`）：tile-3 workgroup 等 SORT_WG 发布排序行后，把自己仍在寄存器里的 e8m0 写到 AITER `mx_scale_shuffle_idx` 的 32 行 tile 布局；padding 行的 scale 不写。
- **host**：workspace 按 (device, mt) 分配，graph capture 中首次分配会抛错；`@entry` 的 mode 为 `(block_m, 是否清零)`，sizes 16/32/48/64 覆盖 4 个 tier；warm-up 在 compile-only 模式下也会执行 `_route` 的 torch 部分，所以 4 个 tier 的 workspace 都在 warm-up 时分配（已对照 `warm_up.py` 确认）。

## 4. 涉及的技术原理 (Technical Principles)

**Split-K + 同一 launch 内的 workgroup 协作。** decode 行数很小，gate（256×6144 bf16 ≈ 3.1 MB）是主要的字节量。把 K 切成 16 片、expert 切成 4 个 tile，可以用 64–256 个 workgroup 同时读 gate；部分和通过全局内存交给 tile 0–2 的 wave 按固定切片顺序求和（确定性），不需要第二个 launch。代价是 workgroup 之间要等待：整个 grid 必须同时驻留，否则先上 CU 的等待者会占住资源，后面的生产者永远调度不上来。

**Parity 标记代替 flag + fence。** 每个数据字自己带一个 parity 位（fp32 最低尾数位，误差 1 ulp），每次调用 epoch 加一、parity 翻转。上一次调用写下的字 parity 相反，消费者看到 parity 对上就说明这个字本次已写入，不需要额外的 release / acquire flag。前提是每次调用都覆写所有会被轮询的字，以及同一时刻每个设备只有一个调用在跑。

**MXFP8（OCP MX）。** 每 32 个元素共享一个 e8m0 指数 scale（2 的幂），元素存 e4m3。scale = ceil_pow2(amax / 448)，448 是 e4m3 的最大有限值。experts 的 MXFP8 GEMM 按排序后的行读 scale，所以 scale 要按 AITER 的 32 行 tile 预 shuffle 布局写出。

**MoE sort 的格式。** 沿用 AITER `moe_sorting`：每个 expert 的 route 补齐到 `block_m` 的整数倍，`ids = token | slot << 24`，padding 行 `M | topk << 24`，`block_experts[block]` 是该 block 的 expert，`num_valid = [补齐后的总行数, M]`；buffer 容量按 `moe_sorting` 的最坏情况分配。

## 5. 评论区讨论亮点 (Discussion Highlights)

暂无实质讨论（只有作者请 @shen-shanshan、@whx-sjtu review 的留言）。CI 未报告任何 check（`gh` 返回 "no checks reported"），CI 状态未知。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|---|---|---|
| 正确性 / 兼容性：与 AITER experts 输入格式的契约只对 `reference.py` 测试 | ⚠️ 中 | 见 §7.2「与 AITER 输入格式的契约没有进入测试」 |
| 稳定性：CU 不足时 launch 挂死，无驻留守卫 | ⚠️ 中 | 见「没有驻留 CU 守卫」；在 256 CU 的 MI355X 上不触发 |
| 测试覆盖：不清零模式不在 warm-up 测试里 | ⚠️ 低 | 见「warm-up 测试没有覆盖不清零模式」 |
| 文档：README 性能表缺 baseline | ⚠️ 低 | 见「README 性能表缺 baseline」 |
| 设计：prepared handle 只能用 (block_m 32, 清零) 一个变体；family 硬编码 6144 | 📝 | 见对应条目 |
| 性能：33–48 行用 256 个 workgroup，CONFIG 没有测量说明 | 📝 | 见对应条目 |
| 确定性 | 低 | 无 atomic；partial 按切片固定顺序求和；graph replay 与 eager 逐位相等有测试 |
| 合并 | 低 | 与当前 `upstream/main` 三方合并无冲突标记（`git merge-tree` 检查）；与 #67 在 `ROWS` 处会有语义冲突，PR body 已说明 |

---

## 7. Review 意见 (Findings)

### 7.1 仓库规则检查

`check_pr_layout.py` 输出：0 ERROR、0 WARN，仅 2 条 INFO（新 shape 包、family 改动）。以下逐条人工核对。

| 规则 | 结果 | 说明 |
|------|------|------|
| Kernel rule 1: AMD only | ✅ | gfx950 专用，host 按 shape 选变体 |
| Kernel rule 2: FlyDSL only | ✅ | 只有 FlyDSL + ROCDL intrinsic + `s_barrier` inline asm |
| Kernel rule 3: reference 是契约 | ✅ | `reference.py` docstring 写明舍入点、scale 布局、累加精度、容差；测试只 import 它。测试形状覆盖 1–64 行和 padding 行 |
| Kernel rule 4: 所有变体在服务前编译 | ⚠️ | `@entry` 的 mode 包含 block_m 和是否清零，首次调用会 warm-up 该 mode；但 warm-up 测试只覆盖两个清零 mode → [warm-up 测试没有覆盖不清零模式] |
| Kernel rule 5: 每个 shape 一个 kernel | ✅ | 新开包，未给 8192 kernel 加分支 |
| Kernel rule 6: 命名 | ✅ | `router_sigmoid_bias_top8_e256_h6144`，无模型 / 版本 token |
| Kernel rule 7: 确定性，不对输出做 atomic add | ✅ | kernel 中没有 atomic；epoch 字是普通 load / store |
| op entry: blocker 参数与 op 一致、只读 host metadata | ✅ | 新增 `expert_offset`、`block_m` 是 keyword-only 参数，只看 shape / dtype / stride / device |
| op entry: shape → 包只在 `Routes`、行范围只在 `Rows` | ⚠️ | 满足；但 family 里用 `key[0] != 6144`、`x.shape[1] == 6144` 判断能力 → [family 硬编码 6144；prepared handle 只有一个变体] |
| op entry: `prepare_<op>` 编译调用方会用到的变体 | ⚠️ | 只 warm-up (32, 清零)；handle 也只能跑这一个变体，目前自洽 → 同上 |
| op entry: `Rows` 来自实测 | ✅ | `(1, 64)` 与 PR body 的 benchmark 表一致（每个行数都 ≥ 1.95x） |
| AGENTS.md: README ≤ 60 行、四节 | ✅ | 35 行，四节齐全 |
| AGENTS.md: 性能表 "M -> us, vs the baseline" | ⚠️ | 只有本 kernel 一行 → [README 性能表缺 baseline] |
| AGENTS.md: 无 history、无 AITER 比较 | ✅ | `reference.py` 提到 AITER 只是说明布局来源，不是比较 |
| AGENTS.md: 归属头 / SPDX | ✅ | 新文件都有 SPDX；代码改编自同仓库的 h8192 包，docstring 已说明 |
| AGENTS.md: 测量得到的常数一行说明 | 📝 | `CONFIG = {1: 16, ...}` 没有测量说明 → [CONFIG 与 33–48 行的 grid] |
| AGENTS.md: 索引行 | ✅ | `amd_kernels/README.md` 已加一行 |
| tests + benchmark | ✅ | 契约、padding、tie、NaN、graph replay、warm-up、prepared handle；graph replay benchmark 输入大于 MALL |
| PR body：类型、形状、数值契约、命令、结果、baseline、GPU | ⚠️ | 都有；但与 served path 的对比用的是 FlyDSL 0.5.0 和更早的 commit，profile 数字没有产物 → [PR body 数字来源] |

### 7.2 问题列表

| 意见类型 | 🔴 | ⚠️ | 📝 |
|---|---|---|---|
| 【测试】 | 0 | 2 | 1 |
| 【正确性】 | 0 | 1 | 1 |
| 【仓库规则】 | 0 | 1 | 0 |
| 【设计】 | 0 | 0 | 1 |
| 【性能】 | 0 | 0 | 1 |
| 【注释/文档】 | 0 | 0 | 1 |

**⚠️【测试】与 AITER 输入格式的契约没有进入测试** `[已验证]`
- **问题**: 这个 kernel 的价值在于它的输出能直接替代 AITER `moe_sorting` + `fused_dynamic_mxfp8_quant_moe_sort` 的输出（ids 的 `M | 8<<24` 哨兵、`num_valid` 2 个字、`block_experts`、32 行 tile 的 sorted scale 布局、清零的 moe_buf）。但 `tests/moe/router_sigmoid_bias_top8_e256_h6144/test_router.py:52-79` 的 `check()` 只和 `reference.py` 比较，而 `reference.py` 是作者对 AITER 布局的复述（`sorted_rows`、`scale_index` 注明来自 AITER）。PR body 中"given the same top-8, the sort, codes, scales and zeroed buffer are identical"是单独的一次运行，用的是 FlyDSL 0.5.0、清理前的 commit，脚本不在仓库里。孪生包 h8192 有 `test_experts_contract.py` 把输出喂给 experts 验证，本包没有对应测试。
- **影响**: AITER 改动 `moe_sorting` 的填充、`num_valid` 语义或 scale shuffle 后，`reference.py` 和 kernel 仍然一致、测试照样通过，但调用方接入后 experts 会读到错位的行或 scale。目前没有任何 CI 测试能发现这种漂移。
- **行动**: 建议作者加一个测试：用 kernel 自己的 top-8 调用 `aiter.fused_moe.moe_sorting` 和 `aiter.ops.quant.fused_dynamic_mxfp8_quant_moe_sort`，逐位比较 ids / weights / block_experts / num_valid 的有效部分、sorted scales 的 route 行和清零 buffer（没有 AITER 时 skip；CI 镜像里有 AITER）。这是交叉检查，不是第二个 reference，不违反 Kernel rule 3。

**⚠️【正确性】没有驻留 CU 守卫：CU 不够时 launch 会挂死** `[已验证]`（无守卫已验证；挂死依据作者自己的 docstring 和 PR body）
- **问题**: `kernel.py:19-20` 与 PR body "Known limit" 说明 workgroup 之间无超时等待，64–256 个 workgroup 必须同时驻留。`host.py` 和 family 的 blocker / prepare 都不检查设备 CU 数；#98 为这类 kernel 引入了 `RESIDENT` 声明，但本包不在 #98 的列表里。
- **影响**: 在 CU 较少的设备或分区上（例如 MI355X 的 CPX / DPX 分区，或者 MI350P 上"每个 CU 能放 2 个 workgroup"的假设不成立时），mt ≥ 2 的调用（128–256 个 workgroup）会永久挂起，表现为 GPU 100% 忙、服务启动或 warm-up 卡死。#98 正是为同类挂死而开的。在 256 CU 的 MI355X 上不会触发，所以不是 🔴。
- **行动**: 建议作者在本包里按 #98 的约定设 `RESIDENT`（或在 `prepare_expert_routing` / blocker 里按 `multi_processor_count` 返回原因），并与 #98 协调谁后合并谁补上；同时说明"每个 CU 2 个 workgroup"的依据（95 VGPR、≤ 22.6 KB LDS）是否应当体现在 `RESIDENT` 的计算里。

**⚠️【仓库规则】README 性能表缺 baseline** `[已验证]`
- **问题**: `amd_kernels/moe/router_sigmoid_bias_top8_e256_h6144/README.md:24-29` 的表只有本 kernel 的 us。AGENTS.md 要求性能一节是"one table: graph replay, M -> us, vs the baseline"；孪生包 h8192 的 README 有 baseline 一行，并写明 baseline 是"the path the server runs for this layer today"。family README 也写着"the package's README holds its times and the measurement behind `ROWS`"，而 `ROWS[6144] = Rows((1, 64))` 的依据（每个行数都快于 served path）现在只在 PR body 里。
- **影响**: 合并后仓库里找不到 `Rows((1, 64))` 的依据，以后重调时也没有对照基线。
- **行动**: 作者应当按 h8192 README 的写法加一行 baseline（用 "the path the server runs today" 这类说法，不写成和 AITER 比较），数字取自 PR body 表格。

**⚠️【测试】warm-up 测试没有覆盖不清零模式** `[已验证]`
- **问题**: `host.py:116-117` 的 `_mode` 返回 `(block_m, 是否清零)`，一共 4 个 mode；`test_entry_warm_up.py:30-34` 只用默认 `out=None`（清零）跑 block_m 32 / 16，并断言 `warmed == 2`。`accumulator=False` 的两个 mode（`zero=False` 的编译变体）从未走过"warm-up 后不再编译"的检查。
- **影响**: Kernel rule 4 要求测试走遍 batch size 并断言 warm-up 后不再编译。如果以后 `_inputs` 对 `zero=False` 构造的参数与真实调用不一致（例如 accumulator 的处理改了），服务中会出现晚编译，而现有测试发现不了。
- **行动**: 建议作者把测试扩成 4 个 mode（用 `out=make_routing(m, dev, block_m, accumulator=False)` 再跑一轮），断言 `warmed == 4`。

**📝【设计】family 硬编码 6144；prepared handle 只有一个变体** `[已验证]`
- **问题**: `expert_routing_common/host.py:30` 用 `key[0] != 6144` 判断"服务持有全部 expert 的 rank"，`:60` 用 `x.shape[1] == 6144 and block_m in (16, 32)` 判断 block_m。`ExpertRouting.__call__` / `make_out`（`:88-94`）不能传 `block_m` 或 `accumulator`，所以 prepared handle 只能跑 (32, 清零) 一个变体；block_m 16 和不清零只能通过未 prepare 的 `expert_routing` 使用，而那条路径不 shuffle gate。另外，若同时传 `block_m=16` 和 `out=make_routing(..., 32)`，blocker 按 16 检查，kernel 用 `out.block_m`（32），不报错。
- **影响**: 不影响正确性。下一个持有全部 expert 的包（如 H 7168）需要改 family 的这几处条件；调用方如果需要 block_m 16，prepared 路径用不了。
- **行动**: 建议 review 时追问：调用方计划用哪个 block_m（AITER 的 MXFP8 experts 在 1–64 行用哪个）？如果需要 16，就给 `prepare_expert_routing` 加 `block_m` 参数并在 prepare 时 warm-up；能力判断可以改成 family 内一张按 key 的小表，而不是散落的 `6144` 比较。

**📝【性能】CONFIG 没有测量说明，33–48 行使用 256 个 workgroup** `[推测]`
- **问题**: `kernel.py:46-58` 的 `CONFIG = {1: 16, 2: 16, 3: 16, 4: 16}` 是常数表，没有测量说明；行切分 `MS` 取 2 的幂，所以 mt=3 用 4 个行切分，其中第 4 份全是被 clamp 的重复行，多出 64 个 workgroup 重复读一遍 gate。孪生包 h8192 的同类表注明了"measured, graph replay over cold gates (sweep in the benchmark directory)"，并带有 `sweep_decode.py`。
- **影响**: 48 行（12.08 us）比 32 行（10.87 us）多出 1.2 us，可能部分来自这里；也说不清这张表是测出来的还是照搬的。
- **行动**: 建议作者补一行测量说明（结果 + sweep 位置），或者说明 MS 必须取 2 的幂的原因；可以试一下 mt=3 用 3 个行切分。

**📝【测试】top-8 的容差检查在 8/9 名接近时放过整行** `[已验证]`
- **问题**: `test_router.py:56-57` 是 `in_order | (top8_margin < TIE)`：只要某行第 8 名和第 9 名的差小于 1e-5，这一行所有 slot 的 id 都不检查；权重也只在排序后 id 完全相同的行上比较（`:61-63`）。
- **影响**: 随机输入下这样的行很少，但这些行上 1–7 号 slot 的错误会被放过。
- **行动**: 建议放宽只作用于第 8 个 slot（前 7 个仍逐个要求 `in_order`），或者统计被放过的行数并设上限。

**📝【正确性】发布的 route 中 weight 字不带 parity** `[推测]`
- **问题**: `kernel.py:481-483` 用一次 8 字节 store 写 `(id | parity<<31, weight)`，`:301-306` 的 SORT_WG 只检查 id 字的 parity。正确性依赖这次对齐 8 字节 store 对另一个 XCD 的读者单拷贝原子（不会看到新 id + 旧 weight）。h8192 孪生包用的是同一写法，已经在 main 上。
- **影响**: 如果在 agent scope 下不能保证原子，就可能出现排序权重偶发错误、但 id 正确，而且很难复现。
- **行动**: 建议 review 时追问作者是否确认过 gfx950 上 dwordx2 SC1 store 的可见性是原子的；稳妥起见可以把 weight 的最低尾数位也换成 parity 一起检查（误差与 partial 相同，1 ulp）。

**📝【注释/文档】PR body 数字来源** `[已验证]`
- **问题**: "23.0 us of GPU time per layer, over 106 layer calls a step"没有 profile 产物，而且 106 次层调用和"checkpoint stores all 76 gates"对不上（MTP / draft 层？）；served path 对比与 experts L2 误差是用 FlyDSL 0.5.0、清理前的 commit 跑的，而仓库要求 FlyDSL ≥ 0.5.5。
- **影响**: 读者无法复现动机里的数字。
- **行动**: 建议作者说明 106 与 76 的关系，并在当前 head、FlyDSL 0.5.5 上重跑一次 served path 对比（或者把那段标注为旧 commit 的结果）。

## 8. 结论 (Verdict)

⚠️ NEEDS WORK — kernel 设计扎实（无 atomic、固定顺序求和、parity hand-off 每次覆写所有被轮询的字、graph replay 与 padding / tie / NaN 都有测试），没有发现带具体触发条件的错误。合并前建议：把与 AITER 输入格式的契约做成测试、按 #98 补上驻留 CU 守卫、README 补 baseline、warm-up 测试覆盖全部 4 个 mode。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/moe/router_sigmoid_bias_top8_e256_h6144/test_router.py:52-79` — ⚠️ comment
```text
The value of this launch is that its sort, sorted scales and zeroed buffer can replace what moe_sorting and fused_dynamic_mxfp8_quant_moe_sort hand to the experts, but check() only compares against reference.py, which restates AITER's layout (padding sentinel, num_valid, the 32-row scale tiles). The cross-check in the PR body was a separate run on FlyDSL 0.5.0 and is not in the repo, and unlike the h8192 package there is no experts-contract test. Could you add a test that runs aiter's moe_sorting and fused_dynamic_mxfp8_quant_moe_sort on the kernel's own top-8 and compares the valid rows, the routed rows' sorted scales and the zeroed buffer bit for bit (skipped without AITER)? That way a layout change on the AITER side fails here instead of in serving.
```

**C2** `amd_kernels/moe/router_sigmoid_bias_top8_e256_h6144/host.py:126-127` — ⚠️ comment
```text
The launch needs all of its 64-256 workgroups resident at once (kernel docstring and the PR's known limit), but nothing declines it on a device with fewer CUs, such as a CPX/DPX partition, or MI350P if the two-workgroups-per-CU assumption does not hold. There it would hang rather than fall back. #98 adds a RESIDENT declaration for this kind of launch, and this package is not in its list. Could you set it here (or return a reason from prepare_expert_routing based on the CU count) and agree with #98 on which PR adds it?
```

**C3** `amd_kernels/moe/router_sigmoid_bias_top8_e256_h6144/README.md:24-29` — ⚠️ comment
```text
AGENTS.md asks for one graph-replay table of M -> us against the baseline, and the family README says the package README holds the measurement behind ROWS. This table only has this kernel's times, so the evidence for Rows((1, 64)) lives only in the PR body. Please add the baseline row from your benchmark, described as the path the server runs for this layer today, as the h8192 README does.
```

**C4** `tests/moe/router_sigmoid_bias_top8_e256_h6144/test_entry_warm_up.py:30-34` — ⚠️ comment
```text
The entry's mode is (block_m, whether the accumulator is zeroed), so there are four modes, but the scenario only calls with out=None and asserts warmed == 2. The zero=False variants are never checked for late compiles after warm-up (Kernel rule 4). Could you add a pass with out=make_routing(m, "cuda", block_m, accumulator=False) and assert all four modes warm up with no late compile?
```

**C5** `amd_kernels/moe/expert_routing_common/host.py:88-90` — ⚠️ comment
```text
The prepared handle can only run block_m 32 with the accumulator zeroed: __call__ and make_out take no block_m or accumulator, and prepare only warms that mode. Which row block will the MXFP8 experts use at 1-64 rows? If it is 16, prepare_expert_routing probably needs a block_m argument that it also warms up. Separately, the capability checks hard-code 6144 (lines 30 and 60). A small per-key table in the family would keep the next all-experts package from editing these conditions.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks, this is a careful kernel: no atomics, fixed-order split-K sums, a parity hand-off that rewrites every polled word, and good coverage of padding, ties, NaN rows and graph replay. Before merging, I'd ask for: a test that checks the sort, sorted scales and zeroed buffer bit for bit against AITER's moe_sorting and quant-sort on the kernel's own top-8; a resident-CU guard coordinated with #98 so smaller partitions decline instead of hanging; and the baseline row in the README table plus warm-up coverage of the non-zeroing modes. I also left one question on the prepared handle's block_m.
```
