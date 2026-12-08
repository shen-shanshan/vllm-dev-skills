---
pr: 72383
repo: vllm-project/vllm
head_sha: 28e7eb63c50873b2064ed7ff27a26f78c7df71cf
verdict: needs-work
reviewed_at: 2026-12-08T02:56:33Z
skill: vllm-rocm-pr-review
---

# PR #72383: [ROCm][Perf][DSv4.1] Support EPLB initial placement for static mode and add expert placement plan for DeepSeek-V4.1-Flash

> **Author**: @shen-shanshan | **State**: OPEN | **Date**: 2026-12-07
> **Branch**: `rocm-dsv41-eplb-initial-placement` → `main` | **Labels**: documentation, rocm, speculative-decoding, ci/build, deepseek, mrv2, dflash
> **Changes**: +1802 -58 lines across 24 files | **ROCm 相关性**: 部分相关（EPLB 通用层改动对所有后端生效，模型侧只接入 DSv4.1 ROCm 的 AITER MegaMoE）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

本 PR 给 EPLB 增加两个配置项：`initial_placement`（从一个 `.npz` 专家放置 plan 启动，每层给出每个物理槽位对应的逻辑专家，允许热点专家有多个副本）和 `rebalance`（`false` 时整个运行期间保持初始放置，即“静态放置”：不记录负载、不建 communicator 和传输 buffer、不做重排）。首个使用者是 DeepSeek-V4.1-Flash 在 ROCm 上的 AITER MegaMoE 专家（DEP8）：MegaMoE 按 plan 加载权重，EPLB 由模型提供的 `initial_physical_to_logical_map()` 建映射，路由时由现有的 `eplb_map_and_record` 把每条路由分到某个副本。PR 同时附带一个 49 槽/rank 的 plan、生成 plan 的 planner，以及可选的专家负载计数（`VLLM_DSV41_EXPERT_COUNTS`）。实测 AgentX c512 3600 s：总吞吐 +2.7%，p90 interactivity +9.9%。

## 2. 背景与动机 (Background & Motivation)

- DSv4.1-Flash 的路由负载在 agentic 负载下严重不均，EP8 时最热 rank 决定每步 MoE 时长。动态 EPLB 需要在线搬权重（通信与 buffer 开销），而对稳定负载，离线拟合一个带副本的放置、启动后不再变化，就能拿到大部分收益。
- 这套“静态专家放置”此前在 #69097（amd_kernels 路由 + `expert_perm`）中以模型私有方式实现，并被 InferenceX #5323 CI 镜像使用。#69415 合入路由时没有带上它；本 PR 把它改造为 EPLB 的通用能力（`EPLBConfig.initial_placement` + `rebalance`），模型只需加载 plan 并上报映射。
- AITER 的 `v41_flash_ep8` MegaMoE 调优 profile 只认 48 experts/rank；49 槽时 PR 在启动时注册一个副本 profile，直到 pin 的 AITER 包含 ROCm/aiter#8453。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/config/parallel.py` (+17) | `EPLBConfig.initial_placement`、`rebalance`；未开 EPLB 却设置 plan 时报错 |
| `vllm/distributed/eplb/eplb_state.py` (+113 -48) | `_initial_physical_to_logical_map()` 校验模型上报的映射；`add_model` 按 plan 建逐层 `logical_to_physical_map`；`rebalance=False` 时不建 communicator/buffer、不记录、不重排；Elastic EP 拒绝两项新配置 |
| `vllm/distributed/eplb/initial_placement.py`（新增 125） | plan 文件加载/校验（`InitialPlacement.row`，给出应设置的 `num_redundant_experts` 提示）、按文件名查找随包 plan |
| `vllm/distributed/eplb/async_worker.py` (+4 -2) | communicator 变为 Optional 后的类型收窄 |
| `vllm/config/speculative.py`、`v1/worker/gpu/spec_decode/dspark/utils.py` (+1/+1) | 不带 EPLB 的 draft 配置清除 `initial_placement` |
| `vllm/models/deepseek_v4/amd/model.py` (+31) | `PLACEMENT_DIR`、`_initial_placement_row()`；`DeepseekV4MoE` 把 plan 行传给 MegaMoE |
| `vllm/models/deepseek_v4/amd/mega_moe.py` (+72 -3) | `phys2log` 加载；`_register_aiter_profile()` 为 49 experts/rank 注册 AITER profile；可选负载计数 |
| `vllm/models/deepseek_v41/amd/model.py` / `vl_model.py` | `initial_physical_to_logical_map()` 钩子；计数开启时换用 `ExpertCountsModelState` |
| `vllm/models/deepseek_v41/amd/expert_counts.py`（新增 288） | Triton 原子计数 kernel（CUDA graph 安全），侧流异步拷回 host，周期写 `expert_counts_dp<rank>.npz` |
| `vllm/models/deepseek_v41/amd/expert_placement_plan.py`（新增 310） | planner CLI：热点专家复制 + 向量 LPT，模拟 EPLB 副本哈希 |
| `vllm/models/deepseek_v41/amd/configs/expert_plan_S49.npz`（66 KB） | 随包 plan；`setup.py` 加 package_data |
| `vllm/envs.py` (+10) | `VLLM_DSV41_EXPERT_COUNTS`（并排除出 compile factors） |
| tests（+758） | `test_eplb_utils.py` 新增 7 项；`test_expert_placement.py`（新增）；`eplb_placement_gpu8.py`（8 卡脚本，不进 CI）；config/DSpark 用例 |
| CI / docs | `test-amd.yaml`、`test_areas/kernels.yaml` 加新测试；`expert_parallel_deployment.md` 加参数与“静态专家放置”一节 |

### 3.2 架构 / 流程图

启动与前向流程：

```mermaid
flowchart TD
    A[EPLBConfig: initial_placement=expert_plan_S49.npz<br/>rebalance=false, num_redundant_experts=8] --> B[DeepseekV4MoE 构造]
    B --> C[_initial_placement_row<br/>InitialPlacement.row 校验 EP/槽位/层]
    C --> D[MegaMoE 专家 phys2log<br/>_map_global_expert_id 按 plan 加载权重]
    D --> E{49 experts/rank?}
    E -- 是 --> F[_register_aiter_profile<br/>复制 v41_flash_ep8 profile]
    E -- 否 --> G[原有 AITER profile]
    D --> H[EplbState.add_model]
    H --> I[initial_physical_to_logical_map<br/>形状/范围/覆盖校验]
    I --> J[compute_logical_maps → 逐层 logical_to_physical_map]
    J --> K{rebalance?}
    K -- false --> L[不建 communicator/buffer<br/>不记录负载、不重排]
    K -- true --> M[动态 EPLB，从 plan 开始]
    L --> N[forward: eplb_map_and_record<br/>token 哈希选副本 → fused_ep8 / MegaMoE]
    M --> N
```

负载计数到 plan 的离线闭环：

```mermaid
graph LR
    S[serving + VLLM_DSV41_EXPERT_COUNTS] --> K1[Triton 原子计数<br/>按 decode/prefill 分桶]
    K1 --> K2[侧流异步拷回 host<br/>expert_counts_dp*.npz]
    K2 --> P[expert_placement_plan<br/>复制热点 + 向量 LPT]
    P --> Plan[expert_plan_S*.npz]
    Plan --> S
```

### 3.3 关键实现细节

- plan 格式：`phys2log [L, world*S]` + `layer_ids`，可选 `draft_*` 与 `world_size`；`np.load(allow_pickle=False)`；记录 sha256。
- `EplbState.add_model`：`is_async = use_async and rebalance`；plan 的 `logical_to_physical_map` 宽度 pad 到 `num_redundant_experts + 1`（每个逻辑专家至少 1 槽，所以 pad 量不会为负）。
- `rebalance=False` 时 `step()` 跳过 profile 重排与周期重排，`_should_record_current_step` 只在 `log_balancedness` 时记录；balancedness 日志显示 “static placement”。
- MegaMoE 计数在 EPLB 映射之前做，计的是路由器选出的逻辑 id；graph capture 时标记 restart，第一次 eager step 清零。
- AITER profile 注册通过修改 `mega_moe_config._NETWORKS` 并清 `build_mega_moe_bundle_plan` 缓存实现。

## 4. 涉及的技术原理 (Technical Principles)

- **EPLB（Expert Parallel Load Balancer）**：在 EP 部署中维护 `physical_to_logical_map` / `logical_to_physical_map`，允许一个逻辑专家占多个物理槽（冗余副本），路由时把 token 分到某个副本（vLLM 用 token 哈希取模），动态模式下按窗口负载重排并在线搬运权重。
- **静态放置**：离线根据实测负载拟合放置（复制热点专家、做多维 LPT 装箱），启动时直接加载，运行时零搬运、零记录。收益来源是降低每步最热 rank 的 MoE 工作量，表现为 TPOT 与 p90 尾延迟下降。
- **AITER MegaMoE / fused_ep8**：EP8 下把 dispatch、MXFP4 GEMM、combine 融成持久化 kernel；每 rank 槽位数（48→49）改变 kernel 几何，需要对应的调优 profile。
- **CUDA graph 安全计数**：计数 kernel 写持久 buffer，不做 host 同步；step kind 用设备标量传入，因此可随图 replay。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有人工 review。`claude[bot]` 因 PR 来自 fork 未自动 review；mergify 只贴了文档预览链接。
- 设计背景（来自 PR 描述）：方案选择 EPLB 通用配置（而不是 #69097 的模型私有 `expert_perm`）；DSpark draft 在 ROCm 上不注册 EPLB，所以 plan 的 `draft_*` 数组本 PR 不用。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 性能结论只有单次运行 | Medium | 见 §7 ⚠️【性能】 |
| 依赖 AITER 私有表结构 | Medium | 见 §7 ⚠️【兼容性】 |
| “plan + 动态 EPLB”组合没有端到端覆盖 | Medium | 见 §7 ⚠️【测试】 |
| AMD CI 尚未运行 | Medium | 见 §7 ⚠️【测试】CI |
| EPLB 通用层改动影响其他后端 | Low | 两个新字段默认保持旧行为；`EplbModelState.communicator` 改为 Optional，所有使用点已收窄 |
| MTP 类 draft 与 plan 组合 | Low | 见 §7 ⚠️【正确性】`[推测]` |
| 随包二进制数据 | Low | plan 66 KB、测试数据 112 KB，可由 planner 复现 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 性能 | — | 1 | — |
| 兼容性 | — | 1 | — |
| 测试 | — | 2 | — |
| 正确性 | — | 1 | 1 |
| 可维护性 | — | — | 1 |

---

**⚠️【性能】AgentX 结论只有每组一次运行，p90 提升接近单次运行的波动范围** `[已验证]`

- **问题**: PR 描述的 Performance 表（default 346,172 → static 355,441 tok/s/GPU，p90 interactivity 115.1 → 126.5）来自同一节点各一次 3600 s 运行。数字可追溯到作者的运行产物（`summary.json` 与 AgentX 结果 JSON），配置与 InferenceX #5323 recipe 对齐。但同一 recipe 下单次 3600 s 运行的 p90 波动以前观察到约 10%，与 +9.9% 同量级。
- **影响**: 吞吐 +2.7% 与 TPOT −5.8% 方向一致、可信；但 p90 +9.9% 这个 headline 数字不能排除运行间波动，读者可能高估收益。
- **行动**: 建议作者每组至少再跑一次（或给出两次运行的范围），或在描述中注明单次运行；另一台机器上 static 组的独立结果（357,605 / p90 128.7）可作为一致性佐证一并给出。

**⚠️【兼容性】49 槽 AITER profile 通过改写 AITER 私有表注册** `[已验证]`

- **问题**: `mega_moe.py:134-170` 的 `_register_aiter_profile()` 读取并替换 `aiter...mega_moe_config._NETWORKS`、调用 `_match_network` 与 `build_mega_moe_bundle_plan.cache_clear()`，都是 AITER 私有符号；进程级全局修改。字段或缓存名一变，只会打一条 warning，49 槽退回 AITER 未调优配置。
- **影响**: AITER 升级后，静态放置的性能可能悄悄回退（功能仍正确），在 AgentX 这类端到端测试之外难以发现。
- **行动**: 建议作者在描述和代码注释中明确该 shim 的移除条件（pin 的 AITER 包含 ROCm/aiter#8453 后删除），并让 `test_expert_placement.py` 的 profile 测试在 AITER 私有表结构变化时直接失败（而不只是 warning），保证升级 AITER 时 CI 能发现。

**⚠️【测试】“plan + 动态 EPLB（rebalance=true）”只测了建图，没有测重排** `[已验证]`

- **问题**: 文档与描述都说明 `rebalance: true` 加 plan 等于“从 plan 开始的动态 EPLB”。但新增测试中 `test_add_model_uses_model_initial_placement` 只检查 `add_model` 建出的映射；`test_static_placement_never_records_or_moves` 只覆盖 `rebalance=False`。没有用例在 plan 加载的模型上跑一次 `rearrange`（含 communicator 与权重搬运），端到端验证也只跑了 `rebalance: false`。
- **影响**: 从非默认放置开始的第一次重排（`rearrange_expert_weights_inplace` 从 plan 的 `physical_to_logical_map` 出发）没有任何覆盖；如果有假设默认放置的代码路径，会在用户开启该组合时才暴露。
- **行动**: 建议作者补一个 CPU 级用例：plan 加载后执行一次 `rearrange`，检查新旧映射与搬运指令一致；或在文档中把该组合标为“未验证”，只推荐 `rebalance: false`。

**⚠️【测试】AMD Buildkite 尚未运行，新增 CI 步骤未验证** `[已验证]`

- **问题**: 当前 checks 只有 pre-commit、DCO、docs 等，AMD 队列（`test-amd.yaml` 中 MI355 “DeepSeek V4 MoE Integration” 步骤）尚未触发。PR 在该步骤新增了 `test_expert_placement.py`，其中 GPU 计数用例需要 MI355X。
- **影响**: 新测试在 CI 镜像（AITER 版本、amd-kernels pin）上能否通过尚无证据；`eplb_state.py` 等 EPLB 通用改动也需要 CUDA 侧 EPLB 用例全量跑过。
- **行动**: 建议作者在请求 review 前加 `ready` 触发完整 CI（含 AMD 队列），并确认新步骤实际选中、通过了 `test_expert_placement.py`。

**⚠️【正确性】MTP 类 draft 在 draft EPLB 默认开启时会继承目标模型的 plan** `[推测]`

- **问题**: `_apply_draft_eplb_override` 只在 `draft_enable_eplb=false` 时清除 `initial_placement`；`draft_enable_eplb` 默认 `true`，且 `resolved_draft_num_redundant_experts is None` 时原样返回目标配置。若某个 draft 复用 `DeepseekV4MoE`（如 MTP 层）且拿到 `enable_eplb=True`，`_initial_placement_row` 会用 draft 层号去查 plan 的主干行（`draft=False`），触发 “layer N: missing”。
- **影响**: 触发组合为 ROCm + `--moe-backend aiter_mega_moe` + `--enable-eplb` + `initial_placement` + MTP 类 draft。启动时会报一个与用户配置看似无关的错误（失败是安全的，不会算错）。DSpark 路径已由 `_get_dspark_parallel_config` 处理。
- **行动**: 建议 review 时追问作者是否验证过 MTP draft 与 plan 的组合；如果可达，建议对不注册 EPLB 的 draft 一律清除 `initial_placement`，或在报错里提示设置 `draft_enable_eplb=false`。

**📝【正确性】计数快照不是某一时刻的一致切面** `[已验证]`

- **问题**: `expert_counts.py:201-207` 的 `_copy_to_host()` 让侧流等待当前计算流后拷贝 buffer，但拷贝期间后续 step 仍在计算流上原子累加同一 buffer。
- **影响**: 写出的 `.npz` 中不同层可能差几个 step 的计数；对 planner 的统计用途影响可以忽略。
- **行动**: 建议作者在模块 docstring 中注明快照是近似的，或拷贝到双 buffer 中的一份。

**📝【可维护性】DSv4 通用模型文件硬编码 DSv4.1 的 plan 目录** `[已验证]`

- **问题**: `vllm/models/deepseek_v4/amd/model.py:673-692` 的 `PLACEMENT_DIR` 指向 `deepseek_v41/amd/configs`，而 `DeepseekV4MoE` 也服务 DSv4（非 4.1）。
- **影响**: 模型间耦合；DSv4 用户给裸文件名时会先在 DSv4.1 目录里找（之后 `row()` 会因专家数不符报错，不会算错）。
- **行动**: 建议作者让子类（DSv4.1 的 `DeepseekV4MoE`）提供 plan 目录，或把 `PLACEMENT_DIR` 移到 DSv4.1 模块，基类只接收解析好的路径。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

EPLB 侧的设计干净：两个新字段默认保持旧行为，plan 在加载与 `add_model` 两处都有严格校验，静态模式确实不分配 communicator 与 buffer。MegaMoE 的 8 卡一致性、GSM8K 与 AgentX 数据都可追溯。合入前建议补齐：AMD CI 运行结果、“plan + 动态 EPLB”的重排用例（或在文档中收窄到静态模式），以及 AITER profile shim 的移除条件和 CI 失败保护；p90 收益建议用第二次运行确认。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/models/deepseek_v4/amd/mega_moe.py:134-170` — ⚠️ comment

```text
_register_aiter_profile() patches AITER private state (mega_moe_config._NETWORKS, _match_network, and the build_mega_moe_bundle_plan cache) process-wide. If a future AITER renames any of these, we only log a warning and the 49-slot layout silently falls back to untuned MegaMoE configs, which would show up as a perf regression rather than a failure. Could you state the removal condition in the comment (drop once the pinned AITER includes ROCm/aiter#8453) and make the profile test in test_expert_placement.py fail when the table layout changes, so an AITER bump is caught in CI?
```

**C2** `vllm/distributed/eplb/eplb_state.py:602-613` — ⚠️ comment

```text
The docs and description say initial_placement with rebalance=true is dynamic EPLB that starts from the plan, but the new tests only check the maps add_model builds and the rebalance=false path. Nothing runs a rearrangement on a model loaded in a plan placement, and the end-to-end runs used rebalance=false only. Could you add a CPU test that loads a plan and runs one rearrange() (checking the transfers against the old and new maps), or document that combination as unvalidated and recommend rebalance=false for now?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
This cleanly generalizes static expert placement into EPLB: both new fields default to today's behaviour, plans are validated at load and in add_model, and the static mode allocates no communicator or buffers. Before merging, please run the full CI including the AMD queue, add a test (or a doc caveat) for a plan combined with rebalance=true, and guard the AITER profile shim so an AITER bump fails in CI instead of silently losing the tuned profile. A second AgentX run would also firm up the p90 gain. Approve after these.
```
