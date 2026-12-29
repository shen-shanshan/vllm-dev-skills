---
pr: 78204
repo: vllm-project/vllm
head_sha: 59ec570dd91d260aeced50f1ad8518aa46bbd2cb
verdict: lgtm
reviewed_at: 2026-12-29T03:32:41Z
skill: vllm-rocm-pr-review
---

# PR #78204: [Bugfix][EPLB] Keep a speculative draft in its default placement under initial_placement

> **Author**: @whx-sjtu | **State**: OPEN | **Date**: 2026-12-27
> **Branch**: `rocm-eplb-draft-default-placement` → `main` | **Labels**: bug, mrv2, dflash
> **Changes**: +28 -7 lines across 6 files | **ROCm 相关性**: 部分相关（改动在平台无关的共享 EPLB 代码中；但 `initial_placement` 目前只被 ROCm 上 DeepSeek-V4.1 + `aiter_mega_moe` 消费，验证也在 MI355X 上完成）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

当 EPLB 配置了 `initial_placement`（静态专家布局，如随包发布的 `expert_plan_S49.npz`），且 MoE 投机解码 draft（DeepSeek-V4/V4.1 的 DSpark，`draft_enable_eplb` 默认 true）也注册进 EPLB 时，engine 在加载阶段报 `ValueError: EPLB initial_placement is set, but DSparkDeepseekV4ForCausalLM does not load its experts in a given placement`。本 PR 给 `EplbState.add_model` 加一个 `is_draft` 关键字参数，draft 注册时跳过这条只针对 target 模型的检查，从默认布局起步；`EPLBController.maybe_register_speculator` 传 `is_draft=True`。改动 9 行核心代码 + 测试。

## 2. 背景与动机 (Background & Motivation)

- 静态专家布局（`EPLBConfig.initial_placement`）让 target 模型按离线规划好的 plan 加载专家权重。按设计，target 的 plan **不作用于 draft**：`SpeculativeConfig._apply_draft_eplb_override` 与 DSpark 的 `_get_dspark_parallel_config` 都会把 draft 的 `eplb_config.initial_placement` 清成 `None`，所以 draft 按默认布局加载，`initial_physical_to_logical_map()` 返回 `None`。
- 但 draft 注册 EPLB 时被加进 **target 的** `EplbState`，该状态持有的是 target 的 `parallel_config`（`initial_placement` 仍有值）。`add_model` 里"设置了 plan 但模型没按 plan 加载"的安全检查本意只针对 target，结果把 draft 也拦下了。
- 文档 `docs/serving/expert_parallel_deployment.md` 已写明"a speculative draft model keeps its default placement"，现状下唯一的绕过方法是 `"draft_enable_eplb": false`。
- PR 描述提到更大的 open PR #74755（"[EPLB][FT] Load an initial_placement plan in any FusedMoE model"，用 `model_name` 识别 draft）也包含同一修复；本 PR 只落地这一处，用显式 flag。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/distributed/eplb/eplb_state.py` (+9 -2) | `add_model` 新增 `is_draft: bool = False`；`initial_map is None and initial_placement is not None` 的报错条件加上 `and not is_draft`；docstring 说明 draft 用默认布局 |
| `vllm/v1/worker/gpu/eplb_utils.py` (+1) | `EPLBController.maybe_register_speculator` 调 `add_model(..., is_draft=True)` |
| `tests/distributed/test_eplb_utils.py` (+11 -1) | `_add_planned_model` 透传 `is_draft`；新增 `test_draft_keeps_default_placement_under_initial_placement` |
| `tests/distributed/test_eplb_spec_decode.py` (+4 -2) | `FakeEplbState.add_model` 记录 `is_draft`，断言 DSpark draft 注册时传 `True` |
| `tests/v1/worker/test_dspark_utils.py` (+2 -2) | fake `add_model` lambda 接受 `is_draft` |
| `tests/v1/worker/test_gpu_model_runner_v2_eplb.py` (+1) | fake `add_model` 接受 `is_draft` |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[ParallelConfig: enable_eplb + initial_placement=plan.npz] --> B[Target 模型按 plan 加载专家]
    A --> C[Draft parallel config: initial_placement 被清为 None]
    C --> D[Draft 按默认布局加载, initial_physical_to_logical_map 返回 None]
    B --> E[maybe_register_model → add_model target]
    D --> F[maybe_register_speculator → add_model draft]
    E --> G{initial_map is None 且 initial_placement 已设?}
    F --> H{同一检查, 共用 target 的 eplb_config}
    G -- 否, target 有 map --> I[按 plan 建 EPLB 映射]
    H -- 改动前: 是 --> J[ValueError, 加载失败]
    H -- 改动后: is_draft=True 跳过 --> K[按默认布局建 EPLB 映射]
```

```mermaid
sequenceDiagram
    participant R as GPU Model Runner V2
    participant C as EPLBController
    participant S as EplbState(target parallel_config)
    R->>C: maybe_register_model(target)
    C->>S: add_model(target_moe, cfg)
    S-->>C: 使用 initial map（plan）
    R->>C: maybe_register_speculator(dspark)
    C->>S: add_model(draft_moe, draft_cfg, model_name, is_draft=True)
    S-->>C: 默认布局 [0..E-1, 冗余循环]
    C->>R: speculator.set_eplb_state(S)
```

### 3.3 关键实现细节

- 新参数仅影响一处检查；若 draft 真的返回了 `initial_map`，代码仍会使用它（`if initial_map is not None:` 分支不受 `is_draft` 影响），所以 flag 只放宽"未加载 plan"的报错，不会强制 draft 忽略自身的布局。
- draft 与 target 共用同一 `eplb_config`：`rebalance=false` 时 draft 也不搬运（进入 `_update_layer_should_record()` 分支）；`rebalance=true` 时 draft 从默认布局开始参与动态 EPLB。
- `add_model` 在 `vllm/` 中只有三个调用点：`maybe_register_speculator`（本 PR 改）、`maybe_register_model`（target）、`EplbState.from_mapping`（target，elastic 路径）。V1 runner 已不存在于该树中，没有遗漏的 draft 注册点。
- `maybe_register_speculator` 已对 draft 断言 `not enable_elastic_ep`，所以 `is_draft` 与 elastic EP 检查不交叉。

## 4. 涉及的技术原理 (Technical Principles)

- **EPLB（Expert Parallel Load Balancing）**：MoE 在 EP 下，每个物理 slot 存一个逻辑专家副本；`physical_to_logical_map [L, P]` 和 `logical_to_physical_map [L, E, R]` 决定 router 把 token 发到哪个物理专家。冗余专家（`num_redundant_experts`）给热门专家多放副本。
- **静态初始布局（initial_placement）**：离线根据负载统计规划好每层的 `phys2log`，模型加载时按该布局装权重；`rebalance=false` 时运行期不再搬运。只有实现了 `initial_physical_to_logical_map()` 的模型（目前是 ROCm 上 DeepSeek-V4.1 + `aiter_mega_moe`）支持。
- **draft 与 target 共享 EplbState**：MRV2 把 MoE draft（DSpark/MTP）注册进 target 的 `EplbState`，以复用同一 EPLB group/通信器与 step 调度；但 draft 的专家数、冗余数、层数和 target 不同，所以每个模型有独立的 `EplbModelState`，只有 `parallel_config` 是共享的。这正是 bug 的根因：检查读的是共享配置，而非 draft 自身的配置。

## 5. 评论区讨论亮点 (Discussion Highlights)

暂无 reviewer 评论或 review。PR 描述中值得注意的点：
- 作者给出 main 与本 PR 的 A/B：main 在两个 rank 加载即失败（附原始日志）；本 PR 加载成功、8/8 短问答正确、DSpark 接受长度 3.36（日志 "drafts 50, accepted tokens 118, mean acceptance length 3.360"，数字可在原始日志中对上，1 + 118/50 = 3.36）。这是功能冒烟，不是性能声明。
- MI355X 上 "107 passed, 2 skipped" 的运行同时打了 #78185 / #78205 两个 plan PR，没有原始日志；CPU 上 "25 passed, 1 skipped" 附了命令与输出。
- 与 #74755 的重叠：作者明确说明两者修的是同一条件，本 PR 用显式 flag 先落地。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 放宽安全检查导致 draft 用错专家 | Low | draft 的 parallel config 在两条路径上都清掉了 `initial_placement`（已核对 `speculative.py` 与 `dspark/utils.py`），draft 确实按默认布局加载，跳过检查是正确的 |
| 测试只覆盖 `rebalance=true` | Low | 见 §7 📝【测试】；实际触发场景是 `rebalance=false` |
| 与 #74755 机制重叠 | Low | 见 §7 📝【设计】；后合入者需要二选一 |
| CI 只跑了 pre-commit | Low | 见 §7 📝【测试】；无 `ready` label，Buildkite（含 AMD 队列）未跑 |
| CUDA/其他后端回归 | Low | 默认 `is_draft=False`，target 路径不变；CUDA 目前没有支持 `initial_placement` 的模型 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 测试 | — | — | 2 |
| 设计 | — | — | 1 |

ROCm 专项检查结论：改动是平台无关的加载期 Python 逻辑，不涉及 aiter/mori 符号、kernel dispatch、cudagraph 捕获区、dtype/arch 常量或 env var；新符号仅 `is_draft` 关键字，所有调用点与 4 个 test fake 均已同步（含 `test_dspark_utils.py`、`test_gpu_model_runner_v2_eplb.py` 的 fake），没有遗漏签名。没有发现 🔴 或 ⚠️ 级问题。

**📝【测试】新单测只覆盖 `rebalance=true`，未覆盖触发 bug 的静态布局场景** `[已验证]`

- **问题**: `tests/distributed/test_eplb_utils.py:877-883` 的 `test_draft_keeps_default_placement_under_initial_placement` 调 `_add_planned_model(..., initial_placement="plan.npz", is_draft=True)`，`rebalance` 用默认值 `True`。PR 描述中的复现配置是 `"rebalance": false`，走的是 `add_model` 中不建通信器、调用 `_update_layer_should_record()` 的分支。
- **影响**: 当前的修复点在分支之前，两种配置都会命中，所以没有正确性风险；但最常见的部署形态（静态 plan + draft）没有被单测直接锁住，日后若有人在 `rebalance=false` 分支对 draft 加额外假设，回归不会被发现。
- **行动**: 建议作者把该测试按 `rebalance` 参数化（`True`/`False`），`_add_planned_model` 已有该参数，改动很小。

**📝【测试】CI 只跑了 pre-commit，Buildkite（含 AMD 队列）未触发** `[已验证]`

- **问题**: `gh pr checks 78204` 只有 pre-commit、DCO、mergify 等；PR 没有 `ready` label，`tests/distributed/test_eplb_utils.py`、`test_eplb_spec_decode.py`、`tests/v1/worker/*eplb*` 都没有在 CI 跑。作者在 CPU 容器和单卡 MI355X 上本地跑过（MI355X 那次叠加了另外两个 PR）。
- **影响**: 改动很小且测试是 CPU 可跑的，风险低；但合入前应有一轮基于本 PR head（不叠加其他 PR）的 CI 结果。
- **行动**: 建议 review 时请 maintainer 加 `ready` label，确认上述测试在 CUDA 与 AMD 队列都通过。

**📝【设计】与 open PR #74755 的 draft 识别机制重叠** `[已验证]`

- **问题**: #74755（仍 OPEN）用 `model_name` 判断 draft 并包含同一条件；本 PR 引入显式 `is_draft` 参数。两者先后合入会留下两套识别 draft 的方式，或产生合并冲突。
- **影响**: 不影响本 PR 正确性，属于可维护性问题。
- **行动**: 建议作者在 #74755 留言说明本 PR 已覆盖该条件，请其 rebase 后改用 `is_draft`（显式 flag 比解析 `model_name` 字符串更稳妥）。

## 8. 结论 (Verdict)

**✅ LGTM**

根因分析准确（draft 的 parallel config 已清掉 `initial_placement`，但检查读的是共享的 target 配置），修复最小且只放宽对 draft 的一处报错；所有 `add_model` 调用点和 test fake 都已同步，target 路径行为不变。剩下的三条都是可选建议：给新单测加 `rebalance=false` 参数、跑一轮完整 CI、与 #74755 协调。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/distributed/test_eplb_utils.py:877-883` — ⚠️ comment

```text
Nit: this test uses the default rebalance=True, but the failure in the description is with "rebalance": false, which takes the static branch of add_model (no communicator, _update_layer_should_record()). The fix sits before that branch so both cases pass today, but could you parametrize the test over rebalance=True/False so the static-plan plus draft setup is pinned directly? _add_planned_model already takes rebalance, so it is a two-line change.
```

**C2** `vllm/distributed/eplb/eplb_state.py:564-576` — ⚠️ comment

```text
The fix looks right to me: both draft config paths (_apply_draft_eplb_override and _get_dspark_parallel_config) clear initial_placement, so the draft does load in the default placement and only the shared target config tripped this check. Since #74755 is still open and handles the same condition through model_name, could you leave a note there so it rebases onto this explicit is_draft flag instead of adding a second way to detect a draft?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the fix. The root cause is right: the draft's parallel config already drops initial_placement, but add_model checked the shared target config, so a DSpark draft could not join EPLB under a static plan. The is_draft flag only relaxes that one check, all callers and test fakes are updated, and the target path is unchanged. Optional asks: parametrize the new test over rebalance=False (the reported setup), get a full CI run with the ready label, and coordinate with #74755 so only one draft-detection mechanism remains. Approve.
```
