---
pr: 74869
repo: vllm-project/vllm
head_sha: 4ac1c2593062bf5360f3e071763c093f4dac2e53
verdict: needs-work
reviewed_at: 2026-12-29T03:35:31Z
skill: vllm-rocm-pr-review
---

# PR #74869: [ROCm][Perf][DSv4] MegaMoE: MXFP4 activations (A4W4) via --quantization-config.moe.activation

> **Author**: @whx-sjtu | **State**: OPEN | **Date**: 2026-12-16
> **Branch**: `rocm/dsv4-megamoe-a4w4` → `main` | **Labels**: documentation, rocm, deepseek, quantization
> **Changes**: +131 -20 lines across 6 files | **ROCm 相关性**: 完全相关（AITER MegaMoE，仅 ROCm gfx950）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

`DeepseekV4AiterMegaMoEExperts`（`--moe-backend aiter_mega_moe`）此前把 AITER `MegaMoEV2` 的 `quant` 写死为 `"a8w4"`，并静默忽略 `--quantization-config.moe.activation`。本 PR 在构造期把解析出的 MoE activation key 映射为 MegaMoEV2 的 quant：未设置 / `mxfp8` → `a8w4`（默认不变），`mxfp4` → `a4w4`，其他值（含 `null`）启动即报错；投机解码的 draft（DSpark / MTP）始终保持 A8W4。quant 同时进入 runtime 缓存键与 slot-group 键，并决定 fixed-slot 计划的 `a_dtype`；amd_kernels 的 `fused_ep8`（仅 MXFP8）对 A4W4 层自动关闭。作者报告在 PD 部署的 P 实例上开启 A4W4 后 TTFT 均值 -12.3%、p90 -16.2%，ITL 不变。

## 2. 背景与动机 (Background & Motivation)

- 在 MI355X 上，DeepSeek-V4.1-Flash 的 PD 分离部署中，P（prefill）实例每个 step 有大量时间花在 routed experts 上。AITER `MegaMoEV2` 支持把激活量化为 MXFP4（`quant="a4w4"`，权重本来就是 MXFP4），派发的激活字节约减半，GEMM1 以 FP4×FP4 执行。
- `--quantization-config.moe.activation` 是 vLLM 文档化的"覆盖预量化 checkpoint 的 MoE 激活格式"入口；DeepSeek-V4 的 MXFP4 FusedMoE 路径已经通过 `resolve_default_moe_activation_key(kMxfp8Dynamic)` 遵循它（已在 `upstream/main` 的 `vllm/models/deepseek_v4/quant_config.py`、`deepseek_v41/quant_config.py` 中确认），唯独 MegaMoE 路径忽略。
- AITER 依赖：作者称 staged route 自 ROCm/aiter#4980（v0.1.26）支持 a4w4，fused small/large route 自 ROCm/aiter#8623（v0.1.31）支持，main 的 pin 为 v0.1.32，无需 bump。本地 aiter 0.1.31.post1 源码已确认：`MegaMoEV2.__init__` 接受 `quant in ("a4w4","a8w4")`，`build_mega_moe_bundle_plan(a_dtype=...)` 接受 `"fp4"/"fp8"`，`FUSED_QUANTS = ("a8w4", "a4w4")`，且有 V4.1-Flash EP2/EP4/EP8 与 V4-Pro 的 a4w4 tune 函数。
- 前置 PR：#67584（MegaMoE small/large/staged route，已合入）。设计上作者选择复用量化配置入口而非新 env var（`VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4`），与 #67529 / #72541 把 MXFP4 激活 env var 迁移到该入口的方向一致。默认保持 A8W4（opt-in）。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/models/deepseek_v4/amd/mega_moe.py` (+34 -9) | 新增 `_MEGA_MOE_QUANTS` 映射；构造期按 `model_tag` 区分 target / draft 解析 activation，写入 `self.quant`；`MegaMoEV2(quant=self.quant)`；`_uses_fixed_slot` 传 `a_dtype`；`_slot_group_key()` 增加 `quant` 并被 `get_runtime` 缓存键复用 |
| `vllm/models/deepseek_v41/amd/akr_experts.py` (+2) | `post_load` 对 `experts.quant != "a8w4"` 的层不挂 `fused_ep8` |
| `tests/models/test_deepseek_v4_aiter_mega_moe.py` (+80 -8) | 抽出 `_record_mega_moe_v2` 辅助函数；新增 4 个 cpu_test：quant 选择、draft 保持 a8w4、非法值拒绝、A4W4 层不走 `fused_ep8` |
| `vllm/config/kernel.py` (+2 -1) | `aiter_mega_moe` 文档字符串补充激活说明 |
| `docs/features/quantization/online.md` (+10) | 新增 MegaMoE A4W4 用法段落与示例命令 |
| `docs/features/amd_kernels.md` (+3 -2) | `fused_ep8` 需要 MXFP8 激活的说明 |

### 3.2 架构 / 流程图

构造期 quant 选择与运行期分发：

```mermaid
flowchart TD
    A[DeepseekV4MoE 构造<br/>use_mega_moe=True] --> B[DeepseekV4AiterMegaMoEExperts.__init__]
    B --> C{model_tag == backbone?}
    C -- 是（target） --> D[resolve_default_moe_activation_key<br/>kMxfp8Dynamic]
    C -- 否（dspark_head / eagle_head ...） --> E[kMxfp8Dynamic]
    D --> F{在 _MEGA_MOE_QUANTS 中?}
    E --> F
    F -- mxfp8 --> G[self.quant = a8w4]
    F -- mxfp4 --> H[self.quant = a4w4]
    F -- null / 其他 --> X[ValueError 启动失败]
    G --> I[_slot_group_key 含 quant<br/>按 quant 分组计数 large_m_state_slots]
    H --> I
    I --> J[finalize_weights<br/>_uses_fixed_slot: a_dtype=fp4/fp8]
    J --> K[首次 forward: get_runtime<br/>MegaMoEV2 quant=self.quant]
```

amd_kernels `fused_ep8` 与 MegaMoE 的关系：

```mermaid
flowchart LR
    P[akr_experts.post_load] --> Q{fuse_shared_expert?<br/>swiglu_limit?<br/>quant != a8w4?}
    Q -- 任一不满足 --> R[experts.akr = None<br/>日志: fused_ep8 off]
    Q -- 全部满足 --> S[experts.akr = FusedEp8]
    T[forward] --> U{akr 且 decode 行数 <= MAX_ROWS}
    U -- 是 --> V[fused_ep8 MXFP8]
    U -- 否 --> W[MegaMoEV2 a8w4/a4w4]
    R -.-> W
```

### 3.3 关键实现细节

- **映射表**：`_MEGA_MOE_QUANTS = {kMxfp8Dynamic: "a8w4", kMxfp4Dynamic: "a4w4"}`。`QuantKey` 是 `frozen` dataclass，可作 dict key；CLI 字符串 `mxfp4` 经 `QUANT_KEY_NAMES` 解析为 `kMxfp4Dynamic`，匹配成立。
- **target / draft 判定**：`from vllm.compilation.backends import model_tag` 在 `__init__` 内执行，读到的是构造时刻的模块全局值。V2 runner 中 DSpark draft 在 `set_model_tag("dspark_head")` 下构建，MTP / Eagle 走 `load_eagle_model` 的 `set_model_tag("eagle_head")`；target 在默认 `"backbone"` 下构建。代码树中已无 V1 spec-decode 路径，因此所有 draft 都会命中非 backbone 分支。
- **override 来源**：`resolve_default_moe_activation_key` → `user_activation_override("moe", get_current_vllm_config_or_none())`：若当前有 `layer_target_spec_scope` 设置的 per-layer spec 则用它，否则读全局 `quantization_config.moe`。MegaMoE 层不经过 `get_quant_method()`，生产中只会命中全局分支。
- **缓存键**：`get_runtime` 键改为 `(cpu_group id, device, max_tok_per_rank, *_slot_group_key())`，键内容与原先等价外加 `quant`。由此 MTP draft（与 target 同 shape）在 A4W4 下获得独立 runtime 和独立的 slot 计数（作者已在 Limitations 中说明需要额外一份 workspace）。
- **fixed-slot 计划**：`build_mega_moe_bundle_plan(..., a_dtype="fp4"|"fp8")`。aiter 源码中 `fixed_slot_dispatch` 只取决于 `mtpr / world_size / experts_per_rank`，传入 `a_dtype` 保证与 `MegaMoEV2` 内部 `_a_dtype` 一致，没有副作用。
- **行为变化**：`aiter_mega_moe` 下 `moe.activation` 设为 `mxfp8/mxfp4` 以外的值（含 `null`）以前被忽略，现在启动报错。

## 4. 涉及的技术原理 (Technical Principles)

- **MXFP4 / MXFP8（OCP Microscaling）**：每 32 个元素共享一个 E8M0 scale。MXFP4 元素为 E2M1（4 bit），MXFP8 为 E4M3（8 bit）。A8W4 表示激活 MXFP8、权重 MXFP4；A4W4 表示两者都是 MXFP4。gfx950 的 scaled MFMA 原生支持 FP4×FP4，A4W4 让 GEMM1 吞吐更高，dispatch 的数据量也约减半，代价是激活精度下降（作者在高斯输入上测得 A4W4 相对 A8W4 的相对 L2 为 0.179，cosine 0.984）。
- **AITER MegaMoE（`MegaMoEV2`）**：把 EP dispatch、GEMM1+SwiGLU、GEMM2、combine 融合成 FlyDSL 持久 kernel，运行在 MoRI EPv1 shmem 上。按 token 数分为 staged / small-input / large-input 三条 route。MegaMoEV2 持有大块对称堆缓冲，所以同 shape 的所有层共享一个实例，每次调用时重新绑定该层的权重。
- **激活量化在 kernel 内完成**：MegaMoEV2 接收 BF16 hidden states，自行量化成 `_a_dtype`。因此切换 quant 只需改构造参数，不涉及 vLLM 侧的 pre-quant 逻辑。
- **投机解码 draft 的精度**：draft 的激活精度直接影响 acceptance length。本 PR 让 draft 保持 checkpoint 自带的 MXFP8，只对 target 做 A4W4。
- **PD 分离下的收益位置**：P 实例 prefill 的大 batch 主要走 large-input route，MoE 耗时占比高，A4W4 的收益在 TTFT 上体现；D 实例未改动，所以 ITL 不变。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 截至本次 review，PR 没有人工评论或 review，只有 mergify 的文档预览链接。已请求的 reviewer 包括 @tjtanaa、@hongxiayang、@mgoin、@robertgshaw2-redhat 等 15 人，状态为 REVIEW_REQUIRED。
- PR 描述较完整：单测的 before/after 失败对照、aiperf 原始输出、lm-eval 原始输出都附上了。作者也主动披露了两点：端到端与精度测试用的是"等效的本地 env 开关"而非本分支的 flag，PD 精度测试没有 A8W4 对照臂。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 生产 flag 路径无测试覆盖 | Medium | 见 §7 ⚠️【测试】单测走 per-layer targets 注入 |
| AMD 硬件 CI 未在本 PR 上运行 | Medium | 见 §7 ⚠️【测试】MI355 集成步骤未跑 |
| A4W4 精度 | Medium | 只在 V4.1-Flash 上验证；聚合部署 GPQA -0.88 pp（95% CI 跨 0）；opt-in 可接受 |
| fused shared expert 与 A4W4 叠加 | Low | 见 §7 📝【设计】 |
| target/draft 判定依赖编译 tag | Low | 见 §7 📝【可维护性】 |
| 兼容性：`moe.activation` 非法值从"忽略"改为"报错" | Low | 已在 PR 中声明；有部署脚本传其他值时会启动失败 |
| 性能数据可复现性 | Low | 见 §7 📝【性能】 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 测试 | — | 2 | — |
| 设计 | — | — | 1 |
| 可维护性 | — | — | 1 |
| 注释/文档 | — | — | 1 |
| 性能 | — | — | 2 |

---

**⚠️【测试】新单测通过 per-layer `targets` 注入 override，没有覆盖 CLI flag 实际走的全局 `quantization_config.moe` 路径** `[已验证]`

- **问题**: 4 个新测试（`tests/models/test_deepseek_v4_aiter_mega_moe.py:423-470`）都用 `layer_target_spec_scope(QuantSpec(activation=...))` 设置 override，`_make_experts` 传入的 `vllm_config` 是 `SimpleNamespace`，也没有 `set_current_vllm_config`。在 `user_activation_override` 中，ContextVar 非空时直接返回 per-layer spec，不会去读 `get_current_vllm_config_or_none().model_config.quantization_config.moe`。而 PR 描述自己说明 MegaMoE 层"不经过 `get_quant_method()`，per-layer `targets` 到不了它们"，也就是说测试用的注入方式恰好是生产中不会出现的那一条。PR 的 "Not covered yet" 也承认端到端只跑了本地 env 开关，没有跑本分支的 flag。
- **影响**: `--quantization-config.moe.activation mxfp4` → `QuantizationConfigArgs` → `vllm_config` → MegaMoE 构造这条链路完全没有测试。如果构造时 current vllm config 未设置、`QuantizationConfigArgs` 被包装或替换（例如 draft 的 `apply_draft_overrides`、model_config 的后处理），或者 `moe` spec 字段名变化，flag 都会静默失效，target 继续跑 A8W4，不报错也没有日志，单测仍然全绿。
- **行动**: 建议作者补一个测试，在 `set_current_vllm_config` 下构造带 `QuantizationConfigArgs(moe=QuantSpec(activation="mxfp4"))` 的 vllm_config（或用 `EngineArgs` 解析 CLI 字符串），断言 `experts.quant == "a4w4"`；并在 PR 中补一次用本分支 flag 的最小端到端冒烟（启动日志 + 少量请求）。

**⚠️【测试】`:amd: (MI355) DeepSeek V4 MoE Integration` 步骤未在本 PR 上运行** `[已验证]`

- **问题**: `gh pr checks` 只有 pre-commit、DCO、readthedocs、mergify，没有 Buildkite 结果（PR 没有 `ready` 标签）。本 PR 改动的 `vllm/models/deepseek_v4/amd/`、`vllm/models/deepseek_v41/amd/`、`tests/models/test_deepseek_v4_aiter_mega_moe.py` 都在该 AMD 步骤（`.buildkite/test-amd.yaml` / `test_areas/kernels.yaml`）的 `source_file_dependencies` 中。作者给出的单测结果来自 CPU-only 容器（用 `sitecustomize` 伪装 gfx950）和本地单卡 MI355X，硬件相关的 deselected/skipped 用例没有在 CI 上跑过。
- **影响**: 需要 MI355X + amd-kernels 的 21 个 deselected / 22 个 skipped 用例（包括 `fused_ep8`、真实 aiter import 路径）在合入前没有 CI 证据。`_uses_fixed_slot` 的 `a_dtype` 参数在单测中被 monkeypatch 掉，只有真实 aiter 才会执行到。
- **行动**: 建议作者请 maintainer 加 `ready` 标签，或手动触发 AMD MI355 DeepSeek V4 MoE Integration 步骤，并在 PR 中贴出通过结果。

**📝【设计】fused shared expert 打开时，shared expert 的激活也会变成 A4W4，PR 未说明也未验证** `[已验证]`

- **问题**: `fuse_shared_expert=True`（`resolve_layer_fused_shared_expert(..., moe_backend="aiter_mega_moe")` 为真）时，shared expert 被 requant 成 MXFP4 后作为每个 rank 的一个额外 local expert，与 routed experts 共用同一个 `MegaMoEV2(quant=self.quant)`（`mega_moe.py:251-261`、`load_shared_expert`）。A4W4 因此同时作用于 shared expert 的输入。PR 的精度测试、文档、Limitations 都只讨论 routed experts；作者的 P 配置是否启用了 fused shared expert 也没有写明。
- **影响**: shared expert 每个 token 都参与计算，对精度的影响通常比 routed experts 大。用户同时打开 fused shared expert 和 `mxfp4` 时，精度可能低于 PR 报告的数字。
- **行动**: 建议作者在 PR 和 `online.md` 中注明 fused shared expert 也会以 A4W4 运行，说明精度数据对应的 shared expert 配置；如果没有验证过，可以考虑在该组合下报错或给出 warning。

**📝【可维护性】target/draft 判定依赖 `model_tag == "backbone"`，且选中的 quant 没有任何启动日志** `[已验证]`

- **问题**: `mega_moe.py:245-255` 借用 torch.compile 的 `model_tag` 全局变量区分 target 和 draft。目前所有 V2 speculator 都在非 backbone tag 下构建 draft，DSv4 target 也没有在其他 tag 下构建，所以当前行为正确。但这是对编译缓存 tag 的隐式复用，构造期也没有 log 出最终 quant（作者的本地开关会打印 `MegaMoE: target activation quant a4w4`，本分支没有）。
- **影响**: 将来如果有封装（例如 VL wrapper 或新 speculator）改变了 target 的构建 tag，或者某个 draft 在 backbone tag 下构建，A4W4 会静默失效或误用到 draft 上，用户只能通过性能变化才能察觉。
- **行动**: 建议作者在构造期加一行 `logger.info_once`（例如 "AITER MegaMoE activation quant: a4w4 (target) / a8w4 (draft)"），并在注释中写明依赖 `set_model_tag` 约定；更稳妥的做法是显式传入 is_draft 信息。

**📝【注释/文档】`null` 被拒绝时错误信息显示为 "got None."** `[已验证]`

- **问题**: `quant_key_name(None)` 返回 `None`，所以 `--quantization-config.moe.activation null` 的报错是 "... mxfp8 (default) or mxfp4, got None."（`mega_moe.py:256-260`）。同仓库 `_aiter_deferred_activation_key` 对同一情况显示的是 `"null (BF16)"`。
- **行动**: 建议作者在 `activation is None` 时输出 `null (BF16)`，与 oracle 的报错保持一致。

**📝【性能】端到端 A/B 不是本分支，两臂软件栈也不完全相同** `[已验证]`（影响 `[推测]`）

- **问题**: PR 中的 TTFT -12.3% / -16.2% 可以追溯到附带的 aiperf 原始输出，但 A4W4 臂用的是本地 env 开关，对照臂是"同一本地栈的更晚构建，多 4 个补丁"（2 个 env-gated 已关闭，2 个只影响 D 的 prefill-mode 行），每臂只跑了 1 次，且先跑 A4W4。同配置两次 A8W4 运行的 p90 TTFT 噪声为 0.6%，远小于报告的提升，所以结论方向大概率成立，但数字不能由 reviewer 直接复现。
- **行动**: 建议 review 时追问能否用本分支 flag、同一构建重跑一组 A/B（至少 p90 TTFT），或者把对照臂额外补丁的 commit 列出来。

**📝【性能】A4W4 下 `fused_ep8` 关闭，但 `akr_serial_shared` 仍为 True** `[推测]`

- **问题**: `akr_moe.post_load` 只要 MoE-block route 开着，就对所有 `use_mega_moe` 模块设置 `akr_serial_shared = True`（shared expert 在小 step 中改为串行执行），这与 `fused_ep8` 是否挂载无关。A4W4 层失去 `fused_ep8` 后，小 step 既用不上 fused route，也失去了 shared expert 的 aux stream overlap。
- **影响**: 在聚合部署（amd_kernels on + A4W4）的 decode 小 step 上可能出现未量化的性能回退。PD 的 P 实例不开 amd_kernels，不受影响。
- **行动**: 建议作者确认在 `fused_ep8` 未挂载的层上是否还需要串行 shared expert；如果不需要，可以只在 `experts.akr is not None` 时设置。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

改动小、范围收敛：只在 ROCm gfx950 的 `aiter_mega_moe` 路径上生效，默认行为不变，quant 正确进入 runtime 缓存键和 slot 分组键，`fused_ep8` 的关闭判断也合理，AITER 侧符号已对照源码确认存在。合入前需要补两项：一是覆盖 CLI flag 实际走的全局 `quantization_config.moe` 路径的测试，以及一次用本分支 flag 的端到端冒烟；二是 AMD MI355 集成 CI 的通过记录。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/models/test_deepseek_v4_aiter_mega_moe.py:423-432` — ⚠️ comment

```text
All four new tests inject the override through `layer_target_spec_scope(...)`, i.e. the per-layer `targets` ContextVar, which `user_activation_override` returns before it ever reads `quantization_config.moe` from the current VllmConfig. As the PR description notes, MegaMoE layers are not built through `get_quant_method()`, so in production the CLI flag only reaches them via the global spec, and that path is not exercised here (the e2e runs also used a local switch). Could you add a test that builds the experts under `set_current_vllm_config` with `QuantizationConfigArgs(moe=QuantSpec(activation="mxfp4"))` and asserts `quant == "a4w4"`, plus a short smoke run with this branch's flag?
```

**C2** `vllm/models/deepseek_v4/amd/mega_moe.py:251-261` — ⚠️ comment

```text
When `fuse_shared_expert` is on, the shared expert is one extra local expert of the same `MegaMoEV2(quant=self.quant)`, so `mxfp4` also runs the shared expert's activations as A4W4. The accuracy data, docs and Limitations only discuss routed experts, and it is not stated whether the P instances used the fused shared expert. Could you document this in `online.md` (and say which shared-expert setup the accuracy numbers used), or warn/reject this combination if it has not been validated?
```

**C3** `vllm/models/deepseek_v4/amd/mega_moe.py:245-255` — ⚠️ comment

```text
Target vs draft is decided by `model_tag == "backbone"`, which reuses the torch.compile cache tag as a role signal. It is correct with today's speculators, but nothing is logged, so if a future wrapper builds the target under another tag, A4W4 would silently turn off with no visible signal. Consider adding a `logger.info_once` with the selected quant (target/draft) at construction, and a comment that this relies on the `set_model_tag` convention. Minor: with `activation: null` the error below reads "got None."; "null (BF16)" would match the oracle's message.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
This PR makes aiter_mega_moe honour --quantization-config.moe.activation: mxfp4 selects MegaMoEV2 a4w4 for the target, drafts keep a8w4, the quant correctly joins the runtime and slot-group keys, and fused_ep8 declines A4W4 layers. Before merge, please add a test that drives the global quantization_config.moe path the CLI flag actually uses (current tests inject a per-layer targets spec), run a short smoke with this branch's flag, and get the MI355 DeepSeek V4 MoE Integration step green. Documenting that a fused shared expert also runs A4W4 would help. Approve after these.
```
