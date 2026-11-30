---
pr: 69179
repo: vllm-project/vllm
head_sha: d1544bc1b86ac2d35d3835bdc19fd1204f7610db
verdict: needs-work
reviewed_at: 2026-11-30T06:14:51Z
skill: vllm-rocm-pr-review
---

# PR #69179: [ROCm][MoE] Support MiniMax MXFP4 checkpoints in the AITER Triton W4A16 backend

> **Author**: @ZhengGong-amd | **State**: OPEN | **Date**: 2026-11-21
> **Branch**: `rocm-aiter-w4a16-swigluoai-uninterleave` → `main` | **Labels**: rocm, minimax
> **Changes**: +264 -5 lines across 2 files | **ROCm 相关性**: 完全相关（AITER Triton MXFP4 W4A16 MoE 后端，gfx942/gfx950/gfx1250 专属）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

在 MI300X/MI325X（gfx942）上用 `VLLM_ROCM_USE_AITER=1 --moe-backend aiter` 跑 MiniMax 的 MXFP4 checkpoint 时，加载阶段会直接报错：`AiterW4A16ExpertsMonolithic` 既不接受 MiniMax 的路由方式（`RoutingMethodType.MiniMax2`，即 routing method 7），也不接受 MiniMax-M3 的 `SWIGLUOAI_UNINTERLEAVE` 激活。本 PR 只放开这两道门：MiniMax2 走和 DeepSeekV3（MiMo-V2.6）相同的 aiter flat top-k `score_mode="sigmoid"` 路由；`SWIGLUOAI_UNINTERLEAVE` 直接用 experts 基类里已有的 `ApplyMoEActivationConfig`（clamp / alpha / beta，先取量化配置，没有再取模型配置），并映射到 aiter fused swiglu 的 `alpha` / `limit` / `swiglu_add_residual`。另外新增一个层级数值测试，和 fp32 参考实现做对比。

## 2. 背景与动机 (Background & Motivation)

- AMD 的部署 recipe 默认带 `VLLM_ROCM_USE_AITER=1` 和 `--moe-backend aiter`。gfx942 上 `aiter` 后端的候选里，只有 Triton `moe_gemm_a16w4`（`AITER_TRITON_MXFP4_BF16`）的设备门放行 gfx942（CK 的 `AiterMxfp4Experts` 只在 gfx950 上跑 MXFP4），所以它一拒绝，整个 `--moe-backend aiter` 就失败。
- 不加 flag 时这些 checkpoint 会落到 `EMULATION`。按作者的数据，decode 速度不到本 PR 的三分之一。
- aiter kernel 本身已经能跑这两种配置：MiniMax 的路由就是"sigmoid + correction bias 后 top-k，再按 scaled-sum 归一化"，#58262 为 MiMo-V2.6 打开的 flat top-k sigmoid 路径完全适用；oracle 的 `convert_weight_to_mxfp4_moe_kernel_format` 对 `AITER_TRITON_MXFP4_BF16` 一律把 packed `[all gates | all ups]` 交织成 `[g0,u0,g1,u1,…]`，所以 packed 的 `SWIGLUOAI_UNINTERLEAVE` 权重到 kernel 时已经是交织格式。
- 第二轮提交（b82578b8f4）回应了 @okorzh-amd 的 review：初版只读 `quant_config`，缺 clamp 时不做 clamp、缺 alpha 时用 1.0、`beta=None` 时仍保留 residual。现在改为读 `self.activation_config`，缺 limit 直接拒绝，beta 只接受 0/1。
- 作者另外指出，大 M（>~1000 token/call）时 gfx942 上 generic Triton lowering 比 `triton_unfused` 慢，要靠 ROCm/aiter#6908 / #7965 的 gfx942 Gluon kernel 补上，vLLM 侧不需要改。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a16_moe.py` (+32 −5) | ① `aiter_triton_kernel_w4a16_moe_forward` 新增 `activation_config` 参数，`SWIGLUOAI_UNINTERLEAVE` 分支从中取 alpha/limit/residual 并加三条 assert；② `__init__` 的 renormalize 集合、`_supports_routing_method` 加 `MiniMax2`；③ `_supports_activation` 加 `SWIGLUOAI_UNINTERLEAVE`；④ `apply()` 中 MiniMax2 与 DeepSeekV3 同走 `score_mode="sigmoid"`，并转发 `self.activation_config` |
| `tests/models/quantization/test_minimax_w4a16_aiter.py`（新增 232 行） | 单层 MoE：MXFP4 量化 → oracle 转换 → `AiterW4A16ExpertsMonolithic.apply_monolithic`，对比 fp32 反量化参考（MiniMax 路由 + SwiGLU-OAI/SILU）；4 个参数化用例 + 1 个缺 clamp limit 的负例；只在 ROCm + aiter 环境运行 |

### 3.2 架构 / 流程图

后端选择与前向路径（gfx942，`--moe-backend aiter`）：

```mermaid
flowchart TD
    A[MiniMax MXFP4 checkpoint<br/>routing=MiniMax2<br/>act=SILU 或 SWIGLUOAI_UNINTERLEAVE] --> B{select_mxfp4_moe_backend}
    B -->|aiter 候选: CK AITER_MXFP4_BF16| C[gfx942 上设备门拒绝]
    B -->|AITER_TRITON_MXFP4_BF16| D{AiterW4A16ExpertsMonolithic<br/>is_supported_config}
    D -->|PR 前: 拒绝 routing 7 / UNINTERLEAVE| E[ValueError 加载失败]
    D -->|PR 后: 放行| F[oracle 权重转换<br/>packed gate/up → 交织]
    F --> G[apply: score_mode=sigmoid<br/>需要 e_score_correction_bias]
    G --> H[aiter routing<br/>sigmoid+bias 选 top-k<br/>renorm × routed_scaling_factor]
    H --> I{activation}
    I -->|SILU| J[alpha 取自 quant cfg，默认 1.0<br/>不加 residual]
    I -->|SWIGLUOAI_UNINTERLEAVE| K[activation_config:<br/>alpha / clamp_limit 必填 / beta∈0,1 → residual]
    J --> L[moe_gemm_a16w4 GEMM1 + fused swiglu]
    K --> L
    L --> M[moe_gemm_a16w4 GEMM2 + scatter]
```

激活参数的解析链（`ApplyMoEActivationConfig.from_configs`）：

```mermaid
graph LR
    Q[FusedMoEQuantConfig<br/>gemm1_clamp_limit / gemm1_alpha / gemm1_beta] -->|优先| R[ApplyMoEActivationConfig]
    MC[FusedMoEConfig<br/>swiglu_limit / swiglu_alpha / swiglu_beta] -->|回退| R
    R -->|PR 新增: UNINTERLEAVE 分支| W16[AiterW4A16 forward]
    Q -.->|仍然只读 quant cfg| W4[AiterW4A4 forward<br/>gfx1250 孪生后端]
```

### 3.3 关键实现细节

- **路由**：`MiniMax2` 并入 DeepSeekV3 分支，断言 `e_score_correction_bias` 存在，错误信息改用 `routing_method.name`。`renormalize=True`，`routed_scaling_factor` 交给 aiter routing（`scale`）。gfx942 上 MiniMax-M3 的 AMD 模型用 `RoutedScaleMode.OUTPUT`，router 的 scaling factor 被设为 1.0、由 runner 在输出上乘，不会重复缩放（`layer.py` 已处理）。
- **激活**：`SWIGLUOAI_UNINTERLEAVE` 时：
  - `assert activation_config.clamp_limit is not None`，与 `apply_moe_activation` 参考实现一致；
  - `assert beta in (0.0, 1.0)`，因为 aiter fused swiglu 只能表达 `up` 或 `(up+1)`；
  - `swiglu_add_residual = beta == 1.0`。
- **SILU / SWIGLUOAI 分支保持原样**：仍从 `quant_config` 取 alpha/limit（SWIGLUOAI 缺 limit 时默认 7.0）。
- **权重布局**：不需要改。oracle 对该后端无条件交织 gate/up（含 scale 与 bias）。
- **测试**：`EXPERTS=32, TOP_K=4, HIDDEN=512, INTERMEDIATE=384, TOKENS=37`，up 半边乘 3 让 gate/up 混淆可见，相对 L2 误差阈值 0.02；负例断言缺 limit 时抛 `AssertionError("requires gemm1_clamp_limit")`。
- **默认路径变化（作者声明）**：只有 `--quantization-config '{"moe":{"activation":null}}'`（请求 BF16 激活）且不带 `--moe-backend` 时，gfx942 auto 选择从 `EMULATION` 变为本 kernel。Quark checkpoint 的默认（MXFP4 激活请求）仍走 `EMULATION`。

## 4. 涉及的技术原理 (Technical Principles)

- **MXFP4 W4A16 MoE**：权重是 OCP MX FP4（e2m1，32 元素共享一个 e8m0 scale），激活保持 BF16。GEMM 内对权重在线反量化，只省 HBM 带宽，不省激活量化开销，所以收益主要在带宽受限的 decode（小 M）。
- **MiniMax2 路由**：`sigmoid(logits) + bias` 用来选 top-k，权重用未加 bias 的 sigmoid 分数，归一化后乘 `routed_scaling_factor`。和 DeepSeekV3 的区别只是不分组（`num_expert_group` 为空），aiter flat top-k 的 `score_mode="sigmoid"` 原生支持。
- **SwiGLU-OAI 的两种布局**：gpt-oss 的 `SWIGLUOAI` 存交织的 gate/up，MiniMax-M3 的 `SWIGLUOAI_UNINTERLEAVE` 存拼接的 `[gates; ups]`，两者数学相同：`gate.clamp(max=L) * sigmoid(α·gate) * (up.clamp(±L) + β)`。aiter 的 fused swiglu epilogue 读交织布局，所以要靠加载时重排。
- **Monolithic experts**：kernel 自己根据 `router_logits` 做路由（不经过 vLLM router 的 `select_experts`），所以路由语义全由 `score_mode`/`renorm`/`bias` 参数决定。这也是这类后端要显式白名单 `RoutingMethodType` 的原因。
- **小 M / 大 M 的性能分界**：Triton `moe_gemm_a16w4` 的 generic lowering 在 gfx942 上 M 大时 tile 利用率不如 `triton_unfused`，所以 prefill（大 M）吃亏、decode（小 M）占优。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@okorzh-amd**（inline，`aiter_mxfp4_w4a16_moe.py:276`）指出初版的 `SWIGLUOAI_UNINTERLEAVE` 只读 `quant_config`：
  - 缺 `gemm1_clamp_limit` 时不做 clamp；
  - 缺 `gemm1_alpha` 时 alpha=1.0；
  - `gemm1_beta=None` 时仍加 residual，而参考实现把 None 视为 beta 0；
  - 其他后端对该激活都要求提供 limit；
  - 例如 generic mxfp4 method 只转发 limit，就会静默用 alpha 1.0 跑。
- **作者回应**：已复现并在 b82578b8f4 修复。改为读 `apply_moe_activation` 同源的解析结果、拒绝缺 limit、把 beta 0/1 映射到 residual 标志，并补了"参数来自模型配置""无 residual""缺 limit"三个用例，这些用例在旧 head 上都会失败。本报告的孪生后端 finding 正是这条讨论的延伸。
- claude[bot] 因 fork PR 没有执行自动 review。CI 只有 pre-commit / DCO 等轻量检查，**没有 Buildkite（含 AMD）运行记录**。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 孪生 W4A4 后端仍只读 quant cfg | Medium | 见 §7 ⚠️【正确性】孪生后端未同步 |
| 测试覆盖：AMD CI 未运行，单测只覆盖小 M | Medium | 见 §7 ⚠️【测试】 |
| 打开 fused shared expert 时的组合 | Medium | 见 §7 ⚠️【正确性】fused shared expert（推测） |
| prefill 性能取舍 | Low | 大 M 下为 `triton_unfused` 的 0.57x–0.83x、TTFT +4%–33%，见 §7 📝【性能】 |
| MiniMax-M2.7 GSM8K 低 0.5 分（Welch p=0.001） | Low | 作者解释为舍入路径差异，层级误差更接近 fp32（0.29% vs 0.41%）；GPQA 在波动范围内 |
| gfx950/gfx1250 可达但未验证 | Low | 见 §7 📝【兼容性】 |
| 配置错误以 forward 时 assert 报出 | Low | 见 §7 📝【可维护性】 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 正确性 | — | 2 | — |
| 测试 | — | 1 | — |
| 性能 | — | — | 1 |
| 兼容性 | — | — | 1 |
| 可维护性 | — | — | 1 |

---

**⚠️【正确性】孪生后端 `AiterW4A4ExpertsMonolithic` 仍只读 `quant_config`，存在本 PR 刚修掉的同一类静默错误** `[已验证]`

- **问题**：本 PR 让 W4A16 的 `SWIGLUOAI_UNINTERLEAVE` 改读 `self.activation_config`（`aiter_mxfp4_w4a16_moe.py:276-288`）。但同目录的 `aiter_mxfp4_w4a4_moe.py`（gfx1250，同样支持 `MiniMax2` 和 `SWIGLUOAI_UNINTERLEAVE`、同样调 aiter fused swiglu）在 `aiter_triton_kernel_w4a4_moe_forward` 里仍然有三处只看 `quant_config` 的逻辑：
  - limit：`quant_config.gemm1_clamp_limit`，缺省时用 7.0；
  - alpha：`quant_config.gemm1_alpha`，缺省时用 1.0；
  - residual：`swiglu_add_residual = not is_silu and quant_config.gemm1_beta == 1.0`。
- **影响**：触发条件是 gfx1250 + MiniMax-M3 类模型（`SWIGLUOAI_UNINTERLEAVE`）+ 只转发 clamp limit 的量化方法（@okorzh-amd 举的 generic mxfp4 method）。这种情况下会静默用 alpha 1.0 而非 1.702、丢掉 `(up+1)` residual，输出数值错误且没有任何报错。两个孪生后端对同一组模型参数给出不同语义。
- **行动**：建议作者在 W4A4 里做同样的 `activation_config` 改造（顺便统一 assert 文案），或者在 PR 描述里明确作为 follow-up 并开 issue 跟踪。

**⚠️【测试】新测试尚未在 AMD 硬件上跑过，且只覆盖小 M（37 token）路径** `[已验证]`

- **问题**：
  - 新测试带 `skipif(not is_aiter_found_and_supported())`，只在 ROCm 上执行，对应 `.buildkite/test-amd.yaml` 的 ":amd: (MI300) Quantized Models"（`optional: true`）。本 PR 的 checks 里只有 pre-commit / DCO / readthedocs，没有任何 Buildkite 运行。
  - 该 job 的 `source_file_dependencies` 不含 `vllm/model_executor/layers/fused_moe/`，以后只改 `aiter_mxfp4_w4a16_moe.py` 的 PR 不会触发这个测试。
  - 单测 `TOKENS=37`（`test_minimax_w4a16_aiter.py:28`），只走小 M 的 tile 配置。PR 自己的数据表明 >~1000 token/call 时 kernel 行为（以及将来 aiter#7965 换上的 Gluon 路径）不同，大 M 数值没有单测兜底。
- **影响**：数值正确性目前只有作者本地 MI325X 的结果作为证据。合入后 aiter 升级或 Gluon kernel 替换导致的大 M 回归，不会被 CI 捕获。
- **行动**：建议作者请 maintainer 加 `ready` 并跑一次 MI300 Quantized Models（贴出通过记录）；给参数化加一个大 M 用例（例如 `TOKENS=2048`）；可考虑把 `fused_moe/experts/aiter_mxfp4_w4a16_moe.py` 加进该 job 的依赖，或把测试放到 `tests/kernels/moe/` 下，那里的 AMD job 已依赖 `fused_moe/`。

**⚠️【正确性】MiniMax-M3 打开 fused shared expert 时，monolithic kernel 可能静默丢掉 shared expert** `[推测]`

- **问题**：MiniMax-M3 的 AMD 模型（`vllm/models/minimax_m3/amd/model.py`）在 `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1` 且非 EP 时，会把 shared expert 折叠成第 E 个 routed expert 槽位。gfx942 上（`use_aiter_moe_fse=False`）注释说"FSE 走 vLLM top-k bias router 追加"，但 monolithic 路径（`moe_runner.py` 的 `forward_monolithic`）不调用 `select_experts`，`prepare_monolithic_logits` 只是原样返回 E 列 logits，aiter routing 无从选中 shared 槽位。我没有找到 monolithic experts 拒绝 `num_fused_shared_experts > 0` 的检查。本 PR 之前 MiniMax-M3 根本进不了这个 kernel，所以这个组合是新暴露的。
- **影响**：如果推测成立，触发条件是 gfx942 + `VLLM_ROCM_USE_AITER=1` + `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1` + `--moe-backend aiter` + MiniMax-M3 MXFP4。此时 shared expert 的贡献被静默丢弃，精度下降但不报错。另外 `is_shared_expert_quant_fse_compatible` 是否已对这类 Quark checkpoint 关闭 FSE 我没有确认。
- **行动**：建议 review 时追问作者是否在 FSE=1 下验证过 MiniMax-M3；若不支持，作者应当在 `is_supported_config` 中拒绝 fused shared expert 配置，或在模型侧对 monolithic 后端关闭 FSE。

**📝【性能】prefill 取舍与 aiter#7965 依赖应写进使用说明** `[已验证]`

- **问题**：PR 自己给出的数据：
  - 单层在 1100–33000 token/call 时只有 `triton_unfused` 的 0.57x–0.83x；
  - serving 下 TTFT 高 4%–33%，长输入负载吞吐收益缩到 3.5%–6.8%；
  - 带 aiter#7965 后在所有尺寸都领先，但这只是层级计时，没做 serving 验证（作者已注明）。
  - 数字来源可追溯：命令、版本、硬件都写在 PR 描述里，按每组 4 次取中位数。
- **行动**：建议作者在 recipe 或文档里注明：长 prompt / prefill 为主的负载，在 aiter 带上 gfx942 Gluon kernel 前可能更适合 `triton_unfused`；aiter#7965 的收益在 vLLM pin 到包含它的 aiter 版本之前不应视为已交付。

**📝【兼容性】gfx950 / gfx1250 上同样被放行，但只验证了 gfx942** `[已验证]`（影响 `[推测]`）

- **问题**：`_supports_current_device` 对 gfx942/gfx950/gfx1250 都返回真，因此新门槛在三种架构上都生效。
  - gfx950：auto/`aiter` 候选里 CK `AITER_MXFP4_BF16` 排在前面并支持 `SWIGLUOAI_UNINTERLEAVE`，实际选择大概率不变；只有显式 `--moe-backend aiter_triton_mxfp4_bf16` 才会进入。
  - gfx1250：在请求 BF16 激活时，MiniMax 会落到本 kernel。`SWIGLUOAI_UNINTERLEAVE` 走 Gluon a16w4，SILU（MiniMax-M2）走 `_aiter_w4a16_silu_via_a8w4` 回退，两条路径都没有 MiniMax 验证。
- **行动**：建议作者在 PR 描述里说明验证范围只到 gfx942，或补一次 gfx950 显式后端的冒烟测试。

**📝【可维护性】配置错误在第一次 forward 时才以 `assert` 报出** `[已验证]`

- **问题**：`clamp_limit is None` 和 `beta ∉ {0,1}` 两条检查放在 `aiter_triton_kernel_w4a16_moe_forward` 里，也就是每次前向都会走到；`activation_config` 在 `__init__` 就已经确定。
- **行动**：建议作者把这两条检查移到 `AiterW4A16ExpertsMonolithic.__init__`，并用 `ValueError` 代替 `assert`。这样构造期就能给出明确错误，`python -O` 下也不会失效，热路径也少了每步的 Python 判断。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

改动面小、思路正确：路由复用了已在 MiMo 上验证过的 sigmoid flat top-k，激活参数和 `apply_moe_activation` 同源，权重交织由 oracle 保证，层级测试能区分 gate/up 混淆、alpha/residual 错误和 softmax 路由。合入前建议两件事：拿到 AMD CI 对新测试的通过记录（最好加一个大 M 用例）；同步或明确跟踪 W4A4 孪生后端的同类参数问题。fused shared expert 的组合建议在 review 中确认。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a16_moe.py:276-288` — ⚠️ comment

```text
This block now resolves clamp, alpha and beta the same way apply_moe_activation does, which fixes the silent alpha=1.0 / dropped-residual case. The sibling AiterW4A4ExpertsMonolithic (aiter_mxfp4_w4a4_moe.py, gfx1250) also accepts MiniMax2 and SWIGLUOAI_UNINTERLEAVE but still reads only quant_config: limit defaults to 7.0, alpha to 1.0, and the residual is enabled only when gemm1_beta == 1.0. So a quant method that forwards only the clamp limit would run MiniMax-M3 there with the wrong alpha and no (up + 1) residual, with no error. Could you apply the same activation_config handling to the W4A4 path, or note it as a tracked follow-up in the description? (Anchored here because the W4A4 file is not in this diff.)
```

**C2** `tests/models/quantization/test_minimax_w4a16_aiter.py:28` — ⚠️ comment

```text
This test only runs on ROCm, but no Buildkite/AMD job has run on this PR yet. The matching ":amd: (MI300) Quantized Models" job is optional, and it does not list vllm/model_executor/layers/fused_moe/ as a dependency, so later changes to aiter_mxfp4_w4a16_moe.py will not re-trigger it. Also, TOKENS=37 only covers the small-M tile path; your own numbers show the kernel behaves differently above ~1000 tokens per call, and that is the path aiter#7965 will replace. Could you get an MI300 Quantized Models run green on this head and add a large-M case (e.g. TOKENS=2048)? Moving the test under tests/kernels/moe/ would also tie it to the fused_moe dependency.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks, this cleanly opens the AITER Triton W4A16 gates for MiniMax MXFP4: MiniMax2 reuses the proven sigmoid-plus-bias flat top-k path, and SWIGLUOAI_UNINTERLEAVE now takes the same clamp, alpha and beta that apply_moe_activation resolves. Two asks before merge. First, please get the AMD Quantized Models job green on this head, ideally with a large-token case covering the prefill-sized path. Second, please align the W4A4 sibling, which still reads only the quant config for the same activation, or track it as a follow-up. Happy to approve once the CI evidence is in.
```
