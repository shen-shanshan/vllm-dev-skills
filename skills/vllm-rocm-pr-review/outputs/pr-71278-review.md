---
pr: 71278
repo: vllm-project/vllm
head_sha: c153995c34dfd9bf222d1e9199855e8af4f101c3
verdict: needs-work
reviewed_at: 2026-12-09T09:54:11Z
skill: vllm-rocm-pr-review
---

# PR #71278: [ROCm][Perf][MoE] Pack the MXFP4 naive DP dispatch into one all-gather

> **Author**: @llying-001 | **State**: OPEN | **Date**: 2026-12-02
> **Branch**: `llying/rocm-moe-mxfp4-dispatch-pack-main` → `main` | **Labels**: rocm, ready, verified
> **Changes**: +1094 -9 lines across 11 files | **ROCm 相关性**: 完全相关（AITER MXFP4 MoE + naive DP 派发，仅 ROCm gfx950 生效）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
>
> **复审说明**：上次 review 的 head 是 `bc7dfed6f8`（2026-12-07，结论 needs-work）。之后作者在 12-09 把 #71277 的新提交 `f42c2849d7` 合并进来（`c153995c34`）。这个提交回应 #71277 上的 review：在 `test_naive_dp_ep_mxfp4_dispatch.py` 中新增两个对照 AITER 的 GPU 测试，并把该文件加进 AMD CI 的 MI355 FP4/INT4 MoE step。打包相关代码（`mxfp4_dispatch_pack.py`、`naive_dp_ep.py`、`all2all.py`、`envs.py`、`_aiter_ops.py`）和打包测试与上次逐行相同，上次的意见全部保留，行号不变；测试意见补充了 CI 覆盖的情况。
>
> **范围说明**：本 PR 叠在尚未合入的 #71277（MXFP4 naive DP dispatch，提交 `052aa3fb65`）之上，diff 包含 #71277 的全部改动。作者要求只 review 打包相关的提交（`7053d30f4c` + mypy 修复 `817d3a8668`）；12-09 合并进来的 `f42c2849d7` 属于 #71277。本报告的 findings 聚焦这两个提交（打包 kernel、`dispatch_packed`、新 env var、`prepare()` 中的打包分支），#71277 部分只作为上下文描述。

---

## 1. 总结 (Summary)

在 MXFP4 naive DP 派发路径上（#71277：各 DP rank 先把 BF16 激活量化为 MXFP4 再 all-gather），每个 MoE 层每步要 all-gather 四个张量：FP4 激活、e8m0 scale、topk ids、topk weights。RCCL 会把四次 gather 合成一个 grouped collective，但 AITER custom all-gather（#71125 在 FULL cudagraph + 均匀 batch 下恢复的路径）会对每个张量单独启动一个 kernel，每个 kernel 都有一次跨 GPU 同步。本 PR 新增两个 Triton 字节拷贝 kernel，把四个张量逐 token 打包进一行 uint8 buffer，一次 all-gather 之后再拆回连续张量，四次同步减为一次。功能由新 env var `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH_PACK` 控制，默认关闭。

## 2. 背景与动机 (Background & Motivation)

- **依赖链**：#71277（MXFP4 dispatch，OPEN）→ #71125（DP 下 AITER custom AG/RS 的 uniform-batch gate，OPEN）→ 本 PR。只有三者同时存在、并且 AITER custom AG 真正被选中时，本 PR 才有收益。
- **动机**：decode 关键路径上，AITER custom AG 每次调用都要做一次跨 GPU barrier/同步；4 个小张量分别 gather 时同步开销占主导，合并为 1 次可以省下 3 次同步。
- **作者给出的结果**（来自 PR 描述，有服务端命令，没有原始日志）：GLM-5.2-MXFP4、DP4×TP1、MTP3、MI355X，104 条 64K 输入 / 4K 输出的长上下文 decode，step p50 两轮分别 −1.2% / −1.1%（GPU 两半互换）；p90 分别为 51.51→50.31 和 51.39→51.13。不带 #71125 时走 RCCL，结果为 +0.4%（只跑了一轮），即没有收益。
- **为什么加开关**：作者说明收益依赖 #71125，且只在 GLM-5.2-MXFP4 DP4 MI355X 上验证过。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 | 归属 |
|------|------|------|
| `fused_moe/prepare_finalize/mxfp4_dispatch_pack.py`（新增 248 行） | `Mxfp4DispatchLayout` 行布局计算、`_pack_kernel` / `_unpack_kernel` 两个 Triton 字节拷贝 kernel 及 Python 封装 | 本 PR |
| `fused_moe/prepare_finalize/naive_dp_ep.py` (+118 -4) | `_packed_dispatch_manager()`、`_dispatch_packed_mxfp4()`；`prepare()` 在 MXFP4 分支中优先尝试打包派发，成功后提前 return | #71277 + 本 PR |
| `distributed/device_communicators/all2all.py` (+10) | `AgRsAll2AllManager.dispatch_packed()`：用 DP chunk sizes 对单个张量做 `all_gatherv` | 本 PR |
| `vllm/envs.py` (+19) | 注册 `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH`（#71277）与 `..._PACK`（本 PR），默认均为 False | 两者 |
| `vllm/_aiter_ops.py` (+22) | `is_fused_moe_fp4_dispatch_enabled()`（gfx950 门控）、`is_fused_moe_fp4_dispatch_pack_enabled()`，并在 refresh 中同步 | 两者 |
| `fused_moe/experts/rocm_aiter_moe.py` (+50 -5) | `use_mxfp4_dispatch()` token 区间 (128, 2048]、`quantize_mxfp4_for_dispatch()`、workspace 形状识别 packed FP4 输入 | #71277 |
| `fused_moe/modular_kernel.py` (+9) | 当 experts 为 `AiterExperts` 时设置 `prepare_finalize.mxfp4_dispatch = True` | #71277 |
| `tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch_pack.py`（新增 234 行） | 布局 offset、拒绝条件、mock 集合通信下打包与非打包 `prepare()` 逐字节一致、GPU 上 pack/unpack kernel 与 torch 参考实现对比 | 本 PR |
| `tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py`（新增 380 行） | #71277 的测试；12-09 新增两个 gfx950 + AITER 测试：dispatch 发送的 MXFP4 字节与 AITER `fused_dynamic_mxfp4_quant_moe_sort` 在 M=160/256/512、block_m=32/64/128 下逐字节相同；AITER MXFP4 W4A4 fused MoE 对 BF16 输入与预量化输入的输出差在两次 BF16 运行的抖动范围内（257 专家、top 9、hidden 6144） | #71277 |
| `.buildkite/test-amd.yaml`、`.buildkite/test_areas/kernels.yaml`（各 +2） | 在 `(MI355 DPX) FP4 and INT4 MoE Kernels` step（`optional: true`）中运行上述 #71277 测试文件 | #71277 |

### 3.2 架构 / 流程图

`prepare()` 的派发决策（本 PR 新增部分为打包分支）：

```mermaid
flowchart TD
    A[prepare: BF16 a1 + topk] --> B{mxfp4_dispatch 且无 LoRA<br/>且 128 < 全局 token ≤ 2048<br/>且 gfx950 + FP4_DISPATCH=1}
    B -- 否 --> Z[原路径: _quantize_and_setup_dispatch<br/>+ get_ep_group().dispatch]
    B -- 是 --> C[quantize_mxfp4_for_dispatch<br/>per-1x32 MXFP4 + e8m0]
    C --> D{PACK=1 且 manager 为 AgRsAll2AllManager<br/>且 layout 合法: ids int32 / weights fp32 / K%256==0}
    D -- 否 --> E[四张量 BF16 view<br/>get_ep_group().dispatch 四次 gather]
    D -- 是 --> F[_pack_kernel: 每 token 一行 uint8]
    F --> G[manager.dispatch_packed<br/>一次 all_gatherv BF16 view]
    G --> H{all_gatherv 内部}
    H -- FULL graph + uniform batch + sizes 均匀 --> I[AITER custom_all_gather 1 次同步]
    H -- 其他情况 --> J[RCCL all_gatherv]
    I --> K[_unpack_kernel: 拆回 4 个连续张量]
    J --> K
    K --> L[提前 return，跳过 prepare 公共尾部]
    E --> M[公共尾部: LoRA mapping / scale 处理 / 将来的 #69616 本地化]
```

打包行布局（以 K=6144、topk=9 为例，与测试 `test_layout` 一致）：

```mermaid
graph LR
    V["[0, 3072) MXFP4 值 K/2"] --> S["[3072, 3264) e8m0 scale K/32"]
    S --> I["[3264, 3300) int32 topk ids（4 字节对齐）"]
    I --> W["[3300, 3336) fp32 topk weights"]
    W --> P["[3336, 3344) 填充到 16 字节倍数"]
```

### 3.3 关键实现细节

- **布局**：`mxfp4_dispatch_layout()` 只看 shape、dtype 和 stride，所有 rank 一致，因此各 rank 走同一路径，不会出现一边 1 次 gather、一边 4 次 gather 的集合通信不匹配。行宽向上取整到 16 字节，满足 AITER custom AG 的对齐要求；每 token 多出的字节不到 0.3%。
- **`_pack_kernel`**：grid 为 `(cdiv(M, 4), K/256)`，每个 program 拷贝 4 行、128 字节值和 8 字节 scale；`pid_n == 0` 的 program 额外通过 int32 / fp32 view 拷贝 topk ids 和 weights。行索引提升为 int64。
- **`_unpack_kernel`**：grid 为 `(N, cdiv(K/2, 1024))`，按字节拷回四个连续张量（AITER fused MoE 不接受 strided view）。kernel 没有输入 stride 参数，默认 gathered buffer 是行连续的。
- **`dispatch_packed`**：复用 `_get_comm_group` / `_get_sizes`，对单张量调用 `all_gatherv(sizes=...)`；`all_gatherv` 在 sizes 均匀时会把 sizes 置为 None，再由 `_can_use_aiter_ag_rs` 决定走 AITER 还是 RCCL。
- **以 BF16 view 传输**：uint8 buffer 以 `view(torch.bfloat16)` 送入 all-gather（各后端都接受 bf16），纯拷贝语义下字节保持不变。
- **开关**：`PACK` 只在 `FP4_DISPATCH` 生效（gfx950 + AITER fused MoE）时才有效，否则静默不生效。

## 4. 涉及的技术原理 (Technical Principles)

- **MXFP4（OCP MX 格式）**：FP4 e2m1 两个值打包成 1 字节，每 32 个元素共享一个 e8m0（纯指数）scale。按行 per-1x32 量化，因此"先量化再 gather"与"gather 后再量化"得到相同字节，这是 #71277 的正确性基础。本 PR 在此之上只做字节搬运。
- **naive DP/EP 派发（AG/RS）**：DP 各 rank 把本地 token 的激活和路由结果 all-gather 给所有 rank，每个 rank 在全部 token 上跑本地专家，再用 reduce-scatter 合回。decode 时每层都有一次 AG 和一次 RS，处在关键路径上。
- **AITER custom all-gather 与 RCCL grouped collective**：RCCL 可以用 `group_start/end` 把多个 gather 合成一次通信；AITER custom AG 是基于 IPC buffer 的单张量 kernel，每次调用都包含跨 GPU 信号同步。小消息时同步延迟占主导，所以"4 次变 1 次"有意义。vLLM 只在 FULL cudagraph、uniform batch、各 rank sizes 均匀时才选用 AITER AG（`_can_use_aiter_ag_rs`），其他情况回退到 RCCL。
- **CUDA/HIP graph 下的 Python 分支**：打包与否只取决于 env、shape 和 dtype，属于捕获期静态决策；kernel 内部的 `torch.empty` 由 graph 内存池管理，图兼容性没有问题。
- **代价模型**：打包把 3 次同步换成 2 次额外的 Triton launch，外加约 2×N×row_bytes 的 HBM 读写。在 AITER AG 路径上能换来收益；在 RCCL 路径上原本就只有一次 grouped 通信，只剩额外开销。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有人工 reviewer 的实质评论或 review。Claude bot 因 fork PR 跳过，Devin、CodeRabbit 均未执行 review。
- **12-09 更新**：`f42c2849d7` 的提交信息写明是回应 review（来自 #71277），把 #71277 的正确性论证从“先量化再 gather 与 gather 后量化字节相同”推进到“与 AITER fused MoE 内部量化逐字节相同，且端到端 MoE 输出一致”。本 PR 自身没有新的评论或 review。当前 head 上只能看到 GitHub 的轻量检查（4 通过、2 跳过），还没有 Buildkite 结果。
- 作者两次触发 `/ci run`：第一次 build #107673 有 8 个 job 失败后 retry；build #108031（上一个 head `bc7dfed6f8`）全部通过，包括 `(MI300 DPX) MoE Kernels`（`.buildkite/test-amd.yaml` 中运行整个 `tests/kernels/moe`，覆盖了本 PR 新增的测试）以及多项 MI355 分布式和 MoE job。
- PR 描述 Details 中，作者主动指出：如果 #69616 先合入，打包路径也需要补上 fused shared-expert id 本地化（见 §7 第二条）。
- PR 末尾带 "Generated with Claude Code"，并声明使用了 AI 辅助。描述解释了机制（每次 custom AG 一次跨 GPU 同步），不是只列动作，AI 代码风险没有因此升高，但打包分支的覆盖面仍需重点审查。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 打包分支提前 return，跳过 `prepare()` 公共尾部 | Medium | 见 §7 ⚠️【可维护性】，与 #69616 的合入顺序有关 |
| 走 RCCL 的步骤中打包是纯开销 | Medium | 见 §7 ⚠️【性能】 |
| prepare_finalize 直接 isinstance 具体 all2all manager | Low–Medium | 见 §7 ⚠️【设计】 |
| 收益依赖未合入的 #71125，新增常驻开关只换 ~1% | Medium | 见 §7 ⚠️【设计】第二条 |
| 数值正确性 | Low | 纯字节拷贝，有 GPU 往返测试和 mock prepare 等价测试，CI 在 MI300 上通过 |
| 测试覆盖：没有端到端精度、没有 EP 配置 | Low | 见 §7 📝【测试】 |
| 静默回退 | Low | 见 §7 📝【可维护性】 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 性能 | — | 1 | — |
| 可维护性 | — | 1 | 1 |
| 设计 | — | 2 | — |
| 测试 | — | — | 1 |
| 正确性 | — | — | 1 |

---

**⚠️【性能】打包不检查本次 gather 是否真的走 AITER custom AG，RCCL 步骤中只有额外开销** `[已验证]`

- **问题**: `naive_dp_ep.py:237-243` 的 `_dispatch_packed_mxfp4()` 只检查 env、manager 类型和 layout。而 `all_gatherv` 只在 FULL cudagraph、`batch_descriptor.uniform`、各 rank sizes 均匀时才选用 AITER custom AG（`cuda_communicator._can_use_aiter_ag_rs`），其余情况都走 RCCL，而 RCCL 本来就会把四次 gather 合成一次 grouped collective。所以在 PIECEWISE 或 eager 步骤、mixed 或 chunked-prefill 步骤（全局 token 在 128–2048 之间时很常见）、各 rank token 数不均的步骤里，打包只多出 pack 和 unpack 两次 kernel launch 以及约 2×N×row_bytes 的拷贝。
- **影响**: 作者自己的数据表明，走 RCCL 时打包为 +0.4%（无收益）。开启开关后，这些步骤会出现小幅退化，抵消一部分 decode 收益。
- **行动**: 建议作者让打包条件与 `_can_use_aiter_ag_rs` 一致，例如由 communicator 暴露一个"本次 gather 是否会走 custom AG"的查询，或者在 `dispatch_packed` 内部决定是否打包，只在真正能省下同步的步骤上打包。

**⚠️【可维护性】打包分支提前 return，绕过了 `prepare()` 的公共后处理，#69616 先合入时 EP 下结果会出错** `[已验证]`（实际触发取决于合入顺序）

- **问题**: `naive_dp_ep.py:292-296` 在打包成功后直接 `return packed`，不再经过 dispatch 之后的公共尾部（LoRA mapping 回写、scale 处理等）。OPEN 中的 #69616 正是要在这个公共尾部调用 `localize_fused_shared_expert_ids()`，修复 DP+EP+AITER fused shared experts 的乱码问题（其描述称 GLM-5.2-MXFP4 DP4+EP 在 main 上输出乱码）。作者在 Details 中也承认需要补。
- **影响**: 如果 #69616 先合入、本 PR 后合入并沿用当前结构，`VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH_PACK=1` + `--enable-expert-parallel` + `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1`（GLM-5.2 / DeepSeek 类 MXFP4 模型）下，打包路径会跳过 shared expert 本地化，静默输出错误结果。以后在公共尾部加任何后处理，也都要记得在第二个出口复制一份。
- **行动**: 建议作者重构为"打包路径只替换集合通信"：`_dispatch_packed_mxfp4` 返回 gather 后的 `(a1q, a1q_scale, topk_weights, topk_ids)`，然后汇入同一个尾部，不再提前 return。或者至少加一个测试，断言打包与非打包两条路径经过同样的后处理。

**⚠️【设计】prepare_finalize 直接取 all2all manager 并 isinstance 具体类，绕开了 GroupCoordinator / DeviceCommunicator 分层** `[已验证]`

- **问题**: `naive_dp_ep.py:105-111` 的 `_packed_dispatch_manager()` 通过 `getattr(get_ep_group().device_communicator, "all2all_manager", None)` 拿到 manager，并检查 `isinstance(..., AgRsAll2AllManager)`，然后直接调用 `manager.dispatch_packed`。现有的四张量派发都走 `get_ep_group().dispatch()` → `device_communicator.dispatch()` → `all2all_manager.dispatch()`。
- **影响**: fused_moe 层与 communicator 内部实现耦合。将来如果 communicator 包装、替换或子类化 manager（例如在 `CudaCommunicator.dispatch` 中加入统计、EPLB 计时或其他后端），打包路径会静默绕过这些逻辑，或者 isinstance 失败后静默回退。
- **行动**: 建议作者在 `GroupCoordinator` / `DeviceCommunicatorBase` 上加一个对应入口（例如 `dispatch_packed`，默认返回 None 或抛 `NotImplementedError`），由 prepare_finalize 通过 `get_ep_group()` 调用，去掉对具体 manager 类的 isinstance 检查。

**⚠️【设计】新增常驻 env 开关，收益依赖未合入的 #71125，幅度约 1%** `[已验证]`（性能数字 `[unverified]`：只有 PR 描述中的表格，没有原始日志）

- **问题**: `envs.py:1519-1526` 新增 `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH_PACK`，它只在另一个默认关闭的开关 `..._FP4_DISPATCH` 生效时才有意义，而收益又依赖 OPEN 中的 #71125。作者给出的收益是 decode step p50 −1.1% 到 −1.2%（两轮），p90 −2.3% / −0.5%，只覆盖一个模型和一种并行配置（GLM-5.2-MXFP4 DP4 TP1，无 EP），没有 TTFT 或整体吞吐数据。step 时间由 ITL 窗口推导，推导脚本没有给出。
- **影响**: 新增约 250 行 Triton 代码加一个用户可见开关，换来约 1% 的 decode 收益，而且两层开关叠加后，用户难以判断何时该打开。maintainer 通常不接受永久性的 feature flag。
- **行动**: 建议作者把行为挂到现有的 `FP4_DISPATCH` 开关下，按上一条在 AITER AG 生效时自动打包，从而不再需要新开关；或者在 PR 中注明这是临时开关并给出移除计划。另外建议补充原始 benchmark 输出或 step 时间提取脚本，以及至少一组整体吞吐或 p90 交互性指标，并在 #71125 合入后重测。

**📝【测试】缺少端到端精度验证，没有覆盖 EP 配置；打包测试不在新加的 MI355 CI step 中** `[已验证]`

- **问题**: 单测覆盖了 pack/unpack 字节往返（GPU）和 mock 集合通信下的 `prepare()` 等价性，`(MI300 DPX) MoE Kernels` 在上一个 head 上也已运行并通过。但真实 AITER custom AG 传输打包后的 BF16 view，只在作者的 GLM benchmark 中跑过，没有 GSM8K 之类的精度结果；验证命令里也没有 `--enable-expert-parallel`。另外，12-09 新增的 CI 改动只把 #71277 的 `test_naive_dp_ep_mxfp4_dispatch.py` 加进 `(MI355 DPX) FP4 and INT4 MoE Kernels` step，本 PR 的 `test_naive_dp_ep_mxfp4_dispatch_pack.py` 没有加入，该 step 的 `source_file_dependencies` 也不含 `vllm/distributed/device_communicators/`，改动 `all2all.py` 的 `dispatch_packed` 不会触发它。打包测试目前只随 `(MI300 DPX) MoE Kernels` 跑整个 `tests/kernels/moe`，在 gfx942 上运行；两个 step 都是 `optional: true`。
- **行动**: 建议作者在 GLM-5.2-MXFP4 上补一组 `PACK=0/1` 的 GSM8K 对比（理论上应完全一致），并至少跑一次 DP+EP 配置的 smoke 测试；同时把打包测试文件加进 MI355 step 的命令和依赖，并在依赖中加上 `vllm/distributed/device_communicators/all2all.py`，让 gfx950 上真正启用 FP4 dispatch 的路径也有 CI 覆盖。

**📝【可维护性】多种情况下静默回退** `[已验证]`

- **问题**: `PACK=1` 但 `FP4_DISPATCH` 未开、layout 不满足（topk ids 为 int64、weights 非 fp32、K 不是 256 的倍数）、manager 不是 AgRs 时，都会静默退回四次 gather，没有任何日志。另外 K%256 的限制只是 `_PACK_BLOCK_N` 的实现约束（`mxfp4_dispatch_pack.py:64`），比 #71277 的 K%64 更严格。
- **行动**: 建议作者在首次回退时 `logger.info_once` 说明原因，方便用户确认开关是否生效。也可以考虑给 pack kernel 的列方向加 mask，放宽 K%256 的限制。

**📝【正确性】`unpack_mxfp4_dispatch` 假定输入行连续，但只断言了 shape** `[已验证]`

- **问题**: `mxfp4_dispatch_pack.py:226` 只断言 `u8.dim() == 2 and u8.shape[1] == layout.row_bytes`，而 `_unpack_kernel` 按 `row * ROW` 寻址，没有 stride 参数。现在 `all_gatherv` 的输出都是新分配的连续张量，所以没有问题；如果将来某个后端返回 strided view（比如复用 symmetric scratch 的切片），就会静默读错地址。
- **行动**: 建议作者加上 `assert u8.is_contiguous()`，或者把 row stride 传进 kernel。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

打包和拆包都是逐字节拷贝，布局只由 shape/dtype 决定，各 rank 走同一路径，单测与 AMD CI（上一个 head 上的 MI300 MoE Kernels 及 MI355 分布式 job）全部通过；12-09 合并进来的 #71277 测试进一步确认了 dispatch 发送的字节与 AITER 内部量化一致。没有发现必须阻塞的正确性问题。但目前打包不区分本次 gather 走 AITER 还是 RCCL，提前 return 会让 #69616 这类公共后处理漏掉打包路径，派发又绕过了 communicator 分层；再加上收益只有约 1% 且依赖未合入的 #71125，建议先处理这几点再合入。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:237-243` — ⚠️ comment

```text
The packed path is taken whenever the env flag, manager and layout allow it, but the single gather only goes through the AITER custom all-gather when `_can_use_aiter_ag_rs` holds (FULL cudagraph, uniform batch, equal per-rank sizes). In every other step (PIECEWISE/eager, mixed or chunked-prefill steps with 128-2048 tokens, uneven DP sizes) `all_gatherv` falls back to RCCL, which already groups the four gathers, so packing only adds the pack/unpack launches and an extra copy of the rows. Your own RCCL numbers (+0.4%) point the same way. Could you gate the packing on the same condition, e.g. let the communicator report whether this gather will use the custom AG, or decide inside `dispatch_packed`?
```

**C2** `vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:292-296` — ⚠️ comment

```text
`return packed` exits `prepare()` before the shared post-dispatch tail. #69616 (open) adds `localize_fused_shared_expert_ids()` exactly there to fix garbage output with DP + EP + AITER fused shared experts; if it lands first, PACK=1 with `--enable-expert-parallel` would silently skip it, and any later post-gather step would also need to be duplicated here. I think it would be safer for the packed path to replace only the collective: have `_dispatch_packed_mxfp4` return the gathered (a1q, a1q_scale, topk_weights, topk_ids) and fall through to the common tail instead of returning early.
```

**C3** `vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:105-111` — ⚠️ comment

```text
`_packed_dispatch_manager()` reaches into `get_ep_group().device_communicator.all2all_manager` and checks `isinstance(..., AgRsAll2AllManager)`, while every other dispatch goes through `get_ep_group().dispatch()` -> `device_communicator.dispatch()`. This couples the MoE layer to the communicator internals: anything the communicator adds around `dispatch` later would be bypassed here, and a wrapped or subclassed manager would silently disable packing. Consider adding a `dispatch_packed` entry on `GroupCoordinator` / `DeviceCommunicatorBase` (returning None when unsupported) and calling it via `get_ep_group()`.
```

**C4** `vllm/envs.py:1519-1526` — ⚠️ comment

```text
This adds a second user-facing flag that only matters when `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH` is on and, per the description, only pays off together with #71125 (about -1.1% to -1.2% decode step p50 on one model/config, +0.4% without it). If packing were gated on the custom all-gather actually being used (see the comment in naive_dp_ep.py), it could simply follow `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH` without a new env var. Otherwise, could you mark it as temporary with a removal plan, and add the raw benchmark output (or the ITL-window extraction script) plus a throughput or p90 number after #71125 lands?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for this. Packing the MXFP4 dispatch into one buffer is a clean idea: the pack/unpack kernels are byte-exact, the layout depends only on shapes and dtypes so all ranks agree, and AMD CI passed on the previous head. Before merging, I think three things need changing: pack only when the gather actually uses the AITER custom all-gather, since through RCCL it is pure overhead; replace only the collective instead of returning early from prepare(), so post-dispatch fixes like #69616 also apply; and call it through the group coordinator rather than the concrete manager. Changes requested for now.
```
