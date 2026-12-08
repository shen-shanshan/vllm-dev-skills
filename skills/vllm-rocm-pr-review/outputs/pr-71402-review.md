---
pr: 71402
repo: vllm-project/vllm
head_sha: 316593e451f678893c79f975927c4dbc9f464040
verdict: block
reviewed_at: 2026-12-08T09:06:25Z
skill: vllm-rocm-pr-review
---

# PR #71402: [ROCm][Perf] Add quantized FlyDSL all-reduce for large eager TP collectives

> **Author**: @mpashkovskii | **State**: OPEN | **Date**: 2026-12-02
> **Branch**: `uplift/muse-spark-open-816b-a42b-quark-mxfp4/up-iter-26-integrate-mixed-ar-fabric-flydsl-quant` → `main` | **Labels**: rocm, quantization
> **Changes**: +366 -13 lines across 4 files | **ROCm 相关性**: 完全相关
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。审查对象为 head `316593e451`（5 个提交，最后一个 "Consolidate FlyDSL QuickReduce configuration"）。仅做静态审查，未运行 PR 代码。

---

## 1. 总结 (Summary)

在只有 PCIe 互联（非 xGMI 全互联）的 TP4/TP8 组上，HIP QuickReduce 因需要全互联而无法初始化，大的 eager all-reduce 全部回落到 RCCL。本 PR 在这种拓扑下改用 AITER FlyDSL 的 **ring 算法 + 有损量化 codec（INT4/INT6）**，对 ≥4 MiB、连续、16 字节对齐、非 CUDA graph capture 的 BF16 all-reduce 减少链路上传输的字节数。开关复用已有的 `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4|INT6`。同时把 vLLM 对 AITER 的封装从旧的 `QuickAllReduceInt4` 迁移到新的 `FlyQuickAllReduce` API（已有的全互联 INT4 路径显式传 `algorithm="mesh"`）。

## 2. 背景与动机 (Background & Motivation)

- 场景是 PCIe 连接的 MI350P 类 GPU：TP4/TP8 组没有 xGMI 全互联，`QuickAllReduce.__init__` 原来直接 `return`（禁用），所有 all-reduce 由 RCCL 完成，且已接近 PCIe 链路带宽，唯一的加速手段就是减少传输字节数。
- 这是 #59478（全互联时在 HIP QuickReduce 的 size 窗口内选用 FlyDSL INT4 mesh）的补充：本 PR 覆盖 HIP QuickReduce 根本无法初始化的 PCIe 情况，用 AITER 的 ring 调度 + 可分别选择的 reduce-scatter / all-gather codec。
- 作者原始数据：vLLM v0.34.0、816B-A42B MXFP4 MoE、TP4×PP2+EP、8 张 PCIe MI350P，并发 64 时输出 tok/s **+7.4%**；INT6/INT6 SQNR 26.6–29.5 dB；GSM8K 0.9447（与对照差 +0.0045，McNemar p=0.405）。这些数据来自另一个分支和旧版本，不是当前 head。
- 在当前分支上的验证全部在 **4×MI325X（xGMI 全互联）** 上完成，PCIe 路由在该机器上**不激活**：
  - 真实 TP4 INT6/INT6 kernel 测试：SQNR 30.10 dB（直接构造 ring 通信器，绕过拓扑选择）；
  - GSM8K（Qwen3.8-27B TP4）main 0.7468/0.7180，PR 0.7491/0.7180；
  - A/B/A 吞吐 241.97 / 249.53 / 248.75 tok/s，在对照波动范围内。
- 评审过程：Fangzhou-Ai 要求复用原有 QR 环境变量；simondanielsson 要求迁移到 `FlyQuickAllReduce`、显式参数、按模型 dtype 跳过初始化、确保两条路径互斥。最后一个提交 `316593e451` 落实了这些意见，删除了原先新增的 `VLLM_ROCM_QUICK_REDUCE_FLYDSL_CODECS`。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/distributed/device_communicators/quick_all_reduce.py` (+92/-?) | 非全互联且 world_size>2 时调用新的 `_init_flydsl_pcie()`；新增 `flydsl_only` 状态，`should_quick_allreduce` / `quick_all_reduce` / `uses_flydsl_int4` 增加 PCIe 分支；mesh 路径显式传 `algorithm="mesh"` |
| `vllm/_aiter_ops.py` (+33/-?) | `create_flydsl_quick_all_reduce_int4` 改为 import `aiter.ops.flydsl.quick_allreduce.FlyQuickAllReduce`，增加可选 `algorithm/rs_codec/ag_codec/min_bytes`，未设置的参数不传 |
| `vllm/envs.py` (+4) | 在 `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION` 注释里说明 PCIe 上 INT4/INT6 的语义 |
| `tests/distributed/test_quick_all_reduce.py` (+250) | 用假通信器测试 size/dtype/contiguity/graph capture 路由、初始化配置、不支持的 regime、FP16 模型、无 AITER；新增真实 TP4 INT6/INT6 ring 正确性测试（SQNR > 24 dB） |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A["QuickAllReduce.__init__"] --> B{"world_size>2 且非全互联?"}
    B -- 否 --> C["init_quick_all_reduce()<br/>HIP QuickReduce"]
    C --> D{"regime == INT4 且<br/>is_flydsl_quick_reduce_available()?"}
    D -- 是 --> E["_init_flydsl_int4()<br/>create_flydsl_quick_all_reduce_int4(algorithm='mesh')"]
    E --> F["import aiter.ops.flydsl.quick_allreduce<br/>FlyQuickAllReduce（本 PR 新改）"]
    D -- 否 --> G["只用 HIP QR kernel"]
    B -- 是 --> H["_init_flydsl_pcie()（本 PR 新增）"]
    H --> I{"regime ∈ {INT4, INT6}?"}
    I -- 否 --> J["保持 disabled → RCCL"]
    I -- 是 --> K{"模型 dtype 已知且非 BF16?"}
    K -- 是 --> J
    K -- 否 --> L{"FlyDSL 可用?"}
    L -- 否 --> J
    L -- 是 --> M["create(algorithm='ring', rs=ag=codec, min_bytes)<br/>preload()；flydsl_only=True"]
    M --> F
```

```mermaid
flowchart LR
    X["all_reduce(input_)"] --> Y{"qr_comm.should_quick_allreduce?"}
    Y -- "flydsl_only：BF16 + 连续 + 16B 对齐<br/>+ ≥min_bytes + 非 capture" --> Z["FlyDSL ring INT4/INT6（有损）"]
    Y -- 否 --> W["其他后端（PCIe TP4/8 上实际为 RCCL）"]
```

### 3.3 关键实现细节

- **拓扑分支互斥**：`world_size > 2 and not fully_connected` 时进入 `_init_flydsl_pcie()` 后 `return`，不再走 `init_quick_all_reduce()`；所以 PCIe 组不会同时有 HIP QR 和 ring。
- **开关语义**：`_FLYDSL_PCIE_CODECS = {"INT4": "int4", "INT6": "int6"}`，rs/ag 用同一个 codec；`FP`/`NONE` 静默禁用，`INT8`/`INT3` 打 warning 后禁用。
- **阈值**：复用 `VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB`，未设置时 4 MiB；上限不受 `qr_max_size` 限制；`VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB` 与 `VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16` 在 PCIe 路径上不起作用。
- **CUDA graph**：`should_quick_allreduce` 在 `torch.cuda.is_current_stream_capturing()` 时返回 False，capture 中的 all-reduce 由其他后端完成并录进图中，replay 不会走 ring。
- **初始化**：PCIe 路径只调用 `flydsl.preload()`（按 AITER 文档，只做 JIT 和加载，不发起 all-reduce、不同步）；mesh 路径仍是 `compile()` 或 `preload()+allreduce()+synchronize`。
- **AITER API 迁移**：`create_flydsl_quick_all_reduce_int4` 对**两条路径**都改为 `from aiter.ops.flydsl.quick_allreduce import FlyQuickAllReduce`；`algorithm` 在新构造函数中是必填参数。`is_flydsl_quick_reduce_available()` 未改，仍只判断 `_AITER_ENABLED` 和 CDNA 3/4。
- **关闭**：`close()` 无条件关闭 `_flydsl_int4`；PCIe 路径没有 `_ptr`，`qr_destroy` 被 `getattr(self, "_ptr", None)` 跳过。

## 4. 涉及的技术原理 (Technical Principles)

- **QuickReduce 与拓扑**：HIP QuickReduce（源自 mk1 quickreduce）基于 IPC 共享 buffer 的 two-shot all-reduce，要求每对 GPU 之间直连（xGMI 全互联）。PCIe 拓扑下 TP>2 无法使用，只能用 RCCL ring。
- **Ring vs. mesh**：mesh/two-shot 每个 rank 直接与所有 rank 交换分片，依赖全互联带宽；ring 把 reduce-scatter 和 all-gather 各拆成 N-1 步只与邻居通信，对链路拓扑要求低，适合 PCIe。ring 总传输量约 2(N-1)/N × payload，量化 codec 再按位宽压缩（INT6 约为 BF16 的 3/8 加 scale 开销）。
- **有损 codec 与误差累积**：ring 的 reduce-scatter 每一步都要解码、累加、再编码，量化误差会随 N 累积；SQNR 30 dB 意味着相对误差约 3%。数值影响取决于 all-reduce 结果后续是否经过 RMSNorm 等归一化，长上下文和推理链长的任务可能更敏感，作者也说明未评估长上下文精度。
- **eager vs. graph**：vLLM 的 decode 小 batch 通常在 CUDA graph 里执行，all-reduce 在 capture 时选定后端；大 prefill / mixed batch 超出 capture size 时走 eager。本 PR 只作用于 eager 大 payload，即主要加速 prefill 和混合步。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **Fangzhou-Ai**：建议复用原有的 QR 环境变量以统一体验（作者已在 `316593e451` 落实）；并指出 CI 机器都不是 PCIe-only，询问这些测试的意义（作者回复：单元测试用假通信器不依赖拓扑，真实 TP4 测试在 xGMI 上直接构造 ring，**不覆盖自动拓扑选择**）。
- **simondanielsson**：
  - 担心两条路径的初始化冲突（作者：拓扑分支互斥）；
  - 建议改用新的 `FlyQuickAllReduce` API（已改，但这一改动同时影响已有的 mesh 路径，见 §7 第 1 条）；
  - 建议显式参数（已改）；
  - 建议非 BF16 模型跳过初始化（已改，并加测试）；
  - 建议 PCIe 路径也要关闭通信器（作者说明 `close()` 已无条件关闭）。
  - 他还建议用 `vllm bench forward` 隔离 prefill 收益，作者以 ROCm 上该工具会挂起为由没有跑，仍以旧的 +7.4% 作为证据。
- 目前没有 approve，没有 Buildkite 运行记录。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 旧版 AITER 下已有 INT4 mesh 路径启动失败 | 高 | 见 §7「新 import 在 vLLM 打包的 AITER 上不存在」 |
| PCIe 路由在当前 head 未实测 | 中 | 性能/精度证据来自 v0.34.0 旧分支；当前 head 的验证都在 xGMI 上，路由不激活 |
| 已有 INT4/INT6 配置在 PCIe 机器上的行为改变 | 中 | 原来回落到精确的 RCCL，现在自动走有损 ring；PR 描述仍写"不设新开关即保持原行为" |
| 有损 codec 对长上下文精度的影响 | 中 | 作者承认未评估；只有 GSM8K 和 SQNR |
| PCIe 初始化只 preload，无预热 all-reduce | 低 | 与 mesh 路径不一致，首次真实调用可能有额外延迟 |
| 测试覆盖 | 中 | 自动拓扑选择无实测；真实 TP4 测试在旧 AITER 上会报错而不是 skip |
| 可维护性 | 低 | `_flydsl_int4` / `create_flydsl_quick_all_reduce_int4` 名称现在也承载 INT6 ring |

---

## 7. Review 意见 (Findings)

| 意见类型 | 🔴 | ⚠️ | 📝 |
|---------|----|----|----|
| 兼容性 | 1 | 1 | 0 |
| 测试 / 验证 | 0 | 1 | 1 |
| 注释/文档 | 0 | 1 | 0 |
| 性能 / 可维护性 | 0 | 0 | 2 |
| **合计** | **1** | **3** | **3** |

**🔴【兼容性】新 import 在 vLLM 打包的 AITER 上不存在，已有的全互联 INT4 FlyDSL 路径会在启动时报错** `[已验证]`
- **问题**：`vllm/_aiter_ops.py:2761` 把 `from aiter.ops.flydsl import QuickAllReduceInt4` 换成了 `from aiter.ops.flydsl.quick_allreduce import FlyQuickAllReduce`，并且这个工厂函数同时被已有的 mesh 路径（`quick_all_reduce.py:274-280` 的 `_init_flydsl_int4`）和新的 PCIe 路径使用。
  - vLLM 当前打包的 AITER 是 `docker/Dockerfile.rocm_base` 中的 `AITER_BRANCH="v0.1.29.post1"`。该 tag 的 `aiter/ops/flydsl/` 下只有 `quick_allreduce_int4.py` / `quick_allreduce_int4_ipc.py`，**没有** `quick_allreduce.py`。在 GitHub tree 上已核实，本机 nightly `vllm-openai-rocm` 容器中的 `amd-aiter 0.1.29.post1` 也一样。
  - 但 `is_flydsl_quick_reduce_available()`（`_aiter_ops.py:2737-2746`）只检查 `VLLM_ROCM_USE_AITER` 和 CDNA 版本，没有检查模块或类是否存在。
- **触发条件**：gfx942/gfx950，xGMI 全互联 TP2/TP4/TP8，`VLLM_ROCM_USE_AITER=1` + `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4`，AITER 为 `v0.1.29.post1`（即 release 镜像的 `vllm-openai` stage，不经过 test 镜像的 AITER nightly 替换）。此时 `QuickAllReduce.__init__` 会抛出 `ModuleNotFoundError`，engine 启动失败。在 main 上这个配置可以正常使用 #59478 的 FlyDSL INT4 mesh。
  - CI 的 test-base stage 可以用 `AITER_NIGHTLY` 装最新 wheel，所以 CI 很可能发现不了这个问题。
  - 同理，新的 `test_flydsl_codec_allreduce_tp4` 在旧 AITER 上会报错而不是 skip，因为它的 skip 条件也是 `is_flydsl_quick_reduce_available()`。
- **影响**：使用 release 镜像和常见 AMD 推荐配置（AITER + INT4 QR）的用户升级后无法启动服务。
- **行动**：作者应当保持对旧 AITER 的兼容，二选一：
  - (a) 在 `create_flydsl_quick_all_reduce_int4` 中 `try` 导入 `FlyQuickAllReduce`，失败时 mesh 路径回退到 `QuickAllReduceInt4`，PCIe ring 路径保持禁用；
  - (b) 让 `is_flydsl_quick_reduce_available()` 同时检查 `importlib.util.find_spec("aiter.ops.flydsl.quick_allreduce")`，并在同一个 PR 里把 `Dockerfile.rocm_base` 的 AITER pin 升级到包含 `FlyQuickAllReduce` 的版本。
  - 不论选哪种，都需要在 PR 描述中写明所需的最低 AITER 版本。

**⚠️【兼容性】复用 `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION` 后，已有 INT4/INT6 配置在 PCIe TP4/TP8 上会自动切到有损 ring** `[已验证]`
- **问题**：在 `quick_all_reduce.py:168-170` / `305-367`，main 上 PCIe-only 的 TP4/TP8 无论 `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION` 设什么都禁用 QR，all-reduce 由精确的 RCCL 完成。现在只要该变量是 INT4/INT6（很多 AMD 部署脚本会对所有机器统一设置），PCIe 机器上 ≥4 MiB 的 eager BF16 all-reduce 就会自动走有损 ring。
  - PR 描述原本的论点是"lossy codec 不适合自动启用，因此用一个独立的新开关"，现在这个论点已经不成立。
  - 有两个开关，作用也不同：
    - `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB`（小 payload 用 FP 的阈值）在 PCIe 路径上被忽略；
    - `VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB` 也不限制 ring。
  - `envs.py:1512-1515` 只提到了 min size。
- **影响**：已有部署的数值行为在升级后悄悄改变，而这条路径的精度只在旧版本上验证过。
- **行动**：建议作者在 PR 描述和 `envs.py` 注释中明确写出"这是对已有 INT4/INT6 设置在 PCIe 拓扑上的行为变更"，并说明 PCIe 路径会忽略哪些 QR 变量。建议 review 时请维护者（Fangzhou-Ai）确认接受这种默认行为变更；否则可考虑在 PCIe 路径上再加一个显式确认开关。

**⚠️【测试】当前 head 上没有 PCIe 拓扑下的实测，精度/性能证据不能支撑这条路由** `[已验证]`
- **问题**：
  - 所有在当前分支上的结果（GSM8K、A/B/A 吞吐、服务启动日志）都来自 4×MI325X xGMI，作者也说明 PCIe 路由在该机器上不激活，所以 GSM8K 和吞吐只是对照，没有测到有损 codec。
  - 真实 TP4 测试直接构造 ring，绕过了 `_init_flydsl_pcie()` 的拓扑选择、dtype 判断和 `should_quick_allreduce` 的 size/capture 路由。
  - 唯一真正激活路由的数据（+7.4% tok/s、GSM8K 0.9447）来自 vLLM v0.34.0 上的另一个分支，模型/配置与当前 head 不同，PR 中也没有对应的命令和原始输出。
  - simondanielsson 要求的 prefill 隔离测量没有完成。
- **影响**：无法确认当前 head 在 PCIe MI350P 上真的会选中 ring、真的更快、精度可接受。
- **行动**：建议作者在 PCIe-only 机器上（或用 `HIP_VISIBLE_DEVICES` 选出非 xGMI 互联的 GPU 组）对当前 head 做一次 A/B：启动日志要显示 "Using AITER FlyDSL ring QuickReduce"，再给出同配置的吞吐和至少一项精度（最好包含长上下文）。如果拿不到 PCIe 机器，应在 PR 描述中把 +7.4% 明确标为"旧版本、其他分支"的数据。

**⚠️【注释/文档】PR 描述与 head 不一致** `[已验证]`
- **问题**：PR 描述的 Modifications 和服务启动命令仍写着已删除的 `VLLM_ROCM_QUICK_REDUCE_FLYDSL_CODECS=int6/int6`，以及"`rs/ag` 可分别选择"、"不设该开关即保持当前行为"、"在 `envs.py` 中新增一个开关"。head `316593e451` 已删除该变量，rs/ag 也固定为同一个 codec。描述里的测试计数（43 passed）和验证命令对应 `b0263e24db`，不是当前 head。
- **影响**：使用者照描述配置会无效；评审者会误以为默认行为没有变化。
- **行动**：作者应当按 head 更新 Modifications、复现命令和测试结果，并补上上一条要求的行为变更说明。

**📝【性能】PCIe 初始化只 `preload()`，没有像 mesh 路径那样做一次预热 all-reduce** `[推测]`
- **问题**：`quick_all_reduce.py:357` 只调用 `flydsl.preload()`。按 AITER 文档，`preload` 只做 JIT 和加载，不发起 kernel。mesh 路径（`_init_flydsl_int4`）在没有 `compile()` 时会做 `preload()+allreduce()+synchronize`，注释写明是为了"让 JIT 不落在第一次 prefill 和 CUDA graph capture 里"。作者在评审回复里说"caller retains the compile/preload warmup behavior"，与 PCIe 路径的实际代码不符。
- **影响**：首次真实 ring 调用可能包含额外的初始化开销（例如 IPC/peer 映射）。通常会被启动时的 profile run 吸收，影响有限。
- **行动**：建议作者让两条路径的预热方式保持一致，或在注释中说明为什么 ring 只需要 preload。

**📝【测试】真实 TP4 测试的 skip 条件不足** `[已验证]`
- **问题**：`test_flydsl_codec_allreduce_tp4`（`tests/distributed/test_quick_all_reduce.py:835-850`）用 `is_flydsl_quick_reduce_available()` 判断是否 skip，但该函数不检查 `FlyQuickAllReduce` 是否存在。在 `v0.1.29.post1` 上测试会报 import 错误，而不是 skip。
- **行动**：如果按第 1 条在可用性检查中加入 `find_spec`，这条会一起解决；否则建议在测试里单独 `pytest.importorskip("aiter.ops.flydsl.quick_allreduce")`。

**📝【可维护性】命名已与语义不符** `[已验证]`
- **问题**：`_flydsl_int4`、`create_flydsl_quick_all_reduce_int4`、`uses_flydsl_int4` 现在也承载 INT6 ring。类属性 `flydsl_only = False` 与 `__init__` 中的同名赋值重复（类属性只是为了方便测试用 `__new__` 构造对象）。
- **行动**：建议作者在后续 PR 中改名为 `_flydsl_qr` / `create_flydsl_quick_all_reduce` 等，本 PR 不强求。

## 8. 结论 (Verdict)

🔴 **BLOCK**：PCIe ring 本身的路由设计合理（拓扑分支互斥、只作用于 eager 大 BF16 payload、graph capture 时让给其他后端）。但工厂函数改为 import `aiter.ops.flydsl.quick_allreduce`，而这个模块在 vLLM 打包的 AITER `v0.1.29.post1` 中不存在。于是 `VLLM_ROCM_USE_AITER=1` + `INT4` + 全互联 TP 这一已有配置会在启动时报 `ModuleNotFoundError`，必须先修复。此外需要补当前 head 在 PCIe 上的实测、更新 PR 描述，并明确对已有 INT4/INT6 配置的行为变更。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/_aiter_ops.py:2761` — 🔴 blocking

```text
This import breaks the existing fully connected FlyDSL INT4 path on the AITER that vLLM ships. The stack AITER pin in docker/Dockerfile.rocm_base is v0.1.29.post1, and its aiter/ops/flydsl/ has only quick_allreduce_int4.py and quick_allreduce_int4_ipc.py; there is no quick_allreduce.py (the nightly vllm-openai-rocm image has the same amd-aiter 0.1.29.post1). is_flydsl_quick_reduce_available() only checks VLLM_ROCM_USE_AITER and the CDNA version, so with VLLM_ROCM_USE_AITER=1 and VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 on an xGMI TP2/4/8 group, _init_flydsl_int4() now raises ModuleNotFoundError at engine startup, while main runs that config fine. CI may not catch this because the test image can swap in a nightly AITER. Could you either fall back to QuickAllReduceInt4 for the mesh path (and keep the ring path disabled) when FlyQuickAllReduce is missing, or check find_spec("aiter.ops.flydsl.quick_allreduce") in is_flydsl_quick_reduce_available() and bump the AITER pin in this PR? Please also state the minimum AITER version in the description.
```

**C2** `vllm/distributed/device_communicators/quick_all_reduce.py:305-367` — ⚠️ comment

```text
Reusing VLLM_ROCM_QUICK_REDUCE_QUANTIZATION changes behavior for existing deployments: on main, a PCIe-only TP4/TP8 group ignores INT4/INT6 and uses exact RCCL, while with this PR the same setting silently routes every eager BF16 all-reduce of 4 MiB or more through a lossy ring codec. Many AMD launch scripts set INT4 unconditionally, so this is a numeric change on upgrade, not an opt-in. The PR description still argues that a lossy codec should not be enabled automatically and that unsetting a new switch keeps current behavior, which no longer matches the code. Could you document this as a behavior change in the description and in envs.py, and also note that QUANTIZATION_MIN_SIZE_KB, MAX_SIZE_BYTES_MB and CAST_BF16_TO_FP16 do not apply on the PCIe path? It would be good to get an explicit maintainer ack that this default is acceptable.
```

**C3** `tests/distributed/test_quick_all_reduce.py:835-850` — ⚠️ comment

```text
None of the results at this head exercise the PCIe route: the GSM8K and A/B/A numbers come from an xGMI MI325X server where the route is inactive, and this test builds the ring communicator directly, bypassing _init_flydsl_pcie() and the should_quick_allreduce() routing. The only data with the route active (+7.4% output tok/s, GSM8K 0.9447) is from v0.34.0 on another branch. Could you run one A/B of this head on a PCIe-only group, showing the "Using AITER FlyDSL ring QuickReduce" log line, throughput, and at least one accuracy check (ideally long context)? If that is not possible, please label the +7.4% as a measurement on a different version. Also, this test will error rather than skip on AITER v0.1.29.post1; a pytest.importorskip("aiter.ops.flydsl.quick_allreduce") would fix that.
```

**C4** `vllm/distributed/device_communicators/quick_all_reduce.py:357` — ⚠️ comment

```text
The PR description is out of date with 316593e: it still documents VLLM_ROCM_QUICK_REDUCE_FLYDSL_CODECS=int6/int6, independent rs/ag codecs, and a new envs.py switch, and the test counts and commands refer to b0263e2. Could you refresh the Modifications and reproduction commands for the current head? Minor, on this line: the ring path only calls preload(), which per the AITER docstring only JIT-compiles and loads, while the mesh path also runs one warm-up all-reduce and synchronizes so that first-use cost stays out of the first prefill. Either align the two or add a comment explaining why preload is enough here.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
The PCIe ring route is well scoped: topology branches are mutually exclusive, only eager contiguous BF16 payloads above the floor use it, and graph capture falls back to the other backends. However, switching the factory to aiter.ops.flydsl.quick_allreduce breaks the existing INT4 mesh path on the AITER that vLLM ships (v0.1.29.post1 lacks that module), so AITER plus INT4 QuickReduce fails at startup. Please add a fallback or version check, document that INT4/INT6 now enables a lossy codec on PCIe groups, validate this head on a PCIe-only group, and refresh the description. Changes needed before merge.
```
