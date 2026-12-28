---
pr: 76085
repo: vllm-project/vllm
head_sha: 7b0549056db21c8bec9b120d09e40f4f25f5f8be
verdict: needs-work
reviewed_at: 2026-12-28T05:18:37Z
skill: vllm-rocm-pr-review
---

# PR #76085: [ROCm][Perf][Qwen4Exp] --monokernel: serve the split plan on MI300X (gfx942)

> **Author**: @Puyuan-Yang | **State**: OPEN | **Date**: 2026-12-21
> **Branch**: `rocm-qwen4-mono-gfx942-pr1` → `main` | **Labels**: rocm, ready, ci/build, qwen, verified
> **Changes**: +501 -48 lines across 12 files | **ROCm 相关性**: 完全相关（Qwen4 AMD 专属 monokernel 的 gfx942 移植）
> 对比基线：upstream/main `ffed54ee4c`（PR 与 main 的 merge-base 为 `2a1d0f6d19`；PR head 已合入较新的 main）。静态 review，未执行任何 PR 代码。
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

#71973 为 Qwen4-35B-A3B 加入了 `--monokernel`（持久化 FlyDSL launch 跑 GDN decoder 层），但只支持 MI355X（gfx950），在 MI300X 上启动即被拒绝。本 PR 把其中的 **split plan**（vLLM 自己跑 QSA attention / PLE / final mixer / drafter，launch 只跑 GDN 层 + QSA 层的 MLP 半部 + 下一层的 attention mix）移植到 gfx942：用两条 16x16x16 bf16 MFMA 代替 gfx950 的 16x16x32 bf16 MFMA，用 shuffle 代替 permlane swap，把 LDS arena 缩到 64 KB，并限定 bf16 experts、单步最多 12 行。作者报告 MI300X 上 BF16 checkpoint 在并发 1/2 时 mean TPOT 提升 1.20x / 1.24x，gfx950 的 kernel 不变（以 `GFX942` 常量门控）。

## 2. 背景与动机 (Background & Motivation)

- RFC #60904 定义了 `--monokernel` 的目标：对某个模型的 decode 步，用持久化、一 CU 一 CTA 的 launch 替换多个小 kernel，降低低并发场景的 launch 开销与 HBM 往返。#71973 落地了 Qwen4 的 gfx950 版本。
- MI300X 被拒的原因：gfx950 版本依赖 160 KB/workgroup 的 LDS（gfx942 只有 64 KB）、16x16x32 bf16 MFMA、`v_permlane16/32_swap`、MXFP4 scaled MFMA 与 OCP FP8 转换。split plan + bf16 experts 不需要最后两项，前三项都有替代方案。
- DeepSeek-V4.1 的 mono decode（#60731）已在 main 上为 gfx942 写过同类替代（`deepseek_v41/amd/mono/common/gfx942.py`、`arch.py`），本 PR 复用其做法（`mfma_bf16_k32` 逐字一致）。
- 作者把 13–16 行（MTP-3 下 4 个请求）的支持留给叠在本 PR 之上的后续 PR。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `mono/common/arch.py`（新增 +22） | `target_arch()` = FlyDSL `get_rocm_arch()`；模块级常量 `GFX942`（import 时求值） |
| `mono/common/gfx942.py`（新增 +25） | `mfma_bf16_k32`：两条 `mfma_f32_16x16x16bf16_1k` 拼出 K=32 |
| `mono/common/ops.py`（+8 -3） | `xred` 在 gfx942 上 off=16/32 也走 shuffle；cache policy 注释扩到 gfx94x |
| `mono/config.py`（+2） | `GFX942_MAX_T = 12` |
| `mono/kernel.py`（+38 -11） | LDS 16384 words（64 KB）；gfx942 只保留 1 个累加 tile（W0）；out_proj 从 5 行起分 2 段；builder 拒绝 att / full-mode front / prelude / MXFP4 / >12 行；三处 LDS assert 改为 `GFX942 or (...)`；bf16 MFMA 分支 |
| `runtime.py`（+54 -6） | `launch_arch()`（`get_cdna_version()` + 设备名必须为 `AMD_Instinct_MI300X`）；`_device_name()` 带异常保护；`unsupported()` 新增 FlyDSL target 与 GPU 0 一致性检查；`MonoDecode.build()` 中 gfx942 bf16-only 与 12 行上限；full mode 与 MonoDraft 在 gfx942 上直接给出拒绝理由 |
| `tests/.../test_mono_gdn.py`（+202 -17） | 模块门控改用 `launch_arch()`；gfx942 额外宽度参数化；新增 `test_split_plan_launch`（仅 gfx942，含 serving 几何） |
| `tests/.../test_mono_forward_dispatch.py`（+82） | CPU 测试：经由 `runtime.unsupported()` 覆盖 9 种 GPU/target 组合，断言 gfx950 不读设备名 |
| `tests/.../test_mono_full.py`（+3） | gfx942 上模块级 skip |
| `README.md` / `__init__.py` | 新增 MI300X 一节，说明范围与限制 |
| `.buildkite/test_areas/monokernels.yaml`（+23） | 新 optional step `(MI300) Qwen4 Exp gfx942 Specialized Decode`，`device: mi300_1`，跑 dispatch + gdn 两个文件 |

### 3.2 架构 / 流程图

启动门控与 gfx942 构建路径：

```mermaid
flowchart TD
    A[--monokernel 启动] --> B[runtime.unsupported]
    B --> C{launch_arch}
    C -->|get_cdna_version == 4| D[gfx950]
    C -->|cdna == 3 且设备名 == AMD_Instinct_MI300X| E[gfx942]
    C -->|其他 / 读名失败| F[拒绝: GPU 不支持]
    D --> G{FlyDSL target_arch 前缀匹配?}
    E --> G
    G -->|否| H[拒绝: FlyDSL 目标与 GPU 0 不符]
    G -->|是| I[加载权重 → MonoDecode.build]
    I --> J{_full_reasons}
    J -->|gfx942: 恒有理由| K[split plan]
    J -->|gfx950 且模型适配| L[full mode]
    K --> M{gfx942 且 experts != bf16?}
    M -->|是| N[ValueError]
    M -->|否| O[max_reqs = 12 // L 或 16 // L]
    O --> P[precompile: build_qwen4_mono_kernel]
    P --> Q{GFX942 且 att/front/prelude/MXFP4 或 NT>12?}
    Q -->|是| R[ValueError]
    Q -->|否| S[64 KB LDS 布局 + 两条 16x16x16 MFMA]
```

gfx942 与 gfx950 的 kernel 差异点（编译期常量 `GFX942` 选择）：

```mermaid
graph LR
    G[GFX942 常量<br/>FlyDSL get_rocm_arch] --> L1[LDS_WORDS 16384 vs 40448]
    G --> L2[W0: 1 个累加 tile vs 4 个]
    G --> L3[OP_1: 4 行 vs 8 行一段]
    G --> L4[bf16 MFMA: 2x16x16x16 vs 16x16x32]
    G --> L5[xred off=16/32: shuffle vs permlane swap]
    G --> L6[builder 拒绝 att/front/prelude/MXFP4/NT>12]
    G --> L7[att/prep LDS assert 关闭]
```

### 3.3 关键实现细节

- **MFMA 替代**：gfx950 `mfma_f32_16x16x32_bf16` 中 lane l 持有 K `8*(l//16)..+8`；拆成两条 `16x16x16bf16_1k`，第一条取每个 lane 的元素 0..3，第二条取 4..7。A、B 使用同一 K 置换，C 的 16x16 f32 输出布局两种指令一致，所以两次累加恰好覆盖全部 32 个 K（仅 fp32 舍入顺序不同）。
- **xred**：gfx942 无 permlane swap，off=16/32 时用 `shuffle_xor(off, 64)`；所用的 op 为 add / max / min / umax，都满足交换律，配对两个 lane 得到相同的位。
- **LDS**：gfx942 的 arena 为 16384 words（64 KB，一 CU 一 CTA）；尾部 tail 区固定，TAIL_OFF = 16008 words。W0 在 NCT=1 时从 4 个累加 slot 降为 1 个（每个 8192 B）。现有 `store_acc` / `red_rows` 调用全部使用默认 `tile=0`。作者给出的 LDS 用量：4/8/12 行分别为 43/52/60 KB。
- **out_proj 分段**：gfx942 从 5 行起把 `[S][4096]` bf16 分两段装入 LDS（一段实际能装到 6 行，作者为了保持已测 kernel 不变，切换点仍设在 5 行）。
- **门控**：`launch_arch()` 走 `vllm.platforms.rocm.get_cdna_version()`（amdsmi 侧的 `_GCN_ARCH`）加 `get_device_name(0)`；MI325X / MI300X_HF / MI308X 都被拒（MI300X VF `0x74b5` 也映射为 `AMD_Instinct_MI300X`，会被接受）。kernel 侧 `GFX942` 来自 FlyDSL 的 `get_rocm_arch()`（`FLYDSL_GPU_ARCH` / `HSA_OVERRIDE_GFX_VERSION` / `rocm_agent_enumerator` 的第一个 agent），两者在启动时做一致性检查。
- **step 选择**：`plan()` 以 `rows // L` 与 `max_reqs` 比较；MTP-3 下 gfx942 的 `max_reqs = 3`。默认 CUDA graph 尺寸为 1, 2, 4，所以 3 个请求会 replay 4 的 graph（16 行），走 stock 路径（README 已说明）。

## 4. 涉及的技术原理 (Technical Principles)

- **持久化 monokernel**：一次 launch 起 256 个 CTA，每个 CU 一个，CTA 之间通过 mailbox（带 tag 的全局内存，SC1 = device scope）同步，把一层甚至多层 decoder 的所有 stage 放进同一个 kernel。前提是所有 CTA 必须同时驻留，所以要求整卡（≥256 CU），分区模式（DPX/CPX）会被拒。
- **MFMA 指令差异**：CDNA3（gfx942）的 bf16 MFMA 最大到 16x16x16（`_1k` 变体）；CDNA4（gfx950）新增 16x16x32 bf16、scaled f8f6f4（MXFP4）以及 `v_permlane16/32_swap`。FP8 方面，gfx942 是 FNUZ，gfx950 是 OCP。
- **LDS 预算**：gfx942/gfx950 的 LDS 都是每 CU 64 KB / 160 KB，单个 workgroup 的上限分别为 64 KB / 160 KB。monokernel 把所有 stage 的工作区叠在一个 arena 里（彼此 alias），由构建期 Python assert 保证不越界、不与 tail 区重叠。
- **split plan 与 full mode**：full mode 把整个 decoder（含 QSA attention、PLE、MTP drafter）放进 launch；split plan 只覆盖 GDN 段，attention 由 vLLM 自己的 kernel 执行。gfx942 因 LDS（QSA attention 需要 135 KB）与 FP8 格式差异只能走 split plan。
- **CUDA graph 与 launch 宽度**：decode step 会 replay 下一个已捕获的 batch 尺寸，所以 launch 实际服务的行数由 `decode_cudagraph_capture_request_sizes` 和 `GFX942_MAX_T` 共同决定。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@tjtanaa**：要求用 `get_cdna_version()` 选择架构（已改，`launch_arch()`）；要求 MXFP4 在启动时尽早拒绝（作者在 `MonoDecode.build()` 中加了 bf16-only 检查；该检查发生在权重加载之后、KV cache 定尺寸与 precompile 之前。实测 `--quantization mxfp4` 在 gfx942 上本来就会因 MX emulation 后端而被拒）；问 `test_mono_full.py` 在 MI300 step 里是否只会 skip（已从 MI300 step 移除）；cache policy 注释改为 gfx94x / gfx95x（已改）。
- **@okorzh-amd**（多轮、质量高）：
  - 指出 CPU 测试原来只测 `launch_arch()` 本身，去掉门控代码后测试照样通过。作者改为经由 `runtime.unsupported()` 测试，并做了反向验证（删掉被保护的代码后对应用例会失败）。
  - 指出 `get_device_name(0)` 没有保护，amdsmi 出错时会让所有 CDNA3 GPU 带着 amdsmi 异常退出（已加 `_device_name()` 保护）。
  - 指出 `name_reads` 断言在加了保护之后永远不会失败（已改为记录调用后再断言）。
  - 指出 out_proj 注释里的行数有误（已改）。
  - **仍未解决**：gfx950 一侧在当前 head 上没有任何 job 跑过。`(MI355) Qwen4 Exp Specialized Decode` 是 optional step，一直没被选中；作者没有 Buildkite 权限，请求他人在 #112702 上手动选中。
- 作者在 PR 描述中把 "gfx950 is untouched" 改成了更准确的 "the gfx950 kernels are unchanged"，并列出了 gfx950 启动路径上的变化。
- PR 修改了 `.buildkite/`，需要 `vllm-ci-maintainers` 审批（已请求，尚未批准）。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| gfx950 启动路径与测试参数化在当前 head 上没有实测 | Medium | 见 §7「MI355X 一侧在当前 head 上没有任何 job 运行」 |
| gfx942 的运行时规划（bf16-only、12 行上限、drafter 回退）没有 CI 覆盖 | Medium | 见 §7「`MonoDecode.build()` 的 gfx942 分支无测试」 |
| LDS 越界保护在 gfx942 上被不必要地放宽 | Low | 见 §7 kernel assert 一条；目前不可达 |
| kernel 计算正确性 | Low | MFMA 替代与 xred 改写已逐项核对；gfx942 GPU 测试覆盖了它服务的每个宽度 |
| CUDA / XPU / CPU 回归 | Low | 改动全部在 `vllm/models/qwen4_exp/amd/specialized_decode/` 内，且只在 `--monokernel` 下生效 |
| 性能数字溯源 | Low | 测于更早的 main 镜像加拷贝文件，用的是 synthetic acceptance；方法写得完整，但原始日志未附 |
| 可维护性：两份 gfx942 helper 并存 | Low | 与 DSv4.1 的 `mfma_bf16_k32` 逐字重复 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 测试 | — | 2 | 1 |
| 可维护性 | — | — | 2 |
| 注释/文档 | — | — | 1 |

---

**⚠️【测试】MI355X（gfx950）一侧在当前 head 上没有任何 job 运行，但 PR 改变了 gfx950 实际执行的启动路径与测试参数** `[已验证]`

- **问题**：`gh pr checks` 显示 head `7b0549056d` 对应的 Buildkite #112702 已通过（状态为 passed and blocked），新增的 `(MI300) Qwen4 Exp gfx942 Specialized Decode` 跑过并通过；列表里**没有** `(MI355) Qwen4 Exp Specialized Decode`（`monokernels.yaml` 中的 optional step）。但本 PR 确实改动了 gfx950 上会执行的代码：
  - `runtime.py:134-140`：GPU 门控从 `"gfx950" in gcnArchName` 改为 `launch_arch()`（`get_cdna_version()`）。
  - `runtime.py:148-154`：新增的 FlyDSL target 一致性检查。
  - `ops.py` / `kernel.py` import 时经 `arch.py:22` 调用 `get_rocm_arch()`。
  - `test_mono_gdn.py:15-22`：模块门控改写；`test_gdn_launch_3_layers` / `test_mix_tail_launch` 增加了 `fmt` 参数化，gfx950 上靠 `skip_covered` 跳过 bf16。
  PR 描述中"90 个 build key 的 IR/ISA 逐字节一致"是 compile-only 的检查，覆盖不到上述任何一处。
- **影响**：我逐项核对过，kernel 中 gfx950 分支的表达式保持不变（`LDS_WORDS`、`W0`、`OP_1`、`xred` 在 `GFX942=False` 时与 main 相同），所以预计能通过。但启动门控一旦写错，就会让 MI355X 上的 `--monokernel` 整体失效（启动被拒），而且合入后要等 nightly 才会暴露。
- **行动**：建议 review 时请有 Buildkite 权限的维护者在 #112702（或最新 head）上选中 `(MI355) Qwen4 Exp Specialized Decode`，并把结果摘要写进 PR 描述后再批准。按 @okorzh-amd 的推算，结果应为约 104 passed / 53 skipped（main nightly 是 96 / 24）。

**⚠️【测试】`MonoDecode.build()` 中的 gfx942 分支（bf16-only 拒绝、12 行上限）以及 full mode / drafter 的 gfx942 拒绝理由没有任何测试覆盖** `[已验证]`

- **问题**：
  - `runtime.py:415-418`：`if _gfx942() and self.moe_fmt != "bf16": raise` 与 `max_rows = GFX942_MAX_T if _gfx942() else MAX_ROWS`。
  - `_full_reasons()` 与 `MonoDraft.__init__` 中的 `["gfx942: the split plan only"]`。
  以上都只在加载好的模型上执行。CPU 测试 `test_unsupported_gpu_and_flydsl_target` 只走到 `unsupported()`；GPU 测试 `test_split_plan_launch` 直接驱动 `MonoRunner`，不经过 `MonoDecode`。作者在评论中也承认"this CPU test does not reach them"。
- **影响**：如果 12 行上限被误改（例如叠在本 PR 上的 13–16 行 PR 会修改这里），gfx942 上的 precompile 会构建 NT>12 的 key。builder 自身的 `NT > GFX942_MAX_T` 检查会抛 `ValueError`，所以结果是**启动失败**而不是静默错误，但 CI 发现不了。另外，`plan()` 用 `rows // L <= max_reqs` 决定是否走 launch，这条与 CUDA graph 尺寸配合的逻辑目前只靠作者本地 e2e 验证。
- **行动**：建议作者把 `max_rows` 的选择提取成一个不依赖模型的小函数（例如 `max_rows(gfx942: bool)`），并把"gfx942 + 非 bf16 → 拒绝"放进一个可以在 CPU 上测试的 helper，在 `test_mono_forward_dispatch.py` 中加参数化用例。或者在 MI300 step 中加一个最小的 `MonoDecode.plan()` 用例。

**📝【可维护性】kernel 中两处 LDS 布局 assert 在 gfx942 上被不必要地关闭** `[已验证]`

- **问题**：`kernel.py:335-347` 把三处 assert 都改成了 `assert GFX942 or (...)`。逐项计算 gfx942 的值（`TAIL_OFF = 16008`，`W0 = RED_SLOT = 2048`，`NT ≤ 12`，`L ≤ 4`）：
  - 只有 att 区那条（`ATT_M_OFF + 128 <= TAIL_OFF`，`ATT_Q_OFF` 已达 20480）真的放不下，需要放宽。
  - `QI_OFF + 4*NT*68 = 5376`、`PREP_KEYS + L*128 = 4608`、`PREP_OFF + NT*128 = 3584`、`PREP_OFF + 4*L*64 = 3072 <= PREP_KEYS = 4096` 在 gfx942 上全部成立，这两条 assert 没有理由关闭。
  另外，门控条件是"架构"而不是"是否构建了用到这些区域的 stage"：`PREP_OFF` 也被 PLE 的 `stage_ple_emb`（prelude）使用。
- **影响**：目前 builder 在 gfx942 上拒绝 att / front / prelude，这些区域不可达，所以没有实际错误。但如果后续 PR 放开 gfx942 的 PLE / front，LDS 重叠检查已经提前失效，越界会变成静默的数据踩踏。
- **行动**：建议作者把后两条 assert 恢复成无条件形式，第一条改为按 stage 存在与否门控（例如 `assert "att" not in plan or ...`），让保护跟着实际构建的 stage 走。

**📝【可维护性】`mono/common/gfx942.py::mfma_bf16_k32` 与 DeepSeek-V4.1 的同名 helper 逐字重复** `[已验证]`

- **问题**：PR 中的函数体与 `vllm/models/deepseek_v41/amd/mono/common/gfx942.py::mfma_bf16_k32` 完全一致（docstring 已注明出处）。我核对了它的正确性：两个 16x16x16 MFMA 对 A、B 使用同一 K 置换，C 布局一致，能覆盖全部 32 个 K。
- **影响**：日后其中一处修复（例如调整累加顺序或换成 intrinsic 新签名），另一处容易被漏改。
- **行动**：建议作者考虑把这类 gfx942 替代指令放到两个模型都能引用的公共位置；或者至少在两处 docstring 中互相标注"keep in sync"。不阻塞本 PR。

**📝【测试】gfx942 测试的模块门控只看 `launch_arch()`，没有核对 FlyDSL 编译目标；MI300 step 如果整体被 skip 也会显示为绿** `[已验证]`

- **问题**：`test_mono_gdn.py:19-22` 用 `launch_arch()`（amdsmi / 设备名）决定 `GFX942`，而 kernel 用 `arch.GFX942`（FlyDSL `get_rocm_arch()`）。serving 路径在 `unsupported()` 中检查两者是否一致，测试模块不检查。另外，如果 `mi300_1` 池中混入非 MI300X 设备（例如 MI325X），整个模块会以 "gfx950 or MI300X (gfx942) only" skip，step 依然显示为绿。
- **影响**：在设置了 `FLYDSL_GPU_ARCH` 的 MI300X 主机上，测试参数（按 gfx942 选择）与实际编译目标不一致，失败信息会令人困惑；CI 设备变化时 gfx942 覆盖可能静默消失。
- **行动**：建议作者在模块门控里也比较 `arch.target_arch()`，不一致就 skip 并给出明确理由；并考虑在 MI300 step 中断言 `test_split_plan_launch` 确实运行了（例如统计 skip 原因，或加一个 `--require` 类的 env 开关）。

**📝【注释/文档】性能数字的来源与被 review 的 head 不同，原始输出未附** `[已验证]`

- **问题**：TPOT 数字（2.54 → 2.11 ms，1.20x；3.18 → 2.56 ms，1.24x）测于 `main 4e761c0cd4` 镜像加拷贝过去的 PR Python 文件，测量时间早于最后一次 runtime 改动，并且用的是 `rejection_sample_method: synthetic` / `synthetic_acceptance_length: 3.0`。当前 head 已合入更新的 main。PR 描述给出了命令、镜像、GPU、轮次与判定规则，方法可复现，但没有附原始日志，本报告把这些数字视为 [unverified]。另外，描述中 "12 files, +497 -48" 与实际 +501 -48 略有出入。
- **影响**：不影响正确性；读者可能误以为这是在真实 acceptance 下测得的加速。
- **行动**：建议作者在 Result 中注明"TPOT 在 synthetic acceptance 3.0 下测得"，更新文件统计；如有条件，附一份原始 `vllm bench serve` 输出。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

kernel 层面的移植是干净的：每个 gfx942 差异都在 `GFX942` 常量后面，gfx950 的表达式保持不变；两条 16x16x16 MFMA 的替代与 shuffle 版 `xred` 我都逐项核对过，是正确的；64 KB LDS 布局由构建期 assert 保证。gfx942 的 GPU 测试也在 CI 中跑过并通过。需要补的是：当前 head 在 MI355X 上的实测（PR 改动了 gfx950 的启动门控与测试参数化），以及 `MonoDecode.build()` 中 gfx942 运行时分支的测试覆盖；kernel assert 与文档的几处小问题可以一并处理。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/models/qwen4_exp/amd/specialized_decode/runtime.py:134-154` — ⚠️ comment

```text
This changes what an MI355X runs at start-up: the GPU gate now goes through launch_arch() / get_cdna_version(), and the FlyDSL-target check is new. The test parametrization in test_mono_gdn.py also changes on gfx950. The IR/ISA comparison in the description is compile-only and does not reach any of these, and Buildkite #112702 for this head has no "(MI355) Qwen4 Exp Specialized Decode" job. I checked that the gfx950 branches of LDS_WORDS, W0, OP_1 and xred evaluate as on main, so I expect it to pass. Could a maintainer pick that optional step on the current head, and could you add its summary line to the description before merge?
```

**C2** `vllm/models/qwen4_exp/amd/specialized_decode/runtime.py:415-418` — ⚠️ comment

```text
The bf16-only refusal and the 12-row clamp only run inside MonoDecode.build() on a loaded model, so no test reaches them: the CPU test stops at unsupported(), and test_split_plan_launch drives MonoRunner directly. The stacked 13-16-row PR will edit this clamp. Consider moving the max-rows choice and the gfx942 expert-format check into a small model-free helper that test_mono_forward_dispatch.py can parametrize on CPU, so that a regression here fails in CI rather than at precompile.
```

**C3** `vllm/models/qwen4_exp/amd/specialized_decode/mono/kernel.py:335-347` — ⚠️ comment

```text
Only the first of these three asserts needs relaxing on gfx942 (ATT_Q_OFF alone is already 20480 words, past TAIL_OFF = 16008). With W0 = 2048, NT <= 12 and L <= 4, the QI/PREP_KEYS and PREP_OFF checks hold on gfx942 (5376, 4608, 3584 and 3072 <= 4096). PREP_OFF is also used by the PLE prelude stage. Could you keep the last two unconditional and gate the first on the att stage being built (e.g. `"att" not in plan or ...`) rather than on GFX942? That way the overlap checks stay live if a later PR enables more stages on gfx942.
```

**C4** `tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py:19-22` — ⚠️ comment

```text
The module picks GFX942 from launch_arch() (amdsmi / device name), but the kernel picks it from FlyDSL's compile target (arch.GFX942). Serving checks that the two agree in unsupported(); this test does not. With FLYDSL_GPU_ARCH set on an MI300X, the parameter lists and the compiled kernel would disagree. Consider also skipping, with a clear reason, when arch.target_arch() does not match ARCH. It may also be worth making the MI300 step fail if test_split_plan_launch is skipped as a whole, so that a change in the mi300_1 pool cannot silently drop the gfx942 coverage.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
This cleanly brings the Qwen4 split-plan monokernel to MI300X. Every gfx942 change sits behind GFX942, the two 16x16x16 bf16 MFMAs correctly cover the 16x16x32 product, and build-time asserts check the 64 KB LDS layout. Before merging, please get the (MI355) Qwen4 Exp Specialized Decode step run on this head, since the gfx950 start-up gate and test parametrization changed but nothing ran them. Please also add CPU coverage for the bf16-only refusal and the 12-row clamp in MonoDecode.build(), and keep the two still-valid LDS asserts unconditional. Approve after the MI355 run is green.
```
