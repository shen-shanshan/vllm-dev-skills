---
pr: 70085
repo: vllm-project/vllm
head_sha: 52d7136698007362f2cae591528ff028e1155526
verdict: lgtm
reviewed_at: 2026-12-07T03:04:10Z
skill: vllm-rocm-pr-review
---

# PR #70085: [Bugfix][ROCm] Skip unavailable all-reduce fusion without AITER

> **Author**: @lunarwhite | **State**: OPEN | **Date**: 2026-11-26
> **Branch**: `fix/rocm-allreduce-pass-guard` → `main` | **Labels**: bug, rocm, ready, torch.compile
> **Changes**: +22 -1 lines across 2 files | **ROCm 相关性**: 完全相关（ROCm 未启用 AITER 时的 torch.compile pass 选择）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

本 PR 修复 ROCm 上一个启动期崩溃：当用户显式设置 `pass_config.fuse_allreduce_rms=True` 且未启用 AITER（`VLLM_ROCM_USE_AITER=0`）时，`PostGradPassManager.configure()` 落入通用 `else` 分支去实例化 `AllReduceFusionPass`，但该类只在 `current_platform.is_cuda()` 时才被 import，于是抛出 `NameError`。修复方式是把 `else` 收窄为 `elif current_platform.is_cuda()`，其余平台走新增的 `else` 分支，`warning_once` 提示后跳过该融合。同时新增一个配置级回归测试（构造真实 `VllmConfig`，直接调用 `configure()`，断言 warning 文本）。

## 2. 背景与动机 (Background & Motivation)

`vllm/compilation/passes/pass_manager.py` 对各 fusion pass 采用"按平台条件 import"的边界：FlashInfer 版 `AllReduceFusionPass` 只在 CUDA 下 import（作者引用 #22202 建立的这一边界），ROCm 版 `RocmAiterAllReduceFusionPass` 只在 AITER（含 RDNA AITER）启用时 import。而 `configure()` 中的消费者写法是 `if rocm_aiter_ops.is_enabled(): ROCm 版 else: CUDA 版`——即"非 AITER 一律视为 CUDA"，与 import 边界不一致。

默认配置下不会触发：`enable_allreduce_rms_fusion()` 在 ROCm 上只在 `rocm_aiter_ops.is_enabled() and TP > 1` 时返回 True，因此默认值在 ROCm 无 AITER 时为 False。只有显式 opt-in（如 `--compilation-config '{"pass_config": {"fuse_allreduce_rms": true}}'`）才会撞上 `NameError`。作者选择"修正消费者、保持 import 边界"而非在 ROCm 上 import FlashInfer pass，并明确不声称任何性能收益。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/compilation/passes/pass_manager.py` (+6 -1) | `configure()` 中 all-reduce + RMSNorm fusion 的分支：`else` → `elif current_platform.is_cuda()`，新增 `else` 分支 `logger.warning_once(...)` 跳过 |
| `tests/compile/passes/test_pass_manager.py` (+16) | 新增 `test_allreduce_fusion_without_aiter`：仅在 ROCm 且 AITER 未启用时运行，开启 `fuse_allreduce_rms` 后调用 `configure()`，断言日志中出现 "Skipping all-reduce RMSNorm fusion" |

### 3.2 架构 / 流程图

修改前后 `fuse_allreduce_rms` 的 pass 选择逻辑：

```mermaid
flowchart TD
    A["configure(): fuse_allreduce_rms == True"] --> B{"rocm_aiter_ops.is_enabled()?"}
    B -- 是 --> C["RocmAiterAllReduceFusionPass<br/>(AITER 启用时已 import)"]
    B -- 否 --> D{"current_platform.is_cuda()?<br/>(本 PR 新增)"}
    D -- 是 --> E["AllReduceFusionPass<br/>(FlashInfer, 仅 CUDA import)"]
    D -- 否 --> F["warning_once 并跳过融合<br/>(ROCm 无 AITER / RDNA AITER / XPU 等)"]
    B -. 修改前: 否 .-> G["AllReduceFusionPass<br/>ROCm 上未 import → NameError"]
    style G fill:#fdd,stroke:#c00
    style F fill:#dfd,stroke:#090
```

模块级 import 边界与 `configure()` 消费者的对应关系：

```mermaid
graph LR
    subgraph 模块级 import
        I1["is_enabled() 或 is_rdna_aiter_enabled()"] --> RAP["RocmAiterAllReduceFusionPass"]
        I2["is_cuda()"] --> FIP["AllReduceFusionPass"]
    end
    subgraph "configure() 选择（本 PR 后）"
        S1["is_enabled()"] --> RAP
        S2["elif is_cuda()"] --> FIP
        S3["else: 跳过 + warning"]
    end
```

### 3.3 关键实现细节

- 修复仅 6 行，位于 `pass_manager.py:180-189`；AITER 分支与 CUDA 分支的选择逻辑与 main 完全一致，只是把"其余平台"从"误用 CUDA pass"改为"警告并跳过"。
- 警告使用 `logger.warning_once`（基于 `lru_cache` 去重），文案为 "Skipping all-reduce RMSNorm fusion: requires CUDA or ROCm with AITER enabled."
- `pass_config.fuse_allreduce_rms` 本身仍保持 True，不在配置层被改写（与 XPU 在 `XPUPlatform.check_and_update_config` 中直接置 False 的做法不同，见 §7）。
- 新测试用真实 `VllmConfig()`（无 model），不启动模型；`skipif` 条件为 `not is_rocm() or rocm_aiter_ops.is_enabled()`，在 import 期求值。
- 已核对 upstream/main（`926b9ba5d1`）：`pass_manager.py` 该处仍为原始 `else` 写法，问题在 main 上依然存在，本 PR 无重复修复。

## 4. 涉及的技术原理 (Technical Principles)

- **vLLM post-grad pass manager**：`PostGradPassManager` 作为 Inductor 的 `post_grad_custom_post_pass` 注入，`configure()` 根据 `PassConfig` 的各 `fuse_*` 开关组装 pass 列表，`uuid()` 把 pass 列表与 `pass_config.compile_factors()` 纳入 Inductor 编译缓存 key。
- **AllReduce + RMSNorm 融合**：TP>1 时每层 row-parallel 线性层后的 all-reduce 与随后的 residual add + RMSNorm 可以融合为一个通信+计算 kernel，减少一次 HBM 往返与 kernel launch。CUDA 上由 FlashInfer trtllm allreduce fusion 实现，ROCm 上由 AITER custom all-reduce 的 fused AR+RMSNorm 实现；无 AITER 的 ROCm 没有对应实现。
- **按平台条件 import**：`pass_manager.py` 在模块顶部按 `is_cuda()` / `rocm_aiter_ops.is_enabled()` 等条件 import 各 pass，避免在不支持的平台上拉入 FlashInfer / AITER 依赖。代价是 import 条件与使用处条件必须严格一致，否则就会出现本 PR 修复的 `NameError`。
- **`warning_once`**：vLLM logger 通过 `lru_cache` 对 (logger, msg, args) 去重，同一进程内同一条消息只打印一次——对用户友好，但对依赖日志断言的测试有顺序敏感性。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@ChuanLi1101**：指出原测试用 `vllm_runner` 启动模型过重，`PostGradPassManager.configure()` 级别的测试即可；并要求"跳过时要 warn，不要静默丢弃融合"。作者已全部采纳：加了 `warning_once`，测试改为配置级。
- **作者验证**：在单卡 MI355X、`VLLM_ROCM_USE_AITER=0` 下，base 叠加新测试复现 `NameError: name 'AllReduceFusionPass' is not defined`（1 failed, 4 passed），patch 后 5 passed；早期版本还在 tiny-random Llama 上比对过 fusion 开/关的 greedy 输出一致（该测试已被替换，仅作为历史证据保留在描述中）。
- **CI**：作者通过 `/amd-ci run` 触发了 Buildkite AMD CI #15923（bot 先把落后 321 个 commit 的分支 merge 了 main，即当前 head `52d7136698`）；GitHub 状态显示 "passed and blocked"。上游 CUDA CI 未运行。
- 无 maintainer 的 approve / request-changes review；claude[bot] 因 fork PR 未执行自动 review。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| CUDA / ROCm+AITER 行为回归 | Low | 两条分支逻辑与 main 一致，仅改变"其余平台"分支 |
| 静默降级 | Low | 显式 opt-in 被跳过时有 warning，且仅打印一次；不会改变数值 |
| 标志位语义不一致 | Low | `fuse_allreduce_rms` 仍为 True，下游其他读取方仍认为融合开启，见 §7 📝【设计】 |
| RDNA + AITER 提示文案误导 | Low | 见 §7 📝【注释/文档】 |
| 测试覆盖 | Low | 新测试只在 AMD CI 的 optional 编译 pass 步骤中运行，且只断言日志，见 §7 📝【测试】 |
| 硬件范围 | Low | 纯配置/pass 选择逻辑，与 gfx942 / gfx950 架构无关 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 设计 | — | — | 1 |
| 注释/文档 | — | — | 1 |
| 测试 | — | — | 2 |

本 PR 改动面极小，核心修复正确且已完成跨文件验证：`AllReduceFusionPass` 的模块级 import 条件（`is_cuda()`）现在与 `configure()` 中的使用条件完全一致；`configure()` 中其余 pass 在 ROCm 上的引用（`AddRMSNormFusionPass`、`RMSNormQuantFusionPass`、`ActivationQuantFusionPass`、`MLADualRMSNormFusionPass`、Muse 系列等）均已有匹配的 import 守卫，未发现同类兄弟 bug。另已确认显式开启该标志后启动路径上的其他读取方在 ROCm 无 AITER 时不会出错：`VllmConfig._set_compile_ranges` 中 `flashinfer_max_size()` 在非 CUDA 平台返回 None，不会插入额外的 compile range 切点；Mistral Large 4 AMD 模型的 `fused_allreduce_rms_norm` 在无 AITER 时回退为显式 all-reduce + RMSNorm，结果正确。以下均为非阻塞建议。

---

**📝【设计】标志位在配置层仍为 True，与 XPU 的处理方式不一致** `[已验证]`

- **问题**: 本 PR 只在 `pass_manager.py:185-189` 跳过 pass，`pass_config.fuse_allreduce_rms` 仍保持 True。而 XPU 在 `vllm/platforms/xpu.py` 的 `check_and_update_config` 中对同一标志打印 warning 后直接 `setattr(pass_config, flag, False)`。因此在 ROCm 无 AITER 时，其他读取方仍认为融合已开启：`configure()` 中 `enable_transformers_norm_canonicalization` 仍会为 Transformers 后端模型加入 `AddRMSNormFusionPass` / `RMSNormReshapeFusionPass`；`mistral_large4/amd/model.py` 的 `defers_allreduce()` 仍返回 True；`quick_all_reduce.py` 仍会打印"fuse_allreduce_rms is on"类提示；编译缓存 key 也包含该值。
- **影响**: 当前不会产生错误结果（上述路径均已确认有正确回退），但"标志说开、实际没开"会让日志和行为难以对应，也让后续新增的读取方容易误判。
- **行动**: 建议作者评估是否在 `RocmPlatform.check_and_update_config` 中对"无 AITER 时显式开启 `fuse_allreduce_rms`"做与 XPU 一致的处理（warning + 置 False），或至少在 PR 描述中说明为何选择只在 pass 选择处跳过（例如有意保留 Mistral Large 4 AMD 的 eager 推迟 all-reduce 路径）。

**📝【注释/文档】RDNA + AITER 场景下警告文案自相矛盾** `[已验证]`

- **问题**: 模块级 import 条件是 `rocm_aiter_ops.is_enabled() or rocm_aiter_ops.is_rdna_aiter_enabled()`（`pass_manager.py:21`），但选择条件只看 `rocm_aiter_ops.is_enabled()`（`pass_manager.py:181`），而在 RDNA 上 `is_enabled()` 为 False、`is_rdna_aiter_enabled()` 为 True。所以 RDNA 上设置 `VLLM_ROCM_USE_AITER=1` 并开启该融合时，会走到新的 `else` 分支，提示 "requires CUDA or ROCm with AITER enabled"，但用户的 AITER 其实已经开启。
- **影响**: 不影响正确性（修复前这里是 `NameError`，修复后是跳过），但提示信息会误导 RDNA 用户去排查 AITER 开关。
- **行动**: 建议作者把文案改得更准确，例如 "requires CUDA (FlashInfer) or ROCm with AITER on a CDNA GPU"，或在 RDNA + AITER 时给出单独提示。

**📝【测试】测试仅断言 `warning_once` 文本，对执行顺序敏感，且未直接验证 pass 列表** `[已验证]`

- **问题**: `test_allreduce_fusion_without_aiter`（`test_pass_manager.py:88-99`）只断言 `"Skipping all-reduce RMSNorm fusion" in caplog_vllm.text`。`warning_once` 通过 `lru_cache` 在进程内去重，如果同一 pytest 进程里此前已有其他测试触发过同一条消息（AMD CI 是在单个进程里跑整个 `compile/passes` 目录），断言就会误报失败。另外测试没有直接检查 `pass_manager.passes` 中不包含任何 all-reduce 融合 pass。
- **影响**: 目前目录中没有其他测试会命中这一分支，所以现在能通过；但测试较脆弱，而且如果以后某次重构改了文案，又不小心加入了别的 pass，这个测试也发现不了。
- **行动**: 建议作者补一个结构化断言，例如 `assert not any("AllReduceFusion" in type(p).__name__ for p in pass_manager.passes)`，把日志断言作为次要检查；或在测试前清理 `_print_warning_once` 的缓存。

**📝【测试】新测试只在 AMD CI 的 optional 步骤中运行，需确认实际执行** `[已验证]`（是否已执行 `[推测]`）

- **问题**: 由于 `skipif` 的条件，新测试在 CUDA CI 上恒被跳过；唯一会执行它的是 `.buildkite/test-amd.yaml` 中的 ":amd: (MI300) PyTorch Compilation Passes"（`optional: true`，未设置 `VLLM_ROCM_USE_AITER`，默认 False）。Buildkite AMD CI #15923 在 GitHub 上显示 "passed and blocked"，公开 build 状态为 `blocked`，无法确认这个 optional 步骤是否真的跑过。
- **影响**: 修复本身由作者在 MI355X 上复现并验证过（base 出现 NameError、patch 后通过），风险很低；但 CI 层面可能并没有实际覆盖。
- **行动**: 建议 review 时追问作者或 AMD CI 维护者确认 MI300 编译 pass 步骤在 #15923 中已执行并通过；如未执行，可解除 block 补跑。

## 8. 结论 (Verdict)

**✅ LGTM**

修复精准地对齐了 `AllReduceFusionPass` 的 import 边界与使用条件：消除了 ROCm 无 AITER 时显式开启 all-reduce + RMSNorm 融合导致的启动期 `NameError`，CUDA 与 ROCm+AITER 两条路径保持不变，复现与验证证据充分，也采纳了 reviewer 的意见。以上 4 条均为非阻塞的 📝 建议（RDNA 文案、标志位一致性、测试健壮性、CI 执行确认），可在本 PR 中顺手处理，也可以放到后续。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

以下评论可直接复制到 GitHub PR review 的对应文件/行位置（新文件行号，按 diff hunk 头推算）：

**C1** `vllm/compilation/passes/pass_manager.py:185-189` — ⚠️ comment (non-blocking nit)

```text
Nit: on RDNA with VLLM_ROCM_USE_AITER=1, `rocm_aiter_ops.is_enabled()` is False while `is_rdna_aiter_enabled()` is True (that is why the module-level import at the top also checks the RDNA variant). So RDNA users who opt into this fusion land in this branch and see "requires CUDA or ROCm with AITER enabled" even though AITER is enabled. Could you make the message more precise, e.g. "requires CUDA (FlashInfer) or ROCm with AITER on a CDNA GPU"?
```

**C2** `tests/compile/passes/test_pass_manager.py:96-99` — ⚠️ comment (non-blocking nit)

```text
Since `warning_once` dedups through an `lru_cache`, this assertion depends on no earlier test in the same pytest process having emitted the same message (AMD CI runs the whole `compile/passes` directory in one process). Consider asserting on the configured pass list as the primary check, e.g. `assert not any("AllReduceFusion" in type(p).__name__ for p in pass_manager.passes)`, and keeping the log check as secondary. That also guards against a future rename of the warning text.
```

**C3** `vllm/compilation/passes/pass_manager.py:183-189` — ⚠️ comment (non-blocking, design question)

```text
Optional design question: XPU handles the same unsupported case in `XPUPlatform.check_and_update_config` by warning and setting `fuse_allreduce_rms = False`. Here the flag stays True, so other readers (the Transformers-backend norm canonicalization passes, `defers_allreduce()` in the Mistral Large 4 AMD model, the QuickReduce hint, the compile cache key) still see the fusion as on. I checked that those paths fall back correctly, so this is not a bug. Was keeping the flag True intentional, or would disabling it at config level on ROCm without AITER be cleaner?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the fix. Narrowing the fallback to current_platform.is_cuda() makes the AllReduceFusionPass usage match its CUDA-only import, so explicitly enabling fuse_allreduce_rms on ROCm without AITER no longer crashes with a NameError. The CUDA and ROCm AITER selections are unchanged. A few optional notes: the warning text is misleading on RDNA with AITER enabled, and the test could assert on the configured pass list rather than a warning_once message. Please also confirm that the optional MI300 compilation-passes job actually ran. Approving.
```
