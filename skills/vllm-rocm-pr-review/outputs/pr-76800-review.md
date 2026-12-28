---
pr: 76800
repo: vllm-project/vllm
head_sha: 4e9720134613b7bd37764fd38d67feb72d301613
verdict: needs-work
reviewed_at: 2026-12-28T05:19:31Z
skill: vllm-rocm-pr-review
---

# PR #76800: [ROCm][Perf][MiniMax-M3] --monokernel: FFN launch on MI300X (gfx942)

> **Author**: @Puyuan-Yang | **State**: OPEN | **Date**: 2026-12-22
> **Branch**: `rocm-minimax-m3-mono-gfx942` → `main` | **Labels**: rocm, ready, ci/build, minimax
> **Changes**: +1308 -51 lines across 10 files | **ROCm 相关性**: 完全相关（MiniMax-M3 AMD 专属目录 + MI300 Buildkite step）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
> 静态 review，未运行任何 PR 代码。PR head `4e97201346` 是 bot 把 main 合入分支后的 merge commit（merge base `f84f11ae3d`）；对比基线为 upstream/main `ffed54ee4c`。merge base 之后 main 上没有改动本 PR 触及的 MiniMax-M3 AMD 文件、DeepSeek-V4.1 `mono/common/` 或 `monokernels.yaml`（只有 #77106 改了 `minimax_m3/common/vision_tower.py`，与本 PR 无关）。

---

## 1. 总结 (Summary)

#62712 为 `amd/MiniMax-M3-MXFP4` 在 MI355X（gfx950）上加入了 `--monokernel`：每个稀疏层（3–59）的 FFN 后半段（attention all-reduce + residual、Gemma norm、FP32 router top-4、共享与路由专家、MoE all-reduce）跑在一个常驻的 FlyDSL launch 里。本 PR 把同一个 launch 移植到 4×MI300X（gfx942）TP4。gfx942 缺两样东西，PR 分别用替代方案补上：(1) gfx942 没有 `v_cvt_scalef32_pk_bf16_fp4`，改为复用 DeepSeek-V4.1 的 gfx942 helper（#60731），先把 FP4 转成 FNUZ FP8 字节，再转成 f32，乘上 scale 后截取 bf16；(2) gfx942 上 vLLM 的 MoE 权重布局不同，也不跑 fused shared expert，所以在 `process_weights_after_loading` 外面包一层 hook，加载时额外生成一份 gfx950 布局（`AITER_MXFP4_MXFP4`）的专家副本，共享专家放在 expert 128。作者报告的 mean TPOT：c=1 从 9.00 降到 5.27 ms（1.71x），c=16 从 19.56 降到 15.54 ms（1.26x）。代价是每张 GPU 多占 51.8 GiB，KV cache 预算从 129 GiB 降到 77 GiB。

## 2. 背景与动机 (Background & Motivation)

- #62712（RFC #60904）的 `--monokernel` 在 MI300X 上启动时直接被拒绝（`requires CDNA4/gfx950; requires 256 compute units, found 304`）。拒绝的原因是 kernel 依赖 gfx950 专属的 FP4→BF16 转换指令，并且直接读 vLLM 在 gfx950 上的专家布局。
- DeepSeek-V4.1 在 #60731 已经把 mono decode 移植到 gfx942，留下了一套 FNUZ helper（`common/gfx942.py`：`fp4x8_fnuz`、`byte_exp2`、`fp8x2_f32`、`bf16_hi_pair`）和 `weights942.fp4_drop_negative_zero_`。也正是 #60731 开了“gfx942 上额外存一份专家副本”的先例。本 PR 复用这些 helper，所以 MiniMax-M3 的 `mono/ffn.py` 和 `mono/sync.py` 都不用改。
- 收益只出现在低并发 decode：1–16 行的 step 走 launch，c≥32 时走 stock 层，TPOT 和 main 持平。
- 作者明确写出的限制：只支持 MXFP4 checkpoint，recipe 里 MI300X 用的 MXFP8 checkpoint 不支持；只支持 TP4；不支持投机解码；c=16 的 TTFT 有原因不明的离群轮次；baseline 的共享专家走 `EmulationMxfp4LinearKernel`，收益里有一部分来自这条 stock 路径本身较慢。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `specialized_decode/mono/a16w4.py` (+42) | `GFX942` 为真时，`scale_f32` 改用 `byte_exp2(word, byte, 7)`（scale 指数多加 7）；`dequant` 走新增的 `_dequant_gfx942`：`fp4x8_fnuz` → `fp8x2_f32` → f32 乘 scale → `bf16_hi_pair`。新增常量 `FNUZ_SHIFT=7`、`GFX942_SCALE_CODES=(1,247)` |
| `specialized_decode/runtime/weights.py` (+309 -19) | 新增 `launch_arch()`（`@functools.cache`）：CDNA4 → gfx950；CDNA3 且部署的所有 GPU 都叫 `AMD_Instinct_MI300X` → gfx942；其余返回 None。新增 `Gfx942ExpertCopy` / `gfx942_expert_copy`（拼接共享专家、校验 scale code 范围、改写 -0、调用 `AITER_MXFP4_MXFP4` 的转换）；新增 `capture_gfx942_copies` / `_capture_gfx942_copy`，包装三个模块的 `quant_method.process_weights_after_loading`；新增 `_gfx942_copy`，检查 separate shared expert、W4A16 Triton experts、BF16 shared 激活三个前提；`MonoLayerWeights.from_layer` 在 gfx942 上读副本 |
| `specialized_decode/runtime/guards.py` (+26 -4) | FlyDSL target（`ARCH`）与 GPU 架构不一致时，两个方向都拒绝；gfx942 要求 304 CU，非 MI300X 的 CDNA3 拒绝 |
| `specialized_decode/runtime/spec.py` (+9) | gfx942 上拒绝投机解码 |
| `amd/model.py` (+10) | `--monokernel` 走 FFN-only 路径时，在 `__init__` 里调用 `capture_gfx942_copies` |
| `README.md` (+54 -8) | 新增 MI300X 一节：转换方式、副本内存、必需的设置、被拒绝的配置、启动命令 |
| tests (+824 -20) | `test_ops.py`：新增 dequant 逐码对照测试（两种架构都跑），以及 gfx942 副本布局测试；`test_model.py`：gfx942 上重新走一遍加载路径，把 stock 路由专家和共享专家都替换成 FP32 参考实现；`test_runtime.py`（+491）：设备判定、load hook、副本拒绝、reload 失败抛错等 CPU 用例 |
| `.buildkite/test_areas/monokernels.yaml` (+34) | 新 step `(MI300) MiniMax M3 gfx942 MonoKernel`，`device: mi300_4`；依赖列表包括 DSv4.1 `mono/common/`、`weights942.py`、`oracle/mxfp4.py`、`aiter_mxfp4_w4a16_moe.py`、`quark_ocp_mx.py`、`platforms/rocm.py` |

### 3.2 架构 / 流程图

加载期 hook：生成 gfx942 专家副本

```mermaid
flowchart TD
    A["MiniMaxM3Model.__init__<br/>--monokernel → FFN-only 路径"] --> B{"launch_arch() == gfx942 ?"}
    B -- 否 --> Z["不做任何事（gfx950 读 vLLM 自己的张量）"]
    B -- 是 --> C["包装 3 个模块的 quant_method.process_weights_after_loading：<br/>routed experts / shared gate_up / shared down"]
    C --> D["加载器对每个模块调用 hook"]
    D --> E{"raw 里已有 3 份？"}
    E -- 否 --> F["clone 当前 checkpoint 张量，暂存在闭包 raw 中"] --> G["original(layer)：vLLM 原地转换为 Triton 布局"]
    E -- 是 --> H["gfx942_expert_copy：拼接 expert 128<br/>校验 scale code 1..247<br/>-0 → +0<br/>AITER_MXFP4_MXFP4 shuffle"]
    H --> I{"已有副本？(reload)"}
    I -- 否 --> J["moe.mono_gfx942 = copy"]
    I -- 是 --> K["按地址原地 copy_ 进旧副本<br/>(CUDA graph 继续读旧地址)"]
    J --> G
    K --> G
    D -. 出错 .-> L{"已有副本？"}
    L -- 否 --> M["存成拒绝字符串 → 启动期 model_refusals 报错"]
    L -- 是 --> N["抛 RuntimeError"]
```

gfx942 上单个 dword 的 dequant（`_dequant_gfx942`）

```mermaid
graph LR
    W["fp4x2 dword<br/>8 个 e2m1"] --> F["fp4x8_fnuz<br/>even/odd 两个 dword<br/>每字节 = e2m1 × 2^-7"]
    S["E8M0 code c"] --> X["byte_exp2(c, +7)<br/>f32 = 2^(c-120)"]
    F --> C["fp8x2_f32<br/>(v_cvt_pk_f32_fp8, FNUZ)"]
    C --> M["f32 乘法<br/>= e2m1 × 2^(c-127)"]
    X --> M
    M --> B["bf16_hi_pair<br/>取 f32 高 16 位（精确）"]
    B --> O["4 × i32 = 8 个 bf16<br/>→ mfma_bf16 (gfx942 走 k32 分支)"]
```

### 3.3 关键实现细节

- **转换的精确性**：`fp4x8_fnuz` 把 e2m1 的 `s e1 e0 m` 放到 FNUZ e4m3 的 bit7 / bit4..3 / bit2。FNUZ 的 bias 是 8，所以普通数和 subnormal 0.5 都正好等于原值 × 2^-7。scale 指数 +7 抵消掉这个系数。code+7 ≤ 254 推出上限 247；code 0 在 gfx950 的 `scale_f32` 里读作 0.0（code<<23），这里会读作 2^-120，所以被排除在外。
- **-0**：nibble `0x8` 映射成字节 `0x80`，在 FNUZ 里是 NaN。副本里用 `fp4_drop_negative_zero_` 把它改写成 +0（从 DSv4.1 的 `weights942.py` import，作者按 review 意见去掉了重复实现）。改写在 shuffle 之前做，因为 shuffle 只重排字节、不拆 nibble，所以先改后改结果一样，`test_gfx942_copy_is_the_gfx950_layout` 逐字节验证了这一点。
- **启动期判定**：`launch_arch()` 只对“分配给本部署的 GPU”命名（`get_assigned_physical_gpu_ids()`），结果按进程缓存。gfx942 要求 CU 数等于 304，launch 仍然只用 256 个 CTA，每个 CU 一个。
- **前提检查**：`_gfx942_copy` 要求 `is_fused_shared_expert_enabled == False`、`mxfp4_backend is AITER_TRITON_MXFP4_BF16`、kernel 是 `AiterW4A16ExpertsMonolithic`，以及 shared expert 的 `ocp_mx_linear.config.activation_quant_key is None`（即 `--quantization-config '{"linear":{"activation":null}}'`）。这样 stock 层和 launch 在数学上是同一个计算。
- **gfx950 隔离**：`a16w4.py` 的分支依据是 trace 期常量 `GFX942`（来自 FlyDSL target）；runtime 的分支依据是 `launch_arch() == "gfx942"`。gfx950 上唯一的行为变化是：设置了 `ARCH=gfx942` 时会被拒绝。作者给的证据是 30 个 build key 的 LLVM IR / ISA 与 main 逐字节一致。

## 4. 涉及的技术原理 (Technical Principles)

- **MXFP4 / E8M0**：每 32 个 e2m1（1-2-1 位）权重共用一个 8 位、纯指数的 E8M0 scale，值为 2^(c-127)。e2m1 的取值只有 {0, 0.5, 1, 1.5, 2, 3, 4, 6}，最多两位有效位，所以乘上 2 的幂之后，只要不上溢/下溢，bf16 就能精确表示。正因为这样，“取 f32 高 16 位”是精确的，不需要舍入。
- **FNUZ vs OCP FP8**：gfx942 硬件的 FP8 是 FNUZ 格式（bias 8，没有 -0，`0x80` 是 NaN，最大值 240）；gfx950 用的是 OCP e4m3（bias 7，最大值 448）。用 FP8 转换指令间接解码 FP4，等于借用 FNUZ 的指数域来装 e2m1，所以必须处理 -0 → NaN 的问题。
- **常驻 launch + 每 CU 一个 CTA**：launch 内部的 CTA 之间有握手，要求所有 CTA 同时驻留。MI355X 有 256 个 CU，正好一一对应；MI300X 有 304 个 CU，只占用其中 256 个。跨 XCD 的 handoff 使用 `sc1`（device scope）的 load/store；`test_isa_orders_handoff_data_around_av_none_fences` 在两种架构上都检查生成的 ISA。
- **process_weights_after_loading**：vLLM 加载完 checkpoint 后，会对每个带 quant_method 的模块调用 `quant_method.process_weights_after_loading(module)`，把权重原地转换成 kernel 布局。本 PR 在转换发生前截获 checkpoint 顺序的张量，另存一份。reload 有三条路径：cold-start 风格的全量处理、layerwise reload、kernel-format 直接 `copy_`，三者调用 hook 的方式各不相同（见 §7）。
- **KV cache 预算**：worker 先加载模型，再做 profiling，用 `gpu_memory_utilization × 总显存 − 模型占用 − 激活峰值` 算出 KV 容量。副本在加载期生成，因此被计入模型占用，KV 预算会相应变小，不会 OOM。

## 5. 评论区讨论亮点 (Discussion Highlights)

@okorzh-amd 留了 8 条 inline 意见和 1 条 issue 评论，作者在 `76ab5bc4e7..2b12e34ba2` 里逐条处理了：

- **`launch_arch()` 未缓存**：每个 rank 会调用 116 次，每次都走一遍 amdsmi init/shutdown。reviewer 在 8 卡 MI355X 上估算会给启动增加约 21 s。作者加了 `@functools.cache`，吞掉的异常改为 `logger.warning`。作者在 MI300X 上没能复现这个开销。
- **只有 gfx942 检查 target 与 GPU 是否一致**：在 MI355X 上设置 `ARCH=gfx942` 时，会在 vLLM 自己的 gfx950 张量上构建 FNUZ 转换。现在两个方向都会拒绝，代价是 gfx950 上多了一种新的启动拒绝。
- **load hook 失败只被存成字符串**：reload 时副本更新失败不会报错，launch 继续读旧专家。现在只要副本已存在，失败就抛错；kernel-format 的权重也会被拒绝或抛错。作者承认没有在真实 MI300X 服务上跑过 `reload_weights`。本报告认为 reload 仍有两条路径没覆盖，见 §7 第一条。
- **CI 依赖缺 stock 加载路径的文件**：已补上四个路径和 `weights942.py`。
- **MI355 step 没有在当前 head 上跑过**：作者贴出了 Buildkite CI #112642 的结果，MI355 step `115 passed, 4 skipped`，MI300 step `116 passed, 3 skipped`。`test_dequant_matches_reference` 第一次在 gfx950 上跑并通过。
- **死字段 / 重复实现 / 测试冗余**：删掉了 `layout` 和 `negative_zeros`；改为 import DSv4.1 的 -0 改写函数；删掉了一个永远通过的测试和若干重复行。`launch_arch` 末尾 7 行与 DSv4.1 `plan.py` 的重复保留了，作者提议在后续 PR 里抽成公共函数。
- **c=16 的 TTFT 离群**：reviewer 指出描述里“TTFT 不变高”与数据不符。作者改了描述，又跑了 19 轮也没复现那 3 个离群轮次，已列进 Limits。
- 目前还没有 approve。CI 方面，`checks` 字段为空，以作者在评论里贴的 Buildkite 链接为准。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| reload 后 gfx942 副本过期，launch 与 stock 层用的专家权重不同 | Medium | 见 §7 ⚠️【正确性】 |
| 显存：每 GPU 多 51.8 GiB，KV 预算降 40% | Medium | 已披露，有后续计划（#69290 / #76074）；c≥32 时只有代价、没有收益，见 §7 📝 |
| FP4 转换数值 | Low | 字节映射、scale 范围、-0 处理均已核对；两种架构上都有逐码 bit-exact 测试 |
| 兼容性：设备白名单 | Low | MI300X VF 也被映射成同一个设备名，见 §7 📝 |
| gfx950 回归 | Low | 新分支都有门控；作者证明 IR/ISA 逐字节一致；MI355 CI 绿 |
| 测试覆盖 | Low | MI300 step 进了 CI；没有“部分 reload / kernel-format reload”的用例 |
| 可维护性：hook 以 monkeypatch 方式包装 quant_method 实例方法 | Low | 沿用 DSv4.1 的做法；包装伴随整个进程生命周期，不可撤销 |
| 性能数字溯源 | Low | 来自作者本地的 A/B，镜像、命令、原始表格齐全，CI 不复现性能；见 §7 📝 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 正确性 | — | 1 | — |
| 兼容性 | — | — | 1 |
| 性能 | — | — | 2 |
| 测试 | — | — | 1 |
| 注释/文档 | — | — | 1 |

先说已核对、确认没问题的部分。以下各点均为 `[已验证]`，不单列为 finding：

- `fp4x8_fnuz` 的位映射正确：even 用 `(w<<2)&0x1C`，sign 用 `(w<<4)&0x80`；odd 用 `(w>>2)&0x1C`，sign 用 `w&0x80`。
- `byte_exp2(…, 7)` 与 `GFX942_SCALE_CODES=(1, 247)` 自洽：247+7=254 是 f32 最大的有限指数；code 0 被排除，与 gfx950 读成 0.0 的语义差异也已在注释中说明。
- 参考实现 `_reference.dequant_mxfp4` 用的是 torch 查表和 `exp2`，独立于 kernel 实现，不是结构上的孪生。
- `gfx942_expert_copy` 校验 scale 范围时，routed 与 shared 的 scale 都包含在内。
- 副本在 `process_weights_after_loading` 内生成，worker 在 profiling 之前就完成了这一步，所以 KV 预算已经计入它。按 checkpoint 形状算：每层每 rank 0.90 GiB，57 层共 51.5 GiB，与作者实测的 51.8 GiB 吻合。
- 只有在 whole-layer mono 被拒绝之后才会调用 `capture_gfx942_copies`；whole-layer mono 的 `config_refusal` 要求 CU 数等于 256，所以在 MI300X 上一定会被拒绝，不会误走 whole-layer 路径。
- Buildkite 新 step 用 `device: mi300_4`、`num_devices: 4`，与同文件里 DSv4.1 的 MI300 step 写法一致。

---

**⚠️【正确性】两条 reload 路径不经过 load hook，gfx942 副本会静默过期** `[已验证]`（代码路径；未在硬件上复现）

- **问题**: 副本只在被包装的 `quant_method.process_weights_after_loading` 里更新（`runtime/weights.py:204-262`），而且要等同一层的三个模块（routed experts、shared `gate_up_proj`、shared `down_proj`）都到齐才会 `build()`（`:212-213`）。有两条 reload 路径满足不了这个条件：
  1. `reload_weights(weights_iterator=..., is_checkpoint_format=False)`：`reload/inplace.py::reload_weights_from_iterator` 只做 `param.copy_()`，然后调用 `finalize_model_weights`。后者会跳过所有带 quant_method 的模块（`weight_utils.py:1589-1616`），hook 根本不会执行，也就不会出现作者在 review 回复里说的“raise on a reload”。
  2. checkpoint 格式但只含部分权重的 iterator reload（layerwise）：对于没收到权重的模块，`finalize_layerwise_processing` 只调用 `_place_kernel_tensors` 并打一条 warning（`layerwise.py:262-272`），不调用 hook。如果某层只更新了 routed experts 而没有更新 shared expert（或者反过来），`raw` 会一直等待：副本不更新，并且闭包里一直保留约 0.9 GiB 的 clone。
- **影响**: 在 MI300X TP4 `--monokernel` 上，任一种 reload 之后，1–16 行的 decode step（launch，读旧副本）和 ≥32 行或 mixed step（stock 层，读新权重）使用的是两套不同的专家，不报错，也没有日志。在 gfx950 上，launch 读的是 vLLM 自己的张量（零拷贝 view），kernel-format 的 `copy_` 会同步生效。所以这是 gfx942 独有的语义差异。`spec.py` 只拒绝了 `weight_transfer_config`，没有拒绝 `collective_rpc("reload_weights", ...)`。
- **行动**: 建议作者在 gfx942 上实现 `WeightReloadValidator`，直接拒绝 reload（Ergo 的 `vllm/models/ergo/amd/model.py:431` 就是这么做的，reviewer 之前也提过）。如果要支持 reload，作者应当让 hook 按模块独立更新副本的对应 slot（routed 写 0–127，shared 写 128；`e8m0_shuffle` 和 `shuffle_weight` 都是按 expert 独立处理的），并补上 kernel-format reload 的处理，再加一个“部分 reload / kernel-format reload 后副本与 stock 权重一致”的 CPU 用例。

**📝【兼容性】MI300X VF 也会被当作 MI300X 接受** `[已验证]`

- **问题**: `launch_arch()` 判断的是 `names == {"AMD_Instinct_MI300X"}`（`runtime/weights.py:67`），而 `vllm/platforms/rocm.py` 的 `_ROCM_DEVICE_ID_NAME_MAP` 把 `0x74b5`（MI300X VF，SR-IOV）也映射成了 `"AMD_Instinct_MI300X"`。README 写的是“dedicated, unpartitioned GPUs”。
- **影响**: 云上整卡 VF（304 CU）会通过所有检查，走上一条没有验证过的路径（launch 依赖跨 XCD 的 `sc1` handoff 和 10 s 的有界等待）。大概率没问题，但这和“只在 MI300X 上验证过”的说法不完全一致。
- **行动**: 建议作者要么在 README 里注明 VF 也会被接受、但未经验证，要么在 `launch_arch()` 里额外检查 asic device id，把 VF 排除掉。

**📝【性能】副本占用 51.8 GiB/GPU，但启动时没有任何提示** `[已验证]`

- **问题**: README 和 PR 描述都写了 KV 预算会从 129 GiB 降到 77 GiB，但运行时没有日志告诉用户这个代价。c≥32 时 step 走 stock 层，TPOT 与 main 持平，内存代价却一直存在。
- **影响**: 长上下文或高并发部署的用户打开 `--monokernel` 后，KV 容量少了 40%，可能更早触发 preemption，而且很难查到原因。
- **行动**: 建议作者在副本生成完成后打一条 `logger.info`（层数、总 GiB），并在 README 里写明：只有在低并发（≤16）decode 场景下才值得开启。

**📝【性能】收益里有一部分来自 baseline 共享专家的 emulation 路径；性能数字只来自作者本地** `[已验证]`

- **问题**: PR 描述 details 里写明，baseline 的共享专家走 `EmulationMxfp4LinearKernel`，c=1/4/8/16 时分别花 1.0/1.9/2.8/6.1 ms。与“不跑共享专家”的 stock step 这个下界比，launch 在 c=16 时反而慢 15%。所有 TPOT 数字都来自作者在镜像 `nightly-rocm101-5abeebdb5b` 上的本地 A/B（三次独立启动、交错执行、取中位数），命令和原始表格齐全；CI 只验证了正确性。
- **影响**: 一旦 stock 的 gfx942 共享专家路径优化了，c=8–16 的收益可能消失甚至变负。这不影响合入，但会影响 recipe 怎么推荐这个 flag。
- **行动**: 建议 review 时追问：作者是否打算在 README 里注明 c=16 的收益依赖 baseline 的 emulation 路径；或者在 stock 路径优化后重新测一次。

**📝【测试】MI355 step 的依赖列表没有覆盖 a16w4.py 新增的 import** `[已验证]`

- **问题**: `a16w4.py` 现在在模块级 import `deepseek_v41/amd/mono/common/arch.py`（`GFX942`）和 `common/gfx942.py`，gfx950 上也会 import。`(MI355) MiniMax M3 MonoKernel` 的 `source_file_dependencies` 只列了 `vllm/models/minimax_m3/amd/` 和对应的测试，没有列 `deepseek_v41/amd/mono/common/`。新的 MI300 step 列了。这个缺口在 #62712 时就存在（当时已经 import 了 `common/ops.py`），本 PR 让它更明显了。
- **影响**: 只改 `common/arch.py`（例如改 `GFX942` 的判定方式）的 PR 会改变 MiniMax 在 gfx950 上的 kernel 分支，但不会触发 MiniMax 的 MI355 step。DSv4.1 的 MI355 step 会跑，但覆盖不到 MiniMax 的 launch。
- **行动**: 建议作者顺手把 `vllm/models/deepseek_v41/amd/mono/common/` 加进 MI355 step 的依赖。

**📝【注释/文档】README 的 Toolchain 段落版本号已过时** `[已验证]`

- **问题**: `specialized_decode/README.md:106-115` 还写着 FlyDSL 0.3.4.1、“AITER `v0.1.25` in `docker/Dockerfile.rocm_base`”，而 main 的 `Dockerfile.rocm_base` 已经是 `AITER_BRANCH="v0.1.32"`。本 PR 修改了这一段的末句，补了一句“gfx942 port was validated with FlyDSL 0.5.5, from AITER v0.1.32”，于是同一段里出现两个互相矛盾的版本。此外，`test_isa_orders_handoff_data_around_av_none_fences` 的 docstring 仍写着“on gfx950”，但它现在在两种架构上都会跑。
- **行动**: 建议作者把整段统一更新为当前镜像的 FlyDSL/AITER/LLVM 版本，并同步修改该测试的 docstring。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

移植本身做得很扎实：FNUZ 转换的字节映射、+7 指数偏移、1–247 的 scale 范围和 -0 改写都核对无误，两种架构上都有 bit-exact 测试；gfx950 路径有严格门控，CI 也是绿的；副本在加载期生成，KV profiling 已经计入。合入前需要处理一点：kernel-format reload 和部分 reload 不会经过 load hook，launch 会静默地继续用旧专家。在 gfx942 上直接拒绝 reload，是最简单的修法。其余都是可选的文档和日志改进。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/models/minimax_m3/amd/specialized_decode/runtime/weights.py:229-262` — ⚠️ comment

```text
Two reload paths still bypass this hook, so the gfx942 copy can go stale silently. reload_weights(..., is_checkpoint_format=False) only copy_()s params and then calls finalize_model_weights, which skips modules that have a quant_method, so the wrapper never runs and nothing raises. A partial checkpoint-format reload is the second case: modules that receive no weights only get _place_kernel_tensors, so build() keeps waiting for the missing module and holds about 0.9 GiB of clones. In both cases the 1-16-row launches keep the old experts while stock steps use the new ones. Could you refuse reloads on gfx942 with a WeightReloadValidator (as Ergo does), or update the copy per module and handle the kernel-format path?
```

**C2** `vllm/models/minimax_m3/amd/specialized_decode/runtime/weights.py:67` — 📝 nit

```text
_ROCM_DEVICE_ID_NAME_MAP maps 0x74b5 (MI300X VF) to "AMD_Instinct_MI300X" as well, so a whole-GPU SR-IOV VF passes this check and the 304-CU check. The README says dedicated, unpartitioned GPUs only. Consider either noting in the README that VFs are accepted but not validated, or checking the asic device id here to exclude them.
```

**C3** `vllm/models/minimax_m3/amd/specialized_decode/README.md:113-115` — 📝 nit

```text
This Toolchain paragraph now cites two versions. It still says FlyDSL 0.3.4.1 and "AITER v0.1.25 in docker/Dockerfile.rocm_base", while main pins v0.1.32 and the new sentence says the gfx942 port was validated with FlyDSL 0.5.5. Could you update the whole paragraph to the current image? While you are there, the docstring of test_isa_orders_handoff_data_around_av_none_fences still says "on gfx950", but the test now runs on gfx942 too.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for porting the MiniMax-M3 FFN launch to MI300X. The FNUZ FP4 conversion checks out: the byte mapping, the +7 scale shift, the 1-247 code range and the -0 rewrite are exact. The gfx950 path stays gated, and the copy is made at load, so KV sizing accounts for it. One thing should change before merge: a kernel-format reload_weights or a partial reload never reaches the load hook. The 1-16-row launches would then silently keep the old experts while stock steps use the new ones. Refusing reloads on gfx942 would close this. The rest are optional doc and log nits.
```
