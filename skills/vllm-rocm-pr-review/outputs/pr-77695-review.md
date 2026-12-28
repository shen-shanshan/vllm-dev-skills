---
pr: 77695
repo: vllm-project/vllm
head_sha: 9f159f8a51eef5f303582b134d749085a08d434e
verdict: needs-work
reviewed_at: 2026-12-28T07:45:52Z
skill: vllm-rocm-pr-review
---

# PR #77695: [ROCm][Perf] HY4.1 Flash: run the IndexPool pool and query kernels on gfx950

> **Author**: @ZhengGong-amd | **State**: OPEN | **Date**: 2026-12-25
> **Branch**: `hyperloom/a6de33166af2-flash-rocm-indexpool-kernels` → `main` | **Labels**: rocm, ci/build
> **Changes**: +394 -53 lines across 4 files | **ROCm 相关性**: 部分相关（AMD indexer 改用 NVIDIA 目录下的 Triton kernel；同时修改了 NVIDIA 路径的共享 kernel 文件）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
> 静态 review，未运行任何 PR 代码。PR head `9f159f8a51`（2026-12-28 已 rebase），merge base `0cdaf5826d`；与当前 main（`c1697d115a`）无冲突，mergify 在 12-25 的冲突提示已过期。与 #77694 在 `compressed_indexer.py` 上可以自动合并。

---

## 1. 总结 (Summary)

HY4.1 Flash 的 12 个 sparse 层在 ROCm 上准备 compressed indexer 的输入时，新 group key 要经过 `gated_pool` → `rotate_indexer` → `fwht_quantize` → `write_pool`，query 要经过 `rotate_indexer` → `fwht_quantize` → head 权重缩放，都是 torch 算子链，decode 32 token 时每次 forward 合计 4.1 ms。NVIDIA 路径（#68770）已经各用一个 Triton kernel 完成，但其中调用了只有 CUDA libdevice 才有的 `tldevice.div_rn`，在 ROCm 上无法编译。本 PR 把这一处改成两个后端都支持的 `tl.div_rn`，给 `pool_quantize_write` / `quantize_query` 增加可选的 `inverse`（rope 频率表）参数，并让 gfx950 上的 AMD indexer 直接调用这两个 kernel。

## 2. 背景与动机 (Background & Motivation)

- 两个 kernel 在 FP8 量化时 clamp 到 448 并转成 `float8e4nv`（OCP FP8），只适用于 gfx950；gfx942 的 FNUZ 格式需要不同的 clamp 和类型，所以加了 gfx950 门控。AMD indexer 构造时本来就要求 OCP FP8。
- `inverse` 参数让 AMD 侧传入模块已有的 `rope_inverse` buffer，保证 kernel 和 torch 链用同一张频率表；作者测到在 gfx950 上直接在设备上计算会有 14/32 项差 1 ulp。
- 作者给出的收益（TP2，MI355X）：TPOT 降低 10.7–15.6%，吞吐提升 11–18.5%；这两步本身 4093 → 376 µs（32 token）。query 的 FP8 结果与 torch 链逐位一致；pool 行在 276,156 行中有 78 行最多 10 个字节不同（FP32 ulp 级差异碰上 BF16 舍入边界）。精度 GPQA/GSM8K 无显著变化。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/models/hy_v4_flash/nvidia/indexpool_ops.py` | `_rotate_fwht_quantize` 中 `tldevice.div_rn` → `tl.div_rn`；`_rope_arguments`、`quantize_query`、`pool_quantize_write` 增加可选 `inverse`，为 None 时行为不变 |
| `vllm/models/hy_v4_flash/amd/compressed_indexer.py` | 从 `..nvidia.indexpool_ops` 导入两个 kernel；`self.fused = on_gfx950() and rope_dim == 64`；抽出 `_write_pool` / `_quantize_query`，`fused` 时调用 kernel，否则保留原 torch 链 |
| `tests/models/hy_v4_flash/test_rocm_indexpool_fused.py` | 新文件：两个 kernel 与 torch 链对比（含 M-RoPE / 1-D、head 补齐、0 slot）、CUDA graph replay、关闭 `fused` 后 indexer 与模块参考实现对比（gfx950 only） |
| `.buildkite/test_areas/models_basic.yaml` | 把新测试加入 MI355 的 Basic Models 步骤 |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[FlashCompressedIndexer.forward] --> B[prepare_groups]
    B --> C[_write_pool]
    C --> D{self.fused<br/>gfx950 且 rope_dim==64}
    D -->|是| E[cat values,gates<br/>pool_quantize_write<br/>一个 Triton kernel]
    D -->|否| F[gated_pool → rotate_indexer<br/>→ fwht_quantize → write_pool]
    A --> G[_quantize_query]
    G --> H{self.fused}
    H -->|是| I[quantize_query<br/>一个 Triton kernel]
    H -->|否| J[rotate_indexer → fwht_quantize<br/>→ 权重缩放 → head 补齐]
    E & F & I & J --> K[rocm_fp8_paged_mqa_logits → select_groups]
    subgraph 共享文件 nvidia/indexpool_ops.py
        L[_rotate_fwht_quantize<br/>tl.div_rn 取代 tldevice.div_rn]
        M[_rope_arguments<br/>新增 inverse 参数]
    end
    E -.-> L
    I -.-> L
```

### 3.3 关键实现细节

- AMD 侧仍有两个 `nn.Linear`（`key_value_projection`、`key_gate_projection`），fused 路径先 `torch.cat((values, gates), -1)` 拼成 kernel 需要的 `[slots, ratio, 256]`；NVIDIA 侧是一个合并的 `key_projection`。
- AMD 传 `mx_scales=False`，因为 AMD 的 logits kernel 读 FP32 scale；head 补齐数沿用 AMD 的 `max(16, next_power_of_2(num_heads))`。
- 重构后的 torch 链与原代码一致（`raw.float()` 改在调用处做），非 gfx950 的 OCP FP8 设备（如 gfx12）继续走这条链；新测试 `test_compressed_indexer_eager_chain_matches_reference` 在 gfx950 上手动关掉 `fused` 来覆盖它。
- NVIDIA 侧只有 `div_rn` 一处数值相关的改动；`inverse=None` 时仍按 `(theta, device)` 缓存在设备上计算频率表。

## 4. 涉及的技术原理 (Technical Principles)

- **IndexPool 的 key/query 量化**：新 group 的 key 由组内若干 token 经门控加权池化、RMSNorm、RoPE、FWHT（快速 Walsh–Hadamard 变换，用于把能量摊平、降低量化误差）后，按行求 amax 得到 2 的幂次 scale，再量化成 FP8 写入 pool；query 做同样的 RoPE + FWHT + FP8 量化，并把 scale 折进 head 权重。整条链都是逐行小算子，融合成一个 kernel 主要省的是 launch 和中间张量读写。
- **`div_rn` 与 libdevice**：`tldevice`（`triton.language.extra.libdevice`）在 CUDA 和 HIP 后端的函数集合不同，`div_rn` 只在 CUDA libdevice 中存在；`tl.div_rn` 是 Triton 核心语言的 IEEE 舍入到最近的除法，两个后端都能编译。两者在 CUDA 上语义相同，但生成的指令序列不一定逐字一致。
- **OCP FP8 与 FNUZ**：gfx950 使用 OCP `e4m3fn`（最大 448），gfx942 使用 `e4m3fnuz`（最大 240），所以 clamp 常数和目标类型都与架构绑定。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 只有 mergify 在 12-25 提示有冲突；PR 已在 12-28 rebase 到 `0cdaf5826d`，该提示已过期。
- 作者在描述中明确说明：NVIDIA 路径的改动没有运行过，因为 CI 只在 MI355 上运行 `tests/kernels/test_hy_v4_flash_kernels.py`，而 `test_pool_quantize_write` 在 ROCm 上被跳过。
- 作者也说明 kernel 是从 `nvidia/indexpool_ops.py` 导入，而不是移到 `common/`。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性 | Low | AMD 侧 query 逐位一致、pool 行仅舍入边界差异；精度评测无变化 |
| 兼容性 | Medium | 修改了 NVIDIA 路径的共享 kernel，但没有在 NVIDIA 上运行；见 §7 |
| 测试覆盖 | Medium | NVIDIA 侧对应测试不在任何 NVIDIA CI 步骤中；本 head 尚未跑过 Buildkite |
| 可维护性 | Low | AMD 模块依赖 `nvidia/` 下的文件；两个 Linear + `cat`；见 §7 |
| 性能 | Low | `cat` 多一次拷贝，量级远小于收益 |

---

## 7. Review 意见 (Findings)

| 意见类型 | 数量 |
|---------|------|
| 【兼容性】 | 1 |
| 【设计】 | 1 |
| 【性能】 | 1 |
| 【测试】 | 1 |

**⚠️【兼容性】NVIDIA 路径的 kernel 被修改，但没有在 NVIDIA 上运行过** `[已验证]`
- **问题**：`nvidia/indexpool_ops.py:100` 把 `tldevice.div_rn` 改为 `tl.div_rn`，这是 NVIDIA 上 HY4 Flash 的 query 和 pool 量化 kernel（`_rotate_fwht_quantize`）。作者说明没有在 NVIDIA 上运行。核实 CI 配置：`tests/kernels/test_hy_v4_flash_kernels.py` 只出现在 `kernels.yaml` 中 `Miscellaneous Kernels` 的 AMD mirror 命令里，B200 步骤不运行它，而唯一覆盖这段 kernel 的 `test_pool_quantize_write` 带 `requires_cuda`，在 MI355 上被跳过（`quantize_query` 在 NVIDIA 侧没有单独的单测）。因此 CI 对这一改动在 NVIDIA 上没有任何覆盖。
- **影响**：两者都是舍入到最近的除法，预期结果一致；但如果 `tl.div_rn` 在 CUDA 上的实现与 libdevice 的 `div_rn` 有任何差异，NVIDIA 上的 FP8 scale 选择会悄悄改变，且没有测试会发现。
- **行动**：作者应当在合入前，在一块 NVIDIA GPU 上运行一次 `pytest tests/kernels/test_hy_v4_flash_kernels.py -k pool_quantize_write`（两个 kernel 共用 `_rotate_fwht_quantize`），并把结果贴到描述中；或请有 NVIDIA 机器的 reviewer 帮忙确认。

**📝【设计】AMD 模块从 `nvidia/` 导入 kernel** `[已验证]`
- **问题**：`amd/compressed_indexer.py:17` 从 `..nvidia.indexpool_ops` 导入 `pool_quantize_write` 和 `quantize_query`。作者在描述中承认这一点，但没有说明原因。
- **影响**：以后只关注 NVIDIA 的修改（例如再引入 CUDA 专属的 `tldevice` 函数）会直接破坏 ROCm；`nvidia/indexpool_ops.py` 还导入了 `SparseIndexerTopk` 等 NVIDIA 侧依赖。新的 MI355 测试能发现编译失败，但这个约束从目录名上看不出来。
- **行动**：建议作者把这两个 kernel 及其辅助函数移到 `hy_v4_flash/common/`（与 `common/indexpool_cache.py` 并列），或至少在 `nvidia/indexpool_ops.py` 顶部注明这些 kernel 也被 ROCm 使用、不能使用 CUDA 专属的 libdevice 函数。

**📝【性能】fused 路径先 `cat` 两个投影的结果** `[已验证]`
- **问题**：`amd/compressed_indexer.py:96-101` 分别做 `key_value_projection` 和 `key_gate_projection` 两次 FP32 GEMM，再 `torch.cat` 成 kernel 需要的输入；NVIDIA 侧用一个合并的 `key_projection`。
- **影响**：每个 sparse 层多一次 GEMM launch 和一次拷贝，与本 PR 的收益相比很小。
- **行动**：可选。建议作者在后续 PR 中加载权重时把两个 Linear 合并成一个，与 NVIDIA 侧保持一致。

**📝【测试】本 head 尚未跑过 Buildkite** `[已验证]`
- **问题**：只跑了 pre-commit、DCO 等轻量检查。新测试已加入 `models_basic.yaml` 的 MI355 步骤。
- **行动**：建议 maintainer 合入前 `/ci run`，确认 MI355 Basic Models 和 Miscellaneous Kernels 通过。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**：AMD 侧实现正确，收益显著且证据完整；但本 PR 修改了 NVIDIA 路径的共享 kernel，而 CI 在 NVIDIA 上对此没有任何覆盖。合入前需要在 NVIDIA 上运行一次对应的 kernel 测试。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/models/hy_v4_flash/nvidia/indexpool_ops.py:100` — ⚠️ comment

```text
This changes the NVIDIA quantization kernel, and nothing in CI covers it on NVIDIA: tests/kernels/test_hy_v4_flash_kernels.py only runs in the MI355 mirror of Miscellaneous Kernels, where the requires_cuda test_pool_quantize_write is skipped. tl.div_rn and libdevice div_rn should both round to nearest, but if they differ the FP8 scale choice on NVIDIA changes silently. Could you run `pytest tests/kernels/test_hy_v4_flash_kernels.py -k pool_quantize_write` (both kernels share _rotate_fwht_quantize) once on an NVIDIA GPU and add the result to the description?
```

**C2** `vllm/models/hy_v4_flash/amd/compressed_indexer.py:17` — 📝 nit

```text
The AMD indexer now depends on kernels under nvidia/, so a later NVIDIA-only change, such as another CUDA-only libdevice call, would break ROCm. Consider moving pool_quantize_write and quantize_query with their helpers to hy_v4_flash/common/, or at least noting at the top of nvidia/indexpool_ops.py that ROCm uses these kernels too.
```

**C3** `vllm/models/hy_v4_flash/amd/compressed_indexer.py:96-101` — 📝 nit

```text
Nit for a follow-up: the fused path runs two FP32 projections and then concatenates them for the kernel. Merging key_value_projection and key_gate_projection into one Linear at load time, as the NVIDIA side's key_projection does, would save a GEMM and a copy per sparse layer.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
The AMD side looks good: the indexer reuses the NVIDIA IndexPool kernels on gfx950 with its own frequency table, the eager chain stays for other GPUs, and the bit-identical query and accuracy results are convincing. One request before merge: the tl.div_rn change edits the NVIDIA kernel, and CI never runs those tests on NVIDIA, so please run test_pool_quantize_write once on an NVIDIA GPU. Optionally, move the shared kernels to common/ so ROCm no longer depends on nvidia/.
```
