---
pr: 78201
repo: vllm-project/vllm
head_sha: 9ea449f416ac17afec7aa88355fa54bf1ecf9f97
verdict: lgtm
reviewed_at: 2026-12-29T03:34:19Z
skill: vllm-rocm-pr-review
---

# PR #78201: [ROCm][DSv4.1] Engram HIP VMM host table: find the GPU's NUMA node from its PCI address

> **Author**: @whx-sjtu | **State**: OPEN | **Date**: 2026-12-27
> **Branch**: `rocm-dsv41-engram-vmm-numa-node` → `main` | **Labels**: rocm, deepseek
> **Changes**: +35 -1 lines across 2 files | **ROCm 相关性**: 完全相关（DSv4.1 Engram 的 ROCm 专属 HIP VMM host table 路径）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

`VLLM_ROCM_ENGRAM_HIP_VMM=1` 时，DeepSeek-V4.1 Engram 的 DP 共享 host table 通过 `hipMemCreate`（HOST_NUMA location）分配在 HIP VMM pinned host memory 中，而选择 location 需要当前 GPU 的 NUMA node。原实现用 `current_platform.get_all_device_numa_nodes()[current_device_index]`，在每个 DP rank 独立 API server + `--device-ids` 分配单卡时，ROCm 平台遍历全部可见设备会抛错并返回 `None`，导致 VMM 路径被静默关闭、回退到 `/dev/shm`。本 PR 改为先用 `torch.cuda.get_device_properties()` 拿当前设备的 PCI 地址，直接读 `/sys/bus/pci/devices/<bdf>/numa_node`，失败（无 sysfs 条目或 `-1`）时再回退到原平台列表，并补了一个 2 卡 ROCm 单测。

## 2. 背景与动机 (Background & Motivation)

- Engram 表很大（PR 中实例：384006168 行 × 256，94.42 GiB），多个 DP 副本共享一份 host 副本。放在 `/dev/shm`（以及 `mmap`+register、`mlock`、`hipHostMalloc`）的页是**可迁移**的：当宿主把 GPU 所在 NUMA node 填满时，内核迁移这些页，GPU 读表期间被阻塞。作者在 prefill 实例上测到 30–128 s 的全 worker 停顿；HIP VMM host memory 不可迁移，同样的内存压力下无停顿（max request latency 3.1 s vs 42–128 s）。
- 问题在于：PD 部署中常见的「每个 DP rank 一个 API server + `--device-ids`」形态下，`_assigned_physical_gpu_ids` 只有 1 个元素，而 `RocmPlatform.get_all_device_numa_nodes()` 遍历 `range(device_count())`，对第二个设备 `device_id_to_physical_device_id(1)` 抛 `IndexError`，被外层 `except Exception` 吞掉并返回 `None`。host table 于是报 "the GPU's NUMA node is unknown"，`host_memory_supported()` 返回 False，只留下一行 INFO 日志——用户以为开了 VMM，实际没生效。
- 作者有意**不修改**平台 helper（它还服务于自动 NUMA 绑定），只改 host table 自己的查询；并提出后续可给 ROCm 增加与 CUDA 对齐的 `get_device_numa_node()`。
- PR 描述给出了修复前后的原始日志、2 卡 MI355X 上的测试输出（main 失败 / PR 通过）以及 3600 s PD 运行中 DEP2/DEP4 全部 rank 走 VMM 路径的说明。性能数字（30–128 s 停顿、3.1 s vs 42–128 s）来自作者内部压力测试，PR 中无脚本/日志链接，属 `[unverified]`，但这些数字只用于说明动机，不是本 PR 改动本身的性能声明。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/models/deepseek_v41/amd/ops/engram_host_table.py` (+17 -1) | `_gpu_numa_node()`：先按当前设备 PCI 地址读 sysfs `numa_node`，`>= 0` 直接返回；`AttributeError/OSError/ValueError` 或 `-1` 时回退到 `current_platform.get_all_device_numa_nodes()[device]` |
| `tests/distributed/test_engram_dp_shard.py` (+18) | 新增 `test_engram_hip_host_table_numa_node_with_assigned_device`（ROCm + ≥2 GPU）：monkeypatch `_assigned_physical_gpu_ids=[device]`，断言平台列表返回 `None` 而 `_gpu_numa_node()` 仍等于修改前平台给出的 node |

### 3.2 架构 / 流程图

`_gpu_numa_node()` 的新查询流程：

```mermaid
flowchart TD
    A[_gpu_numa_node 调用] --> B[device = torch.accelerator.current_device_index]
    B --> C[torch.cuda.get_device_properties device<br/>取 pci_domain_id / pci_bus_id / pci_device_id]
    C --> D["拼 BDF: dddd:bb:dd.0（小写 hex）"]
    D --> E[读 /sys/bus/pci/devices/BDF/numa_node]
    E -->|node >= 0| F[返回 node]
    E -->|node == -1| G[回退：平台列表]
    C -->|AttributeError| G
    E -->|OSError / ValueError| G
    G --> H{get_all_device_numa_nodes 返回 None?}
    H -->|是，如 --device-ids 单卡| I[RuntimeError: the GPU's NUMA node is unknown]
    H -->|否| J["返回 nodes[device]"]
    I --> K[host_memory_supported 记 INFO 并回退 /dev/shm]
```

调用方关系（均在同一文件内）：

```mermaid
graph LR
    S[host_memory_supported] --> P[_page_bytes cache]
    S --> N[_gpu_numa_node]
    P --> N
    T[_create_table] --> N
    T --> R[_check_reserve numa_node]
    N --> X[_host_allocation_prop HOST_NUMA id]
    X --> M[hipMemCreate / hipMemGetAllocationGranularity]
```

### 3.3 关键实现细节

- **设备号命名空间**：`torch.accelerator.current_device_index()` 是进程内「可见」序号；`torch.cuda.get_device_properties(visible_idx)` 返回的 PCI domain/bus/device 是该 HIP 设备的真实物理地址，因此在 `HIP_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES` 重映射以及 `--device-ids` 下都指向正确的物理卡，不需要再经过 vLLM 的 logical→physical 映射。这正是本 PR 绕开平台列表失败点的关键。
- **BDF 格式**：`f"{domain:04x}:{bus:02x}:{device:02x}.0"`——小写 hex、4 位 domain、function 固定 0。与 sysfs 目录名格式一致（本机 sysfs 实测 GPU 为 `0002:00:01.0`、`0003:00:01.0` 等，`numa_node` 分别为 0/1），也与 torch 自带 `torch/numa/binding.py::_get_numa_node_index_for_device_index` 的拼法逐字相同。
- **异常面**：`AttributeError` 覆盖旧版 torch 没有 `pci_domain_id` 属性的情况；`OSError` 覆盖容器无 `/sys`、BDF 不存在；`ValueError` 覆盖内容无法解析。`-1`（固件未给出 PCI 设备的 NUMA 亲和性）走回退。
- **回退路径**行为与 main 完全相同（只是把 `current_device_index()` 提到前面复用）。
- 无新 env var、无新依赖、不改平台层与 CUDA 路径；仅在 `VLLM_ROCM_ENGRAM_HIP_VMM=1` 时被调用，影响面很小。

## 4. 涉及的技术原理 (Technical Principles)

- **HIP VMM host allocation**：`hipMemCreate` 配合 `hipMemAllocationProp.location = {HOST_NUMA, node}` 在指定 NUMA node 上分配 pinned host 物理页，再用 `hipMemExportToShareableHandle(POSIX_FD)` 导出 FD，经 unix socket 发给其他 DP rank 映射。这类页由驱动持有、不可被内核迁移，而 `/dev/shm`、`mlock` 页在 NUMA 平衡/压缩时可以被迁移。
- **PCI 设备的 NUMA 亲和性**：Linux 在 `/sys/bus/pci/devices/<domain:bus:device.function>/numa_node` 暴露设备所连 root complex 所属的 NUMA node；单 NUMA 主机或未提供 ACPI `_PXM` 的虚机上常为 `-1`。torch 的 NUMA 绑定 helper 把 `-1` 视为 node 0。
- **vLLM 设备号三命名空间**：`interface.py` 明确区分 logical（local rank，索引 `_assigned_physical_gpu_ids`）、visible（torch 序号）与 physical（amdsmi/NVML 序号）。`RocmPlatform.get_all_device_numa_nodes()` 以 `range(device_count())`（visible 数量）作为 logical ID 去查 `_assigned_physical_gpu_ids`，当后者长度小于可见设备数（`--device-ids` 单卡）时必然越界——这就是本 PR 的根因。
- **GPU 分区**：MI300X/MI355X 的 CPX 等分区模式下，多个 HIP 设备共享同一个物理 PCI function，HIP 设备属性不提供 function 号，固定 `.0` 会落到物理卡本身，NUMA 结果仍正确（与 torch helper 同一假设）。

## 5. 评论区讨论亮点 (Discussion Highlights)

截至 review 时 PR 无任何 issue comment、inline review comment 或 review；已请求 @tjtanaa、@dllehr-amd、@hongxiayang、@Fangzhou-Ai review。CI 只跑了 pre-commit / DCO 等 GitHub Actions（均通过），Buildkite（含 AMD 镜像任务）尚未触发。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：sysfs 返回的 node 与旧平台列表不一致 | Low | 二者都来自同一内核拓扑；新测试正是断言二者相等 |
| 兼容性：`numa_node == -1` 的主机在 `--device-ids` 下仍然无法走 VMM | Low | 见 §7「`-1` 时仍回退到已知会失败的平台列表」 |
| 兼容性：容器无 `/sys` / 旧版 torch 无 PCI 属性 | Low | 被 `OSError` / `AttributeError` 捕获，行为退回 main |
| 测试覆盖：AMD Buildkite 尚未运行，回退分支无测试 | Low | 见 §7 两条【测试】备注 |
| 可维护性：同一 sysfs 查询在 torch、XPU 平台、本文件各有一份 | Low | 见 §7【设计】备注 |
| 性能 | — | 每次调用多一次小文件读取，`_page_bytes` 有缓存，调用次数个位数，可忽略 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 兼容性 | — | — | 1 |
| 测试 | — | — | 2 |
| 可维护性 | — | — | 1 |
| 设计 | — | — | 1 |
| 正确性 | — | — | 1 |

核心改动经核对是正确的：`torch.cuda.get_device_properties()` 取的是可见设备对应的物理 PCI 地址，BDF 拼法与 sysfs 目录名及 torch 自带 NUMA helper 一致，且失败时完整退回 main 的行为。以下均为非阻塞备注。

**📝【兼容性】`numa_node == -1` 时仍回退到在 `--device-ids` 下已知会失败的平台列表** `[已验证]`（amdsmi 在这类主机上返回值 `[推测]`）

- **问题**: `engram_host_table.py:138` 只在 `node >= 0` 时返回，`-1` 落到 `:142` 的 `get_all_device_numa_nodes()`；而本 PR 要解决的场景（`--device-ids` 单卡）下该函数恒返回 `None`（`rocm.py:1489-1512` 遍历 `range(device_count())` 越界后被 `except Exception` 吞掉），于是 `:144` 抛 RuntimeError。torch 自带的 `torch/numa/binding.py::_get_numa_node_index_for_device_index` 用相同 BDF 拼法，但对 `-1` 取 `max(node, 0)`。
- **影响**: 在 GPU 的 sysfs `numa_node` 为 `-1` 的主机（单 NUMA 主机或未透传 NUMA 拓扑的虚机）上，`VLLM_ROCM_ENGRAM_HIP_VMM=1` + `--device-ids` 仍会静默回退到 `/dev/shm`，与 PR 描述「holds under `--device-ids`」的说法在这类主机上不符。这不是回归（main 在这里同样失败），常见的双路 MI355X 服务器上 `numa_node` 为非负值，不受影响。
- **行动**: 建议作者在 `/sys/devices/system/node/online` 只有一个 node 时把 `-1` 视为 0（与 torch helper 一致），或至少在注释里写明 `-1` 时 `--device-ids` 部署仍不走 VMM。

**📝【测试】AMD Buildkite 尚未运行，需确认 MI355 任务通过后再合入** `[已验证]`

- **问题**: `gh pr checks` 只有 GitHub Actions（pre-commit、DCO 等）通过，Buildkite 未触发（PR 尚无 `ready` label）。新测试所在的 `tests/distributed/test_engram_dp_shard.py` 已在 `.buildkite/test_areas/distributed.yaml` 的 AMD 镜像任务 `:amd: (MI355) Distributed DP Extended`（`mi355_4`，`optional: false`，`source_file_dependencies` 包含 `vllm/models/deepseek_v41/` 与该测试文件）中运行。
- **影响**: 目前唯一的验证是作者在 2 张 MI355X 上的本地运行；CI 环境（容器 sysfs、amdsmi 版本）下 sysfs 与 amdsmi 是否给出相同 node 尚未在 CI 中证实。
- **行动**: 建议 review 时追问：加 `ready` 后确认 MI355 Distributed DP Extended 任务中该测试为 passed（而非 skipped）。

**📝【测试】新测试只覆盖 sysfs 成功分支，回退分支没有测试** `[已验证]`

- **问题**: `test_engram_dp_shard.py:1178-1189` 在真实 sysfs 可读、`numa_node >= 0` 时，只走 `engram_host_table.py:130-139` 的新分支；`-1` / `OSError` / `AttributeError` 回退到平台列表、以及两者都失败时 `RuntimeError` 的路径均无测试。同时 `expected` 取自 amdsmi，测试隐含假设 amdsmi 与 sysfs 结果一致（合理，但若 CI 机器 sysfs 为 `-1`，测试会以 RuntimeError 失败而非 skip）。
- **影响**: 回退分支被后续改动破坏时无测试拦截；在 `numa_node == -1` 的 CI 主机上该测试会误报失败。
- **行动**: 建议作者补一个用 monkeypatch `builtins.open`（或让 `get_device_properties` 抛 `AttributeError`）走回退分支的小用例，并在 sysfs 读到 `-1` 时 `pytest.skip`。

**📝【可维护性】`except ...: pass` 静默吞掉 sysfs 失败原因** `[已验证]`

- **问题**: `engram_host_table.py:140-141` 对三类异常直接 `pass`，`-1` 也无任何日志；回退再失败时最终只剩 `host_memory_supported()` 里的 INFO "the GPU's NUMA node is unknown"。
- **影响**: 用户看到 VMM 没生效时，无法分辨是 sysfs 不可读（如容器无 `/sys`）、`-1`、torch 缺属性还是平台列表失败——这正是本 PR 动机里「只有一行 INFO」的同类可观测性问题。
- **行动**: 建议作者在回退前加一行 `logger.debug`（或把 sysfs 失败原因拼进最终 RuntimeError 的消息）。

**📝【设计】同一 sysfs 查询已在 torch 与 XPU 平台中存在，ROCm 平台仍缺 per-device 接口** `[已验证]`

- **问题**: 新代码与 `torch/numa/binding.py::_get_numa_node_index_for_device_index`、`vllm/platforms/xpu.py:877-888` 的 `get_device_numa_node` 是同一逻辑；CUDA（`cuda.py:945`）、XPU 都有 `get_device_numa_node()`，`RocmPlatform` 没有，`get_all_device_numa_nodes()` 在 `--device-ids` 下仍失败，自动 NUMA 绑定也因此被关闭（PR 日志中的 WARNING 仍会出现）。作者已在描述中说明这是有意的范围控制。
- **影响**: 现在不影响正确性；但后续若再有 ROCm 代码需要「当前设备的 NUMA node」，会再复制一份，或继续踩平台列表的坑。
- **行动**: 建议作者按描述中提到的 follow-up 把该查询收进 `RocmPlatform.get_device_numa_node()`（与 CUDA/XPU 对齐），届时本函数改为调用它；可在注释中留一个指向 follow-up 的说明。

**📝【正确性】回退分支用 visible 序号索引 logical 列表（既有问题）** `[已验证]`

- **问题**: `engram_host_table.py:145` 的 `nodes[device]` 中，`nodes` 按 logical ID 排列（`rocm.py` 中经 `device_id_to_physical_device_id(device_id)`），`device` 却是 torch visible 序号；`interface.py` 的注释明确写了 "torch device indices are visible IDs, not vLLM logical IDs"。此行为与 main 相同，非本 PR 引入。
- **影响**: 只有在 sysfs 失败且 logical→visible 映射非恒等时才会取到别的卡的 node（结果仅是性能次优，不影响数值）；实际组合较少见。
- **行动**: 建议作者在做 ROCm `get_device_numa_node()` follow-up 时一并消除这里的命名空间混用，本 PR 可不处理。

## 8. 结论 (Verdict)

**✅ LGTM**

改动小而准确：按当前可见设备的物理 PCI 地址读 sysfs，绕开了 `--device-ids` 下平台列表必然失败的点，BDF 拼法与 sysfs 及 torch 自带 helper 一致，失败时完整退回 main 行为，且只在 opt-in 的 `VLLM_ROCM_ENGRAM_HIP_VMM=1` 下生效。所有意见均为非阻塞备注；合入前确认 AMD MI355 Buildkite 任务中新测试通过即可。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/models/deepseek_v41/amd/ops/engram_host_table.py:136-139` — 📝 nit

```text
When sysfs reports `numa_node == -1`, this falls through to `get_all_device_numa_nodes()`, which in the `--device-ids` case this PR targets always returns None, so the VMM path is still disabled on such hosts (not a regression, main fails there too). torch's own `torch/numa/binding.py` uses the same BDF format and treats -1 as node 0. Consider mapping -1 to 0 when the host has a single online NUMA node, or noting in the comment that -1 hosts still fall back to /dev/shm.
```

**C2** `vllm/models/deepseek_v41/amd/ops/engram_host_table.py:140-141` — 📝 nit

```text
The sysfs failure is swallowed silently, so when the fallback also fails the user only sees "the GPU's NUMA node is unknown" without knowing whether /sys was unreadable, the node was -1, or torch lacked the PCI attributes. Could you add a `logger.debug` here, or include the sysfs error in the final RuntimeError message? It would make the next "VMM silently off" report much easier to diagnose.
```

**C3** `tests/distributed/test_engram_dp_shard.py:1178-1189` — 📝 nit

```text
This test covers the sysfs success path only; the fallback to the platform list (sysfs -1, OSError, or missing `pci_domain_id`) has no coverage. Consider a small case that forces the fallback (e.g. monkeypatching `get_device_properties` to raise AttributeError). Also, on a CI host where sysfs reports -1 this test fails with RuntimeError rather than skipping; a `pytest.skip` for that case would avoid a false failure. Please also confirm it passes in the MI355 Distributed DP Extended job once Buildkite runs.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Reading the NUMA node from the current device's PCI address is a clean fix: the properties come from the visible device, so they stay correct under --device-ids and visible-device masks, the BDF format matches sysfs and torch's own NUMA helper, and every failure falls back to main's behavior. Optional notes: hosts reporting numa_node -1 still fall back to /dev/shm under --device-ids, a debug log on the swallowed sysfs error would help, and the fallback branch has no test. Approve once the MI355 Buildkite job passes.
```
