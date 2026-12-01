# vLLM Fast Start（Preload / Weight Cache Daemon）特性代码走读技术文档

> **分析代码版本**: vLLM `main`，commit `10b1fed689`
> **最后更新**: 2026-12-01

> **文档版本**: 2.0（1.0 版基于 upstream `2fb320d830`，2026-10-26）
> **对应 RFC**: [#56049 [Feature]: Fast Start For vLLM](https://github.com/vllm-project/vllm/issues/56049)（作者 @liusy58，Open）

---

## 文档概述

**Fast Start** 是 vLLM 为缩短引擎**重启 / 扩缩容**启动时间而引入的一组能力，用户可见的名字是 **Preload**（`vllm preload`）。它的核心是一个**常驻的、每 GPU 一个的权重守护进程（Weight Cache Daemon）**：守护进程只做一次「读 checkpoint → 量化后处理 → TP/EP 切分 → warmup」，然后把处理好的权重常驻显存，新的 vLLM 引擎通过**本地共享句柄**（CUDA IPC handle 或 VMM 文件描述符）直接映射这些权重（zero-copy），从而跳过磁盘加载、权重后处理和 kernel autotune。

用户侧的入口非常简单：

```bash
vllm preload --model /path/to/model --tensor-parallel-size 4                    # 启动守护进程
vllm serve   /path/to/model --tensor-parallel-size 4 --load-format ipc_cache    # 引擎从守护进程加载
```

**相对 1.0 版（`2fb320d830`）的主要变化**：

| 方向 | 变化 | PR |
|------|------|----|
| 导出格式 | `TensorEntry` 按张量导出 → **manifest + 按 storage 导出**；守护进程在 warmup 后 `capture_state()` 并**丢弃 model** | #64641 / #68210 |
| 本地共享后端 | 新增可插拔 `IPCBackendBase`：`torch_ipc`（默认）与 `vmm_ipc`（cuMem/hipMem + POSIX FD，`SCM_RIGHTS` 传递） | #68210 |
| Loader 模式 | **删除 `copy` 模式**与 `release` 命令，`ipc_cache` 只剩 zero-copy | #68388 |
| D2D 权重 | 新副本可以从已加载副本**直接拷贝权重**：同机 `peer_ipc`、跨机 Mooncake RDMA（`--weight-cache-seed`） | #64641、#70534 |
| Warmup 缓存 | 拆为 `warmup_cache/` 包：FlashInfer autotune 表 + **compiled cache bundle**；新增可插拔共享 store（Mooncake） | #65168 / #63753 / #68460 / #70533 |
| 显存账 | IPC 回退磁盘后**退还外部权重 charge**（`ExternalWeightCharges`） | #63488 |
| 生命周期 | 任一 rank 退出则整个 preload 组退出；D2D 拷贝租约（lease）保证优雅退出 | #63692 / #64641 |
| 量化 | online FP8、CUTLASS NVFP4、ModelOpt FP8 / block FP8 / INT8、compressed-tensors FP8 / block FP8 / WNA16 / W8A8 INT8、AutoGPTQ/AWQ Marlin 等 | #63672 #63754 #64119 #63673 #63976 #68328 #68176 #70161 |
| 模型 | Qwen4Exp PLE（Engram）CPU offload 表：私有 pinned 与 DP 共享两种 | #69627 / #70786 |
| Cache key | 新增多模态跳过组件、Engram 布局、`indexer_kv_dtype` 字段 | #66396 / #69627 / #70786 |
| 移除 | 引擎侧 `daemon_lost` Event、in-place `load_weights` reload、`peer_cache` 内部 load format | #68388 / #70534 |

**本文覆盖范围**：

| 范围 | 内容 |
|------|------|
| 已合入 main | 权重守护进程、`ipc_cache` loader、`vllm preload` CLI、TP/PP/DP/EP/多节点、MTP/EAGLE draft 组、两种本地共享后端、预处理权重的量化契约、显存记账与回退、守护进程退出检测、FlashInfer autotune 预热、compiled cache 种子、共享 store、D2D 权重镜像、Qwen4Exp PLE offload |
| RFC 中尚未完成 | 统一 autotune cache、daemon-loss 接入 health check、output-equivalence CI、Supervised restart、跳过 `profile_run`、import 开销优化、启动指标等（见 5.6 节） |

**目标读者**：

- 希望理解 vLLM 启动路径、权重加载机制的开发者
- 需要在 K8s / 弹性扩缩容场景下缩短 vLLM 冷启动时间的部署工程师
- 准备为 Fast Start roadmap 贡献代码的社区开发者

**阅读指南**：只想会用 → 直接看第五部分；想理解原理 → 第一部分 + 第三部分 3.1~3.4；想了解多副本扩容 → 3.6、3.7；想贡献代码 → 第二、三部分 + 5.6 Roadmap + 附录 A。

---

# 第一部分: Fast Start 基础与架构总览

## 1.1 Fast Start 原理

### 1.1.1 问题：vLLM 启动时间都花在哪里

一个 vLLM 引擎从 `vllm serve` 到能接收请求，大致经历以下阶段：

```mermaid
flowchart LR
    A["进程启动 & import<br/>(API server / EngineCore / Workers)"] --> B["分布式初始化<br/>NCCL / custom AR"]
    B --> C["模型构建<br/>create_model"]
    C --> D["读 checkpoint<br/>load_weights (磁盘/网络 IO)"]
    D --> E["权重后处理<br/>process_weights_after_loading<br/>(量化 / repack / shuffle / MLA 吸收)"]
    E --> F["torch.compile / JIT 编译"]
    F --> G["profile_run<br/>测量显存"]
    G --> H["Kernel warmup<br/>FlashInfer autotune"]
    H --> I["CUDA Graph capture"]
    I --> J["Ready"]

    style D fill:#ffcccc
    style E fill:#ffcccc
    style F fill:#ffe0b3
    style H fill:#ffe0b3
```

对于大模型（如 100B+ MoE、FP8/FP4 量化），红色的 **checkpoint 读取 + 权重后处理** 往往要数分钟；橙色的 **JIT 编译与 FlashInfer autotune** 在大 MoE 模型上也是剩余启动时间的主要组成。而这些工作在**同一份模型、同一份并行配置**下每次重启都是重复的。

可以把启动时间写成：

$$
T_{\text{start}} = T_{\text{import}} + T_{\text{dist}} + \underbrace{T_{\text{load}} + T_{\text{postproc}}}_{\text{权重}} + \underbrace{T_{\text{compile}}}_{\text{JIT}} + T_{\text{profile}} + \underbrace{T_{\text{autotune}}}_{\text{kernel 调优}} + T_{\text{cudagraph}}
$$

Fast Start 的思路是：**把与引擎生命周期无关、只与「模型 + 配置 + 硬件」相关的产物（artifact）缓存下来并跨引擎、跨副本复用**。目前已落地三类 artifact：

| Artifact | 节省的阶段 | 复用范围 |
|----------|-----------|---------|
| 后处理后的权重 | $T_{\text{load}} + T_{\text{postproc}} \rightarrow T_{\text{map}}$（秒级） | 节点内：守护进程 → 引擎（zero-copy）；跨副本：守护进程 → 守护进程（拷贝） |
| FlashInfer autotune 表 | $T_{\text{autotune}} \rightarrow T_{\text{cache\_load}}$ | 磁盘缓存、D2D、共享 store |
| Compiled cache bundle（FlashInfer cubin / JIT workspace） | $T_{\text{compile}}$ | D2D 描述符 + 共享 store 取数据 |

### 1.1.2 基本思想

```mermaid
flowchart TB
    subgraph Before["传统重启"]
        direction LR
        E1["Engine #1<br/>读盘+后处理+tune"] -->|"crash / 升级 / 缩容"| E2["Engine #2<br/>再次 读盘+后处理+tune"]
    end
    subgraph After["Fast Start"]
        direction LR
        D["Weight Cache Daemon<br/>(每 GPU 一个)<br/>读盘+后处理+tune 只做一次"]
        F1["Engine #1"]
        F2["Engine #2"]
        D -- "本地共享句柄映射 (zero-copy)" --> F1
        D -- "本地共享句柄映射 (zero-copy)" --> F2
        M["Mirror Daemon<br/>(新副本)"]
        D -- "D2D 权重拷贝<br/>peer_ipc / RDMA" --> M
    end
```

四个关键设计点：

1. **缓存的是「后处理 + warmup 之后」的权重**：守护进程跑完 `process_weights_after_loading`（FP8 重量化、MoE shuffle/repack、NVFP4 swizzle 等）以及 warmup，再用 manifest 记录最终的 canonical 参数与 buffer（包括 warmup 中新建或替换的张量）。引擎侧进入「预处理模式」（`weights_already_processed()`），只重建 Python 侧状态（例如 MoE kernel 对象），不再改动张量。
2. **zero-copy 共享显存**：引擎直接映射守护进程的分配，每张 GPU 只有一份权重；显存账本里把这部分从 `gpu_memory_utilization` 中扣掉。`copy` 模式已在 #68388 删除（它会让显存翻倍、启动比冷启动还慢）。
3. **按 storage 而不是按张量共享**：manifest 把每个张量描述为某个 storage 上的视图（offset / shape / stride / dtype），共享 storage（tied 权重、MLA 的 `W_UV` / `W_UK_T`）只导出一次，引擎侧重建后保持相同的别名和显存占用。
4. **严格的缓存校验 + 可靠回退**：守护进程和引擎各自计算 `WeightCacheKey` 指纹，任何字段不一致都不复用，回退到默认的磁盘加载（`fallback=True` 时）。

### 1.1.3 收益分析

设模型 shard 大小为 $S$（单卡），磁盘/网络读取带宽 $B_{\text{io}}$，后处理耗时 $T_{\text{post}}$：

$$
T_{\text{weights}}^{\text{disk}} \approx \frac{S}{B_{\text{io}}} + T_{\text{post}}, \qquad
T_{\text{weights}}^{\text{ipc}} \approx N_{\text{storage}} \cdot t_{\text{import}} + T_{\text{meta\_init}}
$$

其中 $N_{\text{storage}}$ 为导出的 storage 数（`torch_ipc` 下约等于张量数，通常数千；`vmm_ipc` 打包后可大幅减少），$t_{\text{import}}$ 为一次打开 IPC handle / 导入 FD 的开销，与 $S$ 无关。因此**模型越大、量化后处理越重，收益越明显**。

**D2D 权重镜像**（新副本从已加载副本拷贝）的耗时：

$$
T_{\text{mirror}} \approx \frac{\sum_i \text{nbytes}_i}{B_{\text{link}}} + T_{\text{meta\_init}} + T_{\text{world\_group}}
$$

只拷贝 manifest 记录的逻辑 `nbytes`，不拷贝 VMM 粒度填充。

zero-copy 下的显存账：

$$
M_{\text{engine budget}} = \lceil M_{\text{total}} \times \text{gpu\_memory\_utilization} \rceil - M_{\text{daemon exported weights}}
$$

即守护进程持有的权重计入引擎预算，所以 KV cache 容量与磁盘加载**一致**（PR #62583 实测：disk 152.71 GiB vs daemon 152.73 GiB）。

**PR 中的实测数据**（均为各 PR 作者报告的单次测量）：

| 场景 | 硬件 / 模型 | 结果 | 来源 |
|------|-----------|------|------|
| D2D 权重种子 vs 冷 preload | GB200，Qwen3-30B-A3B，TP4 | READY 230 s → **100 s**；18.75 GiB/rank 2.19 s（RDMA） | #64641 |
| D2D 权重传输 | GB200 两节点，DeepSeek-V4.1-Flash，TP4 | 502 GiB 约 **9.3 s**（~54 GiB/s，4 张 RoCE NIC） | #64641 |
| Compiled cache 种子 | B300，K3-like MoE | 守护进程启动 ~337 s → **~34 s** | #63753 |
| VMM 打包 vs CUDA IPC（原型） | 4×GB200，Qwen3-235B-A22B，TP4 | 平均 attach 延迟 5.95 s → 4.77 s（−19.78%），VMM 分配数 −84.6% | #68210 |
| PLE CPU offload | 4×GB200，Qwen3.8-Flash-Next，TP4 | READY 时 HBM 92.89 → **69.10 GiB/GPU**；重启 model load 2.23 s | #69627 |
| 回退后退还预算 | B300，Qwen3-4B | 回退时 KV cache 10.82 → **18.34 GiB**（与直接磁盘加载一致） | #63488 |

### 1.1.4 关键指标与术语

| 指标/术语 | 含义 |
|----------|------|
| Cold start | 没有可用守护进程或缓存未命中，走磁盘加载 |
| Warm restart | 守护进程已就绪且指纹匹配，引擎映射守护进程的权重 |
| Cache hit / mismatch / fallback | 指纹完全匹配 / 至少一个字段不匹配 / 回退磁盘加载 |
| Exported weight bytes | 守护进程导出给引擎的**不同非 CPU 分配的总字节数**（不是 `memory_allocated()`） |
| Mirror | 通过 `--weight-cache-seed` 从源副本拷贝权重的守护进程 |
| Lease | 源守护进程为每次未确认的 D2D 拷贝持有的租约，优雅退出时等待确认 |

---

## 1.2 vLLM Fast Start 整体架构

### 1.2.1 系统架构总览图

```mermaid
flowchart TB
    subgraph CLI["vllm preload（launcher 父进程）"]
        P["PreloadSubcommand.cmd<br/>vllm/entrypoints/cli/preload.py"]
        H["/health (FastAPI+uvicorn)<br/>--weight-cache-health-port"]
        P --> H
    end

    subgraph Daemons["Weight Cache Daemons（spawn，每 GPU × 每角色一个进程）"]
        direction LR
        subgraph DT["target 组"]
            D0["WeightCacheDaemon<br/>rank 0 / GPU0"]
            D1["WeightCacheDaemon<br/>rank 1 / GPU1"]
        end
        subgraph DD["draft 组（EAGLE 类：MTP/EAGLE/EAGLE3）"]
            DD0["WeightCacheDaemon<br/>is_draft=True / GPU0"]
        end
        BK["IPCBackendBase<br/>torch_ipc / vmm_ipc"]
        WC["WarmupCache<br/>FlashInfer autotune / compile_cache"]
    end

    subgraph Engine["vllm serve --load-format ipc_cache"]
        W0["GPU Worker 0<br/>IpcModelLoader"]
        W1["GPU Worker 1<br/>IpcModelLoader"]
    end

    subgraph Storage["共享资源"]
        S["Unix Domain Socket<br/>/tmp/vllm_weight_cache_{uid}/<br/>vllm_weight_cache_{hash(gpu_uuid)}[_draft].sock"]
        AC["本地磁盘<br/>FlashInfer autotune 缓存"]
        ST["共享 store（可选）<br/>Mooncake: vllm-warmup-cache/..."]
        CK["Checkpoint<br/>(safetensors)"]
    end

    P -- spawn --> D0 & D1 & DD0
    CK -- "load_weights (仅一次)" --> D0 & D1
    D0 --- BK
    D0 --- WC
    WC -- "读写" --> AC
    WC -- "publish / get" --> ST
    D0 -. bind .-> S
    W0 -- "pickle: get_memory / get_state / watch" --> S
    S -- "manifest + StorageEntry<br/>(IPC args 或 SCM_RIGHTS FD)" --> W0
    W0 -- "kernel warmup 读取" --> AC

    Remote["另一副本的 daemon<br/>(--seed-listen-* / Unix socket)"] -- "D2D：权重 manifest + mover seed<br/>autotune 表 / compile bundle 描述符" --> D0
```

### 1.2.2 核心组件与职责划分

| 组件 | 文件 | 职责 |
|------|------|------|
| `PreloadSubcommand` | `vllm/entrypoints/cli/preload.py` | 解析参数、规划本机 rank、为 target/draft 组 spawn 守护进程、同机镜像的 GPU 放置、等待就绪、`/health`、监督所有 rank 与信号处理 |
| `WeightCacheDaemon` | `.../weight_cache/daemon.py` | 加载（磁盘或 D2D）并后处理一个 shard、warmup、`capture_state`、释放通信资源、在 Unix socket 上服务 |
| `IPCBackendBase` | `.../weight_cache/ipc_backends/` | `materialize(storages)` 生成 `StorageRecord`；`export_storage(record)` 生成可重建的 `StorageEntry` |
| `IpcModelLoader` | `.../weight_cache/ipc_loader.py` | `load_format="ipc_cache"`：拉取 state → 导入 storage → `build_model_from_processed_weights` → watch；不可用/不匹配时回退 `DefaultModelLoader` |
| `build_model_from_processed_weights` | `vllm/model_executor/model_loader/utils.py` | meta 设备建模 + 注册预处理张量 + 预处理模式后处理；**引擎 loader 和镜像守护进程共用** |
| `WeightCacheKey` / `WeightCacheState` | `.../weight_cache/protocol.py` | 缓存指纹；消费侧 state DTO（manifest / storages / aliases / attrs）；socket 目录安全检查、JSON 帧 |
| `serial_utils` | `.../ipc_backends/serial_utils.py` | pickle 长度前缀帧；`SharedFileDescriptor` 通过 `SCM_RIGHTS` 传递 |
| `SeedTransport` / `Seedable` | `.../weight_cache/transport.py` | D2D 端点：同机走 Unix socket（pickle），跨机走 token 认证的 TCP JSON |
| `WarmupCache` 族 | `.../weight_cache/warmup_cache/` | `FlashInferWarmupCache`（autotune 表）、`CompileArtifactWarmupCache`（编译产物 bundle） |
| `ArtifactStore` | `.../weight_cache/artifact_store.py` | 磁盘 store 与可插拔共享 store（`mooncake`） |
| `WeightShardSeed` / `WeightMover` | `.../weight_cache/weight_seed/` | D2D 权重：源侧 `resolve` + 租约；目标侧 `load_peer_model`；mover `peer_ipc` / `mooncake` |
| 工具函数 | `.../weight_cache/utils.py` | `build_weight_cache_key`、`collect_tensors`、`exported_weight_bytes`、`ExternalWeightCharges`、draft 判定 |
| 引擎侧集成 | `gpu_worker.py`、`v1/worker/utils.py::request_memory`、各 quant method | 显存记账与回退退还、`supports_pre_processed_weights` 契约 |

### 1.2.3 数据流与控制流

- **控制面**：
  - 守护进程 Unix socket 上的 4 条命令 `get_state` / `get_memory` / `seed` / `watch`（pickle，仅同用户本地进程）；
  - D2D TCP 通道上的 JSON 请求（token 认证，用于跨机）。
- **数据面**：权重本身**从不经过 socket 序列化**。
  - `torch_ipc`：socket 里传 `reduce_tensor` 产生的 CUDA IPC 参数，引擎用 `rebuild_cuda_tensor` 打开同一块显存；
  - `vmm_ipc`：socket 里传 `VmmStorage`（FD 引用 + size + offset），真正的 FD 由 `SCM_RIGHTS` 附带，引擎 `cuMemImportFromShareableHandle` / `hipMemImportFromShareableHandle` 后映射；
  - pinned CPU storage（如 PLE 表）：复制进 Linux memfd，FD 同样走 `SCM_RIGHTS`，引擎 `mmap` + host register；
  - 可分页 CPU 张量与空 storage：按值传输；
  - D2D 权重：`peer_ipc` 用同一套本地句柄做 GPU→GPU 拷贝，`mooncake` 用 TransferEngine 做 RDMA 读。

---

## 1.3 执行流程详解

### 1.3.1 示例场景设定

> 4×GPU 单机，Qwen3-30B-A3B-NVFP4，TP=4，开启 FlashInfer autotune，默认 `torch_ipc` 后端 + `fallback=True`。

### 1.3.2 完整时序

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant L as vllm preload (父进程)
    participant D as WeightCacheDaemon (rank i)
    participant FS as 磁盘 / autotune 缓存
    participant W as Engine Worker i (IpcModelLoader)

    U->>L: vllm preload --model M -tp 4
    L->>L: create_engine_config / check_ipc_platform_support<br/>plan_local_ranks → range(0, 4)
    L->>D: spawn _run_daemon(global_rank=i, ...)
    D->>D: __init__: build_weight_cache_key（加载前指纹）
    D->>FS: load_model: init_distributed + 读 checkpoint
    D->>D: check_ipc_quant_support → process_weights_after_loading
    D->>FS: warmup: store → D2D → 本地 autotune，写 per-rank 表
    D->>D: capture_state: build_manifest → 丢弃 model → backend.materialize
    D->>D: d2d.start_listener（如配置）
    D->>D: release_distributed: 销毁 NCCL/AR/FI workspace、cuBLAS workspace
    D->>D: serve_forever: flock + bind socket(0600)
    D-->>L: ready_queue.put((role, rank))
    L-->>U: ===== Weight cache daemon READY =====

    U->>W: vllm serve M -tp 4 --load-format ipc_cache
    W->>D: get_memory
    D-->>W: exported_weight_bytes
    W->>W: request_memory: 预算 -= 外部权重
    W->>D: get_state(cache_key)
    D->>D: mismatched_fields(client_key)
    D-->>W: backend + storages + manifest + aliases + attrs + gpu_uuid
    W->>W: rebuild_entries → rebuild_tensors（按 manifest 重建视图）
    W->>W: meta 设备 initialize_model → 注册张量<br/>weights_already_processed(): 只重建 kernel 状态
    W->>D: watch（保持连接）
    W->>FS: kernel warmup: 所有 rank 都命中 autotune 表 → 跳过 dummy-run sweep
    W-->>U: Ready
```

### 1.3.3 分步解读

| 步骤 | 位置 | 说明 |
|------|------|------|
| ① 配置 | `PreloadSubcommand.cmd` | `vllm preload` 复用 `EngineArgs.add_cli_args`，因此**参数与 `vllm serve` 完全一致**，保证两边算出的配置/指纹相同；禁止 `--load-format ipc_cache` |
| ② 规划 | `plan_local_ranks` | 返回本机连续的 global rank `range`，按 DP→PP→TP 排序 |
| ③ 指纹 | `WeightCacheDaemon.__init__` | **必须在加载前计算**，因为 `process_weights_after_loading` 可能修改 `hf_config.quantization_config` |
| ④ 加载 | `get_model` | 磁盘路径在 create_model 后、慢速 load_weights 前做量化方法检查；镜像守护进程改走 `load_peer_model` |
| ⑤ 预热 | `WarmupCache.warmup` | FlashInfer autotune（复用已加载模型）；源副本再打包 compiled cache |
| ⑥ 捕获 | `capture_state` | manifest 记录**warmup 之后**的 canonical 张量；丢弃 model，后端 materialize storage |
| ⑦ 释放 | `release_distributed` | 服务阶段只导出句柄，不需要通信器；释放约 2.5 GiB/GPU（#62583） |
| ⑧ 服务 | `serve_forever` | 状态就绪后才 bind socket，早到的引擎会连不上 → 回退或等待 |
| ⑨ 记账 | `gpu_worker` → `get_external_weight_memory` | 把守护进程导出的权重计入预算，回退时退还 |
| ⑩ 映射 | `IpcModelLoader.load_model` | 校验指纹、GPU UUID 与后端 → 导入 storage → meta 模型注册 |
| ⑪ 监视 | `_watch_daemon` | 后台线程阻塞在 `recv(1)`，守护进程退出即打印告警 |

---

# 第二部分: 核心接口与基类分析

## 2.1 核心类关系

```mermaid
classDiagram
    class BaseModelLoader {
        +load_config: LoadConfig
        +download_model(model_config)
        +load_weights(model, model_config)
        +load_model(vllm_config, model_config) nn.Module
        +get_external_weight_memory(vllm_config) int
    }
    class IpcModelLoader {
        +socket_path / socket_dir
        +is_draft: bool
        +fallback: bool
        +load_model()
        +load_weights() NotImplementedError
        -_request_state_once() WeightCacheState
        -_rebuild_storages()
        -_watch_daemon()
        -_fallback_load()
    }
    class WeightCacheDaemon {
        +cache_key: WeightCacheKey
        +backend: IPCBackendBase
        +state: WeightCacheState
        +warmup_caches: list~WarmupCache~
        +weight_seed: WeightShardSeed
        +d2d: SeedTransport
        +load_model()
        +warmup()
        +capture_state()
        +release_distributed()
        +serve_forever(ready_callback)
    }
    class IPCBackendBase {
        <<abstract>>
        +materialize(storages) list~StorageRecord~
        +export_storage(record) StorageEntry
    }
    class TorchIPCBackend
    class VmmIPCBackend {
        +max_allocation_bytes = 1 GiB
        -_plan_packs()
    }
    class StorageRecord {
        +owner: object
        +storage: UntypedStorage
        +byte_offset: int
    }
    class StorageEntry {
        <<Protocol>>
        +rebuild(device_index, cache) StorageRecord
    }
    class TensorEntry
    class VmmStorage
    class MemfdStorageEntry
    class WeightCacheState {
        <<NamedTuple>>
        +manifest: dict
        +storages: list~StorageRecord~
        +aliases: dict
        +attrs: dict
    }
    class Seedable {
        <<Protocol>>
        +kind: str
        +request_params(ctx)
        +resolve(request)
        +validate_remote(request)
        +validate_payload(payload)
        +install(ctx, payload)
    }
    class WarmupCache {
        +adopt_before_load(daemon, transport)
        +warmup(daemon, transport)
    }
    class FlashInferWarmupCache {
        +kind = "flashinfer_autotune"
    }
    class CompileArtifactWarmupCache {
        +kind = "compile_cache"
    }
    class WeightShardSeed {
        +kind = "weights"
        +active_copies
        +start_release() / finish_release()
    }
    class WeightMover {
        <<abstract>>
        +prepare_seed(storages)
        +copy_into(storages, seed, buffers)
        +fill(manifest, seed, device)
    }
    class SeedTransport {
        +fetch() / adopt() / request()
        +handle_request(req, remote)
        +start_listener()
    }

    BaseModelLoader <|-- IpcModelLoader
    IPCBackendBase <|-- TorchIPCBackend
    IPCBackendBase <|-- VmmIPCBackend
    StorageEntry <|.. TensorEntry
    StorageEntry <|.. VmmStorage
    StorageEntry <|.. MemfdStorageEntry
    WeightCacheDaemon o-- IPCBackendBase
    WeightCacheDaemon o-- WeightCacheState
    WeightCacheState o-- StorageRecord
    IpcModelLoader ..> WeightCacheState : 接收
    Seedable <|-- WarmupCache
    Seedable <|-- WeightShardSeed
    WarmupCache <|-- FlashInferWarmupCache
    WarmupCache <|-- CompileArtifactWarmupCache
    WeightShardSeed o-- WeightMover
    WeightCacheDaemon o-- SeedTransport
    SeedTransport o-- Seedable
```

## 2.2 核心接口定义

### 2.2.1 Loader 接口扩展：`get_external_weight_memory` 与回退退还

`BaseModelLoader` 有一个默认返回 0 的钩子，`IpcModelLoader` 覆写它，让 worker 在做显存快照前知道「有多少权重显存是别的进程持有的」。#63488 之后，每次查询都会以 socket 路径为 key 记一笔 charge，回退磁盘时把对应 charge 移到 `fallback_bytes`：

```python
# 文件: vllm/v1/worker/gpu_worker.py
            # Weights from external model loader process
            with self._external_weight_charges.track():
                external_weight_memory = get_model_loader(
                    self.load_config
                ).get_external_weight_memory(self.vllm_config)

            # take current memory snapshot after external weights are ready
            self.init_snapshot = init_snapshot = MemorySnapshot(device=self.device)
            ...
            self.requested_memory = request_memory(
                init_snapshot, self.cache_config, external_weight_memory
            )
        ...
        # load_model 之后
        if self._external_weight_charges.fallback_bytes:
            self.requested_memory = self._resolve_requested_memory()
            logger.info("Updated engine memory budget after disk fallback: %s GiB", ...)
```

```python
# 文件: vllm/model_executor/model_loader/weight_cache/utils.py
def record_external_weight_charge(socket_path: str, memory_bytes: int) -> None:
    if accounting := _active_external_weight_charges.get():
        accounting._charges[socket_path] = memory_bytes


def record_external_weight_fallback(socket_path: str) -> None:
    if accounting := _active_external_weight_charges.get():
        accounting.fallback_bytes += accounting._charges.pop(socket_path, 0)
```

按 socket 路径记账意味着 target 与 draft 是**独立**的两笔：只有回退的那个模型的 charge 被退还，仍在映射的模型保留 charge。`request_memory` 本身的校验不变，只是在 extensible KV cache 下不再要求 `free_memory >= engine_memory`（预算只是上限）：

```python
# 文件: vllm/v1/worker/utils.py
    if external_weight_memory > 0:
        engine_memory = requested_memory - external_weight_memory
        if engine_memory <= 0:
            raise ValueError("Externally held weights ... exceed the desired GPU memory utilization ...")
        # With the extensible KV cache the budget is only a cap; exceeding free
        # memory over-reserves address space rather than pages.
        if (init_snapshot.free_memory < engine_memory
                and not cache_config.enable_extensible_kv_cache):
            raise ValueError("Free memory ... is less than the engine's budget after excluding external process's weights ...")
```

`IpcModelLoader.get_external_weight_memory` 还会在**最后一个 PP stage** 上额外查询 draft 组（engine 只在最后一个 stage 运行 draft 模型）；`fallback=False` 时会像 `load_model` 一样等待守护进程就绪，避免返回 0 而多给预算。

### 2.2.2 量化方法契约：`supports_pre_processed_weights`

```python
# 文件: vllm/model_executor/layers/quantization/base_config.py
class QuantizeMethodBase(ABC):
    supports_pre_processed_weights: bool = False
    """Whether `process_weights_after_loading` supports running under
    `weights_already_processed`. Methods must skip tensor transforms in
    that mode; the loader driver rejects methods that do not declare support."""
```

```python
# 文件: vllm/model_executor/utils.py
@contextmanager
def weights_already_processed():
    """Mark that weights are already in post-processed (runtime) format, so
    `process_weights_after_loading` skips tensor transforms (used by the
    weight cache IPC loader)."""
    token = _weights_pre_processed.set(True)   # ContextVar
    try:
        yield
    finally:
        _weights_pre_processed.reset(token)
```

这是 Fast Start 对量化子系统**唯一的侵入点**：每个 quant method 在 `process_weights_after_loading` 开头判断 `is_weights_pre_processed()`，只恢复「张量导出带不过去的 Python 侧状态」。值得注意的是，越来越多的方法把这个标志写成 **property**，按「实际选中的 kernel」动态决定——因为同一种量化格式在不同 kernel 下的后处理布局不同：

| 方法 | 文件 | 支持条件 / pre-processed 下做什么 |
|------|------|------|
| `UnquantizedLinearMethod` / `VocabParallelEmbedding` 方法 | `layers/linear.py` / `layers/vocab_parallel_embedding.py` | 无条件支持，无需处理 |
| `UnquantizedFusedMoEMethod` | `fused_moe/unquantized_fused_moe_method.py` | 重建 kernel；**MoonEP backend 不支持**（它把参数重排出参数表） |
| `Fp8LinearMethod` | `quantization/fp8.py` | 无条件支持；补 `layer.input_scale = None`（动态激活量化依赖） |
| `Fp8MoEMethod` | `quantization/fp8.py` | `_init_moe_kernel(layer)` 只重建 kernel |
| `Mxfp4MoEMethod` | `quantization/mxfp4.py` | 无条件支持 |
| `ModelOptNvFp4FusedMoE` / `ModelOptNvFp4EmbeddingMethod` | `quantization/modelopt.py` | 支持；CUTLASS 下守护进程只融合一次激活 scale，引擎复用且不修改共享张量 |
| `ModelOptLinearMethod` | `quantization/modelopt.py` | property：FP4；FP8 per-tensor / per-token 且 kernel 为 CUTLASS；FP8 128-block 且 CUTLASS block；MXFP8 且 kernel 支持；INT8 且 Marlin + FP16/BF16 激活（#63754 / #64119 / #68176） |
| Online FP8（`fp8_per_tensor/per_channel/per_block`） | `quantization/online/fp8.py` | property：无 requantization source 且 kernel 为 CUTLASS（#63672） |
| Online MXFP8 | `quantization/online/mxfp8.py` | property：kernel 声明支持（FlashInfer CUTLASS、ROCm native、AITER FlyDSL、emulation） |
| compressed-tensors W8A8 FP8 | `.../schemes/compressed_tensors_w8a8_fp8.py` | property：CUTLASS FP8，或 128×128 block + CUTLASS block（#63673 / #63976） |
| compressed-tensors WNA16 / AutoGPTQ / AutoAWQ | `compressed_tensors_wNa16.py` / `auto_gptq.py` / `auto_awq.py` | property：Marlin kernel + FP16/BF16 激活（#68328） |
| compressed-tensors W8A8 INT8 | `.../schemes/compressed_tensors_w8a8_int8.py` | property：per-channel、动态对称激活且 kernel 匹配（#70161） |
| KV cache 量化 | `quantization/kv_cache.py` | 跳过 scale 处理 |
| Qwen4Exp MegaMoE / PLE embedding | `vllm/models/qwen4_exp/...` | 支持（#69627 / #70786） |
| `compressed_tensors_moe_w4a8_mxfp4` | — | **显式 False** |

```python
# 文件: vllm/model_executor/layers/quantization/fp8.py
    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        if is_weights_pre_processed():
            # Weights are already in kernel format; rebuild the kernel only.
            self._init_moe_kernel(layer)
            return
        ...
```

检查发生在三处：守护进程 `get_model()` 在慢速 `load_weights` 前调用 `check_ipc_quant_support(model)`；`build_model_from_processed_weights`（引擎 + 镜像守护进程）在 meta 模型上再调用一次；`process_weights_after_loading` 驱动层在 pre-processed 模式下兜底抛 `RuntimeError`。

> **注意**：online 量化（在线把 BF16 量化成 FP8）在守护进程里只有选中 CUTLASS 时才能通过检查，因此文档要求**守护进程和引擎都传** `--kernel-config '{"linear_backend": "cutlass"}'`；`linear_backend` 同时也是 `WeightCacheKey` 的字段。

### 2.2.3 本地共享后端：`IPCBackendBase`

```python
# 文件: vllm/model_executor/model_loader/weight_cache/ipc_backends/base.py
@dataclass(slots=True)
class StorageRecord:
    owner: object                    # 持有生命周期的对象（tensor / VmmAllocation / MemfdStorageEntry）
    storage: torch.UntypedStorage
    byte_offset: int = 0             # 打包后的逻辑 storage 在物理分配中的偏移


class StorageEntry(Protocol):
    def rebuild(self, device_index: int, cache: dict | None = None) -> StorageRecord: ...


class IPCBackendBase(ABC):
    """Materialize shared storage and export rebuildable entries."""

    @abstractmethod
    def materialize(self, storages: list[torch.UntypedStorage]) -> list[StorageRecord]:
        """Return records in manifest order. Copied inputs may be replaced in place."""

    @abstractmethod
    def export_storage(self, record: StorageRecord) -> StorageEntry:
        """Describe a storage without copying it for each consumer."""
```

```python
# 文件: vllm/model_executor/model_loader/weight_cache/ipc_backends/__init__.py
IPC_BACKENDS: dict[str, type[IPCBackendBase]] = {
    "torch_ipc": TorchIPCBackend,
    "vmm_ipc": VmmIPCBackend,
}
```

职责划分很清晰：后端**只**负责「把 storage 放到可共享的分配里 + 描述它」，张量视图的重建交给 manifest（`rebuild_tensors`），与量化契约和 D2D mover 都解耦。引擎侧无需配置后端，它接受守护进程响应中声明的后端（不在 `IPC_BACKENDS` 中则按 mismatch 处理）。

### 2.2.4 Socket 协议命令

| 命令 | 请求字段 | 成功响应 | 用途 |
|------|---------|---------|------|
| `get_state` | `cache_key: WeightCacheKey` | `{"status":"ok","backend","storages","manifest","aliases","attrs","gpu_uuid"}`；不匹配时 `{"status":"mismatch","fields":[...]}` | 拉取共享句柄与 manifest |
| `get_memory` | — | `{"status":"ok","memory_bytes","gpu_uuid"}` | 显存记账；launcher 也用它获取源副本 GPU UUID 做镜像放置 |
| `seed` | D2D 请求（`kind` + key 字段） | `SeedTransport.handle_request` 的结果 | 同机 D2D（pickle 可携带本地句柄，JSON 不行） |
| `watch` | — | `{"status":"ok"}`，之后连接保持不关 | 守护进程退出检测 |

消息格式：`!Q` 8 字节长度前缀 + `pickle` 负载；含 `SharedFileDescriptor` 的消息通过 pickle persistent-ID 记录 FD 引用，实际 FD 以每批 ≤128 个的 `SCM_RIGHTS` 附带传递，**绝不以进程本地整数序列化**（`SharedFileDescriptor.__reduce__` 直接抛 `TypeError`）。

> 1.0 版中的 `release` 命令随 `copy` 模式一起删除（#68388）；`get_state` 也不再有 `is_reload` 字段（`load_weights` 已直接抛 `NotImplementedError`）。

### 2.2.5 异常体系

| 异常 | 触发 | `fallback=True` 时行为 |
|------|------|---------------------|
| `WeightCacheUnavailableError` | socket 不存在/连不上/权限不对/守护进程报错/导入 FD 失败 | 回退磁盘 |
| `CacheConfigMismatchError` | 指纹不一致、GPU UUID 不一致、后端未知 | 回退磁盘 |
| `CacheConfigMismatchError`（角色） | target/draft 角色与 model_config 不一致 | **直接抛出**（在 `check_weight_cache_loader_support` 中，先于 try） |
| `UnsupportedQuantForIPCError` | 有 quant method 不支持预处理权重 | **直接抛出** |
| `UnsupportedPlatformForIPCError` | 非 CUDA/ROCm（如 XPU） | **直接抛出** |
| `ValueError("... EPLB")` | 开启 EPLB | **直接抛出** |
| 其它构建异常 | 注册张量失败等 | **直接抛出**（1.0 版会回退；现在 `_build_model` 不在 try 内） |

## 2.3 注册机制

`ipc_cache` 作为普通的 load format 注册进 loader 注册表，不需要改 engine 主路径：

```python
# 文件: vllm/model_executor/model_loader/__init__.py
LoadFormats = Literal[..., "ipc_cache", ...]
_LOAD_FORMAT_TO_MODEL_LOADER: dict[str, type[BaseModelLoader]] = {
    ...
    "ipc_cache": IpcModelLoader,
}
```

#64641 曾引入内部 load format `peer_cache`（镜像守护进程用），#70534 将其删除，改为守护进程在 `get_model()` 中直接调用 `load_peer_model()`——`peer_cache` 从来不能作为 `vllm serve --load-format` 使用。

`vllm preload` 作为 CLI 子命令通过 `cmd_init()` 注册：

```python
# 文件: vllm/entrypoints/cli/preload.py
def cmd_init() -> list[CLISubcommand]:
    return [PreloadSubcommand()]
```

---

# 第三部分: 核心实现深度分析

## 3.1 守护进程：加载、预热、捕获与服务

守护进程入口把生命周期写得非常直白：

```python
# 文件: vllm/model_executor/model_loader/weight_cache/daemon.py
def _run_daemon(global_rank, local_rank, vllm_config, distributed_init_method,
                socket_dir, ready_queue, *, is_draft=False, seed_config=None,
                device_index=None, warmup_cache_stores=(),
                weight_cache_backend="torch_ipc") -> None:
    ...
    daemon = WeightCacheDaemon(...)
    daemon.load_model()
    if not daemon.serves_model:          # PP 非最后 stage 的 draft 守护进程
        daemon.release_distributed()
        return
    daemon.warmup()
    daemon.capture_state()
    # FlashInfer warmup has populated the compiler caches before the source
    # listener becomes available to target daemons.
    daemon.d2d.start_listener()
    daemon.release_distributed()
    daemon.serve_forever(
        ready_callback=lambda: ready_queue.put((daemon.role, daemon.global_rank))
    )
```

```mermaid
stateDiagram-v2
    [*] --> Init: __init__（计算 WeightCacheKey）
    Init --> Rendezvous: load_model: init_distributed_environment
    Rendezvous --> Exit: serves_model 为 False（PP 非末 stage 的 draft）
    Rendezvous --> AdoptCompile: adopt_before_load（compile bundle）
    AdoptCompile --> LoadDisk: 默认
    AdoptCompile --> LoadPeer: seeds_weights=True
    LoadDisk --> Warmup
    LoadPeer --> Warmup
    Warmup --> Capture: capture_state（丢弃 model）
    Capture --> Listen: d2d.start_listener
    Listen --> Release: release_distributed
    Release --> Serving: serve_forever
    Serving --> Draining: SIGTERM / SIGINT
    Draining --> [*]: 等待 D2D 租约确认（≤300 s）
```

### 3.1.1 Rank 规划

global rank 按 **DP → PP → TP** 枚举：

$$
\text{global\_rank} = dp\_rank \cdot (pp \cdot tp) + pp\_rank \cdot tp + tp\_rank
$$

#70532 把 `plan_local_ranks` 简化为返回一个连续的 `range`，每个守护进程在 `__init__` 中自己用 `divmod` 算出 `(dp_rank, rank_in_dp)`：

```python
# 文件: vllm/model_executor/model_loader/weight_cache/daemon.py
def plan_local_ranks(parallel_config: ParallelConfig) -> range:
    """Contiguous global ranks on this node, ordered by DP, then PP, then TP."""
    dp_size = parallel_config.data_parallel_size
    tp_size = parallel_config.tensor_parallel_size
    pp_size = parallel_config.pipeline_parallel_size
    if parallel_config.nnodes > 1:
        world_size = dp_size * pp_size * tp_size
        if world_size % parallel_config.nnodes != 0:
            raise ValueError(...)
        local_size = world_size // parallel_config.nnodes
        base = parallel_config.node_rank * local_size
        return range(base, base + local_size)

    first_dp = parallel_config.data_parallel_rank
    end_dp = first_dp + parallel_config.data_parallel_size_local
    if dp_size > 1 and end_dp > dp_size:
        raise ValueError(...)
    return range(first_dp * pp_size * tp_size, end_dp * pp_size * tp_size)
```

```python
# 文件: vllm/model_executor/model_loader/weight_cache/daemon.py（WeightCacheDaemon.__init__）
        ranks_per_dp = self.pp_size * self.tp_size
        self.world_size = parallel_config.data_parallel_size * ranks_per_dp
        dp_rank, rank_in_dp = divmod(global_rank, ranks_per_dp)
        # Per-rank caches and expert placement follow the engine worker's rank.
        parallel_updates: dict[str, int] = {"rank": rank_in_dp}
        if parallel_config.data_parallel_size > 1:
            start_dp_rank = (global_rank - local_rank) // ranks_per_dp
            parallel_updates.update(
                data_parallel_rank=dp_rank,
                data_parallel_rank_local=dp_rank - start_dp_rank,
            )
        parallel_config = replace(parallel_config, **parallel_updates)
```

**数值示例**：TP8 × DP2 × EP，4 节点，每节点 4 卡（world=16，每节点 local_world=4）：

| node_rank | local_rank | global_rank | dp_rank | tp_rank |
|-----------|-----------|-------------|---------|---------|
| 0 | 0..3 | 0..3 | 0 | 0..3 |
| 1 | 0..3 | 4..7 | 0 | 4..7 |
| 2 | 0..3 | 8..11 | 1 | 0..3 |
| 3 | 0..3 | 12..15 | 1 | 4..7 |

这与引擎 worker 的连续 rank 分配完全一致，保证每个 engine worker 都能在**本节点**找到持有其 shard 的守护进程（本地共享句柄只在节点内有效）。单节点 DP（`nnodes == 1` 但 `dp_size > data_parallel_size_local`）时，launcher 会把 `nnodes` / `node_rank` 换算为 `dp_size // local_dp` / `first_dp // local_dp`，并要求跨节点时 `--data-parallel-address` 不是 `127.0.0.1`。

### 3.1.2 自己的 rendezvous

守护进程组成**独立的 world group**（独立端口 `--weight-cache-master-port`），原因：守护进程可能在引擎启动时还在加载，不能和引擎抢同一个 `--master-port`。

```python
# 文件: vllm/model_executor/model_loader/weight_cache/daemon.py
    def load_model(self) -> None:
        torch.accelerator.set_device_index(self.device_index)
        # Outside the config context so the daemon keeps its own rendezvous
        # instead of the engine's; model parallel groups (TP/DP/EP) are then
        # carved out of this world group like in the engine.
        init_distributed_environment(
            world_size=self.world_size, rank=self.global_rank,
            distributed_init_method=self.distributed_init_method,
            local_rank=self.device_index, backend=current_platform.dist_backend,
        )
        if not self.serves_model:
            # Model parallel groups are created collectively by every rank.
            with set_current_vllm_config(self.vllm_config):
                ensure_model_parallel_initialized(self.tp_size, self.pp_size)
            return
        for cache in self.warmup_caches:
            cache.adopt_before_load(self, self.d2d)       # compile bundle 先于建模
        with set_current_vllm_config(self.vllm_config):
            ensure_model_parallel_initialized(self.tp_size, self.pp_size)
            with single_pp_stage() if self.is_draft else contextlib.nullcontext():
                self.model = self.get_model()
        gc.collect()
        torch.accelerator.empty_cache()
```

两点新变化：

- **`device_index` 与 `local_rank` 分离**：同机镜像副本需要看到所有 GPU（CUDA IPC handle 按 index 指定设备），launcher 会把镜像的 rank 放到源副本未占用的 GPU 上，再显式传入 `device_index`；
- **draft 用 `single_pp_stage()`**：engine 只在最后一个 PP stage 跑 draft，draft 守护进程按单 stage 构建；非末 stage 的 draft 守护进程只参与集合建组然后退出（`daemon_serves_model`）。

> **关键洞察**：守护进程必须像 engine worker 一样设置 `parallel_config.rank = rank_in_dp`。#62583 之前没设，所有 rank 都用 `torch_aot_compile/<hash>/rank_0_0` 的编译产物，而 Inductor 代码里硬编码了 `set_device(0)`，导致 warm compile cache 下 TP>1 的 warmup **死锁**。

### 3.1.3 加载：磁盘或镜像

```python
# 文件: vllm/model_executor/model_loader/weight_cache/daemon.py
    def get_model(self) -> torch.nn.Module:
        ...
        init_workspace_manager(target_device)
        if self.d2d.seeds_weights:
            # The daemon is both ends of the weights kind: it fetches this
            # rank's shard from its source over its own D2D endpoint, and
            # load_peer_model installs the payload into a model.
            payload = self.d2d.fetch(self.weight_seed, self)
            assert payload is not None
            return load_peer_model(vllm_config, model_config, is_draft=self.is_draft,
                                   payload=payload, transport=self.d2d)
        loader = get_model_loader(load_config)
        with set_default_torch_dtype(model_config.dtype):
            with target_device:
                model = loader.create_model(vllm_config, model_config)
            check_ipc_quant_support(model)          # 慢加载前 fail fast
            loader.load_weights(model, model_config)
            process_weights_after_loading(model, model_config, target_device)
        return model.eval()
```

磁盘路径用的是普通 loader（`get_model_loader(load_config)`，默认 safetensors），所以支持所有磁盘 loader 的加速手段；镜像路径详见 3.7 节。

### 3.1.4 捕获状态：`capture_state`

这是 2.0 版最核心的变化。守护进程在 warmup **之后**把模型张量收敛成 manifest + storage 列表，然后**丢弃整个 model**，只保留 storage：

```python
# 文件: vllm/model_executor/model_loader/weight_cache/daemon.py
    def capture_state(self) -> None:
        """Materialize canonical post-warmup storages and drop the model."""
        tensors, kinds, aliases = collect_tensors(self.model)
        manifest, source_storages = build_manifest(tensors, kinds)
        attrs = export_model_attrs(self.model)
        # DP 共享 PLE 表：直接接管已有的 /dev/shm FD，不复制
        shared_entries = collect_shared_host_entries(tensors, manifest, source_storages)
        try:
            for index in shared_entries:
                source_storages[index] = torch.UntypedStorage(0)
            remove_bytecode_hooks(self.model)
            self.model = None
            self.vllm_config.compilation_config.static_forward_context.clear()
            _ROPE_DICT.clear()
            del tensors, kinds
            gc.collect()
            torch.accelerator.empty_cache()
            storages = self.backend.materialize(source_storages)
            for index, entry in shared_entries.items():
                storages[index] = StorageRecord(owner=entry, storage=torch.UntypedStorage(0))
        except BaseException:
            for entry in shared_entries.values():
                entry.fd.close()
            raise
        self.state = WeightCacheState(storages=storages, manifest=manifest,
                                      aliases=aliases, attrs=attrs)
```

为什么要在 warmup 之后、丢弃模型之前捕获？

1. warmup 可能新建或替换张量（例如懒初始化的 buffer），只有之后捕获才能拿到「最终态」；
2. 丢弃 model（并清理 `static_forward_context`、RoPE 缓存字典、Dynamo bytecode hook）后，只有 storage 被 `state` 引用，任何不在参数/buffer 中的中间态都会被释放；
3. `vmm_ipc` 需要把 storage **拷贝**到可导出的 VMM 分配，先释放模型再逐包拷贝，可避免同时持有两份完整模型。

### 3.1.5 释放启动资源

```python
# 文件: vllm/model_executor/model_loader/weight_cache/daemon.py
    def release_distributed(self) -> None:
        free_before, _ = torch.accelerator.get_memory_info()
        get_world_group().barrier()          # 不能在 peer 还在 warmup 集合通信时拆通信器
        destroy_fi_ar_workspace()            # warmup 中 all-reduce fusion 懒创建
        destroy_model_parallel()
        destroy_distributed_environment()
        gc.collect()
        if current_platform.is_cuda():
            clear_workspaces = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
            if clear_workspaces is not None:
                clear_workspaces()           # #63451
        torch.accelerator.empty_cache()
```

#62583 的实测（4×B300，Qwen3-30B-A3B-NVFP4，TP4）：

| | disk load | daemon（修复前） | daemon（修复后） |
|---|---|---|---|
| KV cache | 152.71 GiB / 13,343,600 tokens | 152.61 GiB | **152.73 GiB / 13,345,760 tokens** |
| 计入引擎的权重 | 4.29 GiB | 4.35 GiB | 4.24 GiB |
| 守护进程 GPU 显存 | - | 8,244 MiB | **5,698 MiB** |
| warm compile cache 下 warmup | - | 4/4 hang | 2/2 ready |

> **注意**：cuBLAS workspace 清理只在 `is_cuda()` 时执行，ROCm 上不走这一步（hipBLASLt workspace 由其它路径管理）。

### 3.1.6 服务循环与优雅退出

```python
# 文件: vllm/model_executor/model_loader/weight_cache/daemon.py
    def serve_forever(self, ready_callback=None) -> None:
        def _shutdown(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)
        socket_path = self._socket_path
        ensure_private_socket_dir(os.path.dirname(socket_path),
                                  strict_perms=self.socket_dir is None)
        lock_fd = self._acquire_gpu_lock(socket_path)   # flock LOCK_EX|LOCK_NB
        if os.path.exists(socket_path):
            os.unlink(socket_path)                       # 只有持锁者才删 stale socket
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(socket_path)
        os.chmod(socket_path, 0o600)
        server.listen()
        self.d2d.start_listener()
        if ready_callback is not None:
            ready_callback()
        try:
            while True:
                conn, _ = server.accept()
                self._serve_connection(conn)
        finally:
            self._shutdown(server, socket_path, lock_fd)

    def _drain_shutdown_clients(self, server) -> None:
        self.weight_seed.start_release()                 # 拒绝新的 D2D 拷贝租约
        deadline = time.monotonic() + WEIGHT_COPY_LEASE_TIMEOUT_S   # 300 s
        # Keep accepting local lease acknowledgements until the source
        # registrations and weights are safe to tear down.
        while self.weight_seed.active_copies and time.monotonic() < deadline:
            ...
            self._serve_connection(conn)
        self.weight_seed.finish_release()                # 超时则抛错并保留注册
```

要点：

- **单线程串行 accept**：请求都很小，串行足够；D2D TCP listener 在独立线程中运行；
- **socket 路径用 GPU UUID 的 hash**：与 `CUDA_VISIBLE_DEVICES` 的重映射无关，且保持在 AF_UNIX ~108 字节路径限制内；
- **每 GPU 一把 `.lock` 文件锁**：第二个守护进程会 fail fast，不会把活着的 socket 偷换掉；
- **租约感知的退出**：作为 D2D 源时，SIGTERM 后先停止发放新租约，继续 accept 本地确认消息直到所有拷贝确认或超时，才释放权重与 Mooncake 内存注册，避免镜像方读到已释放的显存。

## 3.2 Manifest 与本地共享后端

### 3.2.1 `collect_tensors` + `build_manifest`

```python
# 文件: vllm/model_executor/model_loader/weight_cache/utils.py
def collect_tensors(model):
    tensors, kinds, aliases, canonical_by_id = {}, {}, {}, {}

    def _add(name, tensor, kind):
        canonical = canonical_by_id.get(id(tensor))
        if canonical is not None:
            aliases[name] = canonical            # tied weight：只记别名
            return
        canonical_by_id[id(tensor)] = name
        tensors[name] = tensor
        kinds[name] = kind

    for name, param in model.named_parameters(remove_duplicate=False):
        _add(name, param, "param")
    # named_buffers 包含 non-persistent buffer（如 rotary cache），state_dict 会漏掉
    for name, buffer in model.named_buffers(remove_duplicate=False):
        if name in tensors or name in aliases:
            continue
        _add(name, buffer, "buffer")
    return tensors, kinds, aliases
```

```python
# 文件: vllm/model_executor/model_loader/weight_cache/weight_seed/utils.py
def build_manifest(tensors, kinds) -> tuple[dict[str, Any], list[torch.UntypedStorage]]:
    """Describe `tensors` as views over their unique storages."""
    storages, index_by_storage, views = [], {}, {}
    for name, tensor in tensors.items():
        storage = tensor.untyped_storage()
        index = index_by_storage.setdefault((tensor.device, storage.data_ptr()), len(storages))
        if index == len(storages):
            storages.append(storage)
        views[name] = {
            "storage": index,
            "offset": tensor.storage_offset(),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "is_param": kinds[name] == "param",
        }
    manifest = {
        "storages": [{"nbytes": s.nbytes(), "device": s.device.type} for s in storages],
        "tensors": views,
    }
    return manifest, storages
```

两层去重：

| 层级 | 去重依据 | 解决的问题 |
|------|---------|-----------|
| `aliases` | 同一个张量对象（`id(tensor)`） | tied 权重（`lm_head.weight` 与 `embed_tokens.weight`）在引擎侧恢复**参数身份** |
| manifest storage | 同一块 storage（`(device, data_ptr)`） | 同一 storage 上的多个视图（如 MLA 的 `W_UV` / `W_UK_T`）只导出、只拷贝一次，保持别名与显存占用 |

manifest 是纯 JSON 可序列化的结构，因此**同一份 manifest 既用于本地 IPC，也用于跨机 D2D**。引擎/镜像侧用 `rebuild_tensors` 重建视图，并先做越界检查：

$$
\text{extent}(v) = \Big(\text{offset} + \sum_k (\text{shape}_k - 1)\cdot\text{stride}_k + 1\Big)\cdot\text{itemsize} \le \text{buffer.nbytes}
$$

### 3.2.2 `torch_ipc`：PyTorch CUDA IPC（默认）

```python
# 文件: vllm/model_executor/model_loader/weight_cache/ipc_backends/torch_ipc.py
@dataclass(slots=True)
class TensorEntry:
    """A single storage exported through CUDA IPC or shipped by value."""
    ipc_args: tuple | None = None
    cpu_tensor: torch.Tensor | None = None

    @classmethod
    def from_storage(cls, storage):
        buffer = storage_bytes(storage)              # 整个 storage 的 uint8 视图
        if buffer.is_cuda:
            _, ipc_args = reduce_tensor(buffer)
            return cls(ipc_args=ipc_args)
        return cls(cpu_tensor=buffer.cpu())

    def rebuild(self, device_index, cache=None) -> StorageRecord:
        if self.ipc_args is None:
            buffer = self.cpu_tensor
        else:
            args = list(self.ipc_args)
            # Index 6 是 device index；守护进程和引擎的 CUDA_VISIBLE_DEVICES 可能不同
            args[6] = device_index
            buffer = rebuild_cuda_tensor(*args)
        return StorageRecord(owner=buffer, storage=buffer.untyped_storage())
```

与 1.0 版的区别：`TensorEntry` 现在描述的是**一整块 storage 的字节**，而不是一个带 shape/stride 的张量。守护进程只在启动时 materialize 一次；每个 `get_state` 消费者调用 `export_storage` 时，`torch_ipc` 仍会为该消费者新做一次 `reduce_tensor`（PyTorch 的 IPC 引用计数要求每次导出独立登记，见 #56472）。

### 3.2.3 `vmm_ipc`：CUDA/HIP VMM + POSIX FD（#68210）

```python
# 文件: vllm/model_executor/model_loader/weight_cache/ipc_backends/vmm_ipc.py
class VmmIPCBackend(IPCBackendBase):
    """Move canonical GPU storages to exportable VMM allocations after warmup."""
    _ALIGNMENT = 512

    def __init__(self, max_allocation_bytes: int = 1 << 30): ...

    def materialize(self, storages):
        records = materialize_pinned_cpu_storages(storages)   # pinned CPU → memfd
        # 按设备分组，非空 CUDA storage 进入打包
        for device_index, indices in groups.items():
            sizes = [records[i].storage.nbytes() for i in indices]
            for offsets in self._plan_packs(sizes, self.max_allocation_bytes):
                allocation = VmmAllocation(pack_nbytes, device_index)  # cuMemCreate / hipMemCreate
                buffer = allocation.tensor()
                for source, offset in zip(sources, offsets):
                    buffer[offset : offset + source.numel()].copy_(source)
                torch.accelerator.synchronize(device_index)
                for index, offset in zip(pack_indices, offsets):
                    records[index] = StorageRecord(owner=allocation,
                                                   storage=buffer.untyped_storage(),
                                                   byte_offset=offset)
                ...
                torch.accelerator.empty_cache()               # 每包拷完即释放源
        return records

    def export_storage(self, record):
        if not record.storage.is_cuda or not record.storage.nbytes():
            return export_tensor(record)                       # CPU / 空 storage 走 torch_ipc 路径
        owner = cast(VmmAllocation, record.owner)
        return VmmStorage(owner.fd, owner.size, record.byte_offset)
```

打包规则（`_plan_packs`）：按输入顺序把 storage 依次放入当前包，起始偏移按 512 字节对齐；超过上限（默认 1 GiB）就开新包；单个超大 storage 独占一个分配；每个分配最后向上取整到驱动粒度 $g$：

$$
\text{offset}_i = \Big\lceil \frac{\text{end}_{i-1}}{512} \Big\rceil \cdot 512, \qquad
\text{alloc\_size} = \Big\lceil \frac{\text{offset}_{\text{last}} + \text{size}_{\text{last}}}{g} \Big\rceil \cdot g
$$

引擎侧 `rebuild_entries` 用一个 `cache` 字典按 FD 去重：同一个包内的多个逻辑 storage 只 `import_fd` + `map` 一次：

```python
# 文件: vllm/model_executor/model_loader/weight_cache/ipc_backends/vmm_ipc.py
@dataclass
class VmmStorage:
    fd: SharedFileDescriptor
    size: int
    byte_offset: int = 0

    def rebuild(self, device_index, cache=None) -> StorageRecord:
        base = cache.get(self.fd) if cache is not None else None
        if base is None:
            with torch.accelerator.device_index(device_index):
                allocation = VmmAllocation(self.size, device_index, self.fd)   # import + map
                storage = allocation.tensor().untyped_storage()
            base = StorageRecord(owner=allocation, storage=storage)
            if cache is not None:
                cache[self.fd] = base
        return StorageRecord(owner=base.owner, storage=base.storage, byte_offset=self.byte_offset)
```

`VmmAllocation` 通过 `__cuda_array_interface__` 交给 `torch.as_tensor`，PyTorch 会保留 Python owner，因此张量存活期间映射不会被释放；`close()` 依次 unmap → release handle → free reserved。`vllm/utils/vmm_driver.py` 中 `get_vmm_driver()` 在 `torch.version.hip` 存在时返回 `HipVmmDriver`，所以 **ROCm 同样支持 `vmm_ipc`**。

显存记账：`exported_weight_bytes` 按 `(device, data_ptr)` 去重后求和 `storage.nbytes()`；VMM 下多个 record 共享同一个分配，粒度填充只计一次。

### 3.2.4 pinned CPU storage：memfd

```python
# 文件: vllm/model_executor/model_loader/weight_cache/ipc_backends/memfd_storage.py
def materialize_pinned_cpu_storages(storages):
    """Move nonempty pinned CPU storages into memfds and wrap the other storages."""
    for index in range(len(storages)):
        storage = storages[index]
        if storage.device.type == "cpu" and storage.nbytes() and storage.is_pinned():
            record = MemfdStorageEntry.from_storage(storage)   # memfd_create + mmap + copy
            storages[index] = record.storage
            del storage
            torch.accelerator.empty_host_cache()               # 拷完一张表就释放旧 pinned 分配
        else:
            record = StorageRecord(owner=storage, storage=storage)
        records.append(record)
    return records
```

消费侧 `MemfdStorageEntry.rebuild` 对 FD 做 `mmap` + `host_register`（`cudaHostRegister` / `hipHostRegister`），并用 `weakref.finalize` 在最后一个张量视图释放时 unregister。两个后端都调用这个函数，所以 PLE 表 offload 与后端选择无关（见 3.8 节）。

## 3.3 引擎侧加载：`IpcModelLoader.load_model`

### 3.3.1 主流程与回退状态机

```mermaid
flowchart TD
    A["load_model()"] --> B{"check_weight_cache_loader_support<br/>CUDA/ROCm? EPLB? 角色一致?"}
    B -- 否 --> X1["raise（不回退）"]
    B -- 是 --> E["_fetch_state: build_weight_cache_key<br/>get_state"]
    E -- "连不上 / 守护进程报错 / 导入 FD 失败" --> U["WeightCacheUnavailableError"]
    E -- "status=mismatch / GPU UUID 不同 / 后端未知" --> M["CacheConfigMismatchError"]
    E -- ok --> F["_build_model:<br/>_rebuild_storages → build_model_from_processed_weights"]
    F -- "任何异常" --> X3["raise（不回退）"]
    F -- 成功 --> WT["_watch_daemon"] --> OK["返回模型"]
    U --> H{"fallback?"}
    M --> H
    H -- False --> X4["raise"]
    H -- True --> FB["_fallback_load:<br/>DefaultModelLoader(load_format='auto')<br/>+ record_external_weight_fallback"]
```

`fallback=False` 时有**启动等待**语义：`_with_startup_wait` 以 0.5 s 间隔重试，最长 `state_timeout_s`（默认 300 s），用于「守护进程和引擎同时启动」的场景。#69627 的实测表明，守护进程与引擎同时启动比串行启动快约 93 s（两者的启动开销被重叠了）。

### 3.3.2 导入 storage 并重建视图

```python
# 文件: vllm/model_executor/model_loader/weight_cache/ipc_loader.py
    def _request_state_once(self, cache_key) -> WeightCacheState:
        with self._connect(self.state_timeout_s) as conn:
            send_msg(conn, {"cmd": "get_state", "cache_key": cache_key})
            response = recv_msg(conn)                  # SCM_RIGHTS FD 在这里一并收取
        ...
        self._check_gpu_uuid(response["gpu_uuid"])
        backend = response.get("backend")
        if backend not in IPC_BACKENDS:
            raise CacheConfigMismatchError(f"weight_cache_backend mismatch: unsupported backend {backend!r}")
        device_index = torch.accelerator.current_device_index()
        try:
            records = rebuild_entries(response["storages"], device_index)
        except (OSError, ValueError) as e:
            raise WeightCacheUnavailableError(str(e)) from e
        return WeightCacheState(manifest=response["manifest"], storages=records,
                                aliases=response["aliases"], attrs=response["attrs"])

    def _rebuild_storages(self, state) -> dict[str, torch.Tensor]:
        """Rebuild manifest tensors from one imported buffer per storage."""
        buffers = [
            record_bytes(record, storage["nbytes"])    # 按 byte_offset 截取逻辑 nbytes
            for record, storage in zip(state.storages, state.manifest["storages"], strict=True)
        ]
        return rebuild_tensors(state.manifest, buffers)
```

`rebuild_entries` 若中途失败，会关闭已导入的所有 owner，避免泄漏 VMM 映射。

### 3.3.3 在 meta 设备上建模 + 注册张量（引擎与镜像共用）

```python
# 文件: vllm/model_executor/model_loader/utils.py
def build_model_from_processed_weights(vllm_config, model_config, prefix, tensors,
                                       manifest, aliases, attrs, load_config) -> nn.Module:
    """Build a model on meta and install already post-processed weights."""
    target_device, device_index = _load_device(load_config, vllm_config)
    with set_default_torch_dtype(model_config.dtype):
        with torch.device("meta"):                     # 不分配任何显存
            model = initialize_model(vllm_config=vllm_config, model_config=model_config, prefix=prefix)
        check_ipc_quant_support(model)
        _register_processed_tensors(model, tensors, manifest, aliases)
        # load_weights 会设置的 Python 标志（如 EAGLE 对 embed_tokens/lm_head 的所有权）
        for name, value in attrs.items():
            setattr(model, name, value)
        with weights_already_processed():
            process_weights_after_loading(model, model_config, target_device)
        _materialize_remaining_meta_tensors(model, torch.device(target_device.type, device_index))
    return model.eval()
```

`_register_processed_tensors` 用 `module.register_parameter / register_buffer` **替换**而不是 `param.data = ...`（对 meta 张量会失败），按 manifest 的 `is_param` 区分参数与 buffer；tied 别名注册「同一个对象」以保持参数身份。最后 `_materialize_remaining_meta_tensors` 为守护进程没提供的占位张量分配未初始化显存，并对参数打印 `Materializing empty parameter ... missing from the weight cache` 告警。

> **注意**：这一步仍是已知风险点。「导出集合与 meta 模型集合不一致」类问题（RFC 列出的 #62115 MoE router 留在 meta 占位上，已关闭未合入）都会落到这里。由于现在守护进程在 warmup 后捕获，warmup 新增的张量也会进入 manifest，这类问题比 1.0 版更少。

### 3.3.4 只剩 zero-copy

| 维度 | 1.0 版 | 2.0 版（当前） |
|------|--------|---------------|
| 模式 | `zero_copy`（默认）/ `copy` | 只有 zero-copy（#68388） |
| 删除原因 | — | `copy` 让加载瞬间显存翻倍、启动比冷启动还慢 |
| 每卡权重份数 | zero-copy 为 1 | 1 |
| in-place reload（`load_weights`） | 支持，带 RoPE 特例 | `NotImplementedError` |
| 构建异常 | 回退磁盘（copy 模式先 `release`） | 直接抛出 |
| 与 sleep mode | zero-copy 不兼容 | 不兼容（权重不在 CuMemAllocator 里） |

### 3.3.5 守护进程丢失检测（#62734）

zero-copy 下如果守护进程退出，CUDA driver 会保持已映射内存直到引擎退出，**引擎仍可继续服务**；但此时若再起一个守护进程，GPU 上就会有两份权重。

```python
# 文件: vllm/model_executor/model_loader/weight_cache/daemon.py
    def _handle_watch(self, conn):
        self._prune_watchers()
        self._watchers.append(conn.dup())   # serve_forever 会关 conn，保留一个 dup
        send_msg(conn, {"status": "ok"})
```

```python
# 文件: vllm/model_executor/model_loader/weight_cache/ipc_loader.py
    def _wait_for_daemon_exit(self, conn, socket_path):
        with conn, contextlib.suppress(OSError):
            while conn.recv(1):      # 守护进程永不写；退出时 recv 返回 b""
                pass
        logger.warning("Weight cache daemon at %s exited. This engine keeps serving ...")
```

由于连接绑定在**守护进程实例**上，即使同一路径上重启了新守护进程也不会掩盖这次丢失。watch 失败是 best-effort 的，不会让已经映射好的 `load_model` 走回退。

> **关键洞察**：RFC 里的 "Daemon-loss semantics" 期望 fail fast + health check 上报；当前 main 的实现是**检测并告警、继续服务**。1.0 版暴露的 `daemon_lost` Event 已被删除，现在只有一条 warning 日志，这一项在 RFC 中仍未勾选。

## 3.4 缓存校验：`WeightCacheKey`

### 3.4.1 字段全览

| 字段 | 来源 | 为什么需要 | 引入 PR |
|------|------|-----------|---------|
| `checkpoint` | `hash_checkpoint()`：各 safetensors 分片的**文件名 + header**哈希；取不到则用模型路径 | 不同目录下相同权重也能命中 | #54921 |
| `model_arch` | `hf_config.architectures` | — | #54921 |
| `tp_size/tp_rank`, `pp_size/pp_rank` | 并行组；**draft 固定 (1, 0)** | shard 布局 | #54921 / #55477 |
| `dp_size/dp_rank` | `get_engine_dp_placement`；**非 MoE 模型强制 (1, 0)** | MoE EP 下不同 DP rank 持有不同 expert；dense 模型各 DP 副本相同 | #57386 / #60179 |
| `enable_expert_parallel`, `expert_placement_strategy` | ParallelConfig | expert 分布 | #55490 |
| `dtype`, `quantization`, `quant_config_hash` | ModelConfig + checkpoint quant config + runtime 覆盖 | 量化布局 | #54921 / #55465 |
| `rope_parameters_hash` | text config 的 `rope_parameters` + `max_position_embeddings`（整数化浮点） | RoPE cache buffer 是导出的 | #60994 |
| `kv_cache_dtype`, `kv_cache_dtype_skip_layers` | CacheConfig | KV 量化 scale 处理不同 | #61758 |
| `moe_backend`, `linear_backend`, `linear_backend_per_quant` | KernelConfig | backend 决定后处理布局（shuffle / repack） | #63506 |
| `language_model_only`, `mm_encoder_only`, `mm_disabled_modalities` | MultiModalConfig（limit 为 0 的模态） | 决定哪些组件（如 vision tower）被构建，跳过的组件不在导出中 | #66396 |
| `engram_cpu_offload`, `engram_embedding_across_dp` / `engram_dp_shared_memory` | EngramConfig | PLE 表的放置与切分 | #69627 / #70786 |
| `indexer_kv_dtype` | AttentionConfig | sparse indexer KV 的 dtype | #69627 |
| `is_draft` | 角色 | target/draft 组隔离 | #57312 |
| `revision`, `vllm_version` | — | 防跨版本误用 | #54921 |

#64641 把指纹构造抽成 `build_weight_cache_key(vllm_config, model_config, is_draft)`，守护进程、引擎 loader、镜像守护进程三方共用，保证「请求的 shard」与「被指纹的 shard」一定一致：

```python
# 文件: vllm/model_executor/model_loader/weight_cache/utils.py
def build_weight_cache_key(vllm_config, model_config, *, is_draft=False) -> "WeightCacheKey":
    parallel_config = vllm_config.parallel_config
    tp_size = parallel_config.tensor_parallel_size
    rank = parallel_config.rank
    dp_size, dp_rank = get_engine_dp_placement(vllm_config, parallel_config.data_parallel_rank)
    engram_config = vllm_config.engram_config
    return WeightCacheKey.from_model_config(
        model_config, cache_config=vllm_config.cache_config,
        tp_size=tp_size, tp_rank=rank % tp_size,
        pp_size=1 if is_draft else parallel_config.pipeline_parallel_size,
        pp_rank=0 if is_draft else rank // tp_size,
        dp_size=dp_size, dp_rank=dp_rank, is_draft=is_draft,
        enable_expert_parallel=parallel_config.enable_expert_parallel,
        expert_placement_strategy=parallel_config.expert_placement_strategy,
        kernel_config=vllm_config.kernel_config,
        engram_cpu_offload=bool(engram_config and engram_config.cpu_offload),
        engram_dp_shared_memory=bool(engram_config and engram_config.dp_shared_memory),
        engram_embedding_across_dp=bool(engram_config and engram_config.embedding_across_dp),
        indexer_kv_dtype=vllm_config.attention_config.indexer_kv_dtype,
    )
```

守护进程比对后把不匹配字段名直接回给引擎，引擎日志里能看到类似 `WeightCacheKey mismatch on fields: ['kv_cache_dtype']`，便于排查。

### 3.4.2 checkpoint 指纹的取舍

```python
# 文件: vllm/model_executor/model_loader/weight_cache/protocol.py
def hash_checkpoint(model: str) -> str | None:
    if not os.path.isdir(model):
        return None
    files = glob.glob(os.path.join(model, "*.safetensors"))
    if os.path.isfile(os.path.join(model, SAFE_WEIGHTS_INDEX_NAME)):
        files = filter_duplicate_safetensors_files(files, model, SAFE_WEIGHTS_INDEX_NAME)
    if not files:
        return None
    hasher = safe_hash(b"", usedforsecurity=False)
    for path in sorted(files, key=os.path.basename):
        hasher.update(os.path.basename(path).encode())
        hasher.update(_safetensors_header(path))    # 只读 header，不读权重字节
    return hasher.hexdigest()
```

只哈希 header（张量名/dtype/shape/offset）非常快，但**无法区分「结构相同、数值不同」的两份 checkpoint**（例如同结构的微调权重）。#59648（采样张量字节做指纹）仍为 Open。

镜像守护进程可能所在主机**没有** safetensors（只要求有 config 文件），此时它的 `checkpoint` 字段退化为模型路径。`seed_mismatches` 为此做了特例：若本地 `checkpoint == model == source_model`，忽略 `checkpoint` 字段的不匹配——所以这种场景下源与镜像要用**同一个 `--model` 路径**。

> **注意**：RFC 明确要求「缺失字段绝不能静默复用不兼容条目」（Cache-key audit 已勾选）。历史上 RoPE、DP keying、KV 量化、kernel backend、多模态组件、Engram 都是事后补上的字段，说明新增「影响后处理布局或导出集合的配置」时，**必须同步检查是否需要加入 `WeightCacheKey`**。

## 3.5 推测解码：draft 守护进程组

对 EAGLE 类 speculator（MTP / EAGLE / EAGLE3），`vllm preload` 额外启动一组 `is_draft=True` 的守护进程，使用独立的 socket（`*_draft.sock`）、独立的 rendezvous 端口（`--weight-cache-draft-master-port`，多节点默认 `master_port + 1`）与独立的 cache key。判定逻辑在 #68798 后改为看 `SpeculatorConfig` 的类型，而非方法名字符串：

```python
# 文件: vllm/model_executor/model_loader/weight_cache/utils.py
def is_draft_model_cacheable(speculative_config) -> bool:
    """Whether the daemon serves the speculative draft as a separate role:
    EAGLE-style drafts only. Other drafts keep loading from disk in the engine."""
    return (
        speculative_config is not None
        and speculative_config.draft_model_config is not None
        and isinstance(speculative_config.speculator_config, EagleSpeculatorConfig)
    )
```

引擎侧的路由在 `get_draft_load_config`：

```python
# 文件: vllm/model_executor/model_loader/utils.py
def get_draft_load_config(vllm_config: VllmConfig) -> LoadConfig:
    speculative_config = vllm_config.speculative_config
    if speculative_config is not None and speculative_config.draft_load_config is not None:
        return speculative_config.draft_load_config
    load_config = vllm_config.load_config
    if load_config is not None and load_config.load_format != "ipc_cache":
        return load_config
    kwargs = (
        # Route the draft to the daemon's draft group.
        {"model_loader_extra_config": {**load_config.model_loader_extra_config, "is_draft": True}}
        if is_draft_model_cacheable(speculative_config)
        # 无 draft 组：从磁盘加载，避免打到 target 守护进程造成指纹不匹配
        else {"load_format": "auto", "model_loader_extra_config": {}}
    )
    return replace(load_config, **kwargs)
```

PP 下的行为：

```python
# 文件: vllm/model_executor/model_loader/weight_cache/daemon.py
def daemon_serves_model(is_draft, global_rank, parallel_config) -> bool:
    """The engine runs the draft model only on the last pipeline stage. Draft
    daemons on other stages join the group's rendezvous and then exit."""
    pp_size = parallel_config.pipeline_parallel_size
    pp_rank = global_rank // parallel_config.tensor_parallel_size % pp_size
    return not is_draft or pp_rank == pp_size - 1
```

launcher 只把 `serves_model=True` 的进程放进 `serving` 集合等待就绪，干净退出的非服务 draft 进程不视为故障。EAGLE 类 draft 的 `load_weights` 会设置诸如「是否共享 target 的 embed_tokens/lm_head」的 Python 标志，这些通过 `attrs`（`EXPORTED_MODEL_ATTRS = tuple(SupportsEagleBase.__annotations__)`）一并传给引擎。

## 3.6 Warmup 缓存：autotune 表与 compiled bundle

### 3.6.1 统一的 `WarmupCache` 接口与存储层级

```python
# 文件: vllm/model_executor/model_loader/weight_cache/warmup_cache/base.py
class WarmupCache(Seedable):
    """One daemon warmup cache and its cache-specific D2D semantics."""

    def adopt_before_load(self, daemon, transport) -> None:   # 建模之前
        pass

    def warmup(self, daemon, transport) -> None: ...           # 加载之后
```

```python
# 文件: vllm/model_executor/model_loader/weight_cache/artifact_store.py
def artifact_key(kind: str, config_hash: str, filename: str) -> str:
    return f"vllm-warmup-cache/{kind}/{config_hash}/{filename}"

class ArtifactStore(Protocol):
    name: str
    def get(self, key: str) -> bytes | None: ...
    def put(self, key: str, data: bytes) -> None: ...

# Shared backends for preload --warmup-cache-stores; a new backend is one entry.
STORE_BACKENDS: dict[str, Callable[[], ArtifactStore]] = {
    "mooncake": MooncakeArtifactStore,
}
```

| 层级 | 实现 | 读 | 写 |
|------|------|----|----|
| tier 0 | `DiskArtifactStore`（FlashInfer autotune 缓存根目录） | 永远先读 | 本地调优结果写入 |
| tier 1..n | `--warmup-cache-stores` 列表（目前只有 `mooncake`） | 按顺序，首个命中即返回 | 扇出到全部 store；Mooncake 首写者胜出 |

store 名拼错或初始化失败是**启动错误**；运行时 store 操作是 best-effort，不会阻塞 warmup。`atomic_write_bytes`（#70533 去重）用同目录临时文件 + `os.replace` 保证原子写。

### 3.6.2 FlashInfer autotune 表

```python
# 文件: vllm/model_executor/model_loader/weight_cache/warmup_cache/flashinfer_autotune.py
class FlashInferWarmupCache(WarmupCache):
    kind = "flashinfer_autotune"

    def warmup(self, daemon, transport) -> None:
        vllm_config = daemon.vllm_config
        # Mirrors the gate in the engine's kernel warmup.
        if (vllm_config.kernel_config.enable_flashinfer_autotune is False
                or not has_flashinfer()
                or not current_platform.has_device_capability(90)
                or is_draft_model_cacheable(vllm_config.speculative_config)):
            return
        from vllm.model_executor.warmup.kernel_warmup import flashinfer_autotune
        try:
            current_platform.update_block_size_for_backend(vllm_config)
            runner = build_warmup_runner(vllm_config, daemon.device_index,
                                         is_draft=daemon.is_draft, model_config=daemon.model_config)
            runner.load_model(model=daemon.model)        # 复用已加载的 shard
            # Shared stores come before D2D: they are built for read fan-out.
            if not self._adopt_from_stores(runner):
                transport.adopt(self, runner)
            # The runner requires skip_attn when no KV cache exists
            flashinfer_autotune(runner, skip_attn=True)
            self._publish_autotune_table(runner)
        finally:
            gc.collect()
            torch.accelerator.empty_cache()
```

获取顺序：**本地磁盘已有 → 共享 store → D2D 源副本 → 本地调优**。store 优先于 D2D 的理由是 store 为读扇出而设计，而 D2D 会让一个繁忙的源守护进程反复代理相同字节。调优结束后，本地表会发布到所有 store。

关键点：

- `vllm preload` 在开启 autotune 时用 `UsageContext.OPENAI_API_SERVER` 构造配置，确保与 `vllm serve` 得到同样的默认值 → 同样的 autotune **config hash**；
- 结果写到 per-rank 文件 `<autotune root>/<config_hash>/autotune_configs_dp{dp}_rank{r}.json`（根目录在 `VLLM_CACHE_ROOT` 下，或由 `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` 指定）；
- 引擎 kernel warmup 时 `_load_shared_autotune_cache` 要求**调优组内所有 rank 都有一致的文件并加载成功**才跳过 dummy-run sweep（sweep 里有集合通信，必须全体一致）；
- `validate_payload` 用 FlashInfer 的 `_classify_metadata_mismatches` 拒绝 GPU / CUDA / cuDNN 环境不一致的表——这种表 FlashInfer 永远不会加载，写进去反而会让每次启动都重新调优。

> **注意**：开启 EAGLE 类推测解码时两个守护进程组都跳过 autotune（target 跑不了 drafter 的 dummy pass，draft 调出的表 key 在 draft 配置上，没有引擎会查），由第一个引擎调优；单 rank 守护进程使用 FlashInfer 的 v2 managed store（`autotune_v2`），既不参与 D2D 种子也不读共享 store。ROCm 上没有 FlashInfer，这一步直接跳过。

### 3.6.3 Compiled cache bundle（#63753 / #68460 / #70533）

FlashInfer cubin 下载与 JIT 编译是另一大块启动开销。`CompileArtifactWarmupCache` 把 `FLASHINFER_CUBIN_DIR` 与 `FLASHINFER_WORKSPACE_BASE` 两个目录打成一个 tar bundle，**数据走共享 store、描述符走 D2D**：

```mermaid
sequenceDiagram
    participant S as 源 daemon（--seed-listen-*）
    participant ST as 共享 store（Mooncake）
    participant T as 目标 daemon（--seed-source-* 或 --weight-cache-seed）

    Note over S: warmup 后 prepare()
    S->>S: _bundle(roots) → tar（≤ 8 GiB）<br/>digest = sha256(bundle)
    S->>ST: put("vllm-warmup-cache/compile_cache/<sha256>/bundle.tar")
    Note over T: adopt_before_load（建模之前，最多轮询 300 s）
    T->>S: D2D 请求 kind=compile_cache, version=1
    alt 源已发布
        S-->>T: status=ok，payload = key + bundle_size + sha256
        T->>ST: get(key)
        T->>T: 校验长度 + sha256 → _install：逐成员校验路径后原子写
    else 源无 bundle / 出错
        S-->>T: miss / error
        T->>T: 本地编译
    end
```

安全与鲁棒性细节：

- bundle 跳过符号链接、`.lock` / `.tmp` 文件，嵌套根目录只打包一次；
- 安装前逐成员校验：必须是普通文件，路径不得为绝对路径或包含 `..`，根名必须在白名单里；
- 发布失败（例如超过 8 GiB 上限）只打 warning，源守护进程**继续服务权重**并不宣告 bundle（#68460 修复了之前直接让源挂掉的问题）；
- **必须同时有活的 D2D 源和相同的 store 配置**：store 单独无法冷启动 compiled cache（与 autotune 表不同）。

## 3.7 D2D 传输与权重镜像

### 3.7.1 `SeedTransport`：两种控制面

```python
# 文件: vllm/model_executor/model_loader/weight_cache/transport.py
class SeedConfig(NamedTuple):
    """A daemon's D2D endpoints and shared token (Unix paths need none)."""
    listen: tuple[str, int] | None = None
    source: str | tuple[str, int] | None = None    # Unix socket 路径 或 (host, port)
    token: str | None = None
    seed_weights: bool = False                     # 由 --weight-cache-seed 置位
```

| 维度 | 同机（`source` 是 Unix socket 路径） | 跨机（`source` 是 `(host, port)`） |
|------|-------------------------------|------------------------------|
| 通道 | 源守护进程的 owner-verified Unix socket，命令 `seed` | 独立 TCP listener 线程 |
| 编码 | pickle（可携带 CUDA IPC handle / FD） | JSON（`MAX_JSON_MSG_SIZE = 64 MiB`，请求 ≤64 KiB） |
| 认证 | 文件属主 + `SO_PEERCRED` | `--seed-token`，`hmac.compare_digest` |
| 未认证超时 | — | 整消息 deadline 10 s，防 trickle 攻击阻塞 accept |
| 可用 seedable | 全部 | 全部，但 `weights` 拒绝 `peer_ipc`（`validate_remote`） |

协议格式与 1.0 版一致：`request: {"kind": ..., <key fields>, "token"}`，`response: ok + payload / miss / error`。端口规则：每个守护进程监听/拨号 `base_port + group_index * world_size + global_rank`，一个 `host:base_port` 覆盖一个单节点副本（包括 draft 组）。

### 3.7.2 `WeightShardSeed`：源侧

```python
# 文件: vllm/model_executor/model_loader/weight_cache/weight_seed/seed.py
class WeightShardSeed(Seedable):
    kind = "weights"

    def resolve(self, request):
        if request.get("acknowledge"):
            return self._acknowledge()                     # 镜像拷贝完成后的确认
        backend = parse_seed_backend(request.get("seed_backend", PEER_IPC_BACKEND))
        with self._lease_lock:
            if self._release_pending:
                raise ValueError("Weights are being released")
            mover = self._mover(backend)
            seed = mover.prepare_seed(self._daemon.state.storages)
            self._active_copies += 1                       # 发放租约
            return {
                "cache_config": asdict(daemon.cache_key),
                "model": daemon.model_config.model,        # 无 safetensors 时的匹配兜底
                "manifest": state.manifest,
                "aliases": state.aliases,
                "attrs": state.attrs,
                "seed": seed,                              # mover 专属；seed["backend"] 选 mover
            }
```

### 3.7.3 目标侧：`load_peer_model`

```python
# 文件: vllm/model_executor/model_loader/weight_cache/weight_seed/loader.py
def load_peer_model(vllm_config, model_config, prefix="", *, is_draft=False, payload, transport):
    check_weight_cache_loader_support(vllm_config, model_config, is_draft=is_draft)
    manifest = payload["manifest"]
    mover = get_mover(payload["seed"]["backend"])
    device = torch.device(current_platform.device_type, torch.accelerator.current_device_index())
    tensors = mover.fill(manifest, payload["seed"], device)   # 分配 + 拷贝 + rebuild_tensors
    acknowledge_lease(transport)                              # 释放源侧租约
    model = build_model_from_processed_weights(               # 与引擎 ipc_cache 同一管线
        vllm_config, model_config, prefix, tensors, manifest,
        aliases=dict(payload["aliases"]), attrs=dict(payload["attrs"]),
        load_config=vllm_config.load_config,
    )
    return model
```

在拷贝之前，`validate_weights_payload` 先做结构检查，再把 `cache_config` 用 pydantic `TypeAdapter(WeightCacheKey)` 还原并与本地指纹比对，**任何字段不一致都拒绝镜像**（失败时也会发送 acknowledge，避免源侧租约泄漏）。

镜像是一个**普通守护进程**：自己组 world group、自己 warmup、自己服务引擎；因此支持链式种子（镜像再作为源）。代价是镜像仍需本地 config 文件、需要建 world group 和 meta 模型。若配置了 `--weight-cache-seed` 而没有显式 `--seed-source-*`，每个守护进程会自动从它的权重源获取 warmup 缓存。

### 3.7.4 两种 mover

```python
# 文件: vllm/model_executor/model_loader/weight_cache/weight_seed/core.py
class WeightMover(ABC):
    name: SeedBackend                                  # "peer_ipc" | "mooncake"

    @abstractmethod
    def prepare_seed(self, storages: list[StorageRecord]) -> dict[str, Any]: ...
    @abstractmethod
    def copy_into(self, storages, seed, buffers: list[torch.Tensor]) -> None: ...

    def fill(self, manifest, seed, device) -> dict[str, torch.Tensor]:
        buffers = [allocate_storage(storage, device) for storage in manifest["storages"]]
        self.copy_into(manifest["storages"], seed, buffers)
        return rebuild_tensors(manifest, buffers)
```

| 维度 | `peer_ipc` | `mooncake` |
|------|-----------|------------|
| 选择条件 | `--weight-cache-seed` 是 Unix socket 路径列表 | 是 `host:base_port` 列表 |
| 源侧 `prepare_seed` | 用守护进程自己的 IPC 后端导出（`torch_ipc` handle 或 VMM FD），附带 `source_gpu_uuid` | 每个分配向 TransferEngine `batch_register_memory` 一次，发布 session + `(ptr+offset, nbytes)` regions |
| 目标侧 `copy_into` | 按 UUID 找到源 GPU 的本地 index → `rebuild_entries` → `copy_(non_blocking=True)` | 新建 TransferEngine，注册本地 buffer → `batch_transfer_sync_read` → 注销 |
| 跨主机 | ❌ | ✅（需 Mooncake、`--seed-token`） |
| GPU 可见性 | 镜像必须看到源 GPU；不要用 `CUDA_VISIBLE_DEVICES` 重映射 | 无要求 |
| 失败安全 | 失败后同步 | 失败的拷贝把 engine + buffer 放进 `_retained_copies`，防止 use-after-free |
| 实测（#64641） | tiny 模型 0.12 GiB / 0.25 s | Qwen3-30B 18.75 GiB/rank 2.19 s；DSv4.1 502 GiB ~9.3 s |

> **注意**：`docs/features/preload.md` 与 #64641 描述里把跨机 mover 称作 `rdma`，但代码中的 backend 名是 `mooncake`（`MooncakeMover(protocol="rdma")`）。看日志时以 `mooncake` 为准。

### 3.7.5 同机镜像的 GPU 放置

```python
# 文件: vllm/model_executor/model_loader/weight_cache/weight_seed/utils.py
def mirror_device_indices(addresses, num_local) -> list[int]:
    """A same-host mirror's GPU indices: the free ones past the source's."""
    source_uuids = set()
    for path in addresses:
        ...  # 对每个源 socket 发 get_memory，取回 gpu_uuid
    occupied = {i for i in range(device_count) if current_platform.get_device_uuid(i) in source_uuids}
    if len(occupied) != len(source_uuids):
        raise ValueError("... a same-host mirror must see every GPU")
    free = [i for i in range(device_count) if i not in occupied]
    if len(free) < num_local:
        raise ValueError(...)
    return free
```

launcher 自动推断放置，无需额外参数，并且支持任意源放置（不只是前 N 张卡）。

## 3.8 Qwen4Exp PLE（Engram）CPU offload 表（#69627 / #70786）

Qwen4Exp 的 PLE（Per-Layer Embedding，Engram）表非常大（Qwen3.8-Flash-Next 有约 100 GB 的 PLE 分片），vLLM 支持把它 offload 到 pinned host 内存。Fast Start 支持两种形态：

| 形态 | 配置 | 守护进程侧 | 平台 |
|------|------|-----------|------|
| 私有 pinned | `--engram-config '{"cpu_offload":true,"dp_shared_memory":false}'` | `materialize_pinned_cpu_storages` 把每张表复制进 memfd | CUDA / ROCm |
| DP 共享 | `{"cpu_offload":true,"dp_shared_memory":true}`（DP>1 默认） | `collect_shared_host_entries` 直接 `F_DUPFD_CLOEXEC` 接管 `/dev/shm` 的 backing FD，**不复制** | 仅 CUDA |

DP 共享时，同节点所有 DP 守护进程和服务中的 DP worker 对每个 TP shard 只映射**一份物理拷贝**；某个 DP worker 重启/停止只注销自己的映射，不影响兄弟 rank。不支持的组合：磁盘表（`disk_offload=true`）、非 UVA host staging、Engram peer pool（`peer_group_size > 0`）、Qwen4Exp HiSparse、以及 CPU offload PLE 表的 D2D 种子。

## 3.9 安全模型

Socket 协议使用 pickle，因此**只信任同一用户的本地进程**，层层设防：

| 防线 | 实现 |
|------|------|
| 私有目录 | 默认 `<tempdir>/vllm_weight_cache_{uid}`，`0700`；已存在则 chmod 并校验 |
| 私有 socket | bind 后 `chmod 0600` |
| 拒绝符号链接 / 非本人所有 | `verify_private_dir` / `verify_socket_owner`（`os.lstat`） |
| 组/其他人可访问的目录 | 自动派生目录严格拒绝；用户显式配置目录只校验属主（`strict_perms=False`） |
| 对端 UID | Linux `SO_PEERCRED` |
| 单 GPU 互斥 | `flock` 锁文件 |
| FD 传递 | `SharedFileDescriptor` 禁止 pickle，只能经 `SCM_RIGHTS`；单消息 FD 数上限 65536 |
| D2D TCP 通道 | 仅 JSON（认证前绝不解码 pickle）、请求 64 KiB 上限、token 常数时间比较、未认证整消息 10 s deadline；**不加密**，需可信网络 |
| 共享 store | store 是信任边界：Mooncake 集群里的任何写者都能影响其它节点加载的 autotune 表与 compiled bundle |

---

# 第四部分: 方案对比

## 4.1 vLLM 中与「加速加载/重启」相关的方案

| 方案 | 原理 | 节省的阶段 | 是否跨进程复用显存 | 局限 |
|------|------|-----------|------------------|------|
| **Fast Start (`ipc_cache`)** | 常驻守护进程持有后处理权重，本地共享句柄映射 | 读盘 + 后处理 + (autotune / JIT) | ✅ zero-copy | 同节点、同用户；仅 CUDA/ROCm；不支持 EPLB、sleep mode |
| **Fast Start D2D 镜像** | 新副本从已加载副本拷贝后处理权重 | 读盘 + 后处理 | ❌（拷贝） | 需本地 config；跨机需 Mooncake；源与镜像布局同构 |
| `runai_streamer` / `instanttensor` / fastsafetensors 类 | 更快的 IO（并发流式读、direct IO） | 读盘部分 | ❌ | 仍要做后处理；每次重启都读 |
| `sharded_state` | 预先保存按 TP 切好的 shard | 切分开销、部分 IO | ❌ | 仍需读盘，后处理需看格式 |
| `tensorizer` | 序列化/反序列化张量，支持 S3 流式 | 读盘 | ❌ | 需要预先序列化 |
| Sleep mode | 引擎内部 offload/丢弃权重并恢复 | 不重启进程即可释放显存 | 同进程 | 不解决进程重启；与 `ipc_cache` 冲突 |
| torch.compile / AOT 缓存 | 磁盘缓存编译产物 | compile | — | 与 Fast Start 互补 |

> **关键洞察**：Fast Start 与其它方案不是互斥关系。守护进程本身的「首次加载」仍走普通 loader，可以叠加更快的 IO loader；D2D 镜像解决的是**新副本**的首次加载；`ipc_cache` 解决的是**同一副本第二次及之后**的重启。

## 4.2 `torch_ipc` vs `vmm_ipc`

| 维度 | `torch_ipc`（默认） | `vmm_ipc` |
|------|-------------------|-----------|
| 分配 | 保持 PyTorch caching allocator 的原分配 | 拷贝进 `cuMemCreate` / `hipMemCreate` 分配，按 1 GiB 打包 |
| 句柄 | `reduce_tensor` 的 CUDA IPC 参数，每个消费者新做一次 | POSIX FD（`SharedFileDescriptor`），`SCM_RIGHTS` 传递 |
| 导入 | 每 storage 一次 `rebuild_cuda_tensor` | 每个**包**一次 import + map（FD 去重） |
| 守护进程 materialize 成本 | ~0 | 需拷贝一次（#68210 原型：Qwen3-235B ~1.33 s） |
| 导出字节 | 原 storage 大小 | 多出粒度填充（原型：+93 MiB/rank） |
| attach 延迟（原型） | 5.95 s | 4.77 s（−19.78%） |
| 平台 | CUDA、ROCm | CUDA、ROCm（Linux） |
| 引擎兼容 | 新引擎可连接 | 新引擎可连接 |

> **注意**：`docs/features/preload.md` 提到 `--weight-cache-vmm-max-allocation-bytes`，但当前 main 的 CLI **没有这个参数**（守护进程以 `IPC_BACKENDS[name]()` 无参构造，打包上限固定为 1 GiB）。删除该文档描述的 #69620 尚未合入。

## 4.3 节点内 / 跨节点的边界

```mermaid
flowchart LR
    subgraph NodeA["节点 A"]
        DA["daemon 副本 1"] -- "本地共享句柄 (节点内)<br/>torch_ipc / vmm_ipc" --> EA["engine"]
        DA2["daemon 副本 2（同机镜像）"]
        DA -- "peer_ipc 拷贝" --> DA2
    end
    subgraph NodeB["节点 B（新加入）"]
        DB["daemon 副本 3"] -- "本地共享句柄" --> EB["engine"]
    end
    DA -- "D2D 控制面 (TCP JSON + token)<br/>权重 manifest / autotune 表 / bundle 描述符" --> DB
    DA == "Mooncake RDMA<br/>权重 storage" ==> DB
    ST[("Mooncake store")]
    DA -- "publish autotune / bundle" --> ST
    ST -- "get" --> DB
```

| 通道 | 范围 | 状态 |
|------|------|------|
| 本地共享句柄 | 节点内，引擎 ↔ 守护进程 | 已完善，两种后端 |
| `peer_ipc` 权重镜像 | 节点内，守护进程 ↔ 守护进程 | 已合入（#64641） |
| Mooncake RDMA 权重镜像 | 跨节点 | 已合入（#64641） |
| D2D autotune / compiled bundle | 跨节点 | 已合入（#63088 / #63753） |
| 共享 store | 跨节点，无需活的源（仅 autotune 表） | 已合入（#65168） |

---

# 第五部分: 配置与使用指南

## 5.1 关键参数说明

### 5.1.1 `vllm preload` 专有参数

`vllm preload` 接受 **所有** `vllm serve` 的引擎参数（`EngineArgs.add_cli_args`），并额外提供：

| 参数 | 默认值 | 说明 |
|------|-------|------|
| `--weight-cache-backend` | `torch_ipc` | `torch_ipc` / `vmm_ipc`；引擎不需要也不能另行配置 |
| `--weight-cache-socket-dir` | `<tempdir>/vllm_weight_cache_{uid}` | socket 目录；需与引擎 `socket_dir` 一致 |
| `--weight-cache-master-port` | 单机自动选空闲端口 | 守护进程自己的 rendezvous 端口；**守护进程跨节点时必填**，必须与引擎 `--master-port` 不同 |
| `--weight-cache-draft-master-port` | 多节点 `master_port + 1`，单机自动 | draft 组 rendezvous 端口 |
| `--weight-cache-health-port` / `--weight-cache-health-host` | 关闭 / `0.0.0.0` | 父进程 `/health`：全部服务 rank 就绪且无进程退出时 200，否则 503 |
| `--seed-listen-host` / `--seed-listen-port` | — | 作为 D2D 源对外监听（base port） |
| `--seed-source-host` / `--seed-source-port` | — | 只从源副本拉取 warmup 缓存（不拉权重） |
| `--seed-token` | — | D2D 共享密钥；有任何 TCP 端点时必填，没有 TCP 端点时传了也报错 |
| `--weight-cache-seed` | — | 从已加载副本拉取权重：同机传每张本地 GPU 一个 target socket（逗号分隔，设备顺序）；跨机传每个源节点一个 `host:base_port`（`node_rank` 顺序）。与 `--seed-source-*` 互斥，不能混用两种形式 |
| `--warmup-cache-stores` | — | 逗号分隔的共享 store（如 `mooncake`，通过 `MOONCAKE_CONFIG_PATH` 连接） |

### 5.1.2 `ipc_cache` loader 参数（`--model-loader-extra-config`）

| Key | 默认值 | 说明 |
|-----|-------|------|
| `socket_path` | 由 GPU UUID 派生 | 显式 socket 路径（不能与 draft 角色同用） |
| `socket_dir` | 每用户私有目录 | socket 所在目录 |
| `fallback` | `true` | 不可用/不匹配时回退磁盘；`false` 时会等待守护进程就绪直到 `state_timeout_s` |
| `connect_timeout_s` | `5.0` | 连接超时 |
| `state_timeout_s` | `300.0` | 拉取 state 的超时；`fallback=false` 时也是启动等待上限 |

> 1.0 版的 `mode` key 已删除，传入会触发 `Unexpected extra config keys` 错误。

## 5.2 典型配置示例

### 5.2.1 单机 TP

```bash
# 终端 1：常驻
vllm preload --model /models/Qwen3-30B-A3B-NVFP4 --tensor-parallel-size 4 \
    --weight-cache-health-port 8999

# 终端 2：可以反复重启
vllm serve /models/Qwen3-30B-A3B-NVFP4 --tensor-parallel-size 4 \
    --load-format ipc_cache
```

### 5.2.2 严格模式（禁止静默回退，便于发现配置漂移）

```bash
vllm serve /models/M --tensor-parallel-size 4 --load-format ipc_cache \
    --model-loader-extra-config '{"fallback": false, "state_timeout_s": 600}'
```

### 5.2.3 VMM 后端

```bash
vllm preload --model /models/M --tensor-parallel-size 4 --weight-cache-backend vmm_ipc
vllm serve   /models/M --tensor-parallel-size 4 --load-format ipc_cache
```

### 5.2.4 Online FP8（需双方指定 CUTLASS）

```bash
vllm preload --model /models/M-bf16 -tp 4 --quantization fp8_per_tensor \
    --kernel-config '{"linear_backend": "cutlass"}'
vllm serve   /models/M-bf16 -tp 4 --quantization fp8_per_tensor --load-format ipc_cache \
    --kernel-config '{"linear_backend": "cutlass"}'
```

### 5.2.5 多节点 TP16

```bash
# node 0
vllm preload --model /models/M --tensor-parallel-size 16 \
    --nnodes 2 --node-rank 0 --master-addr 10.0.0.1 --weight-cache-master-port 29600
# node 1
vllm preload --model /models/M --tensor-parallel-size 16 \
    --nnodes 2 --node-rank 1 --master-addr 10.0.0.1 --weight-cache-master-port 29600
```

### 5.2.6 大 EP 解码集群（TP1 × DP16 × EP，每节点 4 卡）

```bash
# node r
vllm preload --model /models/M --tensor-parallel-size 1 --enable-expert-parallel \
    --data-parallel-size 16 --data-parallel-size-local 4 \
    --data-parallel-start-rank $((4*r)) --data-parallel-address 10.0.0.1 \
    --weight-cache-master-port 29600
```

### 5.2.7 MTP 推测解码

```bash
vllm preload --model /models/DeepSeek-V3 -tp 8 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
vllm serve   /models/DeepSeek-V3 -tp 8 --load-format ipc_cache \
    --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

### 5.2.8 同机权重镜像（GPU 0-3 → GPU 4-7）

```bash
# 源副本，已在服务
vllm preload --model /models/M -tp 4 --weight-cache-socket-dir /run/vllm-a

# 镜像副本：自动放到源未占用的 GPU 上
vllm preload --model /models/M -tp 4 --weight-cache-socket-dir /run/vllm-b \
    --weight-cache-seed /run/vllm-a/vllm_weight_cache_<h0>.sock,/run/vllm-a/vllm_weight_cache_<h1>.sock,/run/vllm-a/vllm_weight_cache_<h2>.sock,/run/vllm-a/vllm_weight_cache_<h3>.sock
```

### 5.2.9 跨机权重镜像 + compiled cache（Mooncake）

```bash
# 源主机
MOONCAKE_CONFIG_PATH=/path/to/mooncake_config.json \
vllm preload --model /models/M -tp 8 \
    --seed-listen-host 0.0.0.0 --seed-listen-port 29700 --seed-token "$TOKEN" \
    --warmup-cache-stores mooncake

# 镜像主机：权重走 RDMA，autotune 表与 compiled bundle 自动从同一源获取
MOONCAKE_CONFIG_PATH=/path/to/mooncake_config.json \
vllm preload --model /models/M -tp 8 \
    --weight-cache-seed 10.0.0.1:29700 --seed-token "$TOKEN" \
    --warmup-cache-stores mooncake
```

多节点源时按 `node_rank` 顺序传多个地址，例如 `--weight-cache-seed 10.0.0.1:29700,10.0.0.2:29700`；IPv6 写作 `[addr]:port`。

### 5.2.10 只同步 autotune 表（无权重镜像）

```bash
# 源副本
vllm preload --model /models/M -tp 4 \
    --seed-listen-host 0.0.0.0 --seed-listen-port 29600 --seed-token "$TOKEN"
# 新副本
vllm preload --model /models/M -tp 4 \
    --seed-source-host <src> --seed-source-port 29600 --seed-token "$TOKEN"
```

### 5.2.11 Qwen4Exp PLE offload

```bash
vllm preload --model Qwen/Qwen3.8-Flash-Next -tp 2 --data-parallel-size 2 \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}'
vllm serve   Qwen/Qwen3.8-Flash-Next -tp 2 --data-parallel-size 2 --load-format ipc_cache \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}'
```

## 5.3 部署与调优建议

> **性能提示**：守护进程与引擎的参数要**一字不差**地对齐（模型路径之外的 dtype、quantization、kv-cache-dtype、TP/PP/DP/EP、`--kernel-config` 中的 backend、RoPE 覆盖、多模态 `--language-model-only` / `--mm-encoder-only` / 为 0 的 `--limit-mm-per-prompt`、`--engram-config`、`indexer_kv_dtype` 等），否则静默回退磁盘加载。上线前用 `fallback=false` 跑一次，确认真正命中。

1. **容器部署**：守护进程与引擎必须在同一节点、能看到同一组物理 GPU，并且以**同一用户**运行（socket 权限检查）。K8s 中通常把两者放在同一个 Pod 的两个容器，并共享 socket 目录（emptyDir）；用 `--weight-cache-health-port` 做守护进程的 readiness probe。两种后端都可以部署在服务 Pod 之外，只要 GPU 访问、socket 挂载、属主和容器设置允许。
2. **同时启动守护进程与引擎**：引擎设 `fallback=false` 会等待守护进程就绪，两者的启动开销可以重叠（#69627 实测节省约 93 s）。
3. **显存规划**：守护进程额外开销 ≈ 权重 + 少量运行时；`gpu_memory_utilization` 已经包含守护进程持有的权重，**不需要手动调低**。注意回退磁盘时守护进程**不会**释放它的权重，GPU 上实际会有两份。
4. **升级 vLLM**：`vllm_version` 在 key 里，新版本引擎不会命中旧守护进程；需同步重启守护进程。
5. **守护进程重启**：引擎仍在用旧守护进程的显存时重启守护进程，会出现两份权重；引擎日志会有 `Weight cache daemon ... exited` 警告。正确做法是先停引擎再重启守护进程。任一 rank 退出时整个 preload 组都会退出（#63692），应整组重启后再接入新引擎。
6. **优雅退出 D2D 源**：作为源的守护进程收到 SIGTERM 后最多等 300 s 让镜像确认拷贝，launcher 在此基础上再给 30 s，编排系统的 `terminationGracePeriodSeconds` 要留足。
7. **FlashInfer cubin**：autotune 不能与权重加载重叠（同 GPU 上的拷贝会干扰计时）。想让每台机器只下载一次 cubin，在构建镜像时执行 `python -m flashinfer download-cubin`。
8. **不支持的组合**：EPLB、sleep mode、XPU 等非 CUDA/ROCm 平台、未声明 `supports_pre_processed_weights` 的量化方法（如 compressed-tensors W4A8 MXFP4 MoE、MoonEP backend）。

## 5.4 ROCm 注意事项

| 项 | ROCm 上的情况 |
|----|-------------|
| `torch_ipc` | 支持（HIP IPC，经 PyTorch `reduce_tensor`） |
| `vmm_ipc` | 支持（`HipVmmDriver`，`hipMemCreate` + POSIX FD） |
| FlashInfer autotune / compiled bundle | 不适用（无 FlashInfer，warmup 直接跳过） |
| cuBLAS workspace 清理 | 只在 CUDA 上执行 |
| MXFP8 预处理权重 | ROCm native 与 AITER FlyDSL MXFP8 kernel 已声明支持 |
| 私有 pinned PLE | 支持；DP 共享 PLE 仅 CUDA |
| CI | `test_weight_cache.py` 的单 GPU 用例在 AMD MI300 Model Executor step 中运行（#63488 描述） |

## 5.5 常见问题排查

| 现象 | 可能原因 | 排查 |
|------|---------|------|
| 日志 `falling back to disk loading` + `mismatch on fields: [...]` | 两边参数不一致 | 看字段名对齐参数 |
| `Cannot connect to weight cache daemon` | 守护进程未就绪/目录不一致/CUDA_VISIBLE_DEVICES 看不到同一 GPU | 检查 `/health`、`socket_dir`、GPU UUID |
| `Daemon GPU ... != engine GPU ...` | 显式 `socket_path` 指错 GPU | 改用 `socket_dir` 自动派生 |
| `weight_cache_backend mismatch` | 引擎版本不认识守护进程的后端 | 对齐 vLLM 版本 |
| `Another weight cache daemon already owns ...` | 同 GPU 已有守护进程 | 停掉旧的 |
| `UnsupportedQuantForIPCError` | 某层 quant method 不支持预处理权重（或未选中 CUTLASS/Marlin） | 双方加 `--kernel-config`，或换量化方案 |
| `Unexpected extra config keys ... ['mode']` | 仍在传 1.0 版的 `mode` | 删掉 `mode` |
| `Materializing empty parameter ... missing from the weight cache` | meta 模型有张量不在导出集合中 | 检查模型的后处理是否替换了参数；按 3.3.3 节排查 |
| `Seed daemon cache differs on fields ['checkpoint']; no safetensors ...` | 镜像主机无 safetensors，且 `--model` 与源不同 | 使用与源相同的 `--model` 路径 |
| `A --weight-cache-seed source socket belongs to a GPU that is not visible here` | 同机镜像用了 `CUDA_VISIBLE_DEVICES` | 让镜像看到所有 GPU |
| `Timed out waiting for ... weight-cache copy acknowledgement(s)` | 镜像拷贝未确认就关闭源 | 确认镜像已就绪，或延长退出宽限期 |

## 5.6 RFC Roadmap 状态（截至 2026-12-01）

| 方向 | 已完成 | 进行中 / 待做 |
|------|-------|-------------|
| Weight Daemon 核心 | #54921 Fast Start；**D2D 权重镜像 #64641**（采用 #60086 的数据面）；VMM 后端 #68210；删除 copy 模式 #68388 | RFC 中仍挂着 #56047 / #60086（均 Open） |
| 并行 | DP #57386、PP #55477、EP #55490、多节点 #55468 | DP+EP 端到端测试 |
| 量化 | FP4 #55465、MXFP8 #57316、online FP8 / CUTLASS NVFP4 #63672、ModelOpt FP8 #63754 / block FP8 #64119 / INT8 #68176、compressed-tensors FP8 #63673 / block FP8 #63976 / WNA16 #68328 / W8A8 INT8 #70161 | 更多 kernel / MoE 量化 |
| 模型 & 显存 | MTP draft 组 #57312、MLA 吸收跳过 #57320、显存记账 #57298、回退退还 #63488、PLE offload #69627 / #70786 | — |
| CLI | `vllm preload` #56680、`/health` #58552、组监督 #63692、重构 #70532 / #70533 / #70534 | `vllm/preload` 目录重组（#70301，Open）、重构系列第 4 个 PR |
| Autotune / 编译 | 守护进程预调优 #60085、D2D 种子 #63088、共享 store #65168、compiled cache #63753 / #68460 | 统一 autotune cache（与 FlashInfer `autotune_v2` #55671 合流） |
| Robustness | #62583 显存/死锁、#62734 退出检测、#63506 backend key、多模态 key #66396、key 审计（RFC 已勾选） | #59648 checkpoint 字节采样指纹、#59813 EP 回退（Open）、output-equivalence CI、Supervised restart、daemon-loss 接入 health check |
| 启动时间 | — | 懒加载重 import、worker 用 fork、zygote 进程；缓存命中时跳过 `profile_run`；持久化 JIT cache；按角色 warmup；KV connector 注册并行化；CUDA graph capture 优化 |
| 可观测性 & 文档 | — | 分阶段启动 span、命中/回退指标、`benchmarks/` 启动基准、部署文档 |

> **贡献建议**：RFC 中未勾选项大多是边界清晰的独立工作，例如「缓存命中时持久化/跳过 `profile_run`」「Fast Start 指标」「启动基准脚本」「output-equivalence 测试」「把 watch 的退出事件接入 `/health`」。另外，`docs/features/preload.md` 中 `--weight-cache-vmm-max-allocation-bytes` 与 `rdma` mover 的描述和代码不一致，也是容易上手的文档修正。

---

# 附录

## A. 关键代码位置索引

| 组件 | 文件 | 关键符号 |
|------|------|---------|
| CLI 入口 | `vllm/entrypoints/cli/preload.py` | `PreloadSubcommand.cmd`、`_HealthState`、`_validate_seed_args` |
| 守护进程 | `vllm/model_executor/model_loader/weight_cache/daemon.py` | `WeightCacheDaemon`（`load_model` / `get_model` / `capture_state` / `release_distributed` / `serve_forever` / `_drain_shutdown_clients`）、`_run_daemon`、`daemon_serves_model`、`plan_local_ranks`、`get_draft_daemon_config` |
| 引擎 loader | `vllm/model_executor/model_loader/weight_cache/ipc_loader.py` | `IpcModelLoader`、`_request_state_once`、`_rebuild_storages`、`_watch_daemon` |
| 共用建模管线 | `vllm/model_executor/model_loader/utils.py` | `build_model_from_processed_weights`、`_register_processed_tensors`、`_materialize_remaining_meta_tensors`、`get_draft_load_config`、`process_weights_after_loading` |
| 协议/指纹/安全 | `vllm/model_executor/model_loader/weight_cache/protocol.py` | `WeightCacheKey`、`WeightCacheState`、`hash_checkpoint`、`hash_rope_parameters`、`get_socket_path`、`verify_*`、`check_weight_cache_loader_support`、`send_json/recv_json` |
| 后端契约 | `.../weight_cache/ipc_backends/base.py` | `IPCBackendBase`、`StorageRecord`、`StorageEntry`、`rebuild_entries`、`record_bytes` |
| `torch_ipc` | `.../weight_cache/ipc_backends/torch_ipc.py` | `TorchIPCBackend`、`TensorEntry`、`export_tensor` |
| `vmm_ipc` | `.../weight_cache/ipc_backends/vmm_ipc.py`、`vllm/utils/vmm_driver.py` | `VmmIPCBackend._plan_packs`、`VmmAllocation`、`VmmStorage`、`get_vmm_driver` |
| pinned CPU | `.../weight_cache/ipc_backends/memfd_storage.py` | `MemfdStorageEntry`、`materialize_pinned_cpu_storages`、`collect_shared_host_entries` |
| 帧与 FD | `.../weight_cache/ipc_backends/serial_utils.py` | `send_msg/recv_msg`、`SharedFileDescriptor`、`send_descriptors/receive_descriptors` |
| 工具 | `.../weight_cache/utils.py` | `build_weight_cache_key`、`collect_tensors`、`exported_weight_bytes`、`ExternalWeightCharges`、`is_draft_model_cacheable`、`build_warmup_runner` |
| D2D 通道 | `.../weight_cache/transport.py` | `Seedable`、`SeedConfig`、`SeedTransport` |
| Warmup 缓存 | `.../weight_cache/warmup_cache/` | `WarmupCache`、`FlashInferWarmupCache`、`CompileArtifactWarmupCache`、`_bundle/_install` |
| Artifact store | `.../weight_cache/artifact_store.py` | `artifact_key`、`DiskArtifactStore`、`MooncakeArtifactStore`、`STORE_BACKENDS`、`atomic_write_bytes` |
| 权重镜像 | `.../weight_cache/weight_seed/` | `WeightShardSeed`、`load_peer_model`、`WeightMover`、`PeerIpcMover`、`MooncakeMover`、`build_manifest`、`rebuild_tensors`、`validate_weights_payload`、`mirror_device_indices` |
| Loader 注册 | `vllm/model_executor/model_loader/__init__.py` | `"ipc_cache": IpcModelLoader` |
| Loader 基类钩子 | `vllm/model_executor/model_loader/base_loader.py` | `get_external_weight_memory` |
| 预处理上下文 | `vllm/model_executor/utils.py` | `weights_already_processed`、`is_weights_pre_processed` |
| 量化契约 | `vllm/model_executor/layers/quantization/base_config.py` | `supports_pre_processed_weights` |
| 显存记账 | `vllm/v1/worker/gpu_worker.py`、`vllm/v1/worker/utils.py` | `_external_weight_charges`、`_resolve_requested_memory`、`request_memory` |
| Autotune 缓存 | `vllm/model_executor/warmup/kernel_warmup.py`、`flashinfer_autotune_cache.py` | `flashinfer_autotune`、`_load_shared_autotune_cache` |
| 用户文档 | `docs/features/preload.md` | — |
| 测试 | `tests/model_executor/model_loader/test_weight_cache.py` | 冷/热启动、后端、D2D 同机/跨机、compile cache、rank 规划、key 字段、显存与回退、退出检测、组监督、PLE 等 |

## B. 主要 PR 时间线

| PR | 标题 |
|----|------|
| #54921 | Fast Start（初版：守护进程 + `ipc_cache`） |
| #55465 / #55468 / #55477 / #55490 | FP4 / 多节点 / PP / EP |
| #56010 / #56472 / #56669 / #56680 | 非 CUDA/ROCm 拒绝 / 每客户端单独导出 / GPU UUID socket / `vllm preload` CLI |
| #57298 / #57312 / #57316 / #57320 / #57386 | 显存记账 / MTP draft 组 / MXFP8 / MLA 吸收跳过 / DP |
| #58370 / #58552 | 等待守护进程就绪 / `/health` |
| #60085 / #63088 | 守护进程预调 FlashInfer autotune / D2D warmup cache 种子 |
| #60179 / #60994 / #61758 / #63506 | Key：DP / RoPE / KV 量化 / kernel backend |
| #62583 / #63451 / #62734 | 守护进程显存与 warmup 死锁修复 / 释放 cuBLAS workspace / 退出检测 |
| #63692 | 任一 rank 退出则停止 preload 组 |
| #63488 | IPC 回退后恢复引擎显存预算 |
| #63672 / #63754 / #64119 / #63673 / #63976 | online FP8 + CUTLASS NVFP4 / ModelOpt FP8 / ModelOpt block FP8 / compressed-tensors FP8 / compressed-tensors block FP8 |
| #65168 | 可插拔共享 store（Mooncake） |
| #63753 / #68460 | compiled cache D2D 种子 / bundle 发布失败时源继续服务 |
| #64641 | D2D 权重镜像（`--weight-cache-seed`，`peer_ipc` / Mooncake RDMA，manifest 数据面） |
| #66396 | 多模态跳过组件进入 cache key |
| #68328 / #68176 / #70161 | compressed-tensors WNA16 / ModelOpt INT8 / compressed W8A8 INT8 |
| #68388 | 删除 `copy` 模式 |
| #68210 | `vmm_ipc` 后端 |
| #69627 / #70786 | Qwen4Exp PLE 私有 pinned / DP 共享 |
| #70532 / #70533 / #70534 | 重构：rank 放置与就绪 / compile bundle 与原子写 / 删除 `peer_cache` load format |
| #56047 / #60086 / #59648 / #59813 / #70301（Open） | D2D 初版 / D2D stacked / 指纹采样字节 / EP 回退修复 / `vllm/preload` 目录重组 |

## C. 术语表

| 术语 | 解释 |
|------|------|
| Fast Start | RFC #56049 提出的启动加速特性总称 |
| Preload | 用户可见的功能名与 CLI 子命令（`vllm preload`） |
| Weight Cache Daemon | 每 GPU 一个、常驻持有后处理权重的进程 |
| `ipc_cache` | 引擎使用守护进程权重的 load format |
| Manifest | 把每个张量描述为某个 storage 上的视图（offset / shape / stride / dtype）的 JSON 结构 |
| StorageRecord / StorageEntry | 守护进程/消费侧持有的 storage 记录 / 可跨进程重建的 storage 描述 |
| `torch_ipc` / `vmm_ipc` | PyTorch CUDA IPC 句柄 / CUDA·HIP VMM 分配 + POSIX FD 两种本地共享后端 |
| SCM_RIGHTS | Unix domain socket 传递文件描述符的辅助消息机制 |
| memfd | Linux 匿名内存文件，用于共享 pinned CPU 权重 |
| Pre-processed weights | 已经过 `process_weights_after_loading` 的 runtime 布局权重 |
| WeightCacheKey | 守护进程与引擎（或镜像）比对的缓存指纹 |
| Target / Draft 组 | 主模型守护进程组 / 推测解码 draft 模型守护进程组 |
| D2D / Seed | 守护进程之间的状态同步：权重、autotune 表、compiled bundle 描述符 |
| Mirror | 从源副本拷贝权重的守护进程 |
| Mover | D2D 权重的数据面实现：`peer_ipc`（同机）/ `mooncake`（跨机 RDMA） |
| Lease | 源守护进程为每次未确认拷贝持有的租约 |
| Artifact store | warmup 缓存的存储层：本地磁盘 + 可插拔共享 store |
| Fallback | 缓存不可用时回退到默认磁盘加载 |
| PLE / Engram | Qwen4Exp 的 Per-Layer Embedding 表，可 offload 到 pinned host 内存 |
| EPLB | Expert Parallel Load Balancer，当前与 Fast Start 不兼容 |
| Autotune table | FlashInfer 对每个算子选择最佳实现的调优结果（per-rank JSON） |
