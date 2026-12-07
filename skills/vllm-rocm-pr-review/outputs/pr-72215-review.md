---
pr: 72215
repo: vllm-project/vllm
head_sha: f71f6333d9781abb603e00a10e928c9cc05febe6
verdict: needs-work
reviewed_at: 2026-12-07T02:56:14Z
skill: vllm-rocm-pr-review
---

# PR #72215: [Bugfix][KV Connector][Mooncake] Raise the ZMQ socket limit so many concurrent KV pulls don't fail with EMFILE

> **Author**: @whx-sjtu | **State**: OPEN | **Date**: 2026-12-06
> **Branch**: `whx-sjtu:mooncake-zmq-socket-limit` → `main` | **Labels**: bug, kv-connector, mooncake
> **Changes**: +90 -1 lines across 2 files | **ROCm 相关性**: 部分相关（平台无关的 Mooncake KV connector 公共代码；问题在 ROCm 上的 DeepSeek-V4.1-Flash 2P1D 部署中发现，作者在 ROCm 构建上做了进程内验证，AMD CI 的 KV connector 单测队列会运行新测试）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

Decode（D）侧的 `MooncakeConnectorWorker` 在每次 KV pull 时都会在同一个 `zmq.asyncio.Context` 里打开 3 个 ZMQ socket（1 个 DEALER + `get_monitor_socket` 产生的 1 对 PAIR 监控 socket），并一直持有到 prefill（P）侧 prefill 完成、KV 传完为止。libzmq 每个 context 默认最多 1023 个 socket（`ZMQ_MAX_SOCKETS`），因此单个 D worker 最多只能同时挂 341 个 pull，超出后 `make_zmq_socket` / `get_monitor_socket` 抛出 `ZMQError(EMFILE)`，请求失败，P 侧的 block 一直被占用到超时。本 PR 新增 `_make_async_zmq_ctx()`，在创建 context 后、创建任何 socket 之前把 `ZMQ_MAX_SOCKETS` 提高到 `min(ZMQ_SOCKET_LIMIT, RLIMIT_NOFILE soft // 2)`（且永不低于 libzmq 默认值），并补充了一个 600 并发 pull 的 CPU 回归测试。

## 2. 背景与动机 (Background & Motivation)

- **触发场景**：作者在 DeepSeek-V4.1-Flash 2P1D 部署（每个 P 为 DP=4/EP，D 为 DP=8/EP）上跑 agentic 多轮 benchmark（并发 2048）。约 3,000 个在途请求的突发中，30 秒内有 1,359 个 pull 失败；各 D rank 的失败数不均（最忙的 rank 476 个、最闲的 0 个），符合"每个 worker 一个上限"的特征；一小时后 P 侧恰好报告这 1,359 个请求 expired。以上数字来自 PR 描述，报告中未附原始日志，属作者自述。
- **回归来源**（已核实）：`17fcc9da8d`（#65575，"Fail pulls from a lost prefill worker"）给每个 pull 增加了 `_lost_peer_monitor`，使每个 pull 的 socket 数从 1 个变成 3 个，单 worker 的并发 pull 上限从约 1023 降到 341。本 PR 是对这一副作用的补救。
- **失败的连锁后果**：EMFILE 进入 `receive_kv_from_single_worker` 的通用 `except Exception` 分支 → `_handle_failed_recv(... "transfer failed: Too many open files")`；默认 `kv_load_failure_policy` 下请求以内部错误失败。由于 pull 从未到达 P，P 不知道它已失败，只能等 `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`（或 KV lease）过期才释放 block——表现为 D 侧 `num_failed_recvs` 与 P 侧 `num_kv_expired_reqs` 数量一致。
- **为什么不选其他方案**（PR 描述 Alternatives）：
  - 每个 P worker 复用一个 DEALER：P 的 ROUTER 回复（`ERROR` / `LAYOUT_MISS` / `FINISH`）不带 pull id，共享 socket 需要改协议，破坏 P/D 混合版本兼容，并要把每个 pull 的丢失检测合并为共享监控。
  - 用信号量限制并发 pull：等待中的 pull 占满名额，而 P 的 KV cache 被"已 prefill 但排在信号量后面未被拉取"的请求占满，P 无法调度名额持有者等待的 prefill → 死锁直到 abort 超时。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py` (+23 -1) | 新增模块级 `import resource`；新增 `_make_async_zmq_ctx()` 辅助函数；`MooncakeConnectorWorker.__init__` 中 `self.async_zmq_ctx = zmq.asyncio.Context()` 改为调用该函数 |
| `tests/v1/kv_connector/unit/test_mooncake_connector.py` (+67) | 新增 `test_many_concurrent_pulls_do_not_exhaust_zmq_sockets`：真实 consumer worker 向一个"只收不回"的 ROUTER 发起 600 个并发 pull，断言全部到达 P、均未结束、无 load error |

### 3.2 架构 / 流程图

单个 pull 在 D worker 上持有的 ZMQ 资源（修改前后结构不变，仅 context 上限变化）：

```mermaid
flowchart TD
    A[receive_kv_from_single_worker 启动一次 pull] --> B["make_zmq_socket(async_zmq_ctx, DEALER)<br/>socket #1 + TCP 连接"]
    B --> C["_lost_peer_monitor: sock.get_monitor_socket()<br/>libzmq 内部 PAIR (socket #2) + 用户侧 PAIR (socket #3)"]
    C --> D[send 拉取元数据 → 等待 P 回复]
    D -->|P 忙，prefill 排队| D
    D -->|FINISH / ERROR / 连接丢失| E[退出 with 块，关闭 3 个 socket]
    B -.->|context 内 socket 数 ≥ MAX_SOCKETS| F["ZMQError EMFILE"]
    C -.->|同上| F
    F --> G["_handle_failed_recv: transfer failed: Too many open files"]
    G --> H[D 请求失败；P 未收到 pull，block 占用至 abort 超时]
```

`_make_async_zmq_ctx()` 的上限计算：

```mermaid
flowchart TD
    S[zmq.asyncio.Context 创建] --> L["max_sockets = ctx.get(SOCKET_LIMIT)<br/>（Linux epoll 下为 65535）"]
    L --> Q{RLIMIT_NOFILE soft == RLIM_INFINITY?}
    Q -->|否| M["max_sockets = min(max_sockets, soft // 2)"]
    Q -->|是| K
    M --> K{"max_sockets > ctx.get(MAX_SOCKETS)<br/>（默认 1023）?"}
    K -->|是| SET["ctx.set(MAX_SOCKETS, max_sockets)"]
    K -->|否| KEEP[保持 libzmq 默认值]
    SET --> R[返回 ctx]
    KEEP --> R
```

### 3.3 关键实现细节

- **设置时机正确**：libzmq 在 context 创建第一个 socket 时（`ctx_t::start()`）才按 `_max_sockets` 分配 slot 数组；本 PR 在构造函数里、任何 socket 创建之前调用 `ctx.set`，因此新上限会生效。
- **上限取值**：`soft // 2` 的依据是"每个 pull 约 4 个 fd 对应 3 个 socket"（每个 socket 的 mailbox eventfd + DEALER 的 TCP fd），即 `soft // 2` 个 socket 约占 `2/3 · soft` 个 fd，为进程内其他 fd 留出余量。
- **永不降低**：soft 很小（< 2046）时保持 1023 不变，此时 fd 上限本身会先于 socket 上限触发。
- **作用范围**：P 和 D 共用同一构造函数，因此 P 侧（ROUTER 监听 socket、心跳 DEALER）也使用新 context；P 侧只有 1 个 ROUTER，入站连接不占 socket 配额，影响可忽略。slot 数组为 65535 个指针（约 512 KB），内存开销可忽略。
- **不改的部分**：wire 协议、每个 pull 的丢失检测、心跳 socket 全部不变。
- **测试**：临时把进程 soft `RLIMIT_NOFILE` 提到 `8 × 600 = 4800`（hard 不足则 skip），在 60 秒超时内等待 ROUTER 收到全部 600 个请求，然后取消所有 pull 并 `worker.shutdown()`；`finally` 中恢复 rlimit。PR 描述称在 main 上第 342 个起的 pull 会立即失败。

## 4. 涉及的技术原理 (Technical Principles)

- **Mooncake PD 分离 pull 模式**：D 侧 scheduler 为每个需要远端 KV 的请求生成 `PullReqMeta`，worker 通过 ZMQ 侧信道向 P 的 ROUTER 发送拉取请求，P 在 prefill 完成后用 Mooncake Transfer Engine（RDMA/TCP）写入 D 的 KV block 并回复状态。pull 从发出到 P prefill 完成的整个等待期间都持有 socket，所以 P 越忙，D 上在途 pull 越多。
- **libzmq 的 socket 上限与 fd 上限是两回事**：`ZMQ_MAX_SOCKETS`（默认 1023）是每个 context 的 slot 数上限，与进程 `RLIMIT_NOFILE` 无关；超出时 libzmq 也返回 `EMFILE`，错误文案同样是 "Too many open files"，容易被误认为是 ulimit 问题。`ZMQ_SOCKET_LIMIT` 是只读选项，表示该 libzmq 构建可设置的最大值（epoll 后端下为 65535）。
- **socket monitor 的开销**：`zmq_socket_monitor` 会在同一 context 内创建一个内部 PAIR socket 并通过 inproc 连接到用户侧 PAIR，因此一次 `get_monitor_socket` 等于额外 2 个 socket（各有 1 个 eventfd，不占 TCP fd）。
- **vLLM 的 nofile 处理**：`vllm/utils/system_utils.py::set_ulimit(target_soft_limit=65535)` 仅在当前 soft 小于 65535 时把 soft 提到 65535（而不是 hard），调用点只有 API server 的 `setup_server()`；子进程（engine core / worker）通过继承获得该值，`--headless` 启动路径不调用它。这一点与 PR 描述的前提不一致，见 §7。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有人工 review 或讨论。唯一的 review 来自 `claude[bot]`，内容是"fork PR 自动 review 被禁用"，没有实质意见。
- CI 只跑了 pre-commit / DCO / mergify 等轻量检查（全部通过）；没有 `ready` label，Buildkite（包括 CUDA 和 AMD 队列）尚未运行，新测试还没有在任何 CI 上执行过。
- PR 描述末尾带 "Generated with Claude Code" 署名。不过描述对机制（为什么是 341、EMFILE 从哪里来、为什么不选另外两种方案）解释得很充分，不属于"只讲动作"的情况。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| PR 描述中的容量估算与 fd 前提不准确 | Medium | 见 §7 ⚠️【注释/文档】；实际上限通常是 32767 而不是 65535，headless 启动时取决于容器默认值 |
| 修复在低 soft limit 环境下静默不生效 | Low | 设计如此（fd 先耗尽），但没有日志，运维无法区分 socket 上限和 fd 上限，见 §7 📝【可维护性】 |
| 压力转移到 P 侧的 fd 预算 | Low | 每个 pull 对应 P 侧 1 个入站 TCP 连接，D 侧上限放开后 P 侧连接数上限随之提高，见 §7 📝【设计】 |
| 测试修改进程级 `RLIMIT_NOFILE`，失败路径清理不完整 | Low | 见 §7 📝【测试】 |
| 正确性 / 数值 | Low | 只改 context 选项，不涉及 KV 数据路径、kernel 或 dispatch |
| 兼容性 | Low | 新增模块级 `import resource`（仅 Unix）；vLLM 本身不支持 Windows，Mooncake connector 也是按需加载 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 注释/文档 | — | 1 | — |
| 可维护性 | — | — | 1 |
| 测试 | — | — | 2 |
| 设计 | — | — | 1 |

本 PR 不涉及 aiter / mori / ROCm 专属 kernel 或 dispatch，属于 ROCm 用户会走到的共享 Python 路径。ROCm 专项检查结论如下：无 arch/dtype 硬编码，无 stream 同步问题，无 cudagraph 影响，无新的 aiter/mori 符号。新用到的 `zmq.SOCKET_LIMIT`、`zmq.MAX_SOCKETS`、`Context.get/set` 均为 pyzmq/libzmq 4.x 的既有 API。

---

**⚠️【注释/文档】PR 描述关于 fd 上限的前提不准确，有效上限被高估约 2 倍，headless 启动不受 vLLM 提升** `[已验证]`

- **问题**: PR 描述写道 "vLLM raises the soft `RLIMIT_NOFILE` to the hard limit at import"，并据此推算"典型容器（hard 524288）中上限为 65535 个 socket，约 21K 并发 pull"。实际代码中 `vllm/utils/system_utils.py::set_ulimit(target_soft_limit=65535)` 只在 soft < 65535 时把 soft 提到 **65535**（不是 hard）；调用点只有 `vllm/entrypoints/launchers/launcher.py::setup_server()`（API server 启动），不是 import 时；`vllm/entrypoints/cli/serve.py::run_headless()` 路径完全不调用。因此：(a) 容器默认 soft < 65535 时，`_make_async_zmq_ctx` 算出 `min(65535, 65535 // 2) = 32767` 个 socket，约 10.9K 并发 pull；(b) `--headless` 启动的 D 节点（多节点 DP 常见用法）继承容器/系统默认 soft，若为 1024，修复完全不生效（保持 1023）。docstring 中 "Raise the cap to what the process's file descriptor limit can back" 本身没错，但 PR 描述里的数字和前提是错的。
- **影响**: 修复本身是正确的，作者场景（约 3,000 在途请求、单 rank 最多约 476 个失败 pull）下 32767 的上限仍然足够。但这段描述会进入 squash commit message，误导后来排查同类 EMFILE 的人：他们会以为 vLLM 已经把 nofile 提到 hard、socket 上限总是 65535，而 headless 节点或 soft 较低的环境中实际并非如此。
- **行动**: 作者应当修正 PR 描述：说明 soft 只会被提到 65535、只在 API server 启动路径上提升，给出 32767 / 约 10.9K pull 的典型值，并写明 headless 或低 soft limit 部署需要自行 `ulimit -n`。可以考虑在 `docs/features/mooncake_connector_usage.md` 中加一句排障提示。

**📝【可维护性】未记录生效的 `MAX_SOCKETS` 值，上限未提升时没有任何提示** `[已验证]`

- **问题**: `_make_async_zmq_ctx()`（`mooncake_connector.py:3686-3693`）在 `max_sockets <= 1023` 时静默保持默认值，在提升时也不打日志。
- **影响**: 再次出现 "transfer failed: Too many open files" 时，运维无法从日志判断是 ZMQ socket 上限（修复未生效）还是进程 fd 上限，而两者的错误文案完全相同。
- **行动**: 建议作者加一条 `logger.debug`/`info_once`，输出生效的上限及对应的约 `cap // 3` 个并发 pull；未能提升时（soft 太低）给出 `warning_once`，提示提高 `ulimit -n`。

**📝【测试】`_make_async_zmq_ctx` 的边界分支没有单测** `[已验证]`

- **问题**: 新测试只覆盖了"soft 足够大 → 上限被提升"这一条路径。"soft < 2046 → 保持 1023 不降低"和 `soft == RLIM_INFINITY → 取 SOCKET_LIMIT` 两个分支都没有被直接测试。
- **影响**: 以后若有人改动比较方向或去掉 `RLIM_INFINITY` 判断（例如 `min(SOCKET_LIMIT, RLIM_INFINITY // 2)` 在不同平台上的表现），回归不会被发现。
- **行动**: 建议作者补一个轻量参数化测试：mock `resource.getrlimit` 返回 `(1024, …)`、`(65535, …)`、`(RLIM_INFINITY, …)`，断言 `ctx.get(zmq.MAX_SOCKETS)` 分别为 1023、32767、`SOCKET_LIMIT`。这种测试不需要打开大量 socket。

**📝【测试】新测试修改进程级 `RLIMIT_NOFILE`，失败路径上没有 shutdown worker、也没有等待被取消的 pull** `[推测]`

- **问题**: 测试 `test_many_concurrent_pulls_do_not_exhaust_zmq_sockets`（`test_mooncake_connector.py:2561-2618`）只在成功路径上 `await asyncio.gather(*pulls)` 并调用 `worker.shutdown()`。在 `finally` 中只 `pull.cancel()` 而不 await，就恢复了 rlimit。
- **影响**: 如果断言失败或 60 秒超时（也就是这个测试想抓的回归发生时），worker 的 context 还有未关闭的 socket。之后 GC 触发 `__del__ → shutdown() → ctx.term()` 时，可能因为 socket 未关闭而阻塞，导致一次失败升级为整个 shard 挂起，同时还有数百个 fd 泄漏到同 shard 的后续测试中。这一点依赖 pytest-asyncio 在关闭事件循环时如何处理残留 task，未实测。
- **行动**: 建议作者在 `finally` 中先 `await asyncio.gather(*pulls, return_exceptions=True)`，再调用 `worker.shutdown()`（例如用一个 `worker = None` 的哨兵变量），确保失败路径也能干净退出。

**📝【设计】D 侧上限放开后，压力转移到 P 侧的入站连接 fd 预算** `[推测]`

- **问题**: 每个 pull 是一条独立的 DEALER → P ROUTER TCP 连接。过去单个 D worker 最多 341 条，现在最多约 10.9K 条。P 侧 ROUTER 不受 socket 配额限制，但每条入站连接占用 P 进程的 1 个 fd。
- **影响**: 多个 D worker 集中拉取同一个 P worker 时（例如 xPyD 中 P 数量少、D 的 DP 很大），P 侧的 fd 上限（通常为 65535）成为新的瓶颈。libzmq 在 accept 遇到 EMFILE 时会让连接停留在 backlog 中，D 侧表现为 pull 挂起直到 RCVTIMEO 或心跳超时，而不是立即失败。作者场景的规模（约 3,000 在途请求）远低于这个阈值，目前不是阻塞问题。
- **行动**: 建议 review 时追问作者是否评估过 P 侧最坏情况的连接数，并在 PR 描述的 Alternatives 中注明"复用 DEALER"这一后续方案也能解决 P 侧连接数问题。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

修复本身最小且正确：在任何 socket 创建前设置 `ZMQ_MAX_SOCKETS`，取值受 fd 上限约束且永不降低默认值，根因（#65575 引入的每 pull 3 个 socket）分析准确，回归测试能复现问题，对 ROCm 和其他平台都没有数值或 dispatch 风险。需要修改的是 PR 描述中 fd 前提和容量数字的错误（soft 只会被提到 65535、只在 API server 路径上提升、headless 不提升），修正后即可合入。生效上限的日志和边界单测为可选改进。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:3686-3693` — ⚠️ comment

```text
The fix looks right, but the description's premise about the fd limit doesn't match the code. `set_ulimit()` in vllm/utils/system_utils.py only raises the soft RLIMIT_NOFILE to 65535 (not to the hard limit), and only when called from the API-server `setup_server()`; it is not called at import or on the `--headless` path. So in a typical container this function yields min(65535, 65535 // 2) = 32767 sockets (~10.9K concurrent pulls, still plenty for your workload), and a headless D node with a 1024 soft limit keeps the 1023 default. Could you correct the numbers in the PR description (it becomes the commit message) and mention that headless/low-ulimit deployments need `ulimit -n`?
```

**C2** `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:3691-3692` — 📝 nit

```text
Consider logging the effective cap once, e.g. `logger.info_once("Mooncake ZMQ context allows %d sockets (~%d concurrent pulls)", ...)`, and a `warning_once` when the soft nofile limit is too low to raise it. The ZMQ socket-limit EMFILE and the process fd-limit EMFILE produce the same "Too many open files" message, so without this an operator cannot tell which limit they hit.
```

**C3** `tests/v1/kv_connector/unit/test_mooncake_connector.py:2561-2567` — 📝 nit

```text
This test covers the raised-cap path well. Could you add a small parametrized test for `_make_async_zmq_ctx` itself that mocks `resource.getrlimit` to return a soft limit of 1024, 65535 and RLIM_INFINITY, and asserts MAX_SOCKETS is 1023, 32767 and SOCKET_LIMIT respectively? That pins the "never lower the default" and infinity branches cheaply, without opening hundreds of sockets.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Raising ZMQ_MAX_SOCKETS before the context creates any socket, bounded by the soft nofile limit and never below the libzmq default, is a minimal and correct fix for the three sockets each in-flight pull now holds, and the 600-pull test reproduces the failure. One thing to fix before merge: the description says vLLM raises the soft nofile limit to the hard limit at import, but set_ulimit only raises it to 65535 on the API-server path. The typical cap is therefore 32767 sockets, and headless launches get no raise. Logging the effective cap would also help.
```
