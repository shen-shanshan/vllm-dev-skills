---
name: infx-bench-config-alignment
description: >
  Before any local InferenceX benchmark run (especially AgentX / agentic runs) that will be
  compared with an InferenceX CI result, diff the local setup against that CI config item by
  item so that only the change under test differs: synthetic acceptance length from the golden
  curve (e.g. 3.51 for DSv4.1-Flash DSpark 5 tokens, thinking_on), agentx-harness version vs
  infx/bench/agentic/requirements.txt, merged recipe base+override engine args/env (null
  removals, scheduler flags), router args and listen-backlog shim, full warm-up and 3600 s,
  vLLM code vs the CI image, non-alignable container packages, and the competitor's CI
  artifact numbers. Produces a comparison table of every remaining difference and waits for
  the user's confirmation before the run starts. Use automatically whenever planning or
  launching an InferenceX / AgentX run, e.g. "跑一下 #5323 的 AgentX c512 对比",
  "本地复现 InferenceX CI 的 DEP8 结果", "run the AgentX benchmark for this branch".
---

# InferenceX 配置对齐检查

本地跑 InferenceX benchmark（尤其是 AgentX）时，结果要能和某个 InferenceX CI 结果直接比较。
因此开跑前要逐项核对本地配置和要对比的 CI 配置，保证**只有本次要测的改动不同**。其余差异
整理成对照表交给用户，用户确认后才能开跑。

> **为什么要做**：有一次本地 prefill-hold 基线没有设 synthetic 接受长度 3.51，用的还是
> agentx-harness 1.0.12，p90 interactivity 跑出 112，而 CI 是 130.6。把配置对齐之后，本地结果
> 和 CI 的差距在 3% 以内（2026-12-03，见 `vllm-work-files/tasks/dsv41_flash_dspark_decode/results/agentx_c512_3600/README.md`）。

## 何时使用

每次准备跑 InferenceX 测试之前都要自动执行，不需要用户提醒，包括写运行计划、生成运行脚本
（例如用 `infx-bench-script-generator`）、以及启动长时间的 AgentX 运行。如果本次运行不和任何
CI 结果比较（例如纯功能冒烟测试），只核对第 2 项（harness 版本）和第 6 项（环境差异），并在
计划中说明不做对齐的原因。

## 工作流程

### Step 1：确定对比基准

先弄清楚要和哪一个 CI 结果比，向用户确认，或者从会话上下文中推出：

- **InferenceX PR 或 ref**：例如 #5323。以 PR head 的 SHA 为准，不要用本地 checkout 里的
  main。main 上的 recipe 和 PR 中的通常不同，例如 main 没有 DEP8 override。
- **master-config key**：例如 `dsv41flash-fp4-mi355x-vllm-agentic-dspark-dep8`，在
  `inferencex-e2e/configs/amd-master.yaml` 中。
- **override**：例如 `override_dep8_c512`。
- **CI run**：例如 run 46758195381。之后用它的 artifact 数字做比较（见第 7 项）。
- **本次要测的改动**：例如“L1 = L0 + A/B/C/D”。这一项决定了哪些差异是预期之内的。

### Step 2：运行对齐脚本

脚本只用 `git show` 读取对比 ref 上的数据文件，不执行该 ref 中的任何代码。它在本地复现
CI connector 的处理：合并 recipe 的 base 和 override，删掉值为 null 的项，再从 golden 曲线中
查出接受长度并注入 speculative-config。然后和本地实际要跑的配置逐项比较。

```bash
python3 <skill-dir>/scripts/infx_align.py \
  --pr 5323 \
  --config-key dsv41flash-fp4-mi355x-vllm-agentic-dspark-dep8 --override override_dep8_c512 \
  --server-pid auto --router-pid auto \
  --agentx-runtime ~/vllm/agentx_runtime_1014 --router-venv ~/vllm/vllm_router_venv \
  --engine-python ~/vllm/vllm/.venv/bin/python --vllm-repo ~/vllm/vllm \
  --out <task-dir>/alignment_<override>.md
```

- **本地配置的来源**：首选正在运行的进程（`--server-pid` / `--router-pid`，读取
  `/proc/<pid>/cmdline` 和 `environ`），这样核对的就是真正生效的参数。推荐的时机是 server
  和 router 已经起来、client 还没开跑的时候。如果服务还没起，就把运行脚本展开后的完整命令
  写进一个文件，传给 `--server-cmd`；env 用 `KEY=VALUE` 的形式写进另一个文件，传给
  `--server-env`。router 对应 `--router-cmd` 和 `--router-env`。不要试图静态解析多层嵌套的
  运行脚本。
- **一个 PR 下有多个 key 或 recipe 时**，用 `--recipe` 和 `--override` 指定具体的组合。
- 脚本会打印 Markdown 报告，内容包括：基准信息、synthetic 接受长度、harness 版本、引擎参数
  和 env 对照表、router 对照表、vLLM 代码，以及环境中无法对齐的部分。每一行的状态是
  `ok`、`DIFF`、`CI only`、`local only` 或 `expected`（端口、host、模型路径这类本来就会不同的项）。

### Step 3：补齐脚本覆盖不到的项

按 [references/checklist.md](references/checklist.md) 逐项检查。脚本覆盖不到的有：

- client 侧：完整 warmup（`AIPERF_EXPERIMENTAL_FAST=0`，不要用 agentx-fast）、`DURATION=3600`、
  并发数等于 `CONC`、数据集。
- vLLM 代码：脚本根据镜像 tag 和 master config 中的注释列出候选 commit，并检查它们和本地
  HEAD 的关系。要逐个判断本地多出来的 commit 是不是本次要测的改动，DEBUG、日志、实验类的
  commit 必须去掉。镜像里的 commit 如果是 cherry-pick 或移植过来的，在本地不会表现为祖先
  commit，需要按改动内容核对。
- 对比对象的数据：用 CI run 的 artifact，不用 PR 描述里的本地参考值。

### Step 4：输出对照表并等待确认

用中文回复，给出下面这张表（不要只贴脚本的原始输出）：

| 项 | CI（`<PR>@<sha>`，`<override>`） | 本地 | 结论 |
|---|---|---|---|
| synthetic 接受长度 | synthetic，3.51 | synthetic，3.51 | 一致 |
| agentx-harness | 1.0.14 | 1.0.14（`agentx_runtime_1014`） | 一致 |
| … | … | … | 本次要测的改动 / 已对齐 / **无法对齐（原因）** / **需要修改** |

表格后面附上三项内容：

1. 本次要测的改动有哪些。
2. 需要修改的项，以及具体改法。改完后重新运行脚本，直到只剩改动本身和无法对齐的项。
3. 本地无法对齐的项（容器里的 torch、AITER、编译扩展和 CI 镜像不同等），以及它们对结论的
   可能影响。

**用户确认之前不要启动 benchmark。** 对照表要保存到任务目录中（`--out`），以后写结果文档
或 PR 描述时引用。

## 资源

- [references/checklist.md](references/checklist.md)：7 项核对的细节、出处和常见的坑
- `scripts/infx_align.py`：从 InferenceX ref 推导 CI 的实际配置，并和本地进程或命令逐项比对
- 相关 skill：`infx-bench-script-generator` 负责生成本地运行脚本。生成脚本后、开跑前，用本
  skill 做一次核对。
