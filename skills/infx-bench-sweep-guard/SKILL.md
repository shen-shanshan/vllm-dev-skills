---
name: infx-bench-sweep-guard
description: >
  Guard rails and fixed procedure for running a sweep of local InferenceX / AgentX benchmark
  groups whose numbers go into
  a vLLM PR. Enforces: (1) config alignment against a user-given InferenceX PR recipe via
  infx-bench-config-alignment, with the diff table confirmed by the user before anything runs;
  (2) an amd-smi GPU idle check before every group (busy GPUs stop the sweep at once) and a
  timeout on every wait; (3) commit + push of each group's results to
  vllm-work-files/tasks/TASK/ right after it finishes, so a container restart loses nothing;
  (4) one automatic retry when a worker/engine dies or the run is unclean, then skip and record;
  (5) a final comparison table and an update of the Performance section of the PR description.
  Use whenever launching more than one InferenceX / AgentX benchmark run in a row, e.g. "跑一组 AgentX sweep 对比 A/B/C",
  "按 InferenceX #5323 的 recipe 跑 c256/c384/c512 三个点", "run the AgentX sweep for this PR".
---

# InferenceX sweep 保护流程

在本地连续跑多组 InferenceX / AgentX 测试（多个配置、多个 arm 或多个并发点，每组都要占用很长
时间的 GPU）时，必须按本流程执行。各项保护都由 `scripts/sweep_guard.py` 强制执行，不要再手写
一个驱动脚本绕过它。

> **为什么要这样做**：以前出过这些事故。运行环境坏了导致 driver 静默跳过，等待循环没有超时，
> 空等了 4.5 h（2026-11-26）。另一个容器占用了 GPU，导致 worker 一再静默退出（2026-12-07）。
> 容器重建后 `/tmp` 下的数据全部丢失。还有一次没对齐 synthetic AL 和 harness 版本，p90 和 CI
> 差了 14%。

## Step 1：配置对齐（开跑前，必须做）

1. 向用户确认以下信息，没有的就问：要对照的 **InferenceX PR**、master-config key、各组用的
   override，各组之间唯一不同的变量，基线组，结果要写进哪个 **vLLM PR**，以及任务目录
   `vllm-work-files/tasks/<task>/<sweep>/`。
2. 调用 `infx-bench-config-alignment` skill，对照该 PR 的 recipe 逐项列出差异表。报告保存到
   `<results_dir>/align/`。如果各组的 override 不同（例如并发点不同），每个 override 都要出一份
   报告。
3. 用中文把差异表给用户看，**等用户确认后才进入 Step 2**。用户要求修改的项，改完后重新对齐。

## Step 2：准备组命令和 plan.json

**组命令**：每组一条 shell 命令，一般复用已有的运行脚本（例如任务目录里的 `run_5195.sh`，
或 `infx-bench-script-generator` 生成的脚本）。`sweep_guard.py` 在调用命令时会导出 `OUT`
（本次尝试的运行目录）、`TAG`（`<group>_try<n>`）、`DURATION`、`SWEEP_GROUP` 和 `SWEEP_TRY`。
命令必须满足以下要求：

- 结果写到 `$OUT` 下：引擎日志写成 `$OUT/engine.log`，AgentX 结果 JSON（含 `request_metrics`）
  放在 `$OUT/agentic/*.json`。路径不一样时，在 plan 里改 `engine_log` / `result_glob`。
- 内部的每个等待循环都要有上限（server health 最多 30 min，router 最多 5 min，client 用
  `timeout DURATION+7200`）。开跑前用 `grep -nE 'until|while' <脚本>` 检查一遍，发现没有上限的
  循环先改掉。driver 另外还有一层每组的墙钟超时（`group_timeout_s`，默认 DURATION+3 h），超时后
  会杀掉整个进程组。
- 用 `trap cleanup EXIT` 停掉自己拉起的 server、router 和 vllm-rs。plan 中的 `cleanup_cmd` 在
  每次尝试之后还会再兜底执行一次。
- 日志和运行目录放在持久存储上（`/home/shashen/vllm/...`），不要放在 `/tmp`。

**plan.json** 放在任务目录的 `scripts/` 下，示例如下：

```json
{
  "task": "dsv41_flash_dep8_dyn_eplb",
  "sweep": "agentx_c512_3600",
  "results_dir": "/home/shashen/vllm/vllm-work-files/tasks/dsv41_flash_dep8_dyn_eplb/agentx_c512_3600",
  "run_root": "/home/shashen/vllm/sweep_runs/agentx_c512_3600",
  "alignment_report": "/home/shashen/vllm/vllm-work-files/tasks/dsv41_flash_dep8_dyn_eplb/agentx_c512_3600/align/alignment_override_dep8_c512.md",
  "duration_s": 3600,
  "cleanup_cmd": "pkill -f '^vllm::router'; bash /path/to/stop_server.sh; pkill -9 -f vllm-rs; true",
  "preflight_cmds": [
    "/home/shashen/vllm/agentx_runtime_1014/venv/bin/python -c 'import importlib.metadata as m; assert m.version(\"agentx-harness\") == \"1.0.14\"'",
    "/home/shashen/vllm/vllm_router_venv/bin/vllm-router --help >/dev/null",
    "/home/shashen/vllm/vllm/.venv/bin/python -c 'import vllm'"
  ],
  "env": {"AGENTX_RUNTIME": "/home/shashen/vllm/agentx_runtime_1014", "FAST": "0"},
  "baseline": "A",
  "groups": [
    {"name": "A", "label": "static S49", "cmd": "bash /path/to/run_5195.sh", "env": {"EPLB_CONFIG": "{...}"}},
    {"name": "B", "label": "lpt_2d sync", "cmd": "bash /path/to/run_5195.sh", "env": {"EPLB_CONFIG": "{...}"}}
  ]
}
```

可选字段及默认值：`group_timeout_s`（DURATION+10800）、`min_duration_s`（DURATION−100）、
`max_errors`（100）、`gpus`（null，表示全部）、`max_used_vram_mb`（2048）、
`release_wait_s`（300）、`death_patterns`（died unexpectedly / Engine core initialization failed /
EngineDeadError / `Worker proc .* died`）、`extra_copy_globs`、`extra_gzip_globs`、`amd_smi`。
时长按 agentic-bench 的规定设置：最终结果用 3600 s；参数筛选可以用 agentx-fast，即 1200 s
（`FAST=1`，`duration_s` 设为 1200），但不能用 600 s。

## Step 3：开跑前检查，然后启动

```bash
S=<skill-dir>/scripts
python3 $S/sweep_guard.py check --plan <plan.json>        # 输出 OK 才能继续
nohup python3 $S/sweep_guard.py run --plan <plan.json> > <run_root>/nohup.out 2>&1 &
```

`check` 和 `run` 开始时都会做以下检查，任何一项不过都不会开跑：amd-smi 可用；对齐报告存在；
`preflight_cmds` 中每条命令都返回 0（每条最多 300 s）；组名不重复；结果仓库
`git push --dry-run` 能通过。

driver 对每一组按以下步骤执行（一次尝试的流程）：

1. **GPU 空闲检查**：用 `amd-smi process --json` 和 `amd-smi metric -m --json` 检查，要求没有
   进程，且已用显存不超过 `max_used_vram_mb`。第一组开跑前必须已经空闲；之后每组开跑前，最多等
   `release_wait_s`，让上一组释放显存。仍然不空闲就**立即停止整个 sweep**：写入
   `gpu_busy_<时间>.txt` 快照，提交并推送，然后以退出码 3 退出。这时把占用 GPU 的进程告诉用户
   （UNKNOWN PID 来自其他容器），不要自己反复重试。
2. 在独立的进程组中运行组命令，超过 `group_timeout_s` 就先 SIGTERM 再 SIGKILL。
3. **判定**：出现以下任一情况，这次运行就算不干净：没有结果 JSON、时长少于 `min_duration_s`、
   errors 超过 `max_errors`、`engine.log` 匹配到 death pattern、组超时。第一次不干净就自动重试
   一次；第二次仍不干净，就把这组记为 `skipped`，继续跑下一组。
4. 执行 `cleanup_cmd`，然后把小文件（`metrics.json`、结果 JSON、`run.log`、`group.out`，以及
   gzip 压缩后的 `engine.log` 和 `client.log`）复制到 `<results_dir>/<group>/try<n>/`，同时更新
   `status.tsv`、`driver.log` 和 `plan.json`。**每次尝试结束后都立即 commit 并 push**。commit 只
   提交 `results_dir`；push 前先 `pull --rebase --autostash`，最多尝试 3 次。

启动后需要做的事：

- 第一组跑完后马上检查 `status.tsv` 和第一组的 `metrics.json`，确认是真实结果，而不只是 server
  起来了。
- 等待时用后台任务通知，或者设置较长的唤醒间隔，不要频繁轮询。用户问起进度时，读
  `status.tsv` 和 `driver.log` 回答。
- 容器重启或 driver 中断后，用 `run --resume` 续跑：已经 `ok` 的组会跳过，其他组（包括之前
  skipped 或 stopped 的）会重跑。

## Step 4：汇总并更新 PR

1. 生成对比表：`python3 $S/sweep_summary.py <results_dir> --out <results_dir>/summary.md`
   （中文版加 `--lang zh`）。每组取最后一次干净的尝试，相对 baseline 计算吞吐和 p90 的 Δ%；被跳过
   的组列在表格后面，并附上原因。headline 指标是 engine 总吞吐（tok/s/GPU）和 p90
   interactivity。
2. 在 `<results_dir>/README.md` 中写中文结果文档：机器和软件版本、vLLM commit、recipe（引用对齐
   报告）、对比表、跳过的组及原因、结论。提交并推送。
3. **更新 PR 描述的 Performance 一节**（用户已同意直接更新，不需要先确认）：
   - 用英文写成 section 文件（不含标题行）。第一段一句话说明配置，包括 InferenceX PR 的 recipe、
     硬件、代码 commit、时长、harness 版本和完整 warm-up，以及各组之间唯一不同的变量。后面接
     对比表。
   - 只写实测数据，不写模拟值或估计值。不要硬换行，每段或每个列表项占一行。被跳过的组写明
     “not reported (worker died twice)” 之类的原因，不要编数字。
   - 执行
     `python3 $S/update_pr_perf.py --pr <N> --section-file perf.md --backup-dir <results_dir>/pr`。
     它会替换第一个标题含 `Performance` 的小节（连同其子标题），找不到就在 `### Details` 之前
     新建 `### Performance`。如果 PR 用的是别的标题（例如 `### Result`），加上 `--heading Result`。
     原描述和新描述都会备份到 `--backup-dir`。
   - 如果任务目录或 `vllm-dev-skills/docs/tasks/` 中保存了这个 PR 描述的本地副本，同步改掉。
4. 用中文向用户汇报：对比表、跳过或停止的组及原因、PR 描述的 diff（脚本会打印出来）、结果提交的
   commit。

## 资源

- `scripts/sweep_guard.py`：sweep 驱动，负责开跑前检查、GPU 空闲检查、超时、重试和跳过、每组
  推送。`check` 模式只做检查。
- `scripts/sweep_summary.py`：把 `status.tsv` 和各组的 `metrics.json` 汇总成 Markdown 对比表。
- `scripts/update_pr_perf.py`：替换 PR 描述中的 Performance 小节，带备份和 diff，支持
  `--dry-run`。
- 相关 skill：`infx-bench-config-alignment`（Step 1）、`infx-bench-script-generator`（生成组
  命令）、`infx-curve-data-collector`（多个并发点画成曲线时使用）。
