---
name: infx-curve-data-collector
description: >
  After the user has finished one or a series of AgentX (InferenceX agentic) benchmark runs at
  one or more concurrency points, collect all results of that run series into one CSV curve
  file with four columns — Line ID, Line Name (both given by the user), Y = Total Tokens per
  $1 TCO (tok/$) and X = P90 Interactivity (tok/s/user) — computed exactly like the InferenceX
  dashboard (Y = per-GPU total throughput x 3600 / $ per chip-hour, default "Owning at Large
  Hyperscaler Volume" tier, MI355X $1.5; X = 1 / P90 full-response ITL). Saved to this skill's
  outputs/ directory. Invoked manually by the user, e.g. "把这次 AgentX 测试的结果汇总成曲线
  csv", "/infx-curve-data-collector", "collect the AgentX curve data for these runs".
---

# InferenceX AgentX 曲线数据汇总

用户跑完一个或一组并发点的 AgentX 测试后，手动调用本 skill。它把这次测试的所有并发点结果
汇总成一个 CSV 文件，每个并发点一行，用于画 InferenceX dashboard 风格的
“tok/$ vs P90 interactivity” 曲线。

| 列 | 含义 | 来源 |
|---|---|---|
| `Line ID` | 曲线 ID | 用户提供 |
| `Line Name` | 曲线名称 | 用户提供 |
| `Y` | Total Tokens per $1 TCO (tok/$) | 由结果 JSON 计算，见下文 |
| `X` | P90 Interactivity (tok/s/user) | 由结果 JSON 计算，见下文 |

## 指标口径（与 InferenceX dashboard 一致）

本地 AgentX 结果 JSON 中**没有** tok/$ 这一项，dashboard 是现算的。口径来自
`SemiAnalysisAI/InferenceX-app`：

- **Y = `tput_per_gpu × 3600 / $每芯片小时`**
  - `tput_per_gpu` = `request_metrics.throughput.per_gpu.total_tput_tps`（输入 + 输出的总吞吐，
    已按 `num_gpus` 平均），对应 `packages/db/src/etl/agentic-v3-flatten.ts`。
  - 每芯片小时成本默认用 dashboard 的默认档位 “Owning at Large Hyperscaler Volume”（`costh`，
    MI355X 为 $1.5）；`--tier rental` 改用 “Rent - 3 Year Commit”（`costr`，MI355X 为 $2.9）。
    完整单价表在脚本的 `COST_PER_CHIP_HOUR` 中（取自 `packages/constants/src/gpu-keys.ts`）。
- **X = `1 / P90(full-response ITL，单位秒)`**
  - 优先取 `request_metrics.latency.full_response_itl.p90`，没有任何 `full_response_itl` 字段时才
    回退到 `itl.p90`。
  - **不要直接用 `intvty.p90`**：旧版 harness 输出的是 `P90(1/ITL)`，百分位方向是反的
    （例如 p90 比 p50 还小）。dashboard 入库时同样丢弃这个值，改用 `1/p90_itl`
    （见 InferenceX-app `packages/skills/skills/inferencex-api/references/agentic-interactivity.md`）。

## 工作流程

### Step 1：确定 Line ID 和 Line Name

如果用户调用时没给出，用 AskUserQuestion 问用户（可以根据本次测试的内容给出建议值，例如
`L1` / `vLLM DEP8 + static EPLB`）。不要自己编造后直接使用。

### Step 2：找到本次测试的结果 JSON

每个并发点对应一个聚合结果 JSON，文件名一般形如
`<model_prefix>_<framework>_<...>_c<conc>_<...>.json`，内容含 `scenario_type`、`conc`、
`num_gpus`、`request_metrics` 等字段（`infx-bench-script-generator` 生成的脚本写在
`<results-dir>/<RESULT_FILENAME>.json`；也常见于 `<run-dir>/agentic/` 下）。

- 从当前会话上下文中找出本次测试用到的结果目录或文件（运行脚本里的 results 路径、刚跑完的
  run 目录等）。不确定时列出候选路径让用户确认。
- 只纳入“本次测试”的结果：同一目录里如果混有旧的运行、失败重跑或其他配置（如 A/B 两个
  arm），只传本次这条曲线对应的文件或子目录。
- 结果目录中的 `aiperf_artifacts/` 是原始导出，不是聚合结果，脚本会自动跳过。

### Step 3：运行汇总脚本

```bash
python3 <skill-dir>/scripts/collect_curve.py <结果 JSON 或目录> [...] \
  --line-id <ID> --line-name "<名称>" \
  [--hw mi355x] [--tier owning|rental] [--cost-per-gpu-hour <$>] \
  [--out <csv 路径>] [--append]
```

- 目录会被递归搜索，只读取含 `request_metrics.throughput.per_gpu.total_tput_tps` 的 JSON；脚本
  只读 JSON，不执行结果目录中的任何东西。
- `--hw`：本地运行的 JSON 中 `hw` 字段通常为空，此时必须传（例如 `--hw mi355x`）。CI 的
  artifact 一般带 `hw`。
- 默认输出到 `<skill-dir>/outputs/<line-id>_<line-name>_<YYYYmmdd_HHMMSS>.csv`。用户想把多条曲线
  放进同一个 CSV 时，用 `--out <已有 csv> --append` 追加行（不重复写表头）。
- 行按并发数升序排列。CSV 中 Y、X 都保留 3 位小数（与 dashboard 的取整一致）；Y 是原始的
  tok/$ 数值（不是以百万为单位）。

### Step 4：核对并汇报

脚本会打印一张核对表（并发数、GPU 数、单价、tput/GPU、Y、X、ITL 来源字段、成功请求数、
错误数、时长、文件路径）以及告警。逐条检查：

- **同一并发数出现多个结果**：说明混入了别的运行，去掉多余的文件后重跑脚本，或让用户选择。
- **时长不足 3600 s**：例如 agentx-fast 的 1200 s 筛选运行。告诉用户这一点不是正式的 3600 s
  结果，由用户决定是否保留。
- **SKIPPED**：吞吐或 ITL 缺失 / 非正数的结果不写入 CSV（与 dashboard 一致，不插 0 值点），
  需要告知用户。
- 分离式（disagg）配置：脚本按 JSON 的 `num_gpus`（全部芯片）计算成本；dashboard 对部分
  disagg 配置按 decode / prefill 芯片计成本，与 dashboard 对比时需注意。

最后向用户汇报：CSV 路径、写入的行数，以及每个并发点的 Y（以 M tok/$ 表示）和 X，并说明
所用的硬件和 TCO 档位。
