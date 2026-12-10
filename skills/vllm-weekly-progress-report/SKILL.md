---
name: vllm-weekly-progress-report
description: >
  Write the user's weekly vLLM progress report for the work-group meeting: query with gh every PR
  the user created (in any repository, e.g. vllm-project/vllm and Inferact/amd-kernels) from last
  week's Tuesday up to now, keep draft / open / merged PRs (closed-unmerged ones are dropped), plus
  every PR still open now even if it was created earlier, and put them one per row into an English Markdown table with the columns Owner (always "Shen,
  Shanshan") / PR Link / Progress this week / Current issue / blocker / Performance evidence /
  Next plan, each cell 1-2 plain-text sentences; uncertain cells are asked one by one (the user may
  say to leave a cell blank); ends with a short English summary of the week. Saved to this skill's
  outputs/ directory, one sub-directory per run. Invoked manually, e.g. "/vllm-weekly-progress-report", "帮我写本周的工作周报",
  "生成这周组会汇报的 PR 进展表", "write my weekly progress report".
---

# vLLM 每周工作进展汇报

为工作组周会生成一份英文 Markdown 周报：一张 PR 进展表 + 一段本周总结。与用户的交流用中文，
文档内容全部用英文。

## Step 1：收集 PR

```bash
python3 <skill-dir>/scripts/collect_prs.py [--since YYYY-MM-DD]
```

- 时间窗口：从**上周二**（按周一为一周起点，上一个自然周的周二，例如今天是周二则为 7 天前）
  到此刻；用户指定了别的起点时用 `--since`。
- 用 `gh search prs --author @me --created ">=<since>"` 搜索**所有仓库**，保留 Draft / Open /
  Merged，丢弃 closed 未合并的 PR（脚本会列出被丢弃的 PR，在回复中顺带告知用户）。
- 另外用 `gh search prs --author @me --state open` 补上**到此刻仍 open（含 draft）但创建于窗口之前**
  的 PR，JSON 中标记为 `"carried_over": true`，终端概览中带 `(carried over)`。
- 每个 PR 的详情（body、review、CI 汇总、最近评论、commits、改动规模）写入
  本次运行的目录 `outputs/<since>_<today>/prs.json`，终端只打印概览（最后一行给出路径）。
- 排序：`vllm-project/vllm` 在前，其余仓库在后；同一仓库内按创建时间升序。

## Step 2：起草每一格

逐个 PR 阅读 JSON 中的详情，再结合以下上下文起草 4 个内容列：

- 当前会话的上下文；
- 用户的 auto-memory（`~/.claude/projects/*/memory/` 中提到该 PR 号的文件，常含进展、阻塞与
  后续计划）；
- 任务文档：`~/vllm/vllm-dev-skills/docs/tasks/`、`~/vllm/vllm-work-files/tasks/` 中与该 PR 相关的文档
  （用 PR 号或分支名 `head` grep）。

| 列 | 写什么 | 依据 |
|---|---|---|
| Owner | 固定为 `Shen, Shanshan` | — |
| PR Link | PR 的完整 URL（纯文本） | JSON `url` |
| Progress this week | 本周做了什么 + 当前状态，例如 "Created and merged on Dec 2 after review."；carried-over PR 只写窗口内的进展（rebase、处理 review、补测试等），窗口内没有动静就写 "No update this week; still open." | 状态、创建/合并时间、commits、review |
| Current issue / blocker | 尚未解决的问题、等待的 review / 依赖 PR / CI 失败；没有就写 `None` | review 状态、评论、CI 汇总、memory |
| Performance evidence | **只写实测数据**（PR 描述或用户提供的 benchmark 结果，带条件，如 "AgentX c512: +2.7% throughput"）；不写离线模拟或估算 | PR body 的 Validation / 结果表 |
| Next plan | 下一步，例如等待合并、处理 review、补充 benchmark、后续 PR | memory、任务文档、评论 |

写作要求：

- 每格 1-2 句简短英文纯文本：不用 Markdown 格式（加粗、链接、代码块、列表），不换行，不出现
  `|`（改用 `/`）。
- 能从材料中明确得出的格子直接填写；不能确定的格子标记为“待确认”，不要编造。典型的不确定项：
  性能数据在 PR 中没有或不完整、已合并 PR 是否还有后续计划、阻塞原因只在线下讨论过。

## Step 3：逐个向用户确认不确定项

分两轮询问：

1. **先问整列的统一写法**：一次 AskUserQuestion，把多个 PR 共有的同类格子合成一个问题（问题里
   列出涉及的 PR 号），常见的有：
   - 非性能类 PR（Docker / CI / 文档 / 重构 / agent skill）的 Performance evidence：`N/A` / 留空 /
     写功能性验证结果；
   - 已合入且无后续工作的 PR 的 Current issue / blocker 和 Next plan：`None` / 留空 / 逐个询问。
   得到答案后统一套用，这些格子不再逐个问。
2. **再逐个问具体 PR**：按表格顺序，对仍有待确认格子的 PR 调用 AskUserQuestion（每个格子一个
   问题，问题里带上 PR 号、标题和相关现状，例如“又和 main 冲突了，Performance 还是 TBD”；每次
   最多 4 个问题，可以把相邻几个 PR 的问题合进同一次调用）。

两轮的共同规则：

- 选项：1-2 个起草好的候选内容（推荐的放第一个）+ `Leave blank`；用户也可以选 Other 自己输入。
- 用户的回答可能牵动同一 PR 的其它格子（例如回答 Next plan 时说“测出来性能不如静态方案”，
  Blocker 和 Performance evidence 也要随之改写），据此一并调整。
- 用户说某一格留空时，该格写空字符串；用户说某一列整体留空时，后续 PR 不再询问这一列。
- 用户用中文回答时，由你译成简洁的英文再填入。

## Step 4：写文档

保存到与 `prs.json` 同一目录的 `<skill-dir>/outputs/<since>_<today>/weekly_progress.md`（每次运行一个目录；
同名文件已存在时先确认是否覆盖），
格式如下：

```markdown
# Weekly Progress Report: <Mon D, YYYY> - <Mon D, YYYY>

Owner: Shen, Shanshan. PRs created in this period: <N> (<a> merged, <b> open, <c> draft). Still open from earlier weeks: <M>.

| Owner | PR Link | Progress this week | Current issue / blocker | Performance evidence | Next plan |
|---|---|---|---|---|---|
| Shen, Shanshan | https://github.com/vllm-project/vllm/pull/12345 | ... | None | ... | ... |

## Summary

<3-6 sentences or a short bullet list: the main themes of the week (group related PRs, e.g. DSv4.1
perf, amd-kernels integration, CI), what landed, the key measured gains, what is blocked, and the
focus for next week.>
```

- Summary 也只引用表格中已有的实测数据，不引入新的数字。
- 表格行顺序与 `prs.json` 一致（carried-over PR 与本期新建的 PR 混排）；没有 carried-over PR 时
  Owner 行的 "Still open from earlier weeks" 写 0。
- 完成后在中文回复中给出文件路径、PR 数量统计（含 carried-over 数）、被丢弃的 closed PR 以及仍留空的格子。
