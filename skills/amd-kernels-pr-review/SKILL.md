---
name: amd-kernels-pr-review
description: >
  Review pull requests of the Inferact/amd-kernels repository (FlyDSL kernels for vLLM day-0 model support on
  AMD MI355X / MI350X), especially PRs that add a kernel, and write one combined Chinese report in the format of
  vllm-rocm-pr-review: a detailed PR summary with Mermaid diagrams, a repo-rule check table, severity-sorted
  findings, a verdict, copy-paste English inline comments with file:line, and a short English overall comment.
  It checks the repo's own rules read live from the PR's base (README kernel rules, AGENTS.md, the add-kernel
  layout, the op-entry contract) with a layout-check script, and judges kernel quality with the
  vllm-flydsl-kernel-writer playbook. Reports go to this skill's outputs/ and show up in the Pingboard
  dashboard. Use when the user gives an amd-kernels PR number or link and asks to review it, e.g. "review
  amd-kernels PR 109", "帮我 review 一下 amd-kernels 的 PR #109", "看看 Inferact/amd-kernels#110 这个新 kernel 有什么问题".
---

# amd-kernels PR Review

Review an `Inferact/amd-kernels` PR and write **one Chinese report** to
`~/.claude/skills/amd-kernels-pr-review/outputs/pr-<NUMBER>-review.md`: Part A (§1–6) summarizes the PR, Part B
(§7–8) holds the repo-rule table, the findings and the verdict, §9 2–5 copy-paste English inline comments and §10 a
≤100-word English overall comment. The report format follows `vllm-rocm-pr-review` so the dashboard renders both.

| Resource | Use |
|---|---|
| [references/review-rules.md](references/review-rules.md) | where the repo rules live, PR types, the rule checklist, how to apply the FlyDSL playbook, severity gates — read it fully every review |
| `scripts/fetch_pr_data.py` | PR metadata (incl. head / base SHA), diff, files, comments, reviews, CI |
| `scripts/check_pr_layout.py` | mechanical repo-rule checks over the PR's git diff (layout, tests, warm-up, routing, README length, index line, SPDX, Triton / HIP, atomic adds, history, AITER comparison) |
| `~/.claude/skills/vllm-flydsl-kernel-writer/references/` | the kernel playbook: perf, robustness, measurement and GEMM lessons |

## Workflow

### 1. Fetch the PR

```bash
python3 ~/.claude/skills/amd-kernels-pr-review/scripts/fetch_pr_data.py <N> --include-ci \
    --output /tmp/amd_kernels_pr_<N>.json
```

Keys: `pr` (incl. `headRefOid`, `baseRefOid`), `diff` (truncated at 80k chars), `files` (per-file `patch`),
`issue_comments`, `review_comments`, `reviews`, `checks` (empty = no checks reported or pending).

### 2. Get the code and the live rules

Use an existing clone of amd-kernels with `Inferact/amd-kernels` as `upstream`. `~` may not be the user's home in a
container, so find it first: `ls -d ~/vllm/amd-kernels /home/*/vllm/amd-kernels 2>/dev/null`; clone into
`/tmp/amd-kernels` only if none exists. Call its path `$AK`. Fetching does not touch its working tree (never check
out or modify it):

```bash
git -C $AK fetch -q upstream main pull/<N>/head:pr-<N>
gh pr view <N> -R Inferact/amd-kernels --json mergeable,mergeStateStatus
```

Read the rule files at the PR's base (`git show <baseRefOid>:README.md`, `AGENTS.md`,
`.agents/skills/add-kernel/SKILL.md`, `docs/op_entries.md`) — section 1 of the rules reference. Read whole files of
the PR head with `git show pr-<N>:<path>`, not only the diff hunks: the kernel, `host.py`, `reference.py`, the tests,
the family `host.py` and the README.

### 3. Run the layout check

```bash
python3 ~/.claude/skills/amd-kernels-pr-review/scripts/check_pr_layout.py --repo $AK --head pr-<N>
```

Each ERROR / WARN is a lead, not a finding: confirm it in the code (e.g. an atomic add may only count tickets; a
package with only `host.py` holds tuned rows and needs no reference of its own). A clean run proves little: the
script cannot see untested modes, missing hang guards or weak tests — that is steps 4–6.

### 4. Understand the PR (answer before judging)

1. What does the kernel compute, for which shapes, dtypes and row counts, and which vLLM call site / model serves
   it (from the PR body)?
2. Which PR type(s) (rules reference section 2; often more than one) — this decides the mandatory checks. Which
   existing package is its twin (the one it was copied from)? Diff against it.
3. What is the numerics contract: bitwise vs which path, or which tolerance?
4. Why is it faster — fewer launches, fewer bytes, a shorter critical path, better overlap? Is the mechanism stated
   or only the result?
5. What does it change for existing callers: new modes, changed signatures, `Routes` / `Rows` spans?

### 5. Check the repo rules

Walk section 3 of the rules reference for the PR type. Fill the §7 rule table: one row per applicable rule with
✅ / ⚠️ / ❌ / N/A and a short note.

### 6. Judge kernel quality with the FlyDSL playbook

Read the playbook files and walk section 4 of the rules reference (regime, critical path, integer math, memory safety,
invalid inputs, pipelines, epilogue, atomics / multi-GPU, CUDA graph state, tests, measurement). Name concrete code
(function, line) for every point. Run tests or dump ISA only when the user asks for a verified review and the GPU is
idle.

### 7. Gates and blind spots

Apply section 5 of the rules reference: 🔴 only with a concrete trigger, number provenance, CI classification,
AI-code diagnostics, and the blind-spot question.

### 8. Write the report

Use the format below; Chinese (Simplified) unless the user asks for English. Target ≤ ~700 lines: Part A ~200–350,
Part B ~150–300, 3–10 findings. Then tell the user the path, the verdict and the top findings in one or two lines.

## Report format

The file starts with this front matter (plain `key: value` lines; the dashboard reads them):

| Key | Value |
|-----|-------|
| `pr` | PR number |
| `repo` | `Inferact/amd-kernels` |
| `head_sha` | full 40-char `headRefOid` that was reviewed |
| `verdict` | `block` / `needs-work` / `lgtm` — must match §8 |
| `reviewed_at` | `date -u +%Y-%m-%dT%H:%M:%SZ` |
| `skill` | `amd-kernels-pr-review` |

```markdown
---
pr: <N>
repo: Inferact/amd-kernels
head_sha: <40-char SHA>
verdict: block | needs-work | lgtm
reviewed_at: YYYY-MM-DDTHH:MM:SSZ
skill: amd-kernels-pr-review
---

# PR #<N>: <Title>

> **Author**: @author | **State**: OPEN/MERGED/CLOSED | **Date**: YYYY-MM-DD
> **Branch**: `head` → `base` | **Changes**: +X -Y lines across N files
> **PR 类型**: 新增 shape 包 / 新增 op / kernel 性能优化 / Rows 与路由 / 多卡 / 单卡协作 launch / 基础设施（可多选）
> **CI**: 通过 / 失败 / 无检查或进行中（状态未知） | **可合并**: `mergeable` / `mergeStateStatus`
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 review 意见。

## 1. 总结 (Summary)
2–4 sentences: what the kernel computes, for which model / shapes / rows, and the core approach.

## 2. 背景与动机 (Background & Motivation)
The vLLM path it replaces or extends, the served config, why a dedicated kernel.

## 3. 代码修改分析 (Code Change Analysis)
### 3.1 修改的文件
Table grouped by package (kernel / host / reference / family / tests / benchmarks / docs), one line each.
### 3.2 架构 / 流程图
At least one Mermaid diagram: entry → Routes → shape package → kernel phases, or the kernel's data flow / pipeline
(global → LDS → registers → MFMA → epilogue), or the rank protocol. Chinese labels; quote labels with brackets.
### 3.3 关键实现细节
Tile / grid / waves, pipeline depth, fused steps, numerics (rounding points, scale layout), tiers and modes.

## 4. 涉及的技术原理 (Technical Principles)
2–5 short paragraphs: the background a reader needs (MXFP4/8 scales, scaled MFMA, LDS DMA, expert routing, XCDs, …).

## 5. 评论区讨论亮点 (Discussion Highlights)
Substantive reviewer comments only; "暂无实质讨论" if none.

## 6. 风险与潜在问题 (Risk Analysis)
| 风险 | 严重程度 | 说明 |
Terse rows across 正确性 / 性能 / 确定性 / 兼容性 / 测试覆盖 / 可维护性; reference §7 findings by title.

---

## 7. Review 意见 (Findings)

### 7.1 仓库规则检查
| 规则 | 结果 | 说明 |
|------|------|------|
| Kernel rule 2: FlyDSL only | ✅ | … |
One row per applicable rule (Kernel rules 1–7, op-entry contract, AGENTS.md writing / attribution / README, layout
and index, tests and benchmark, PR body). ❌ and ⚠️ rows link to a finding below.

### 7.2 问题列表
Summary table (rows = 类型, columns = 🔴 / ⚠️ / 📝 counts), then findings sorted 🔴 必须修复 → ⚠️ 建议修复 →
📝 建议/备注:

**🔴【类型】标题** `[已验证]/[推测]`
- **问题**: what exactly, with `file:line`
- **影响**: what breaks or what is lost, with the triggering input
- **行动**: "作者应当…" / "建议作者…" / "建议 review 时追问…"

类型: 【正确性】【确定性】【性能】【仓库规则】【测试】【设计】【注释/文档】【可维护性】.

## 8. 结论 (Verdict)
✅ LGTM / ⚠️ NEEDS WORK / 🔴 BLOCK + 1–2 sentence rationale.

## 9. 英文 Review 评论 (Copy-Paste English Comments)
**C<N>** `path/to/file.py:<start>-<end>` — 🔴 blocking / ⚠️ comment / 📝 nit
```text
<3–8 sentences: conclusion, why it matters, the ask>
```

## 10. 英文总结评论 (Overall Review Summary)
```text
<≤100 words>
```
```

Rules for the sections:

- Verdict: 🔴 BLOCK needs at least one 🔴 finding with a concrete trigger; ⚠️ NEEDS WORK when any ⚠️ finding exists;
  ✅ LGTM otherwise.
- §9: 2–5 comments from the top `[已验证]` findings (never from `[推测]`), in severity order; a 📝 finding may
  fill a slot only after all 🔴 / ⚠️ ones and is labelled `📝 nit`. For a partly verified finding, state the verified
  part as fact and ask about the rest. Line numbers are new-file lines from the
  hunk headers `@@ -a,b +c,d @@` of `files[].patch`; inline comments can only attach to lines in the diff — anchor
  on the nearest changed line and say so. Name the repo rule by its public name ("Kernel rule 7", "AGENTS.md") when
  it applies; never internal playbook IDs. Polite, direct, no emojis inside the text.
- §10: one `text` block, English, ≤ 100 words (count): what the PR does and what holds up, the 1–3 main asks
  matching §9, the stance matching `verdict`. No line numbers, no rule codes, no `[推测]` content.

## After the report

- The report shows up in the Pingboard dashboard (PR detail → AI Review) once pushed to
  `shen-shanshan/vllm-dev-skills`; offer to commit and push it:

  ```bash
  cd <vllm-dev-skills checkout> && git add skills/amd-kernels-pr-review/outputs/pr-<N>-review.md \
    && git commit -m "Add amd-kernels review for PR #<N>" && git push
  ```

- If the review found a general kernel lesson (a bug class, a measurement trap, a reviewer rule) that the FlyDSL
  playbook lacks, end with one line offering to distill it into `vllm-flydsl-kernel-writer` (its Mode 2). If a repo
  rule here drifted from the live rule files, offer to update `references/review-rules.md`.
