---
pr: 75429
repo: vllm-project/vllm
head_sha: eb411c2adf5a18ef2fb27704a1e2ffaa7e966e83
verdict: needs-work
reviewed_at: 2026-12-18T03:50:17Z
skill: vllm-rocm-pr-review
---

# PR #75429: [ROCm][Structured Output][BugFix] Stop runaway JSON whitespace with an opt-in xgrammar limit

> **Author**: @rasmith | **State**: OPEN | **Date**: 2026-12-17
> **Branch**: `mi355_dpx_rocm_10_2_fix_infinite_whitespace_loop` → `main` | **Labels**: 无
> **Changes**: +168 -7 lines across 6 files | **ROCm 相关性**: 部分相关（代码改动与平台无关，只有两个测试的服务端参数在 ROCm 上开启）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见（对照 vllm main `9c57e68c97`）。

---

## 1. 总结 (Summary)

ROCm 10.2 CI 的 "MI355 DPX" 机器上，两个 structured output 测试因为模型在 JSON 里无限输出空白、直到 `max_tokens` 而失败。作者定位到根因在 xgrammar 生成的 JSON 文法：token 之间允许任意数量的 `[ \n\r\t]*`，当模型想输出的 token（如缺少必填键时的 `}`）被 mask 掉时，空白是唯一"合法又不太差"的选择，重复几步后空白就成了模型自己的首选。PR 新增一个默认关闭的配置项 `StructuredOutputsConfig.max_whitespace_cnt`，xgrammar 后端把它传给 `compile_json_schema`（JSON / JSON object），并递归写到 structural tag 中每个 `style == "json"`、自身没有设置上限的 `json_schema` 节点上；两个失败测试只在 ROCm 上加 `--structured-outputs-config.max_whitespace_cnt 32`。代码实现正确，默认路径（不设上限）的行为与 main 等价；主要问题是新配置项没有像相邻选项那样校验后端，在 `auto` 回退到 guidance / outlines 时会被静默忽略。

## 2. 背景与动机 (Background & Motivation)

- **触发环境**：CI 的 "MI355 DPX" agent 实际是 MI350X 虚拟功能（PCI chip ID `0x75b0`，128 CU，4 XCC），不是分区后的 MI355X。hipBLASLt 的 MI355X 调优表只对 chip `0x75a3` 生效，128 CU 的表只覆盖 fp16，所以大多数 bf16 GEMM 走 Origami 性能模型选 kernel；vLLM 自己的 `wvSplitK` / `wvSplitKrc` 也按 CU 数切分。结果在最后一位上不同，足以改变 greedy 解码路径。ROCm 10.2 重新调优了 gfx950 bf16 表、改了 Origami 和 stream-K，所以同一机器上 10.2 与 10.1 选到不同 kernel。
- **作者的验证**：关掉 hipBLASLt（`TORCH_BLAS_PREFER_HIPBLASLT=0 ROCBLAS_USE_HIPBLASLT=0`）两个测试都通过；在 MI355X 上按日志回放 agent 的 kernel 选择可以逐位复现 GEMM 输出和 `with_parse` 失败；`reasoning_ended` 在 MI355X 的 10.1 / 10.2 上本来也会失败。
- **结论**：kernel 只决定哪些 prompt 撞上问题，根因是文法；Phi-3.5-mini 也会出现，#38696 报告了 NVIDIA 上的同类现象。
- **相关 PR**：#67031（`structural_tag_registry.py` 中 tool-call tag 的上限，env var 默认 16）、#54497（同样设计的早期提案）、#68990（叠在 #67031 上）、#66761（`</think>` 之后的换行）。main 的 `vllm/tool_parsers/structural_tag_registry.py:616` 已经对某些 tag 写死了 `max_whitespace_cnt=4`。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/config/structured_outputs.py` (+5 -1) | 新字段 `max_whitespace_cnt: int \| None = Field(default=None, ge=1)` |
| `vllm/v1/structured_output/backend_xgrammar.py` (+27 -4) | `__post_init__` 读取配置；JSON / JSON object 编译传入 `max_whitespace_cnt`；STRUCTURAL_TAG 分支把 legacy `structures` 先用 `xgr.StructuralTag.from_legacy_structural_tag(...).model_dump(mode="json")` 转成新格式，再在设置了上限时调用新函数 `_limit_json_whitespace`，最后统一 `compile_structural_tag(s_tag)`（传 dict） |
| `tests/utils.py` (+7) | `ROCM_JSON_WHITESPACE_ARGS`：ROCm 上为 `["--structured-outputs-config.max_whitespace_cnt", "32"]`，其他平台为空 |
| `tests/entrypoints/e2e/openai/responses/test_structured_output.py` (+7) | 模块级覆盖 `default_server_args` fixture，追加上面的参数 |
| `tests/entrypoints/e2e/scale_out/token_in_token_out/test_serving_tokens.py` (+4 -2) | `test_render_then_generate_forwards_reasoning_ended` 的 server 参数追加上面的参数 |
| `tests/v1/structured_output/test_backend_xgrammar.py` (+118) | `TestMaxWhitespaceCnt`：JSON / structural tag / legacy structural tag 三种形式下"恰好到上限接受、超过一个拒绝"，默认不限，以及 `_limit_json_whitespace` 只改 JSON 风格且未自设上限的节点 |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[请求: response_format / structural_tag] --> B{StructuredOutputOptions}
    B -- JSON / JSON_OBJECT --> C[compile_json_schema<br/>any_whitespace, separators,<br/>max_whitespace_cnt=配置值]
    B -- STRUCTURAL_TAG --> D[json.loads grammar_spec]
    D --> E{含 legacy structures?}
    E -- 是 --> F[StructuralTag.from_legacy_structural_tag<br/>.model_dump mode=json]
    E -- 否 --> G[原 dict]
    F --> H{max_whitespace_cnt 已设置?}
    G --> H
    H -- 是 --> I[_limit_json_whitespace<br/>递归: type==json_schema 且 style==json<br/>且自身未设上限 → 写入上限]
    H -- 否 --> J[compile_structural_tag s_tag]
    I --> J
    B -- GRAMMAR / REGEX / CHOICE --> K[不变]
```

```mermaid
flowchart LR
    subgraph 请求后端选择 sampling_params
      R[backend=auto] --> V{validate_xgrammar_grammar 通过?}
      V -- 是 --> X[xgrammar: 上限生效]
      V -- 否 --> G2[guidance / outlines: 上限被忽略且无提示]
      R2[backend=guidance/outlines] --> G3[上限被忽略且无提示]
    end
```

### 3.3 关键实现细节

- **默认路径等价**：`max_whitespace_cnt=None` 时 JSON 编译多传一个 `None` 关键字（xgrammar 0.2.9 的默认值就是 `None`）。STRUCTURAL_TAG 非 legacy 分支从传字符串改为传 `json.loads` 后的 dict，xgrammar 的 `_get_structural_tag_str_from_args` 对 dict 会再序列化，语义相同。legacy 分支原来调用 `compile_structural_tag(tags, triggers)`，xgrammar 内部正是 `StructuralTag.from_legacy_structural_tag(tags, triggers).model_dump_json()`；PR 改为先 `model_dump(mode="json")` 再交给 xgrammar `json.dumps`，只有空白排版不同，解析结果一致。
- **`_limit_json_whitespace`**：遇到 `type == "json_schema"` 的节点即停止递归，只在 `style` 为 `"json"`（`JSONSchemaFormat` 的默认值，legacy 转换后显式为 `"json"`）且 `max_whitespace_cnt is None` 时写入上限；XML 风格（`qwen_xml` 等）和已自设上限的节点（如 main 上 `structural_tag_registry.py:616` 的 4）保持原样。对 `qwen_xml_parameter` 这类把 JSON schema 放在 `json_schema` 字段、但 type 不是 `json_schema` 的格式，函数会递归进 schema 本体；schema 中不会出现 `"type": "json_schema"`，所以不会误改。
- **xgrammar API**：仓库 pin `xgrammar == 0.2.9`（`requirements/common.txt:31`），已核对其 `GrammarCompiler.compile_json_schema` 签名含 `max_whitespace_cnt`，`JSONSchemaFormat` 含 `style` / `max_whitespace_cnt` 字段。
- **配置哈希**：`StructuredOutputsConfig.compile_factors()` 返回 `{}`，新字段不影响编译缓存，这是正确的（只影响 CPU 侧文法）。

## 4. 涉及的技术原理 (Technical Principles)

**约束解码（grammar-constrained decoding）**：xgrammar 把 JSON schema 编译成上下文无关文法，每个解码步计算一个 token bitmask，把会让输出偏离文法的 token 的 logit 置为 -inf。它只保证"不偏离"，不保证"会结束"：当文法允许某个无限可重复的产生式（这里是 `[ \n\r\t]*`），而模型偏好的推进 token 被屏蔽时，模型可能在这个产生式里无限循环。

**为什么限制空白能解决**：把 `[ \n\r\t]*` 改成最多 N 个字符后，第 N 个空白之后只有推进 JSON 的 token 合法，模型被迫输出 `,` 或 `}`，答案在 N 个字符的冗余空白后正常结束。代价是 xgrammar 把有界重复展开成 N 级规则链，每级有自己的 token mask：作者在 Qwen3 tokenizer 上实测，上限 32 时每个编译后文法从 0.14 MB 增至 7.1 MB，每 token mask 从约 7 µs 增至约 22 µs，CPU-bound 离线跑慢 6.2%。

**GEMM 非确定性与 greedy 解码**：不同 GEMM kernel 的累加顺序不同，bf16 结果可能在最后一位不同；logit 排序接近时，greedy 解码就会走上不同路径。这解释了"同一测试在某些 agent 上失败"，但不是 bug 本身。

## 5. 评论区讨论亮点 (Discussion Highlights)

- @AndreasKaratzas（12-18）："I don't understand this. Is there any way to repro this failure on rocm 10.1? Also please attach here links to this failure." 截至 review 时作者尚未回复。PR 描述中其实有部分答案（`reasoning_ended` 在 MI355X 的 10.1 上也会失败），但没有给出 CI 失败链接。
- claude[bot] 因 fork PR 未运行；PR 尚无任何 CI check。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 配置在非 xgrammar 后端被静默忽略 | Medium | 见「`max_whitespace_cnt` 没有后端校验」 |
| 默认行为回归 | Low | 默认 `None`，JSON 与 structural tag 路径与 main 等价（§3.3） |
| 性能 / 内存（开启时） | Low | 每文法 7.1 MB、mask 约 3×；与 `VLLM_XGRAMMAR_CACHE_MB` 默认 512 的交互见 📝 |
| 测试只在 ROCm 上开启上限 | Low | 根因与平台无关，CUDA 上同样可能撞上；见 📝 |
| CI 未运行 | Medium | 无任何 check；需要 `/ci run` 与 AMD CI |
| 与 #67031 / #68990 冲突 | Low | 同一 STRUCTURAL_TAG 分支，后合入者 rebase |

---

## 7. Review 意见 (Findings)

对照 vllm main `9c57e68c97`。PR 的 merge-base `4151f474b7` 落后 main 284 个提交，但这些提交没有碰 PR 修改的 6 个文件，三方合并无冲突。本 PR 的代码不涉及 ROCm kernel、aiter 或 mori；ROCm 相关的只是测试参数。aiter / mori / kernel 数值类规则不适用，已按通用路径检查跨后端影响与配置项注册。

| 意见类型 | 数量 |
|---------|------|
| 【兼容性】 | 1 |
| 【测试】 | 1 |
| 【注释/文档】 | 1 |
| 【性能】 | 1 |

### ⚠️ 建议修复

**⚠️【兼容性】`max_whitespace_cnt` 没有后端校验，在 guidance / outlines 以及 `auto` 回退时被静默忽略** `[已验证]`
- **问题**：`vllm/config/structured_outputs.py:27-30` 新增字段，docstring 写明只对 xgrammar 生效，但 `_validate_structured_output_config` 没有为它加检查。相邻的 `disable_any_whitespace`（要求 xgrammar / guidance）和 `disable_additional_properties`（要求 guidance）都会在后端不匹配时直接 `raise ValueError`。只有 `backend_xgrammar.py` 读取这个字段，guidance / outlines 后端不读。另外，默认 `backend="auto"` 时，`vllm/sampling_params.py`（upstream/main 约 1400–1450 行）会在 `validate_xgrammar_grammar` 失败时把请求改派给 guidance 或 outlines，这些请求同样拿不到上限。
- **影响**：用户为防止空白失控设置了 `--structured-outputs-config.max_whitespace_cnt 32`，但如果显式选了 guidance / outlines，或某个 schema 用到 xgrammar 不支持的特性而被 `auto` 回退，失控仍会发生，且没有任何日志提示。
- **行动**：建议作者在 validator 中对 `backend in ("guidance", "outlines")` 且设置了上限的情况 `raise ValueError`（与相邻选项一致），并在 docstring 或 `auto` 回退处说明：回退到其他后端的请求不受此上限约束（必要时在回退分支 `logger.warning_once`）。

### 📝 建议 / 备注

**📝【测试】上限只在 ROCm 上为两个测试开启，根因与平台无关** `[已验证]`
- **问题**：`tests/utils.py:112-118` 的 `ROCM_JSON_WHITESPACE_ARGS` 只在 ROCm 上非空。作者自己证明了根因在文法（Phi-3.5-mini 复现、#38696 在 NVIDIA 上报告），kernel 只决定哪些 prompt 撞上。CUDA 上换一次 cuBLAS 版本，同样的测试也可能失控。
- **影响**：ROCm 与 CUDA 的测试配置分叉；ROCm CI 不再覆盖这两个测试的默认配置。
- **行动**：建议作者考虑在所有平台上为这两个测试开启上限（上限不改变正常结束的答案，作者已验证逐字节一致），或者在注释中说明为何只在 ROCm 上开启。

**📝【注释/文档】需要回应 reviewer 并补 CI 链接；标题中的 [BugFix] 与 opt-in 实现不完全一致** `[已验证]`
- **问题**：@AndreasKaratzas 要求附上失败链接并说明能否在 10.1 上复现，作者尚未回复；PR 描述中只有本地命令输出，没有 Buildkite 链接。默认配置下用户的行为没有变化，真正修复的是 CI 测试；标题写 `[BugFix]` 容易让人以为默认路径已修复。
- **行动**：建议作者回复评论，贴出两次 CI 失败的 Buildkite 链接，并指出描述中"`reasoning_ended` 在 MI355X 的 ROCm 10.1 上同样失败"这一复现方式；考虑把标题改为 feature + CI fix 的表述。

**📝【性能】开启后每个文法约 7.1 MB，会显著降低 xgrammar 编译缓存的命中容量** `[推测]`
- **问题**：`XgrammarBackend` 用 `cache_limit_bytes=VLLM_XGRAMMAR_CACHE_MB * 1024 * 1024` 创建 `GrammarCompiler`，默认 512 MB。按作者测得的 7.1 MB / 文法（上限 32，Qwen3 tokenizer），缓存只能容纳约 70 个文法，而不设上限时约 3600 个。
- **影响**：schema 种类多的服务开启上限后，重复编译可能明显增加，首 token 延迟上升。作者测得的 6.2% 是 512 个同 schema 请求，未覆盖这种情况。
- **行动**：建议作者在 docstring 中提示内存代价，并建议按需调大 `VLLM_XGRAMMAR_CACHE_MB`。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**：根因分析非常扎实，实现小而正确，默认路径与 main 等价，单测覆盖了三种文法形式与节点筛选规则。合入前建议为 `max_whitespace_cnt` 加上与相邻选项一致的后端校验（至少拒绝 guidance / outlines），说明 `auto` 回退时不生效；同时回应 reviewer 的复现问题、补上 CI 链接并跑一次 CI。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/config/structured_outputs.py:27-30` — ⚠️ comment

```text
This option is only read by the xgrammar backend, but unlike disable_any_whitespace and disable_additional_properties right next to it, _validate_structured_output_config does not check the backend. With --structured-outputs-config.backend guidance or outlines, the limit is accepted and silently ignored. With the default "auto", a request whose schema fails validate_xgrammar_grammar falls back to guidance or outlines in sampling_params.py and also runs without the limit, so the runaway can still happen with no hint. Could you raise a ValueError for guidance/outlines like the sibling options, and note in the docstring (or log once on the fallback) that requests routed away from xgrammar do not get the limit?
```

**C2** `tests/utils.py:112-118` — 📝 nit

```text
The description shows the root cause is in the grammar, not the platform (Phi-3.5-mini also runs away, and #38696 reports it on NVIDIA); the GEMM kernel only decides which prompts hit it. Since a limit of 32 leaves normally finished answers byte-identical, could we enable it for these two tests on every platform instead of ROCm only? Otherwise a cuBLAS update could make the same tests flaky on CUDA. If it must stay ROCm-only, a sentence in the comment on why would help.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the thorough root-cause analysis. The change is small and correct: with no limit, the JSON and structural-tag paths behave as on main, _limit_json_whitespace only touches JSON-style formats without their own limit, and the new tests cover JSON, structural and legacy tags. Before merge, please validate max_whitespace_cnt against the backend like the neighbouring options, so guidance or outlines do not silently ignore it, and document that auto fallbacks run without the limit. Please also answer the reproduction question with the CI failure links and run CI.
```
