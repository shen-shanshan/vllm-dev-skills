---
pr: 71502
repo: vllm-project/vllm
head_sha: 8712c937e8affa1335b07a530e89d84271a3fcaa
verdict: needs-work
reviewed_at: 2026-12-30T02:43:28Z
skill: vllm-rocm-pr-review
---

# PR #71502: [Frontend][DeepSeek-V4.1] Use the prefix token cache in the DeepSeek-V4.1 renderer

> **Author**: @whx-sjtu (Hexiang Wang) | **State**: OPEN | **Date**: 2026-12-03
> **Branch**: `dsv41-renderer-prefix-token-cache` → `main` | **Labels**: documentation, rocm, ...
> **Changes**: +727 -2 lines across 7 files | **ROCm 相关性**: 不相关（平台无关的前端 renderer / tokenizer 改动，CUDA 与 ROCm 走完全相同的代码；PR 带 `rocm` 标签、e2e 数据来自 MI355X，但没有任何 ROCm 专属路径）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 review 意见（非 ROCm 路径：只做通用正确性与 housekeeping 检查）。

---

## 1. 总结 (Summary)

Agentic 多轮请求每一轮都携带完整对话，新一轮的渲染文本以上一轮的文本为前缀，但 renderer 每轮都要把 100K-300K token 的 prompt 从头 tokenize 一遍，在单个 renderer 线程上每请求耗时约 120-250 ms。本 PR 引入 `PrefixTokenCache`（来自已关闭的 #69097，作者 Taoyu Zhu）：按「added token 之后」切开文本，对每个切点保存滚动 blake2b 摘要和对应的 token 数，新 prompt 复用最长共享切点之前的 ids，只编码剩余部分。PR 把缓存接入三处：`DeepseekV41Renderer`（tokenizer 的 `apply_chat_template` 内部）、`BaseRenderer._tokenize_prompt`（`add_special_tokens=False` 的文本 prompt）以及 `HfRenderer` 的 chat 路径（先 `tokenize=False` 渲染，再自行编码），并放宽了对 `normalized` added token 的限制，使 DeepSeek-V4.1 tokenizer 能用上缓存。

## 2. 背景与动机 (Background & Motivation)

- **来源**：缓存本体最初在 #69097 中（Fangzhou-Ai 提交、Taoyu Zhu 编写）。#69097 被 #69415（amd_kernels routes）取代，而 #69415 不包含 renderer 缓存，所以本 PR 改为直接基于 main，自带缓存提交（保留原作者署名）。
- **为什么 DeepSeek-V4.1 用不上原缓存**：
  1. 只有 `HfRenderer` 创建缓存，`DeepseekV41Renderer` 在 tokenizer 的 `apply_chat_template` 内部完成编码，从不经过缓存；
  2. DSv4.1 的 `tokenizer.json` 把 1283 个 added token 中的 47 个（`<｜User｜>`、`<｜Assistant｜>`、`<think>`、工具调用 token 等）标成 `"normalized": true`，原 `maybe_create` 一律拒绝；但它的 normalizer 是空 `Sequence`，这个标志实际不起作用。
- **为什么现在做**：InferenceX AgentX 这类 agentic 负载的 prompt 均值 ~130K token，renderer 已经是 P/D 部署中 API server 的 CPU 热点。作者在 MI355X 2 节点 P/D（DSv4.1-Flash，并发 2048）上测得 prefill 侧 `request_render_duration` 均值 318 → 37 ms，客户端 TTFT p50 -28.6%，decode 节点 renderer CPU 少约 14 核。
- **社区跟进**：AlexMa616 指出 `HfRenderer` 的 chat 请求根本不会经过 `_tokenize_prompt` 钩子，补了 `c4edac9`；shangrilar 指出 Metaspace `prepend_scheme="first"` 会让分段编码与整体编码不一致，作者在 `b70b177` 中修复。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/renderers/prefix_token_cache.py` (+224, 新文件) | `PrefixTokenCache`：`maybe_create` 资格检查（无 lstrip/rstrip/single_word；normalized token 仅限恒等 normalizer 且 added token 不可重叠；排除 Metaspace "first"）；`encode` 的前缀复用、前 8 条校验、被取代条目删除、LRU 淘汰；常量 `MIN_CHARS=16384`、`MAX_TOKENS=32M`、`VERIFY_FIRST=8`、`SUPERSEDE_FRACTION=0.9` |
| `vllm/renderers/base.py` (+21) | `_prefix_token_cache` 类级默认 `None`；`_tokenize_prompt` 在「有缓存、无 offsets、`add_special_tokens is False`、文本 ≥ MIN_CHARS」时走缓存，并按 tokenizer 的 `truncation_side` 手动截断 |
| `vllm/renderers/hf.py` (+45 -1) | `_CHAT_TEMPLATE_ENCODE_DEFAULTS`；`safe_apply_chat_template` 新增 `prefix_token_cache` 参数，满足条件时以 `tokenize=False` 渲染再自行编码；`HfRenderer.__init__` 创建缓存，两处 `render_messages(_async)` 传入 |
| `vllm/renderers/deepseek_v4.py` (+12) | `DeepseekV41Renderer.__init__` 创建缓存，`_apply_chat_template` 通过 kwarg 传给 tokenizer |
| `vllm/tokenizers/deepseek_v41.py` (+14 -1) | 无转义客户端文本时用缓存编码；截断逻辑抽成 `_truncate` 方法供两条路径共用 |
| `tests/renderers/test_prefix_token_cache.py` (+280, 新文件) | 资格检查、ids 一致性、淘汰、取代、Metaspace、`HfRenderer` chat 路径与 encode kwargs 绕过 |
| `tests/tokenizers_/test_deepseek_v41.py` (+131) | 微型 BPE tokenizer 上的多轮 agentic 对话、thinking 开关、截断两侧、转义 prompt 不走缓存、通过 registry 构造 renderer |

### 3.2 架构 / 流程图

三个接入点：

```mermaid
flowchart TD
    A[chat 请求] --> B{renderer 类型}
    B -- DeepseekV41Renderer --> C[tokenizer.apply_chat_template<br/>kwargs: prefix_token_cache]
    C --> C1{prompt 含转义 nonce?}
    C1 -- 是 --> C2[逐区域编码（原路径）]
    C1 -- 否 --> C3{cache.applies?}
    C3 -- 否 --> C4[self.encode]
    C3 -- 是 --> C5[cache.encode + _truncate]
    B -- HfRenderer --> D{缓存可用且 tokenize=True<br/>且 encode 参数均为默认值<br/>且不 sanitize_control_tokens?}
    D -- 否 --> D1[apply_chat_template tokenize=True（原路径）]
    D -- 是 --> D2[apply_chat_template tokenize=False]
    D2 --> D3{cache.applies?}
    D3 -- 是 --> D4[cache.encode]
    D3 -- 否 --> D5["tokenizer(text, add_special_tokens=False)"]
    E[文本 prompt /v1/completions] --> F{缓存存在 且无 offsets<br/>且 add_special_tokens is False<br/>且 applies?}
    F -- 是 --> F1[cache.encode + 手动截断]
    F -- 否 --> F2["tokenizer(text, **kwargs)（原路径）"]
```

`PrefixTokenCache.encode` 内部流程：

```mermaid
flowchart TD
    S[文本] --> T[正则找出所有 added token 的结束位置 = cuts]
    T --> U[对每个 cut 计算前缀滚动摘要]
    U --> V[持锁：从最深 cut 向前查 _by_digest]
    V -- 命中 --> W[复制命中条目的前 n 个 ids，LRU move_to_end]
    V -- 未命中 --> W0[ids 为空]
    W --> X[剩余文本按 cut 切成 pieces，encode_batch]
    W0 --> X
    X --> Y{前 VERIFY_FIRST 条?}
    Y -- 是 --> Y1[整体 encode 比较，不一致则 enabled=False 并返回整体结果]
    Y -- 否 --> Z
    Y1 --> Z[持锁：写入新条目，摘要指向新条目]
    Z --> Z1{命中条目被复用 ≥ 90%?}
    Z1 -- 是 --> Z2[删除被取代的上一轮条目]
    Z1 -- 否 --> Z3
    Z2 --> Z3[超过 MAX_TOKENS 时 LRU 淘汰]
```

### 3.3 关键实现细节

- **正确性前提**：HF fast tokenizer 先按 added token 切分原始文本，再对中间片段 normalize / pre-tokenize。因此「在 added token 之后切开、分别编码、再拼接」与整体编码一致，前提是 added token 不 strip、不受 normalizer 影响、pre-tokenizer 对每段行为一致。`maybe_create` 逐条检查这些前提。
- **normalized added token 的放宽**：backend 先按非 normalized token 切分，normalize 后再按 normalized token 切分。在恒等 normalizer 且 added token 互不重叠时，两步切分等价于一次切分。`_may_overlap` 检查「一个包含另一个」和「一个的后缀是另一个的前缀」两种情况。
- **自校验**：前 `VERIFY_FIRST=8` 条长 prompt 额外整体编码一次并比较，任何不一致都会关闭该进程的缓存。
- **取代（supersede）**：新 prompt 复用某条目 ≥ 90% 的 ids 时，删除该条目（视为同一对话的上一轮），使每个对话只占一个条目，避免在 32M 上限下互相 LRU 淘汰。
- **线程安全**：查表和写表各持一次 `threading.Lock`，编码在锁外执行；缓存自己的 `tokenizers.Tokenizer` 副本只做 `encode` / `encode_batch`，不改 truncation / padding 状态。
- **HfRenderer 路径**：`_CHAT_TEMPLATE_ENCODE_DEFAULTS` 按 identity 比较（`max_length=0` 不会被当作默认值），任何非默认值都回到 HF 原路径；编码放在原 `try` 内，编码异常仍被转换为 400。

## 4. 涉及的技术原理 (Technical Principles)

- **HF tokenizers 的流水线**：added-token 抽取（Aho-Corasick leftmost-longest）→ normalizer → pre-tokenizer → model（BPE / Unigram）→ post-processor。added token 在 normalize 之前就被切出，所以它们是天然的「编码边界」：边界两侧的 BPE merge 不会跨越 added token。缓存正是利用了这一点。
- **位置相关的 pre-tokenizer**：Metaspace `prepend_scheme="first"` 只给整个输入的第一个 split 加 `▁`。分段编码时每段都成了「第一个」，结果与整体编码不同。这是 shangrilar 发现并复现的问题。
- **滚动摘要 + 最长前缀匹配**：对每个 cut 存「文本前缀的 blake2b-128 摘要 → (条目, token 数)」。新 prompt 从最深的 cut 往前找第一个命中，复用到该 cut 的 ids。这相当于在 added-token 边界粒度上做一次前缀查找，代价是 O(切点数) 次哈希。
- **Agentic 多轮负载的特点**：每轮 = 上一轮完整文本 + 生成提示尾巴（`<｜Assistant｜><think>`）被替换为实际回复 + 新的工具结果。上一轮条目只有尾巴不被复用，所以引入了 90% 取代策略。
- **P/D 部署中的 renderer 开销**：renderer 在 API server 进程中运行（`--renderer-num-workers` 个线程），prefill 和 decode 两侧都要渲染同一个请求。renderer 延迟直接计入 TTFT，同时占用 API server 的 CPU。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **AlexMa616**：`HfRenderer` 的 chat 请求从 `apply_chat_template(tokenize=True)` 拿 ids，从不经过 `_tokenize_prompt` 钩子，因此 GLM / Qwen / MiniMax 等模型在 `/v1/chat/completions` 上完全用不到缓存。他给出了 `c4edac9`，并在复查中补了 5 处修正：`sanitize_control_tokens` 默认开启的 tokenizer 保留 HF 路径；encode 参数按 identity 比较；编码放进 `try`；缓存被禁用后回到 HF 路径。作者原样 cherry-pick。他还指出 `/v1/completions` 默认 `add_special_tokens=True`，钩子在那里不生效。
- **shangrilar**（inline）：`maybe_create` 只检查 normalizer，没有检查 pre-tokenizer。Metaspace "first" 下，前 8 轮恰好能通过校验，第 9 轮起会静默产出错误 ids，并在 CPU 上给出了复现。作者在 `b70b177` 中采纳修复，并验证 Metaspace "always" / "never"、ByteLevel、`Prepend` normalizer 都与整体编码一致。
- **whx-sjtu 的 e2e 数据**：MI355X 2 节点 P/D、并发 2048：prefill render −88%，decode render −86%，TTFT p50 −28.6%。作者本地通过 env var 把缓存上限调到 prefill 96M、decode 384M，并明确写道「fixed `MAX_TOKENS = 32M` is too small at this concurrency」。作者还提议把上限做成正式配置项，询问用 CLI/config 字段还是 env var，目前**没有回复，也没有实现**。后续还更正了 ITL 归因：decode step +0.5~1.8%，接近 run-to-run 噪声。
- **kunwarshivam**：在 DSv4.1-Flash 真实 tokenizer 上 ids 全部一致。他建议把 `encode_batch` 换成 `encode_batch_fast`（跳过 offsets），首轮 32 → 29 ms，`RAYON_NUM_THREADS=1` 时 136 → 113 ms。
- **Fangzhou-Ai**：#69097 将关闭，后续会有统一接口 PR 集成 dsv4.1f。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：资格检查遗漏某种位置相关的 tokenizer 配置 | Medium | 自校验只覆盖前 8 条，之后的不一致会静默产生错误 ids。见 §7「自校验只覆盖前 8 条」 |
| 兼容性：`HfRenderer` 默认对所有合格模型启用，且改变所有 chat 请求的编码路径 | Medium | 见 §7「`HfRenderer` 对所有合格模型默认开启」 |
| 性能 / 内存：上限硬编码，作者 e2e 用了本地 override | Medium | 见 §7「缓存上限与阈值硬编码」 |
| 测试覆盖：`_tokenize_prompt` 钩子无测试 | Medium | 见 §7「`BaseRenderer._tokenize_prompt` 钩子没有测试」 |
| 可维护性：依赖 transformers `apply_chat_template` 内部的 encode 调用方式 | Low | `_CHAT_TEMPLATE_ENCODE_DEFAULTS` 需要随 transformers 版本同步维护 |
| 可维护性：截断逻辑三处实现 | Low | 见 §7 📝 |
| 并发：`_verify_left` 与 `enabled` 在锁外读写 | Low | 只会多做几次校验，或在禁用后多写入几个条目，不影响 ids |

---

## 7. Review 意见 (Findings)

非 ROCm 相关，已跳过 ROCm 专项规则（aiter / mori / attention backend / 量化 / 平台分发等）。以下是通用正确性检查与 housekeeping 的结果。

CI：Buildkite #113795（head `8712c937e8`）250 项全部通过，包括 `(CPU) Reasoning + Renderers` 和全部 Entrypoints Integration；状态为 "passed and blocked"（等待批准）。AMD CI 未运行，但本 PR 无 ROCm 专属代码，不构成问题。

| 意见类型 | 数量 |
|---------|------|
| ⚠️【设计】 | 2 |
| ⚠️【测试】 | 1 |
| 📝【正确性】 | 1 |
| 📝【性能】 | 1 |
| 📝【可维护性】 | 1 |
| 📝【注释/文档】 | 1 |

**⚠️【设计】缓存上限与长度阈值硬编码，作者自己的 e2e 用了不在 PR 中的本地 override** `[已验证]`
- **问题**：`vllm/renderers/prefix_token_cache.py:39-41` 中 `MIN_CHARS`、`MAX_TOKENS`、`VERIFY_FIRST` 都是模块常量，既没有 CLI/config 字段，也没有 env var。作者在 12-25 的 e2e 评论中说明：本地通过 env var 把上限调到 prefill 96M、decode 384M，且「fixed `MAX_TOKENS = 32M` is too small at this concurrency」；LRU 回放显示 32M 时 prefill 命中率只有 73-82%，decode 侧在 96M 时只有 35%。作者提出把上限做成正式配置项，但这个提议至今没有实现。
- **影响**：合入后用户无法复现 PR 中的 e2e 收益。在高并发 agentic 部署中，32M 上限会导致在用对话被 LRU 淘汰，命中率明显低于 PR 宣称的水平。反过来，小内存的 API server 也没有办法把它调小或关掉（每进程最多 128 MiB ids）。
- **行动**：建议作者在本 PR 内把 `MAX_TOKENS`（至少它）做成构造参数，由 renderer 选项传入，默认 32M 不变；同时允许 0 / 关闭。并在 PR 描述中注明 e2e 数据使用的上限。

**⚠️【设计】`HfRenderer` 对所有合格模型默认开启，所有 chat 请求的编码路径都会改变，且没有开关** `[已验证]`
- **问题**：标题范围是 DeepSeek-V4.1，但 `vllm/renderers/hf.py:1251-1252` 让每个 `HfRenderer` 都创建缓存。只要 tokenizer 通过 `maybe_create`（大多数 ByteLevel BPE 模型都能通过，例如 GLM、Qwen、MiniMax），`safe_apply_chat_template` 就会对**所有** chat 请求（包括远短于 `MIN_CHARS` 的）改用 `tokenize=False` 渲染再 `tokenizer(text, add_special_tokens=False)`，而不再调用 `apply_chat_template(tokenize=True)`（`hf.py:968-995`）。两者的等价性依赖 transformers 内部的 encode 调用方式，`_CHAT_TEMPLATE_ENCODE_DEFAULTS` 需要随 transformers 版本手工同步（`sanitize_control_tokens` 就是近期才加入的）。
- **影响**：如果某个 transformers 版本或某个自定义 tokenizer 子类在 `tokenize=True` 时做了额外处理，所有 HF 模型的 chat ids 都会静默改变，而运行时自校验只覆盖 ≥ 16K 字符的前 8 条，短 prompt 完全没有校验。出问题时用户也没有办法只关掉缓存。
- **行动**：建议作者 (1) 提供一个关闭开关（可以和上一条的配置项合并，例如上限为 0 即禁用）；(2) 在 PR 标题或描述中明确写出这是所有 HF 模型的行为变化；(3) 考虑短 prompt 继续走 `apply_chat_template(tokenize=True)` 原路径（例如仅当渲染出的文本 ≥ `MIN_CHARS` 时才用自行编码的结果）。或者在描述中说明为什么短 prompt 也必须换路径。

**⚠️【测试】`BaseRenderer._tokenize_prompt` 钩子没有测试** `[已验证]`
- **问题**：`vllm/renderers/base.py:935-951` 新增的缓存分支（`add_special_tokens=False` 的文本 prompt，含按 `truncation_side` 的手动截断）在两个测试文件中都没有被覆盖。测试里没有任何 `TokenizeParams` / `_tokenize_prompt` / `render_prompt` 调用；`test_deepseek_v41.py` 的截断测试只覆盖 tokenizer 内部的 `_truncate`。
- **影响**：这条路径与 `_tokenize_text_prompt` 的截断探测、`_token_truncation` 的二次截断有交互，回归时不会被单测发现。Entrypoints CI 的 prompt 大多短于 16K 字符，基本也不会触发这个分支 `[推测]`。
- **行动**：建议作者加一个 CPU 用例：构造带缓存的 renderer，用 ≥ `MIN_CHARS` 的文本 prompt、`add_special_tokens=False`，分别在无截断、`truncate_prompt_tokens` 左 / 右两侧下，与关闭缓存时的结果比较 `prompt_token_ids`。

**📝【正确性】自校验只覆盖前 8 条，之后的不一致会静默产生错误 ids** `[已验证]`
- **问题**：`prefix_token_cache.py:179-189` 只在前 `VERIFY_FIRST=8` 条长 prompt 上与整体编码比较。shangrilar 的 Metaspace 复现正好说明了风险：常见模板中 special token 后面总跟着空白，前 8 轮全部通过，第 9 轮起才出错。另外 `_verify_left` 在锁外读取，并发时可能多校验几次（无害）。
- **影响**：如果资格检查遗漏了另一种位置相关的配置，缓存会在通过 8 条校验后长期产出错误 ids，而且没有任何信号。
- **行动**：建议作者考虑低频的持续抽样校验（例如每 N 条或每 M 秒校验一次），或者至少在 debug 日志 / metrics 中暴露命中数与校验次数，便于线上排查。

**📝【性能】`encode_batch` 可换成 `encode_batch_fast`** `[已验证]`
- **问题**：`prefix_token_cache.py:173` 只读取 `enc.ids`，却调用了会计算 offsets 的 `encode_batch`。同一个 PR 涉及的 `deepseek_v41.py:373` 已经在用 `encode_batch_fast`。
- **影响**：kunwarshivam 在 DSv4.1-Flash tokenizer 上测得首轮 32 → 29 ms，单线程 rayon 下 136 → 113 ms（评论区数据，未独立复现）。
- **行动**：建议作者换成 `encode_batch_fast`；整体校验处的 `encode` 也可以同样处理。

**📝【可维护性】截断逻辑有三份实现，`base.py` 的版本在 `max_length=0` 时与其他两份不一致** `[已验证]`
- **问题**：`base.py:946-950` 在钩子里内联了一份截断：左侧截断时用 `ids[-max_length:]`，`max_length=0` 会返回全部 ids；而 `deepseek_v41.py` 的 `_truncate` 用 `max(len - max_length, 0)`，`params.py` 的 `_truncation_slice` 对 0 特判为 `slice(0, 0)`。目前下游的 `_token_truncation` 会再截一次，最终结果仍然是空，所以没有可见错误。
- **影响**：三份实现容易继续分叉；如果以后下游不再二次截断，`truncate_prompt_tokens=0` + 左侧截断的 tokenizer + 长文本就会得到错误结果。
- **行动**：建议作者复用同一个截断辅助函数，或者至少与 `_truncate` 的写法保持一致。

**📝【注释/文档】PR 描述与代码 docstring 中有过时或无法追溯的内容** `[已验证]`
- **问题**：
  - PR 描述仍写着 "on this branch (current `main` plus the three commits)" 和 "rebased 12-21"，而分支现在是 6 个功能提交加多次 merge main。
  - "Real data (script not included)" 的 300 条校验脚本没有提供。
  - 模块 docstring 中写入了 MiniMax-M3.1 的测量数字（"encode p50 152 -> 9 ms ..."），代码中无法追溯来源。
  - 缓存被自校验禁用后，已有条目不会释放，最多 128 MiB。
- **影响**：读者难以判断各项数据对应哪个版本的代码；docstring 中的性能数字会随时间过时。
- **行动**：建议作者更新 PR 描述中的提交列表和 Validation 一节，把测量数字从 docstring 移到 PR 描述；禁用缓存时顺便清空 `_entries` / `_by_digest`。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**：缓存算法本身经过多轮社区审查，资格检查严谨，多组真实数据上 ids 零差异，CI 全绿，收益可观。但合入前应补上两项：缓存上限的配置项或关闭开关（作者自己的 e2e 依赖本地 override，并已承认 32M 不够），以及 `_tokenize_prompt` 钩子的测试。同时应在描述中明确这是所有 HF 模型 chat 路径的行为变化。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/renderers/prefix_token_cache.py:39-41` — ⚠️ comment

```text
MAX_TOKENS (and MIN_CHARS) are module constants with no config knob, but your own e2e on MI355X raised the cap to 96M/384M through a local env var and noted that 32M is too small at this concurrency. As merged, users cannot reproduce the reported gains, and small API-server hosts cannot shrink or disable the cache. Could you make the cap a renderer option in this PR (default 32M, 0 = off), as you proposed, and state the cap used for the e2e numbers in the description?
```

**C2** `vllm/renderers/hf.py:1251-1252` — ⚠️ comment

```text
This turns the cache on for every HfRenderer model whose tokenizer qualifies, and safe_apply_chat_template then switches every chat request, including short ones below MIN_CHARS, from apply_chat_template(tokenize=True) to tokenize=False plus a separate encode. The equivalence relies on transformers internals that _CHAT_TEMPLATE_ENCODE_DEFAULTS has to track, and the verify-first check never sees short prompts. Could you call out this all-model behavior change in the title/description, add a way to disable it, and consider keeping the HF path when the rendered text is below MIN_CHARS?
```

**C3** `vllm/renderers/base.py:935-951` — ⚠️ comment

```text
This new cache branch in _tokenize_prompt (text prompts with add_special_tokens=False, including the manual truncation) is not covered by any test; the new tests only exercise the DeepSeek-V4.1 tokenizer path and HfRenderer chat. Could you add a CPU test that renders a prompt of at least MIN_CHARS with add_special_tokens=False and compares prompt_token_ids with the cache on and off, with no truncation and with truncate_prompt_tokens on both sides?
```

**C4** `vllm/renderers/prefix_token_cache.py:179-189` — ⚠️ comment

```text
The self-check only covers the first VERIFY_FIRST prompts. The Metaspace "first" case showed that a missed tokenizer property can pass all 8 checks and then silently corrupt ids from turn 9 on. Would you consider a low-rate ongoing sample (e.g. every Nth prompt) or at least a counter/log of hits and checks, so a future mismatch is visible in production?
```

**C5** `vllm/renderers/prefix_token_cache.py:173` — ⚠️ comment

```text
Only enc.ids is read here, so encode_batch_fast (which skips offsets) should be a drop-in replacement; the DeepSeek-V4.1 tokenizer in this PR already uses it. kunwarshivam measured 32 -> 29 ms on a first turn and 136 -> 113 ms with RAYON_NUM_THREADS=1.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
The prefix token cache is well reasoned: its eligibility checks (identity normalizer, no overlapping added tokens, no first-split Metaspace) match how fast tokenizers split on added tokens, ids matched on all real traces, and render savings are large. Before merge I would ask for a config option for the cache cap with a way to turn it off, since the e2e numbers relied on a local override and 32M is acknowledged as too small; a test for the new _tokenize_prompt branch; and a clear note that HfRenderer chat encoding changes for all eligible models. Changes needed before merge.
```
