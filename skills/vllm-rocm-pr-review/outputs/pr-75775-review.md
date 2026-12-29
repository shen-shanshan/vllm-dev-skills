---
pr: 75775
repo: vllm-project/vllm
head_sha: ed0ca8130db6cf8920058d1a5befe6285f1ecabf
verdict: lgtm
reviewed_at: 2026-12-29T02:11:59Z
skill: vllm-rocm-pr-review
---

# PR #75775: [Doc] Fix register_oot examples that raise TypeError

> **Author**: @Jiapeng-Pei | **State**: OPEN | **Date**: 2026-12-19
> **Branch**: `docs/customop-dispatch-guide` → `main` | **Labels**: documentation
> **Changes**: +2 -2 lines across 1 file | **ROCm 相关性**: 不相关（只改 `docs/design/custom_op.md`，没有运行时代码改动）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 review 意见。
> 静态 review，未运行任何 PR 代码。PR head `ed0ca8130d`，base `d9a012ef08`；GitHub 显示可合并。

---

## 1. 总结 (Summary)

`docs/design/custom_op.md` 里有两处 OOT 注册示例写成 `@CustomOp.register_oot("MMEncoderAttention")`。`register_oot` 的第一个位置参数是被装饰的类（`_decorated_op_cls`），传入字符串会直接抛出 `TypeError: Decorator can only be applied to classes.`。本 PR 把两处都改成关键字形式 `name=...`，没有其他改动。

## 2. 背景与动机 (Background & Motivation)

- 文档的读者主要是硬件插件（vllm-ascend、vllm-gaudi 等）的开发者，照抄示例会在 import 时直接失败。
- 作者最初提交了一个更大的版本（含完整示例和排错表），在 issue #19817 的文档子任务下认领；后来按反馈缩减为两行替换，并 rebase 到当前 main。
- #76263（已于 2026-12-23 合入）修改了 `register_oot` 的 `name` 属性处理：如果子类没有自己定义 `name`，就沿用被替换 op 的规范名。本 PR 不涉及这一行为，只修正文档中的调用方式。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `docs/design/custom_op.md` 第 11 行 | 概述中的 `@CustomOp.register_oot("op_name")` 改为 `@CustomOp.register_oot(name="OriginalClassName")` |
| `docs/design/custom_op.md` 第 281 行 | `MMEncoderAttention` 示例的装饰器改为 `@CustomOp.register_oot(name="MMEncoderAttention")` |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A["@CustomOp.register_oot(...)"] --> B{第一个参数}
    B -->|"字符串 'MMEncoderAttention'<br/>（修改前的文档写法）"| E["TypeError:<br/>Decorator can only be applied to classes."]
    B -->|"None，name='MMEncoderAttention'<br/>（本 PR 写法）"| C[返回 decorator]
    B -->|"类本身<br/>@X.register_oot 无括号"| D[立即注册]
    C --> F["op_registry_oot['MMEncoderAttention'] = 子类"]
    D --> F2["op_registry_oot[X.__name__] = 子类"]
    F --> G["实例化 MMEncoderAttention 时<br/>__new__ 按类名查表，换成子类"]
    F2 --> G
```

### 3.3 关键实现细节

- `CustomOp.register_oot(cls, _decorated_op_cls=None, name=None)`：`_decorated_op_cls` 为 None 时返回装饰器，是类时直接注册，其他类型抛出 `TypeError`。所以只有 `name=` 关键字形式或无括号形式是正确的。
- 注册键是 `name`，未给出时为 `cls.__name__`。通过 `CustomOp.register_oot(...)` 调用时，`cls` 是 `CustomOp` 本身，所以必须显式给出 `name`，否则键会变成 `"CustomOp"`。
- `CustomOp.__new__` 用被实例化类的 `__name__` 查 `op_registry_oot`，所以 `name` 应当是被替换类的类名，而不是 `register("mm_encoder_attn")` 里的规范 op 名。第 11 行的占位名 `OriginalClassName` 准确表达了这一点。
- 按 #76263 之后 main 上的实现，子类没有自己定义 `name` 时会继承父类的规范名（`mm_encoder_attn`），`--compilation-config.custom_ops` 的 `+op/-op` 仍然生效。本 PR 的写法不受影响。

## 4. 涉及的技术原理 (Technical Principles)

- **CustomOp 双注册表**：`op_registry` 按规范 op 名（如 `mm_encoder_attn`）登记 vLLM 内置 op，供 `custom_ops` 配置开关；`op_registry_oot` 按类名登记插件提供的替换类，`__new__` 在构造时据此替换类。
- **Python 可选参数装饰器**：同一个函数同时支持 `@deco` 和 `@deco(name=...)`，做法是判断第一个位置参数是否为类。这种模式下，位置传入的字符串会落到“类”参数上，这正是原文档写法报错的原因。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有 review 或行内评论。作者在评论中 @ 了 @Isotr0py 和 @shen-shanshan 请求 review。
- 作者说明已把 PR 缩减为两行替换，并与 #76263 区分开：后者修的是运行时的名称保留，本 PR 只修文档。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性 | Low | 两处新写法与 main 上的 `register_oot` 签名一致，`name` 取值（类名）也与 `__new__` 的查表方式一致 |
| 性能 | — | 纯文档 |
| 兼容性 | — | 无运行时改动 |
| 测试覆盖 | Low | Read the Docs 预览构建通过；`pre-run-check` 失败只是因为缺少 `ready`/`verified` 标签（作者没有已合入的 PR），与改动无关 |
| 可维护性 | Low | 同一文档后面的 hw-agnostic 小节使用 `@SiluAndMul.register_oot` 写法，两种写法并存，见 §7 |

---

## 7. Review 意见 (Findings)

非 ROCm 相关，已跳过 ROCm 专项规则（A/B/C/D/E/F/G/P）。

| 意见类型 | 数量 |
|---------|------|
| 【注释/文档】 | 1 |
| 【测试】 | 1 |

**📝【注释/文档】可以顺带提一下无需写名字的写法** `[已验证]`
- **问题**：修改后的示例 `@CustomOp.register_oot(name="MMEncoderAttention")` 是正确的，但类名要手写成字符串，写错时只会悄悄不生效（查表找不到，继续使用原类）。同一文档的 hw-agnostic 小节和 #76263 的测试用的是 `@MMEncoderAttention.register_oot`：注册键自动取 `MMEncoderAttention.__name__`，不会写错。
- **影响**：无功能问题，只是两种写法并存，读者不清楚优先用哪种。
- **行动**：可选。建议作者在示例下加一句，说明 `@MMEncoderAttention.register_oot` 是等价写法，并且不需要写名字。

**📝【测试】`pre-run-check` 红灯与本 PR 无关** `[已验证]`
- **问题**：失败原因是 “each PR must have the 'verified', 'ready', or 'ready-run-all-tests' label, or the author must have at least 4 merged PRs (found 0)”，因此 pre-commit 被跳过。作者在描述中贴了本地 `pre-commit run --files docs/design/custom_op.md` 通过的结果，Read the Docs 构建也已通过。
- **行动**：建议 maintainer 合入前加上 `ready` 标签，让 pre-commit 在 CI 中跑一次。

## 8. 结论 (Verdict)

✅ **LGTM**：两处修改把会抛 `TypeError` 的示例改成了与当前 `register_oot` 签名一致的写法，注册键的取值也正确。只有一个可选的文档建议。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `docs/design/custom_op.md:281` — 📝 nit

```text
This is correct now. Optionally, you could add one sentence noting that `@MMEncoderAttention.register_oot` (no parentheses) is equivalent and takes the key from the class name, so it cannot be mistyped; the hw-agnostic section below already uses that form.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
LGTM. Both examples now match the register_oot signature: a positional string lands in the class argument and raises TypeError, while name= registers under the replaced class name that CustomOp.__new__ looks up. Optional: mention that @MMEncoderAttention.register_oot is an equivalent form that needs no name string. The pre-run-check failure is only the missing ready label, so a maintainer may want to add it so pre-commit runs before merge.
```
