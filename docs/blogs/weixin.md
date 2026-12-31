## 一、引言

vLLM 是目前最流行的大模型推理框架之一。作为一个高速迭代的大型开源项目，它的代码库庞大、模块繁多：读懂一个 Feature 的实现路径往往需要好几天，而找任务、搭环境、跑 Benchmark、写 PR 描述、做 Review 这些围绕代码的工作，占用的时间并不比写代码少。

在参与 vLLM 社区开发的过程中，我把这些工作中可以沉淀的部分逐步做成了 Claude Code 的 Skill，放在 vllm-dev-skills 这个仓库中，并搭建了一个项目网站，可以在线阅读工作流介绍和这些 Skill 生成的 vLLM 特性与模型技术文档。上一版介绍是按分类逐个讲 Skill 的；而现在仓库里已经有 26 个 vLLM 相关的 Skill，我的用法也变了：大部分 Skill 不再需要手动输入 `/Skill名称` 去触发，而是在开发过程中由 Agent 根据任务自动选用，Skill 之间也会互相调用。所以这一版换个角度，把这些 Skill 串成一条完整的工作流，介绍每个 Skill 在工作流中的位置和用法，顺带聊聊我对“什么时候该用 AI 自动化”以及“为什么要写技术博客”的一些想法。

> - vLLM：https://github.com/vllm-project/vllm
> - vllm-dev-skills：https://github.com/shen-shanshan/vllm-dev-skills
> - 项目网站：https://shen-shanshan.github.io/vllm-dev-skills/

## 二、几点理念

在介绍具体的工作流之前，先说下我搭这套 Skill 时遵循的几条原则，后面每个 Skill 的取舍基本都由它们决定。

### 2.1 什么时候该用 AI 自动化工作流

我的判断标准很简单：**同一件手动操作重复做了 3 次及以上，就值得考虑把它做成 Skill**。像进容器后搭开发环境、为某个 Benchmark 配置拼启动脚本、按模板写 PR 描述、按固定格式写 Review 报告，这些事情步骤固定、容易出错又没什么创造性，最适合交给 AI。而做什么、方案怎么取舍、最终结果是否可信，仍然需要自己判断。Skill 生成的内容是起点而不是终点，AI 辅助开发的价值在于降低认知负担，而不是替代思考。

另外，并不是每个环节都需要 Skill。做计划、写 UT、读一份 Benchmark 日志这类事情，能力足够强的 Agent 本身就做得不错，对应的 Skill 只是多了一套固定的格式和约定，效果差别不大，哪个顺手用哪个即可。反过来，越是有固定格式、需要团队或社区约定的任务（如 PR 模板、RFC 格式、ROCm 改动的隔离规则），Skill 的价值越明显。单次节省的时间也许不多，但在高频重复的流程里，积累下来的收益相当可观。

最后，给别人看的内容要为读者而写。Agent 默认生成的 PR 描述和 Review 意见往往很长，像一份开发过程的流水账，Reviewer 读起来很吃力；所以相关的 Skill 都要求只保留最终结论。

### 2.2 为什么要写技术博客

工作流的最后一个阶段是写技术博客，这是我有意加进去的，而不是可有可无的收尾。

技术如果不被传播、不被看见，它的价值是被严重低估的。我的想法是，要把一切在做的事情牢牢锁在 IP 构建这项工程中，这个透明化的“麻烦”本身，会充分地给你回报。通过写文章把工作中的细节摊开，满足大家对“工作透明”的需求：当一个人做事的全过程都摊开在大家面前时，其中的每一个细节都会让读者对其本人和作品产生信任与兴趣。声誉是最高效的价值交互筹码，其本质是大家对一个人的集体认知和定价，是一种信用背书；管理自己的声誉，就是管理自己在他人那里的算法。

因此，每做完一个高质量的 Feature 或优化，我都会写一篇技术博客。写博客同样有大量重复劳动（调研最新代码、画图、统一格式），这部分也交给了 Skill。

## 三、AI-Native 开发工作流

老规矩，先上图：

image

这张图按角色分为三部分：

- **作为开发者**：从发现问题到汇报进展共 8 个阶段，红色箭头表示推进顺序，左侧蓝色箭头表示一个任务结束后进入下一轮；
- **作为 vLLM Maintainer**：Review 社区 PR 时使用的 4 个 Skill；
- **让工作流持续进化**：发现新的重复操作后，用 `skill-creator` 把它做成新的 Skill 加入工作流。

图中浅绿色的是 AMD/ROCm 专用的 Skill，浅蓝色的是通用 Skill；虚线表示自动调用：`vllm-rocm-code-dev` 写完代码后会自动调用 `vllm-pr-desc-generator`，`infx-bench-script-generator` 生成测试脚本后、开跑之前会自动调用 `infx-bench-config-alignment`。

使用时，只需要用自然语言描述当前要做的事情，Agent 会根据每个 Skill 的描述自动选用合适的 Skill。比如说一句“我刚进入 vLLM ROCm Nightly 容器，帮我初始化开发环境”，就会触发 `vllm-rocm-env-prepare`。只有想强制指定某个 Skill 时，才需要在末尾加上 `/Skill名称`。

这张图本身也是由仓库中的 `docs/workflow/gen_workflow.py` 生成的：每个阶段有哪些 Skill、每个 Skill 的中英文用途都写在这个脚本里，新增 Skill 后重新运行一次，就会同时生成中英文两个版本。

## 四、作为开发者

### 4.1 发现问题

**`vllm-dev-task-discovery`：先看看社区需要什么。**

想给 vLLM 贡献代码，但面对几千个 Issue 和每天几十个 PR，很难判断某个模块里还有哪些事情值得做、哪些已经有人在做了。输入一个模块、特性或模型方向（如“多模态”），这个 Skill 会从 Open Issue、近期 PR、GitHub Discussion、代码中的 TODO/FIXME、Roadmap 标签以及 Maintainer 的活跃情况中收集信息，整理出一份任务清单，并为每个任务标注难度、所需的前置知识、相关的 Maintainer/Contributor，以及紧急程度和重要程度。

输出样例：vllm_dev_task_multimodal_20260611。

**`vllm-multimodal-open-issue-analyzer`：多模态 Open Issue 整理。**

拉取 vLLM 仓库中与多模态相关的 Open Issue，按问题类型（Bug、Feature Request、性能、CUDA Graph、EPD、具体 VL 模型等）分组，便于快速了解社区当前的痛点。

**`vllm-profile-trace-comparison`：用 Trace 找性能优化机会。**

另一类问题来自性能对比。在 AMD GPU 上，同一个模型、同一套配置，其它推理引擎的 Decode 性能有时比 vLLM 更好，这时就需要定位差距具体出在哪些 Kernel 上。分别采集两个引擎的 Torch Profiler Trace 后，把模型名和两份 Trace 交给这个 Skill：它会先用脚本从两份 Trace 中各切出一个 Decode Step，再对每种层类型（如 Attention 层、MoE 层）各取一层作为样本，生成逐 Kernel 的对比表：各用了哪些 Kernel、是融合实现还是拆开实现、是否用了多流、量化方式有什么差异、耗时差多少。最后，它只针对其它推理引擎明显更快的算子整理出一份 vLLM 的优化 TODO 清单（如还可以做哪些 Kernel Fusion），并按预期收益排序。

输出样例：minimax-m3-trace-comparison_zh_20260905_162716。

> - vllm_dev_task_multimodal_20260611：https://github.com/shen-shanshan/vllm-dev-skills/blob/master/skills/vllm-dev-task-discovery/outputs/vllm_dev_task_multimodal_20260611.md
> - minimax-m3-trace-comparison_zh_20260905_162716：https://github.com/shen-shanshan/vllm-dev-skills/blob/master/skills/vllm-profile-trace-comparison/outputs/minimax-m3-trace-comparison_zh_20260905_162716.md

### 4.2 学习原理

**`vllm-feature-tutorial`：读懂当前任务涉及的特性。**

vLLM 的模块设计复杂，看一段代码往往要在十几个文件之间跳来跳去。输入一个 Feature 名称（如 `Chunked Prefill`、`Prefix Caching`），这个 Skill 会生成一篇中文解析文档，包括背景与动机、核心数据结构（附 Mermaid 类图）、从 API 到底层实现的调用链（附 Mermaid 流程图）、关键代码走读，以及与其他模块的交互关系。这是我用得最多的 Skill 之一：接到一个 EPD 相关的任务时，用它生成文档后，20 分钟内就对整个模块有了基本认知，而之前纯手动阅读至少需要半天。

输出样例：disaggregated_encoder_epd。

**`vllm-model-tutorial`：读懂想要优化的模型。**

和前者关注特性不同，这个 Skill 关注 vLLM 中某个具体的模型（如 Qwen3-VL、DeepSeek-V3、Llama 4 等）。它会先查阅模型的技术报告和论文，再结合 vLLM 中的实现代码，讲清楚模型整体架构、输入预处理流程（对 VLM 还会单独分析 ViT 部分）、Forward 计算过程，以及 MoE、MLA、Gated Attention 等相关技术原理。

输出样例：deepseek_ocr。

这两个 Skill 生成的文档都发布在项目的 GitHub Pages 网站上，可以在线阅读。由于 vLLM 的代码一直在变化，每篇文档开头都标注了最后更新时间，距今超过 3 个月的还会额外提醒内容可能已经过期。

> - disaggregated_encoder_epd：https://github.com/shen-shanshan/vllm-dev-skills/blob/master/skills/vllm-feature-tutorial/outputs/disaggregated_encoder_epd.md
> - deepseek_ocr：https://github.com/shen-shanshan/vllm-dev-skills/blob/master/skills/vllm-model-tutorial/outputs/deepseek_ocr.md
> - GitHub Pages 网站：https://shen-shanshan.github.io/vllm-dev-skills/

### 4.3 设计方案

**`vllm-feature-design`：生成设计文档和核心代码。**

输入 Feature 描述、相关 PR/Issue 链接和参考资料，这个 Skill 会输出核心代码实现（不含测试）和一份 Markdown 设计文档（架构图、数据流、模块改动说明、权衡分析）。它的定位是辅助设计：生成的代码框架准确度大约在 60%～70%，细节还需要手动调整，但起点比从零开始高很多。说实话，直接使用 Agent 的 Plan Mode 效果也差不多。社区中的 Support Mooncake Based ECConnector for EPD 就是在它生成的设计基础上，经过人工调整后提交的。

**`vllm-rfc-generator`：为大特性提交 RFC。**

对于比较大、周期比较长的 Feature 集成，vLLM 社区要求先提交 RFC。这个 Skill 会生成符合社区规范的 RFC 草稿，用于向社区收集反馈，之后也可以作为 Tracker 跟踪相关的 PR 列表。由于 RFC 内容高度依赖领域知识，它更多作为起草工具使用。例如：Support ViT Full CUDA Graph（同样经过了人工调整）。

> - Support Mooncake Based ECConnector for EPD：https://github.com/vllm-project/vllm/issues/39766
> - Support ViT Full CUDA Graph：https://github.com/vllm-project/vllm/issues/38175

### 4.4 开发代码

这一阶段的三个 Skill 都是针对 AMD GPU 开发的，可以根据自己的环境修改成适合自己的版本。

**`vllm-rocm-env-prepare`：进容器后一句话搭好开发环境。**

我平时在 `vllm/vllm-openai-rocm` Nightly 镜像起的容器里开发，容器经常重建，每次都要重复一遍拉代码仓、写配置、同步 `main` 分支、搭建虚拟环境等步骤。这个 Skill 把这些步骤固化成一个可重复执行的流程，已经完成的步骤会自动跳过：

- **代码仓与 Skill**：将 vLLM、vllm-dev-skills、InferenceX（直接用上游仓库）、vllm-perf-analysis-tools 等代码仓 Clone 到宿主机挂载的持久化目录中（MORI 仅在需要时 Clone），并把 vllm-dev-skills 中的 Skill 软链接到 `~/.claude/skills/`；
- **基础配置**：写入 Git 用户信息与常用 Alias、Vim 配置，安装 Node.js 和 GitHub CLI（`gh`，登录留给用户自己完成），并链接 Claude Code 可执行文件；
- **免编译的 vLLM 开发环境**：将当前分支对齐到镜像中 vLLM 的构建 Commit，拷贝镜像里预编译好的 `*.so`，再创建继承系统 site-packages 的 `.venv`，以 Editable 方式安装源码，这样修改 Python 代码后无需重新编译即可生效；
- **模型与数据集**：优先复用只读挂载的 `/shared` 中已有的权重和数据集，没有时再下载；
- **MORI + UMBP（按需）**：用 vLLM 固定的 MORI 版本、打开 `BUILD_UMBP=ON` 源码编译 MORI 并装进 `.venv`，通过检查编译日志和 Import 结果，避免装上一个悄悄关掉了 UMBP 的版本。

**`vllm-rocm-code-dev`：只改 ROCm 路径的代码开发。**

在 vLLM 上做 AMD/ROCm 相关开发时，最容易出问题的是不小心改动了通用代码，影响到 NVIDIA 等其它硬件后端或 vLLM 的公共模块。这个 Skill 把这些约束固化成了开发流程：

- **改动隔离**：优先修改 ROCm 专属代码（如 `vllm/platforms/rocm.py`、`vllm/_aiter_ops.py`、ROCm Attention Backend 等），必须改动通用代码时，通过在基类新增接口、由 ROCm 子类覆写的方式实现，并逐个文件确认其它后端的行为不变；
- **简洁注释**：新增的关键代码只用一两句注释说明“为什么在 ROCm 上要这样做”；
- **PR 描述联动**：代码完成后自动调用 `vllm-pr-desc-generator` 生成英文 PR 描述，之后每次 Rebase、修复 Bug 或根据 Review 意见修改代码，都会同步更新这份描述。

**`vllm-flydsl-kernel-writer`：越用越强的 FlyDSL Kernel 经验手册。**

除了 vLLM 本身，我也在用 FlyDSL 给 AMD GPU 写 Kernel。写 Kernel 的经验很难从文档里学到，大多来自一次次的本地调优和 Reviewer 的意见，但这些经验很容易在下一个 Kernel 里被忘掉。这个 Skill 把它们沉淀成一份经验手册，在编写、优化或 Review FlyDSL Kernel 时由 Agent 自动选用：

- **性能规则**：例如对延迟受限的小 Kernel，要数关键路径上串行等待访存的次数，而不是指令数；和选择结果无关的数据在 Kernel 入口就预加载；先证明数值范围，再用更窄的无符号整数做除法和取模；以及同一地址上 Atomic 的排队开销；
- **健壮性陷阱**：例如标量要按真实宽度读取，否则会越界；在 CUDA Graph 两次回放之间被原地修改的表，每次启动都要重新读取；新增的测试要先故意改坏 Kernel，确认它真的会失败；
- **测量方法**：用 CUDA Graph 回放计时，新旧版本交替运行做 A/B；先用运行时开关把开销拆开，确定优化的上限；再用自带的脚本对比新旧两版 ISA 的指令数、尾部长度和等待次数；
- **持续迭代**：完成一轮调优或处理完 Review 意见后，说一句“把这次 Kernel 优化的经验总结进 Skill”，它会从代码 Diff、Review 评论、Benchmark 日志和 ISA 中整理出带证据的候选经验，和已有条目去重合并，经我确认后再写入手册。

手册中的第一批经验，来自 `amd-kernels` 中 EPLB Router 尾部延迟的一次优化和它的 Review 意见。

### 4.5 测试验证

**`vllm-test-generator`：为改动生成 UT。**

给定一个函数、类或场景，生成覆盖正常路径、边界条件和异常路径的单元测试或端到端测试。在 Prompt 中指定测试文件和复用要求（如“在 `tests/v1/cudagraph/test_encoder_cudagraph.py` 中生成测试，并尽可能复用 `SimpleMockViTModel`”），生成的用例会更贴近仓库已有的风格。和设计阶段类似，直接让 Agent 写 UT 效果也差不多。

**`infx-bench-script-generator`：在本地复现 InferenceX Benchmark。**

InferenceX 的 Benchmark Recipe 默认通过 Slurm 来调度。如果只想在一台本地 GPU 服务器上测某个 Recipe + Override 配置（比如 `dsv4/vllm/mi355x-fp4-mtp/agentic.yaml` 的 `override_dep8_c64`），手动拼启动参数和环境变量很容易出错。这个 Skill 会读取 Recipe 和对应的 Override，确定性地生成三份脚本：

1. `01_docker_run.sh`：在 Host 上启动容器；
2. `02_start_server.sh`：在容器内启动 vLLM Server；
3. `03_run_client.sh`：在容器内运行 AgentX Trace Replay 客户端。

生成的脚本直接交给 Agent 执行测试即可。另外，还可以通过 `vllm serve --profiler-config` 采集一个完整的 Prefill 或 Decode Step，采集到的 Trace 正好可以交给 4.1 节的 `vllm-profile-trace-comparison` 去分析，工作流在这里形成了一个小闭环。

输出样例：dsv4_vllm_mi355x-fp4-mtp_agentic_override_dep8_c64。

**`infx-bench-config-alignment`：开跑前对齐 CI 配置。**

在本地跑 InferenceX 测试，往往是为了和某个 CI 结果比较：要么验证自己的优化相对 CI 基线有没有收益，要么和其它推理引擎的 CI 数据对比。这时最怕的是本地和 CI 除了要测的改动之外，还有别的配置不一致。我就踩过一次坑：本地基线没有设置 Synthetic 接受长度 3.51，用的还是 `agentx-harness` 1.0.12，p90 Interactivity 跑出 112，而 CI 是 130.6，差了十几个百分点；把配置对齐之后，本地结果和 CI 的差距缩小到 3% 以内。

所以每次准备跑 InferenceX 测试（尤其是 AgentX）之前，Agent 都会自动调用这个 Skill。它以对比 PR head 上的代码为准，用脚本推导出 CI 实际使用的配置，再和本地正在运行的 Server、Router 进程逐项比对，核对的内容包括：

1. Synthetic 接受长度：Recipe 里写的 `block` 在 CI 跑吞吐测试时会被替换成 `synthetic`，长度按 `thinking_on` 和 Draft Token 数从 Golden 曲线中查得（DSv4.1-Flash 的 DSpark 用 5 个 Draft Token，对应 3.51）；
2. `agentx-harness` 版本：必须和对比 PR 中 `infx/bench/agentic/requirements.txt` 的版本一致，需要升级时新建一个干净的运行环境，而不是原地升级；
3. 引擎参数和环境变量：合并 Recipe 的 Base 和 Override（包括被设为 `null` 而删除的项），重点检查调度相关的参数；
4. Router 参数、Listen Backlog Shim，以及完整 Warmup 和 3600 秒的测试时长；
5. vLLM 代码：要和 CI 镜像中的代码一致，去掉本地的 DEBUG 等多余 Commit；
6. 本地无法对齐的部分：如容器中的 Torch、AITER 和编译扩展，需要明确列出；
7. 对比对象的数据：使用对方 CI 跑出来的数据，而不是对方 PR 描述中的本地参考值。

核对结果会整理成一张对照表，除了本次要测的改动和无法对齐的部分，其余差异都要先修正；我确认之后，Agent 才会开始跑测试。在图中，它和 `infx-bench-script-generator` 之间的虚线表示：生成脚本之后、开跑之前，会自动进行这一步检查。

**`infx-bench-sweep-guard`：带保护地跑多组测试。**

为一个 PR 准备性能数据时，通常不止跑一组：几个对比 Arm、几个并发点，每组 AgentX 都要占满 8 张卡跑一个多小时，整个 Sweep 往往要通宵无人值守。这时出问题的往往不是被测的代码，而是测试过程本身。我遇到过的有：运行环境被容器镜像更新弄坏，Driver 静默跳过了测试，又卡在一个没有超时的 Health 等待循环里空等了 4.5 小时；同一台机器上的其它容器占用了 GPU，导致 vLLM Worker 一再静默退出；容器重建之后 `/tmp` 下的结果全部丢失。

所以连续跑多组 InferenceX / AgentX 测试时，Agent 会自动调用这个 Skill，按固定流程执行，并且由它自带的 Driver 脚本强制执行各项保护：

1. 配置对齐：开跑前先调用上面的 `infx-bench-config-alignment`，对照我指定的 InferenceX PR 的 Recipe 列出差异表，我确认之后才能开跑，Driver 也会检查对齐报告是否存在；
2. GPU 空闲检查：每组开跑前用 `amd-smi` 检查 GPU 上有没有进程、显存是否已经释放，一旦发现被占用就立即停止整个 Sweep，并把当时的快照记录下来，因为和其它任务抢卡跑出来的数据本身就不可信；
3. 超时：除了运行脚本内部的每个等待循环都要有上限外，Driver 还给每组设置了一个墙钟超时，超时就杀掉整个进程组；
4. 及时保存：每组跑完立即把结果文件提交并推送到 `vllm-work-files` 中对应的任务目录，即使容器重启也不会丢数据，中断后还可以用 `--resume` 从断点续跑；
5. 失败重试：遇到 Worker 中途退出、结果缺失、时长不足或错误数过多，自动重试一次，仍然失败就跳过这一组并记录原因，不影响后面的组；
6. 汇总与更新 PR：全部结束后汇总成一张相对基线的对比表（重点看总吞吐和 p90 Interactivity），并直接更新对应 PR 描述中的 Performance 一节，原描述会先备份。

这样一来，我只需要在开跑前确认一次配置，第二天早上看汇总表和 PR 描述就可以了。

**`infx-curve-data-collector`：汇总 AgentX 曲线数据。**

InferenceX Dashboard 上的 AgentX 结果是一条曲线：横轴是 P90 Interactivity（tok/s/user），纵轴默认是 Total Tokens per $1 TCO（tok/$），每个并发点对应曲线上的一个点。本地跑完一组并发点之后，想把自己的结果画成同样的曲线，和 CI 或其它推理引擎放在一起对比，就要从每个并发点的结果 JSON 里把这两个数取出来。麻烦在于本地结果 JSON 里根本没有 tok/$ 这一项，它是 Dashboard 现算的；而 JSON 里现成的 `intvty.p90` 也不能直接用，因为旧版 Harness 输出的是 `P90(1/ITL)`，百分位的方向是反的。

所以跑完一个或一组并发点的 AgentX 测试后，我会手动调用这个 Skill，告诉它这条曲线的 Line ID 和 Line Name。它会找到本次测试的所有结果 JSON，按 Dashboard 的算法计算两个指标，并把它们写进一个四列（Line ID、Line Name、Y、X）的 CSV 文件，每个并发点一行：

1. Y：单卡总吞吐 × 3600 / 每芯片小时成本，成本默认使用 Dashboard 的 Owning at Large Hyperscaler Volume 档位（MI355X 为 $1.5），也可以切换到 3 年租赁档位；
2. X：`1 / P90(full-response ITL)`，和 Dashboard 入库时的处理方式一致。

同时它会打印一张核对表，提示同一个并发点有多份结果（混入了别的运行）、测试时长不足 3600 秒（如 1200 秒的筛选运行）这类问题，避免把不该进曲线的点画进去。

**`vllm-benchmark-result-analysis`：对比改动前后的结果。**

把 vLLM 自带 Bench 脚本修改前后的两份输出交给它，它会解析吞吐、TTFT、TPOT、ITL 等指标，计算百分比变化并标注改善或退步，生成一份 Markdown 对比报告。这类分析直接让 Agent 做效果也差不多，Skill 的作用主要是统一报告格式。

> - InferenceX：https://github.com/SemiAnalysisAI/InferenceX
> - dsv4_vllm_mi355x-fp4-mtp_agentic_override_dep8_c64：https://github.com/shen-shanshan/vllm-dev-skills/tree/master/skills/infx-bench-script-generator/outputs/dsv4_vllm_mi355x-fp4-mtp_agentic_override_dep8_c64

### 4.6 提交代码

**`vllm-pr-desc-generator`：精简的 PR 描述。**

这个 Skill 按 vLLM 最新的 PR 模板（Overview / Claims / Validation / Details）生成 PR 标题和描述，标题遵循社区的 Tag 规范（如 `[Bugfix][Scheduler]`），缺少的测试数据用占位符标出而不会凭空编造，末尾的 Pull Request Checklist 默认全部勾选。

它最重要的约束是精简。Agent 默认生成的 PR 描述往往非常冗长，把整个开发过程都写了进去，Reviewer 阅读起来很困难；这个 Skill 要求描述只保留最终结论，包括最终方案、重要说明和测试结果，放弃的方案、中间结果和调试过程一律不写。在 `vllm-rocm-code-dev` 的流程中，它会被自动调用，不需要手动触发。

### 4.7 撰写博客

**`vllm-technical-blog-writer`：用我自己的风格写技术博客。**

这个 Skill 基于我在知乎“vLLM 技术分享”专栏中的历史文章，总结了一份写作风格档案；同时从我过去用 draw.io 手绘的配图中提炼出一套画图规范（Comic Sans 字体、draw.io 配色、嵌套容器构图、请求链路红色 / 输出链路蓝色等），让生成的配图直接复刻我的手绘风格。它支持两种用法：

- **按主题写新文章**：给定一个主题，它会先阅读 vLLM 最新 `main` 分支的代码和相关资料，再生成一篇完整的中文技术博客，并按需画好架构图和流程图；
- **补全已有草稿**：给定一篇写了一半的 Markdown 文章和参考资料，它会保留已有的观点、例子和事实，补全缺失的章节。

无论哪种用法，它都会在文章旁边同步生成一份 `zhihu.md`：去掉标题行（知乎的标题单独填写）、各级标题升一级、图片改用由 SVG 渲染出的 PNG（知乎不支持 SVG），可以直接粘贴到知乎编辑器中发布。同时还会生成一份发微信公众号用的 `weixin.md`：内容不变，只调整格式，图片换成占位符（在公众号编辑器中手动上传），由于公众号正文中的外链无法点击，正文里的链接改为纯文本，链接地址统一列在每个小节的末尾和参考资料中。

文章标题统一采用“XXX｜XXX”两段式；写作上让图承担更多信息、文字只负责导读，全文（不含代码）控制在 3 万字以内。如果你也想用它写博客，可以替换其中的风格档案和画图规范，改成你自己的风格。

**`vllm-official-blog-writer`：用 vLLM 官方博客的风格写英文博客。**

如果一项工作值得发到 vLLM 官方博客（vllm.ai/blog）上，就用这个 Skill。它基于官方博客仓库 `vllm-project.github.io` 中的文章，总结了官方的写作习惯：第一段直接给出结果和关键数字，接着讲问题出在哪、改了什么、收益多少、怎么使用，最后是致谢；每个数字都注明硬件、模型、并行方式、负载和 vLLM 版本，文中的 Flag 名和默认值都对照源码核实。它支持三类文章：

- **特性深度解析**：如 GPU 上的 Suffix Decoding、Elastic EP；
- **性能优化案例**：如 Kimi K3 在 MI355X 上的 AgentX 优化；
- **新模型 Day-0 支持**：如 Mistral Large 4。

它也可以把一份中文或英文草稿补全成英文博客。配图模仿官方的浅色扁平示意图（vLLM 蓝黄配色、圆角面板）和 Matplotlib 性能曲线，输出是可以直接向官方仓库提 PR 的 Jekyll Post（带 Front Matter 的 `YYYY-MM-DD-<slug>.md` 和对应的 `assets/figures/` 目录）。和上面的个人博客不同，它全程使用英文，文末也不加 AI 生成声明。

**`vllm-perf-optimize-report-writer`：把做过的性能优化写成教程，真正弄懂背后的原理。**

和 Agent 一起做性能优化时，读 Trace、改代码、跑 Benchmark 大多由 Agent 完成，一个会话下来性能上去了，但每个优化为什么有效，自己未必真正理解。做完一处或一系列优化后，告诉这个 Skill 要总结哪些优化（如“本次会话中 A/B/C/D 四处针对 DSv4.1-Flash DSpark 的性能优化”），它会结合会话历史，以及磁盘上的代码 Diff、Benchmark 日志和 Profiler Trace，写一份给自己看的中文教程。对每一处优化，教程都会讲清楚三件事：

- **Motivation**：Profile 中看到了什么现象，根因是什么，为什么需要这个优化；
- **实现**：具体是怎么做的，配有优化前后的对比图和关键代码；
- **收益**：相对基线的实测性能变化，只采用会话中实际测到的数据，理论估算会单独标注。

教程开头还会补充读懂这些优化所需的基础知识，比如相关的 vLLM Feature、模型结构和硬件原理，并且尽量用图来讲原理：每个优化的原理都画成一张能独立看懂的 SVG 图，标注、示例数值和结论直接写在图里，正文只做串联，再配上 Mermaid 图、表格和性能柱状图。和上面两个写博客的 Skill 不同，它的读者是我自己：目的不是对外分享，而是把 Agent 帮我做的事情真正变成我自己的知识，之后写博客时也可以直接拿它当素材。

### 4.8 汇报进展

**`vllm-weekly-progress-report`：生成周会的 PR 进展周报。**

每周的工作组例会上，需要按固定表格汇报自己这一周在 vLLM 上的进展。以前每次都要先翻一遍 GitHub，找出这一周提过哪些 PR，再挨个回忆进展、卡点、性能数据和下一步计划，往往要花上半个小时。这件事每周重复一次，正好适合做成 Skill。

开会前手动调用这个 Skill，它会先用脚本通过 `gh` 查询从上周二到此刻我创建的所有 PR：不限仓库（如 `vllm-project/vllm` 和 `Inferact/amd-kernels`），Draft、Open 和 Merged 都会统计，Closed 但没有合入的 PR 会被排除；更早创建、到现在仍处于 Open 的 PR 也会一并列出，保证进行中的工作不会漏报。然后结合每个 PR 的描述、Review 状态、CI 结果和最近的评论，以及 Agent 的 Memory 和任务文档，为每个 PR 起草一行英文表格，包括 Owner、PR Link、Progress this week、Current issue / blocker、Performance evidence 和 Next plan 六列，每格只写 1～2 句纯文本。其中性能数据只采用实测结果，离线模拟和估算一律不写。

材料里找不到依据的格子，它不会自己编，而是按 PR 逐个问我，并给出几个候选答案；我也可以直接让某一格或某一列留空。最后，它会在表格之后用一小段英文总结本周的工作主线和当前进展，整份文档保存在 Skill 的 `outputs/` 目录下，会上直接打开即可。

## 五、作为 vLLM Maintainer

除了开发，我还会 Review 社区的 PR。这部分有 4 个 Skill：

**`vllm-rocm-pr-review`：Review AMD/ROCm 相关 PR。**

专门用来 Review 与 AMD/ROCm 相关的 PR（如 AITER、MORI、ROCm Kernel 等改动），生成一份中文报告：先是 PR 详细总结（背景、代码改动分析、技术原理、讨论要点和风险表），然后是按严重程度排序的 Review 意见和结论，最后是标注了文件和 Diff 行号、可以直接复制到 GitHub 的英文评论，以及一段 100 词以内的英文总结。报告开头的 YAML Front Matter 记录了 PR 编号、被 Review 的 Head Commit SHA 和结论，推送到仓库后，Pingboard Dashboard 会据此展示 AI Review 的结论，并判断 PR 在 Review 之后是否又有了新的改动。

输出样例：pr-29304-review。

**`vllm-vit-cg-pr-review`：Review ViT CUDA Graph 相关 PR。**

我在维护 ViT Full CUDA Graph 的 Tracker Issue（#38175），社区里给各个多模态模型接入 Encoder CUDA Graph 的 PR 很多，同类问题会反复出现：用了已经被删掉的接口、Budget 计算的取整方向弄反、Graph 路径和 Eager 路径的数值实现不一致、忘了更新文档和 CI 测试等。这个 Skill 采集了 Tracker 中全部 PR 上我和 @Isotr0py 的 Review 评论，从中提炼出规则和 Reviewer Playbook，并对照 vLLM 最新 `main` 中的 `SupportsEncoderCudaGraph` 协议和 `EncoderCudaGraphManager` 检查 PR。报告格式与 `vllm-rocm-pr-review` 相同，还支持一句话批量 Review Tracker 中所有 Open 的 PR。

输出样例：pr-63074-review。

**`amd-kernels-pr-review`：Review amd-kernels 仓库的 PR。**

amd-kernels 是为 vLLM 在 AMD GPU 上 Day-0 支持新模型而建的 FlyDSL Kernel 库，PR 大多是新增某个 Shape 的 Kernel 或优化已有的 Kernel。Review 这类 PR 要看两方面：一是仓库自己的规则，比如只用 FlyDSL、以 `reference.py` 中的 Torch 实现作为正确性契约、所有变体都要在预热时编译、每个服务 Shape 一个 Kernel、输出不能用 Atomic Add 累加，以及文件组织、Op Entry 约定和 README 格式；二是 Kernel 本身写得好不好。这个 Skill 每次都从 PR 的 Base 分支读取最新的规则文件，先用脚本检查文件布局这类能机械判断的规则，再用 `vllm-flydsl-kernel-writer` 中积累的性能、健壮性和测量经验逐项检查 Kernel 实现，找出关键路径上多余的依赖访存、整数运算的类型、越界和无效输入的处理、流水线和 LDS 的用法等方面的不足。报告格式与 `vllm-rocm-pr-review` 相同，另外加了一张仓库规则检查表；Pingboard Dashboard 只为 amd-kernels 的 PR 展示这个 Skill 生成的报告。

输出样例：pr-109-review。

**`vllm-pr-summary`：快速了解一个 PR。**

有时只想知道某个 PR 改了什么、为什么改，并不打算 Review。这个 Skill 会生成一份 PR 分析报告，包括目的与背景、代码变更分析（含 Mermaid 图）、讨论要点和潜在风险，适合快速浏览社区 PR。

输出样例：pr-35963-summary。

> - pr-29304-review：https://github.com/shen-shanshan/vllm-dev-skills/blob/master/skills/vllm-rocm-pr-review/outputs/pr-29304-review.md
> - ViT Full CUDA Graph 的 Tracker Issue（#38175）：https://github.com/vllm-project/vllm/issues/38175
> - pr-63074-review：https://github.com/shen-shanshan/vllm-dev-skills/blob/master/skills/vllm-vit-cg-pr-review/outputs/pr-63074-review.md
> - amd-kernels：https://github.com/Inferact/amd-kernels
> - pr-109-review：https://github.com/shen-shanshan/vllm-dev-skills/blob/master/skills/amd-kernels-pr-review/outputs/pr-109-review.md
> - pr-35963-summary：https://github.com/shen-shanshan/vllm-dev-skills/blob/master/skills/vllm-pr-summary/outputs/pr-35963-summary.md

## 六、让工作流持续进化

这套工作流不是一次设计好的，而是在日常工作中一点点长出来的。平时工作中，当发现某个手动、繁琐的操作已经重复出现了 3 次及以上，就可以考虑用 `skill-creator` 把它做成 Skill，补充到工作流中，让工作流越来越自动化。

仓库本身的维护也遵循同样的思路。仓库的 `AGENTS.md` 中约定了 Agent 在新增或修改 Skill 之后必须完成的同步工作：创建 `~/.claude/skills/` 下的软链接，同时更新中英文两份 README，在 `gen_workflow.py` 中加上新 Skill 并重新生成中英文两张工作流图，最后更新这篇博客。这样，我只需要描述想要的 Skill，剩下的文档维护工作都由 Agent 按约定完成。

## 七、快速开始

推荐使用 `skills` CLI 安装（需要 Node.js）：

```bash
# 列出本仓库中可用的 Skill
npx skills add shen-shanshan/vllm-dev-skills --list

# 为 Claude Code 安装全部 Skill（用户级，~/.claude/skills）
npx skills add shen-shanshan/vllm-dev-skills -g -a claude-code -s '*' -y

# 之后更新已安装的 Skill
npx skills update -g
```

如果想在本地修改 Skill 并立即生效，也可以 Clone 仓库后把 Skill 软链接到 `~/.claude/skills/`：

```bash
for dir in /path/to/vllm-dev-skills/skills/*/; do
  name=$(basename "$dir")
  ln -sfn "$dir" ~/.claude/skills/"$name"
done
```

安装后，在 Claude Code 中用自然语言描述任务即可，如：“我想了解 vLLM 中的 EPD（Encode-Prefill-Decode）特性，请帮我总结一份技术文档。”每个 Skill 的示例 Prompt 和输出样例都可以在仓库的 README 中找到；如果只想看技术文档，直接访问项目网站即可。

> - skills：https://github.com/vercel-labs/skills
> - README：https://github.com/shen-shanshan/vllm-dev-skills/blob/master/README_zh.md
> - 项目网站：https://shen-shanshan.github.io/vllm-dev-skills/

## 八、总结

本文以工作流的视角重新介绍了 vllm-dev-skills：作为开发者，从发现问题、学习原理、设计方案、开发代码、测试验证、提交代码、撰写博客到汇报进展，每个阶段都有对应的 Skill，并且大多在开发过程中由 Agent 自动选用；作为 Maintainer，有面向 ROCm、ViT CUDA Graph 和 amd-kernels 的 Review Skill；而当新的重复操作出现时，再用 `skill-creator` 把它补进工作流。这套 Skill 记录的是我个人的环境和习惯，更值得参考的是背后的思路：把重复的工作交给 AI，把判断留给自己，并让自己做的事情被看见。

接下来，我会继续补充新的 Skill，并优化现有 Skill 的输出质量。

最后顺带一提，本文是先由我的 `vllm-technical-blog-writer` Skill 根据我口述的要点生成初稿，再由我微调完成的，它本身就是这条工作流中的一环。

## 九、参考资料

- vllm-dev-skills：https://github.com/shen-shanshan/vllm-dev-skills
- vllm-dev-skills 项目网站：https://shen-shanshan.github.io/vllm-dev-skills/
- Agent Skills：https://agentskills.io/home#why-agent-skills
- Extend Claude with skills：https://code.claude.com/docs/en/skills
- vercel-labs/skills：https://github.com/vercel-labs/skills
- vllm-technical-blog-writer Skill：https://github.com/shen-shanshan/vllm-dev-skills/tree/master/skills/vllm-technical-blog-writer

---

欢迎访问项目网站在线阅读，也欢迎感兴趣的朋友 Star、Fork，或者提 Issue 和 PR 贡献新的 Skill！

image

> - 项目网站：https://shen-shanshan.github.io/vllm-dev-skills/
