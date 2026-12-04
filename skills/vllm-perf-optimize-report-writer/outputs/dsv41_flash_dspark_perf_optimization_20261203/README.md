# DeepSeek-V4.1-Flash DSpark 性能优化复盘：draft 一步里的四处浪费（A/B/C/D）

> **优化对象**：DeepSeek-V4.1-Flash + DSpark 投机解码，8 × MI355X（gfx950），DEP8（`--data-parallel-size 8 --enable-expert-parallel`），AgentX c512 场景下的 decode 步
> **代码版本**：
>
> | 优化 | 代码 | 基线 |
> |---|---|---|
> | A | amd-kernels 分支 `fused-ep-h5120-i2304-e16-top3` @ `ff4cc4d` | upstream main `5f73434` |
> | B | vLLM 分支 `rocm-dsv41-swa-decode-meta` @ `cbfdc934fb` | upstream main `07224f2fcd` |
> | C | vLLM 分支 `rocm-dsv41-dspark-context-kv` @ `65e5aaf1b4` | upstream main `0e8c5f622f` |
> | D | vLLM 分支 `rocm-dsv41-dspark-mhc-post` @ `9388e3a895` | upstream main `62c5e884da` |
> | A+B+C+D 合入 decode profile（7.1–7.2） | vLLM `dsv41f-hold-dspark-abcd` @ `9565d59f98` + amd-kernels `local-ba58826-draft-top3` @ `f19fc85` | 同分支去掉 B/C/D：`dsv41f-hold-dspark-base` @ `8d54edb4f2` + amd-kernels `ba58826` |
> | A+B+C+D 合入 AgentX 端到端（7.3） | vLLM `dsv41f-hold-l1` @ `d4eda9b4f0` + amd-kernels `local-ba58826-draft-top3` @ `f19fc85` | `dsv41f-hold-l0` @ `702c85eb6a`（InferenceX #5323 镜像的等价代码）+ amd-kernels `ba58826` |
>
> **相关 PR**：A = [Inferact/amd-kernels#32](https://github.com/Inferact/amd-kernels/pull/32)；B = [vllm#71560](https://github.com/vllm-project/vllm/pull/71560)；C = [vllm#71581](https://github.com/vllm-project/vllm/pull/71581)（合并并替代 #68865 的 DSv4.1 部分和 #60076）；D = [vllm#71525](https://github.com/vllm-project/vllm/pull/71525)
> **原始记录**：`vllm-work-files/tasks/dsv41_flash_dspark_decode/README.md`
> **最后更新**：2026-12-04

这篇教程复盘本次会话针对 DSpark draft 的四处优化。每一处都按三个问题展开：**为什么要改**（Motivation）、**怎么改的**、**改完快了多少**（对比基线）。正文前面用较多篇幅讲 DSpark 和 DSv4.1-Flash draft layer 的原理，读懂这部分，后面四个优化都只是「在 draft 一步里找到一处多余的工作，把它去掉」。

---

## 0. 一图看懂（TL;DR）

### 0.1 四处优化落在 draft 一步的哪里

```mermaid
flowchart LR
    subgraph T["target 一步（40 层，verify 上一轮的 5 个 draft）"]
        T0["target 前<br/>eager 元数据准备"] --> T1["40 层 decoder<br/>(CUDA graph)"] --> T2["lm_head + 拒绝采样"]
    end
    subgraph D["draft 一步（DSpark，3 层）"]
        D0["draft 前<br/>eager 元数据准备"] --> D1["上下文 KV 预计算<br/>(main_proj + 3 层 wkv + 插入 cache)"] --> D2["3 层 draft decoder<br/>attn + MoE"] --> D3["末尾 hc 收拢<br/>post-mix + collapse + norm"] --> D4["draft lm_head<br/>+ Markov 采样"]
    end
    T2 --> D0
    B["B：元数据构建<br/>8 次 launch → 1~2 次<br/>draft 侧录进 graph"]
    C["C：3 个 wkv GEMM → 1 个<br/>去掉 dummy query"]
    A["A：draft MoE<br/>4 个 kernel → 1 个 fused EP"]
    DD["D：post-mix<br/>torch einsum → AITER 单 kernel"]
    B -.-> T0
    B -.-> D0
    C -.-> D1
    A -.-> D2
    DD -.-> D3
    style A fill:#ffe0b2
    style B fill:#ffe0b2
    style C fill:#ffe0b2
    style DD fill:#ffe0b2
```

### 0.2 汇总表

| 优化 | 解决的问题 | 做法（一句话） | 实测收益（相对基线） |
|---|---|---|---|
| **A** draft MoE fused EP8 | draft 的 3 层 MoE（128 专家，top-3）没有 fused kernel，回退到 4-kernel 的 MegaMoE compact 路径 | 在 amd-kernels 里给 `(8, 5120, 2304, 3)` 加一个 fused EP 包：dispatch、两个 GEMM、combine 合成一个 launch | 单层 T=160：**227.4 → 96.5 us（2.36x）**；T=5–1024 全区间 1.14–2.94x |
| **B** SWA 元数据 1~2 次 launch | 每个 SWA KV cache group 的 decode 元数据要 8 个小 kernel；draft 的 3 个 group 每步还在 graph 外 eager 重建 | 单 program 融合 kernel 推广到任意行数（两次 launch）；gfx950 上 draft 元数据更新录进 CUDA graph | 每个 group **15.3–17.2 → 4.0–6.0 us**；服务中三段合计 2452.8 → 2305.2 us（profiler） |
| **C** 上下文 KV | 3 层各算一遍 `wq_a\|wkv`（再丢掉 q 那部分）；插入 KV 还要造一个清零的 dummy query | 3 层 wkv 合成一个 GEMM；改用只插入 KV 的 op | 插入（130 行）**39.8 → 8.4 us**；上下文 KV 段 **176.1 → 104.3 us**（profiler） |
| **D** draft 末尾 post-mix | 最后一层的 post-mix 用纯 torch 的 fp32 einsum（6 个 kernel） | 改用最后一层自带的 `MHCPostOp`（ROCm 上是 AITER 单 kernel） | post-mix（160 行）**41.4 → 4.4 us（9.5x）**；draft 末尾 63.7 → 20.9 us（profiler） |

**端到端说明**：四项都做了 DEP8 服务 A/B，gsm8k 和接受长度都不变。但单项每步只省几十到几百 us，而 decode 步约 20 ms，`vllm bench serve` 吞吐的差异都落在 ±2.5% 的噪声里。

**四项合入后的 decode profile**（第 7 章；DEP8 AgentX c512，同一分支去掉四项作基线，对齐到同一 batch）：**DSpark 每步 1711.0 → 1229.8 us（−28.1%），整个 decode 步的 GPU 工作量 16425.3 → 15895.8 us（−3.2%）**，target 主体不变。

**四项合入后的 AgentX c512 3600 s**（第 7.3 节；InferenceX #5323 的 c512 配置，同机同配置只差四项，各跑一次）：总吞吐 **355,434 → 361,270 tok/s/GPU（+1.6%）**，**p90 交互性 127.0 → 134.1（+5.6%）**，p50 交互性 +4.5%，TPOT p50 −4.3%。和 ATOM #5271 的 CI 结果相比，吞吐差距从 −4.4% 缩小到 −2.8%，p90 交互性差距从 −20.0% 缩小到 −15.6%。

### 0.3 差距从哪来：vLLM 与 ATOM 每步 draft 耗时对比

![每步 draft 耗时分桶：vLLM 基线 vs ATOM](images/overview_draft_buckets.svg)

这张图是本次工作的起点。对比 vLLM 和 ATOM 在同配置下的 profile trace，draft 一步 vLLM 要 1757 us，ATOM 只要 1238 us，差 519 us。差距最大的四个桶，正好对应 A、B、C、D。

---

## 1. 基础知识

### 1.1 投机解码（speculative decoding）回顾

大模型 decode 一次只生成一个 token。每一步都要把全部权重从 HBM 读一遍，batch 不大时，GPU 大部分时间在等内存，算力闲着。投机解码的思路是：

1. 用一个**小而快的 draft 模型**先猜后面 $k$ 个 token；
2. 用**目标模型（target）**一次 forward 同时验证这 $k$ 个 token（相当于 $k+1$ 行的 prefill，比 $k$ 次 decode 便宜得多）；
3. 按拒绝采样规则接受前缀，第一个被拒的位置用 target 的分布重新采样。

衡量效果的关键指标是**接受长度（acceptance length，AL）**：每次 verify 平均产出多少个 token（含 bonus token）。本次 DEP8 配置下，gsm8k 上 AL ≈ 3.44；CI 使用合成接受率，AL 固定为 3.51。

**一个 decode 步 = target verify + draft 生成下一轮的 $k$ 个猜测。** draft 部分的耗时直接加在每一步上，所以 draft 越便宜，接受同样多的 token 就越划算。本次四个优化全部针对 draft 这半步，以及它前后的元数据准备。

> **这和本次优化的关系**：c512 下一个 decode 步约 17–20 ms，其中 draft 相关约 2 ms，即 10% 左右。这 2 ms 里有约 0.5 ms 是可以去掉的浪费。

### 1.2 DSpark：半自回归的并行 draft

DSpark 是 DeepSeek-V4.1 自带的 draft 方案。它的权重放在 target checkpoint 的 `mtp.{0,1,2}.*` 下，但**不是**经典的 MTP：DSv4.1 不支持 `--speculative-config '{"method":"mtp"}'`，配置会直接报错（`vllm/v1/worker/gpu/spec_decode/mtp/config.py`）。

DSpark 的特点是 **半自回归（semi-autoregressive）**：

```mermaid
flowchart TB
    subgraph IN["输入"]
        H["target 第 37/38/39 层的 hidden state<br/>(aux hidden states, 3 × 5120)"]
        TOK["query 块：anchor token + 4 个 noise token<br/>(noise id = 128799)"]
    end
    H --> MP["main_proj (15360→5120) + main_norm<br/>得到 main_x"]
    MP --> CKV["每个 draft 层：wkv(main_x) → kv_norm → RoPE → 写入该层 SWA cache<br/>(上下文 KV 预计算)"]
    TOK --> EMB["embedding"] --> L["3 层 draft decoder<br/>一次 forward 处理 5 个 query"]
    CKV -.->|"attention 读取"| L
    L --> HC["hc 收拢 + final norm"] --> LM["draft lm_head<br/>(全词表 129280)"]
    LM --> MK["Markov head 顺序采样 5 步<br/>每步加一个由上一个 token 决定的 bias (rank 256)"]
    MK --> OUT["5 个 draft token"]
```

和传统自回归 draft 的区别：

| | 自回归 draft（如 EAGLE / MTP） | DSpark |
|---|---|---|
| 生成 $k$ 个 token 需要的 draft forward | $k$ 次 | **1 次**（5 个 query 一起算） |
| token 之间的依赖 | 每步看到上一步的真实 token | backbone 部分不依赖；靠最后的 **Markov head** 顺序采样补上「上一个 token 是什么」的信息 |
| 上下文从哪来 | 上一步 draft 的 KV | target 最后几层的 hidden state，经 `main_proj` 投影后，**每个 draft 层各自算一份 KV** 写进自己的 SWA cache（「上下文 KV 预计算」） |

几个本次会用到的细节（`vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`）：

- **anchor-as-first-prediction**：每个请求放 $N=5$ 个 query（anchor + 4 个 noise token），每个位置预测下一个 token，所以一次产出 5 个 draft token。
- **非因果注意力**：draft 块内的 5 个 query 互相都能看见，包括「未来」的位置；再加上块之前的 128 个窗口位置。每个 query 的索引宽度是 $\mathrm{align}(128+5, 64) = 192$（`get_dspark_swa_index_width`）。
- **整步录成 FULL CUDA graph**：backbone forward 和 Markov 采样都录在一个 graph 里，但 graph 外还有一段 eager 的输入和元数据准备（见 1.5）。

> **这和本次优化的关系**：C 优化的正是「上下文 KV 预计算」这一段；D 优化的是「hc 收拢」里的 post-mix；A 优化的是 draft decoder 里的 MoE；B 优化的是 graph 外的元数据准备。

### 1.3 DSv4.1-Flash 的层结构，以及 draft layer 与 target layer 的区别

DSv4.1-Flash 的 checkpoint 一共 43 层：40 层 target 加 3 层 draft。关键参数（`config.json`）：

| 参数 | 值 | 说明 |
|---|---|---|
| `hidden_size` | 5120 | |
| `num_hidden_layers` / `num_nextn_predict_layers` | 40 / 3 | 3 层 draft = DSpark |
| `num_attention_heads` / `head_dim` / `q_lora_rank` | 64 / 512 / 1280 | MLA 风格：q 先降到 1280 维再升；kv 是单个 512 维的 latent |
| `sliding_window` | 128 | SWA 窗口 |
| `compress_ratios` | 前 40 项为 0/2/1…（target），最后 3 项为 **0** | draft 层不做 KV 压缩、没有 indexer，只用 SWA |
| `hc_mult` | 4 | mHC：4 份残差流（见下） |
| target MoE | 384 专家，top-6，`moe_intermediate_size` 2304，1 个 shared expert | |
| draft MoE | **128 专家，top-3**（`dspark_n_routed_experts` / `dspark_num_experts_per_tok`），I 2304，1 个 shared expert | 和 target 形状不同，这是 A 的根源 |
| `dspark_target_layer_ids` | [37, 38, 39] | 喂给 `main_proj` 的 target 层 |
| `dspark_markov_rank` | 256 | Markov head 的秩 |
| `vocab_size` | 129280 | |

**一个 draft layer 的内部结构**（与 target layer 共用 `DeepseekV4DecoderLayer` 代码）：

```mermaid
flowchart LR
    X["4 份残差流<br/>[T, 4, 5120]"] --> PRE["mHC pre-mix<br/>(4 份 → 1 份)"]
    PRE --> QKV["fused_wqa_wkv<br/>[5120 → 1280 + 512]"]
    QKV --> ATT["SWA 稀疏注意力<br/>(窗口 128 + 块内 5 个)"]
    ATT --> WO["wo_a / wo_b"]
    WO --> SEAM["mHC seam<br/>(post-mix 加 FFN 的 pre-mix)"]
    SEAM --> MOE["MoE：router top-3/128<br/>+ shared expert"]
    MOE --> POST["mHC post-mix<br/>(1 份 → 4 份)"]
    POST --> Y["4 份残差流"]
```

**mHC（hyper-connections）**是 DSv4 系列特有的残差结构：每层不是 1 份残差，而是 `hc_mult = 4` 份。
- 进入子层前，用 **pre-mix** 把 4 份加权合成 1 份；
- 子层输出后，用 **post-mix**（每份一个系数 `post_mix [T, 4, 1]`，再加上 4×4 的 `comb_res_mix` 对残差做混合）写回 4 份；
- 模型最后要把 4 份**收拢（collapse）**成 1 份，才能接 norm 和 lm_head。

D 优化的就是 draft 最后一层的那次 post-mix。

### 1.4 DEP8 与 EP MoE：dispatch / experts / combine

DEP8 = 8 个 data-parallel rank，attention 各算各的；MoE 层做 expert parallel（EP8），每个 rank 只放一部分专家：target 每 rank 48 个（S49 放置下是 49 个），draft 每 rank 16 个。一个 EP MoE 层要做三件事：

1. **dispatch**：把每个 token 发到它的专家所在的 rank（跨 GPU，走 xGMI）；
2. **experts**：各 rank 对收到的 token 做两次 grouped GEMM（gate_up → SwiGLU → down）；
3. **combine**：结果按路由权重发回原 rank 相加。

DEP 是**锁步**的：每层 MoE 都要等最慢的那个 rank，所以 profile 里 MoE kernel 的时间包含等待。本次分析统一用「同一 kernel 跨 8 个 rank 取最小值」（skew-free），把等待剔除掉。

vLLM 在 ROCm 上有两种 MoE 实现：
- **AITER MegaMoEV2 compact 路径**：prepare（含 dispatch）、stage1、stage2、combine，每层 **4 个 kernel**；
- **amd-kernels fused EP**：一个持久化 kernel 完成以上全部工作，每层 **1 个 kernel**。target 的 40 层已经在用它。

### 1.5 CUDA/HIP graph、eager 元数据准备与 KV cache group

**CUDA graph**（ROCm 上叫 HIP graph）可以理解成「录好的宏」：把一串 kernel launch 录下来，之后一次 `replay` 全部发出，省掉每个 kernel 的 CPU 下发开销（每次几 us）。限制是录进去的 kernel 地址、形状都固定，所以每步变化的东西（batch 内各请求的长度、块表、slot mapping），要么写进 graph 读的那些**固定地址的 buffer**，要么在 graph 外 **eager** 地算好。

attention 的 **元数据**（metadata）就是这类每步都变的数据：每个 token 的 SWA 窗口索引、长度、ragged 形式的 indptr 等。vLLM 按 **KV cache group** 组织 KV cache：同一 group 的层共享块表，每个 group 各自构建一份元数据。DSv4.1-Flash DEP8 下：
- target 侧每步在 graph 前构建 4 个 SWA group 的元数据（trace 里 target 前那段约 50 个 eager kernel）；
- draft 的 3 层分在 **3 个 group**，每步在 draft graph 前再构建 3 份（约 33 个 eager kernel）。

vLLM 有一个机制可以把 draft 的元数据构建录进 graph：attention builder 声明 `supports_draft_decode_metadata_update = True`，并实现原地更新的 `update_draft_decode_metadata`。B 用的就是这个机制。

### 1.6 MI355X 与「小 kernel」

MI355X（gfx950，CDNA4）：256 个 CU 分布在 8 个 XCD 上，HBM 带宽约 8 TB/s（实测 GEMM 内能跑到约 7.15 TB/s），8 卡之间是 xGMI 全互联。

对本次优化最重要的一点：**再小的 kernel 也有固定开销**。在 graph replay 里，一个只做几 KB 工作的 kernel 也要约 2 us，eager 下 CPU 下发还要再加几 us。所以「8 个小 kernel 合成 1~2 个」这类优化，收益基本等于「省掉的 kernel 数 × 约 2 us」，和数据量关系不大。B 和 C 都属于这一类。

### 1.7 怎么测：三种口径

| 口径 | 方法 | 优点 | 局限 |
|---|---|---|---|
| **trace 分桶（skew-free）** | torch profiler trace，同一 kernel 跨 8 rank 取最小，按功能分桶 | 能定位「浪费在哪」，能和 ATOM 对比 | profiler 会把约 2 us 的小 kernel **放大到约 4.5 us**（本次 B 的教训） |
| **graph replay 微基准** | 只跑被改动的那段，录成 CUDA graph 重放，不开 profiler | 最干净的「单项真实收益」，同时校验正确性 | 不含系统里的其它干扰 |
| **服务 A/B** | DEP8 起服务：gsm8k（准确率、AL）+ `vllm bench serve` + profile 分段 | 端到端正确性；看改动在真实步里的效果 | 每步只省几十 us 时，吞吐差异被 ±2.5% 的噪声淹没 |

> **常见误区**：只看 profiler 里的 kernel 时间去估「合并小 kernel 能省多少」，会高估一倍左右。本次 B 的第一版就因此判断失误（见第 8 章）。

---

## 2. 基线：优化前 draft 一步是什么样的

### 2.1 配置

- 硬件：8 × MI355X；模型：DeepSeek-V4.1-Flash；DEP8，`--moe-backend aiter_mega_moe --all2all-backend mori --kv-cache-dtype fp8_e4m3 --block-size 128 --max-num-seqs 128 --max-num-batched-tokens 32768`，`VLLM_ROCM_USE_AITER=1`，amd_kernels 路由（S49 专家放置）。
- DSpark：`num_speculative_tokens = 5`。
- 差距分析用的 trace：同事采集的 `vllm-work-files/profile_traces/dsv41_flash/gpu-vllm-dep8c512/traces/w600`（vLLM）和 `gpu-atom-dep8c512/traces/w600`（ATOM），AgentX c512 跑到 600 s 时各抓一个窗口；每 rank 约 22 个请求，即 draft 每 rank 约 110 行。

**贯穿全文的例子**：c512 下每 rank 约 22–33 个请求。draft 每个请求 5 行，所以 draft 每 rank **110–165 行**；target verify 每个请求 6 行，即 **130–200 行**。后文的微基准都会给出这几个行数附近的数字。

### 2.2 draft 一步的分桶（skew-free，us/步）

| 桶 | vLLM | ATOM | 差 |
|---|---:|---:|---:|
| draft MoE（3 层） | 583 | 342 | **+241** |
| draft 前 eager 准备 | 140 | 17（ATOM 在 graph 内） | **+123** |
| 上下文 KV 预计算（含 main_proj） | 150 | 55 | **+95** |
| hc 收拢 + final norm | 60 | 8 | **+52** |
| graph 后 eager 尾巴 | 35 | 3 | +32 |
| 每层 attention 输入 / 输出 GEMM | 175 | 168 | +7 |
| 稀疏注意力 + norm / rope / kv 插入 | 71 | 114 | −43（vLLM 更快） |
| draft lm_head（ATOM 含 allgather） | 235 | 231 | +4 |
| Markov 采样 | 89 | 108 | −19（vLLM 更快） |
| **合计** | **1757** | **1238** | **+519** |

来源：`vllm-work-files/tasks/dsv41_flash_dspark_decode/results/bucket_vllm.txt`、`bucket_atom.txt`（`scripts/bucket.py`）。

前四行就是 A、B、C、D。注意这张表是 **profiler 口径**，B、C 这类小 kernel 的数字偏高，实际可省的量要靠后面每章的 graph replay 微基准确认。

---

## 3. 优化 A：draft MoE 改走 fused EP8（amd-kernels）

### 3.1 Motivation：为什么需要它

**现象**：draft 的 3 层 MoE 每步 583 us（skew-free），ATOM 只要 342 us，是差距最大的一项。trace 里每个 draft MoE 层有 4 个 kernel：`megamoe_prepare_compact` → `megamoe_stage1_compact` → `megamoe_stage2_compact` → `ep_combine_intranode`。而同一个 step 里，target 的 40 层 MoE 只有一个 `moe_fused_ep8x49...` kernel。

**根因**：服务启动日志里有这样一行：

```
amd_kernels fused_ep8 off for model.layers.40.ffn.experts: expert_parallel: no shape package for (8, 5120, 2304, 3) (covered: [(8, 5120, 2304, 6)])
```

amd-kernels 的 fused EP 只覆盖 target 的形状 `(ranks=8, hidden=5120, inter=2304, top_k=6)`。draft 是 128 专家、top-3，`top_k=3` 没有对应的包，vLLM 就回退到 AITER MegaMoEV2 的 compact 路径。vLLM 这边的挂载逻辑（`akr_experts.post_load`）本来就会尝试给 draft 挂 fused EP，只是 kernel 库里没有这个形状。

**机会（估算）**：ATOM 的 draft MoE 每层约 114 us；vLLM target 的 fused EP 比 ATOM 的 small-m kernel 还快（7.07 vs 8.06 ms/步）。所以 draft 换成 fused EP 后，每层预计降到 100 us 左右，3 层每步省 250–300 us（估算）。

### 3.2 怎么做的

**思路**：沿用 amd-kernels 的规则 5（「一个服务形状一份 kernel 拷贝」），从 target 的 `fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8` 拷一份 `fused_ep_mxfp4_h5120_i2304_e16_top3_ranks8`，改形状常数，再按 draft 的行数重新扫分档。

```mermaid
flowchart LR
    subgraph BEFORE["基线：每层 4 个 kernel"]
        P["prepare<br/>(dispatch + 量化)"] --> S1["stage1<br/>GEMM1 + SwiGLU"] --> S2["stage2<br/>GEMM2"] --> CB["combine"]
    end
    subgraph AFTER["优化后：每层 1 个持久化 kernel"]
        F["dispatch → GEMM1(+clamp-SwiGLU+MXFP8 量化) → GEMM2(+路由权重)<br/>→ 每个 tile 算完立即写回 token 所在 rank → 确定性 combine"]
    end
    BEFORE -->|"新增 (8,5120,2304,3) 形状包"| AFTER
    style F fill:#ffe0b2
```

fused EP kernel 是一个持久化 kernel，每个 rank 一次 launch：
1. 前 `nd` 个 workgroup 做 dispatch：量化每个 token 的行，写进专家所在 rank 的接收区；路由记录通过远端原子计数器追加；
2. 所有 workgroup 等到 8 个 rank 的到达标志后，按专家拼出 block 表，从工作队列里取 GEMM1、GEMM2 tile；
3. GEMM2 tile 算完，立即把带路由权重的结果写回 token 所在 rank 的 inbox；
4. 最后按 slot 顺序把 3 个 slot 相加（不用原子加，结果逐位可复现）。

**关键改动**（`amd_kernels/moe/fused_ep_mxfp4_h5120_i2304_e16_top3_ranks8/`）：

```python
# kernel.py：形状常数。E 是默认的每 rank 专家数（最多 NE_MAX=63）
H, I, E, TOPK = 5120, 2304, 16, 3
# kernel 名里带上 top3，避免和 target 版本的 JIT 缓存冲突
name = (f"moe_fused_ep{world}x{epr}_top3_a8w4_h5120_i2304_bm{bm}...")
```

```python
# amd_kernels/moe/mxfp4_experts_common/host.py：注册新形状，vLLM 无需改动
_FUSED_EP = Routes(
    "expert_parallel",
    {
        (8, 5120, 2304, 6): "amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8",
        (8, 5120, 2304, 3): "amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e16_top3_ranks8",
    },
    ("ranks", "hidden", "inter", "top_k"),
)
```

**分档（tier）调整**：top-3 / 16 专家时，每个专家平均收到 $3m/16 \approx 0.19m$ 行（top-6 / 48 专家是 $0.125m$），同样的 token 数下每个专家的行更多。先用 8 卡扫了 6 个分档 × 11 个 token 数 × 2 种路由（均匀、zipf），再在 80–1024 token 上对 8 个邻近变体加扫「全部路由到一个 rank」：64 行分档在 80–640 token 的均匀和 zipf 路由下都最好，所以把它的上限从 448 提到 640，其余沿用 target 的分档。持久化 kernel 的设计、xGMI 和分档的详细解释见补充材料 [supplement_a_fused_ep8_persistent_kernel.md](supplement_a_fused_ep8_persistent_kernel.md)。

**正确性**：
- 8 卡测试对照 `reference.py`（cosine ≥ 0.99999）；
- 检查两次运行、换 token 后再跑、CUDA graph 重放都逐位一致；
- 检查 warm-up 后不再编译；
- 入口测试里加了 vLLM 实际的调用 `expert_parallel_blocker(8, 5120, 2304, 3, 16, 1024) is None`。

> **注意**：本机 GPU 2 有硬件问题。同一个调用跑两次，结果差约 1 个 bf16 ulp；单卡 experts 测试在 GPU 2 上 54/127 失败，其余卡全部通过。所以 8 卡逐位一致性测试是在「把路由到 GPU 2 专家的 route 挪到 GPU 3」的条件下通过的，PR 里也写明了这一点（详见第 8 章）。

### 3.3 效果如何

单层 benchmark：8 卡，bf16 输入，40 组不同输入的 graph replay，每个调用取 8 个 rank 的最大值，A B B A 轮次取中位数。基线是 vLLM draft 当前用的 MegaMoEV2，capacity 和 vLLM 的构造方式一致（32768）。

![优化 A：均匀路由](images/a_draft_moe.svg)

![优化 A：Zipf 路由](images/a_draft_moe_zipf.svg)

| 每 rank 行数 T | 5 | 40 | 80 | **160** | 320 | 640 | 1024 |
|---|---|---|---|---|---|---|---|
| MegaMoEV2，均匀（us） | 156.8 | 194.1 | 205.0 | **227.4** | 258.8 | 323.9 | 384.3 |
| fused EP，均匀（us） | 58.1 | 76.6 | 85.3 | **96.5** | 118.7 | 191.0 | 292.2 |
| 加速 | 2.70x | 2.53x | 2.40x | **2.36x** | 2.18x | 1.70x | 1.32x |
| 全部路由到一个 rank 时的加速 | 2.72x | 1.98x | 2.24x | 2.02x | 1.39x | 1.17x | 1.14x |

来源：`vllm-work-files/tasks/dsv41_flash_dspark_decode/results/draft_moe_fused_ep/{base_megamoe,fused_v1}.json`（`scripts/bench_draft_moe.py`）。

**解读**：c512 下 draft 每 rank 110–165 行，正好落在 2.3x 附近。按 T=160 算，3 层每步省 $3 \times (227.4-96.5) \approx 393$ us（估算），比 trace 估的 241 us 还多：trace 里基线 MegaMoE 每层 194 us，是 skew-free 口径。和 ATOM 比，fused EP 每层约 96 us，也快于 ATOM 的约 114 us。

**合入测试中的实测**（第 7 章，A/B/C/D 一起合入，按 kernel 分桶）：draft MoE（router + dispatch + experts + combine，3 层）每步 **607.3 → 307.8 us（−299.5 us）**，是四项里最大的一块。trace 里原来 MegaMoE 的 prepare / stage1 / stage2 / combine 被一个 `moe_fused_ep8x17_top3_*` kernel 取代，日志显示 draft 的 3 层 `amd_kernels fused_ep8 on 3 layers`。折成每层是约 202 → 103 us（含 router，skew-free 口径）；上面的单层 benchmark 是 227.4 → 96.5 us（T=160，不含 router，8 个 rank 取最大值），两种口径不同，所以实测 −300 us 小于按 benchmark 估算的 −393 us。

> **一句话记住**：draft 的 MoE 形状和 target 不一样，kernel 库没有对应的 fused 版本，于是悄悄回退到慢路径。补上这个形状，每层快 2 倍多。

---

## 4. 优化 B：SWA decode 元数据 8 次 launch → 1~2 次，draft 侧录进 CUDA graph

### 4.1 Motivation：为什么需要它

**现象**：trace 里每个 decode 步有两段 eager 的元数据准备：
- target 前约 50 个 kernel；
- draft 前约 33 个 kernel，其中 3 次 `_prepare_dflash_inputs`，再加 3 遍「`compare` / `fill` / `_compute_swa_indices_and_lens` / `_count_valid_row_entries` / rocprim scan / `_compact_dense_row_to_ragged` / 2 次拷贝」。

ATOM 的 draft 前准备只有 2 个 kernel，而且都在 graph 里。

**根因有两个**：
1. **每个 SWA group 的 decode 元数据要 8 个小 kernel**（ROCm 的 builder 还要额外构建 ragged 形式的索引）。vLLM 里其实已经有一个单 launch 的融合版本 `swa_decode_meta`（#63885），但它只在 `--monokernel` 下启用，而且**最多 32 行**：一个 program 要把整个 batch 放进寄存器。DEP8 c512 每 rank 130–200 行，用不上。
2. **draft 的元数据在 graph 外 eager 构建**。ROCm 的 builder 显式写了：

   ```python
   # Keep fused multi-step decode disabled until update_draft_decode_metadata()
   # also refreshes the ROCm-specific ragged SWA indices and indptrs.
   supports_draft_decode_metadata_update = False
   ```

   基类的原地更新只刷新稠密的 SWA 索引，不刷新 ROCm 多出来的 ragged 索引和 indptr，所以这个开关一直关着。

### 4.2 第一版：只把 draft 元数据录进 graph（被否决）

最直接的做法是补上 ragged 的原地刷新，打开开关，让 draft graph 把元数据更新录进去。正确性没问题：扩展的测试用 main 的代码会失败（indptr 13 个元素有 12 个不对），加上改动后通过。

但服务 A/B 的结果是：

| 每步（profiler） | main | 只录进 graph |
|---|---:|---:|
| draft 前 eager 准备 | 147.5 us，33 个 kernel | 30.1 us，6 个 kernel |
| draft graph | 1940.7 us | 2055.3 us |
| **合计** | **2088** | **2085** |

**工作只是从 graph 外挪到了 graph 内**：那 24 个小 kernel 照样要跑，GPU 时间没有省下来。

### 4.3 第二版：把单 launch 的融合 kernel 推广到任意行数

要省 GPU 时间就必须减少 kernel 数。先试了「单 program 按行块循环」，graph replay 实测：

- 原来的 8 个 kernel，每个 group 只要约 **16 us**（profiler 下看到每个约 4.5 us，被放大了一倍多）；
- 单 program 每行约 0.15–0.2 us，**超过约 80 行就比原路径慢**。

所以最终改成**多 program 并行、两次 launch**，并且不需要跨 program 同步：

```mermaid
flowchart TB
    subgraph L1["launch 1：_decode_swa_meta_kernel（每 2 行一个 program）"]
        A1["读 slot / 请求 / 序列长度 / 块表"] --> A2["写稠密窗口索引、长度、is_valid"] --> A3["写每行的 ragged 个数 counts[row]"]
    end
    subgraph L2["launch 2：_decode_swa_ragged_kernel（每 2 行一个 program）"]
        B1["offset = sum(counts[0 : 本 program 第一行])<br/>（最多 1024 个 int，读一次）"] --> B2["写 indptr"] --> B3["把本行的有效索引压缩写入 ragged 数组"]
    end
    L1 --> L2
    ONE["≤ 8 行：一个 program 两件事一起做（原来的单 launch 逻辑）"]
    style L1 fill:#ffe0b2
    style L2 fill:#ffe0b2
```

关键在第二次 launch：每个 program 自己把前面所有行的个数加起来，得到偏移。这样不需要 decoupled look-back 那种跨 program 的等待；代价是重复读一段 counts，最多 1024 个 int，可以忽略。counts 单独放一块 scratch buffer，由 builder 在 `__init__` 时分配（不能写进 indptr：前面的 program 会同时把它覆盖成累计值）。

核心代码（`vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py`）：

```python
@triton.jit(do_not_specialize=["num_tokens"])
def _decode_swa_ragged_kernel(indices_ptr, indices_stride, lens_ptr, counts_ptr,
                              ragged_ptr, indptr_ptr, num_tokens, WIDTH: tl.constexpr,
                              BLOCK: tl.constexpr, ROWS: tl.constexpr, SCAN: tl.constexpr):
    pid = tl.program_id(0)
    row0 = pid * ROWS
    offset = 0
    for i in range(0, row0, SCAN):                     # 本 program 之前所有行的个数之和
        offs = i + tl.arange(0, SCAN)
        offset += tl.sum(tl.load(counts_ptr + offs, mask=offs < row0, other=0))
    rows = row0 + tl.arange(0, ROWS)
    counts = tl.load(counts_ptr + rows, mask=rows < num_tokens, other=0)
    ends = offset + tl.cumsum(counts, axis=0)           # 本 program 各行的 indptr
    ...
    rank = tl.cumsum(keep.to(tl.int32), axis=1) - 1     # 行内第几个有效项
    tl.store(ragged_ptr + (ends - counts)[:, None] + rank, slots, mask=keep)
```

启用范围（按评审意见收窄为只在 gfx950）：

```python
def _max_rows() -> int:
    """Rows of the largest decode batch that this file builds (0: none)."""
    if _ON_GFX950:
        return sys.maxsize                                  # gfx950：所有 decode batch
    return GFX942_MAX_ROWS if monokernel_cdna3_or_4() else 0   # gfx942：保持 main 的行为
```

```python
# rocm.py：只在 gfx950 上把 draft 元数据更新录进 graph
supports_draft_decode_metadata_update = _ON_GFX950

def update_draft_decode_metadata(self, metadata: DeepseekSparseSWAMetadata) -> None:
    from vllm.models.deepseek_v41.amd.ops import swa_decode_meta

    swa_decode_meta.update(self, metadata)
```

**为什么 gfx942 不直接关掉**：main 上 gfx942 开 `--monokernel` 时本来就在用这个文件里的单 program 路径（最多 32 行，在 MI325X 上测过）。全关会让 gfx942 退步，所以 gfx942 完全保持 main 的行为：同一份代码、同样的 launch 参数。

**参数怎么定的**（graph replay 扫描）：
- tile 1/2/4/8/16/32/64 行 × 1/2/4 warps，tile 2 行、2 warps 在 6–1024 行上最稳，约 5.3–6.2 us；
- 单 program 与两次 launch 的分界：6 行时 4.0 vs 5.4 us，12 行时持平，18–30 行时单 program 反而慢（6.6–8.1 us），所以 `ONE_PROGRAM_ROWS = 8`。

**正确性**：`test_dsv41_gfx942_decode_meta.py` 把 launch 和原来的 8 个 vLLM 算子逐位比对（所有输出先填 −7 再覆盖），覆盖了：
- 最多 128 个请求（768 行）；
- 64/128 两种 block size；
- padding token、replay start、null block。

draft 的「原地更新 = 重新 build」测试也覆盖 ROCm builder。

> **补充材料**：SWA decode 元数据怎么构建、ragged 索引是什么、ROCm 为什么需要它，以及 tile / warp 的含义和调参方法，见 [supplement_b_swa_decode_metadata_and_tiling.md](supplement_b_swa_decode_metadata_and_tiling.md)。

### 4.4 效果如何

**每个 SWA group 的元数据构建**（graph replay，20 组不同 batch，5 轮中位数；计时前逐位校验）：

![优化 B：每个 SWA group](images/b_swa_meta.svg)

**DEP8 服务中的分段**（torch profiler，8 rank 中位数）：

![优化 B：服务分段](images/b_e2e_segments.svg)

| 每步 | main | 优化 B |
|---|---:|---:|
| target 前 eager 准备 | 312.8 us，50 个 kernel | 222.9 us，26 个 kernel |
| draft 前 eager 准备 | 149.1 us，33 个 kernel | 30.8 us，8 个 kernel |
| draft graph（元数据更新已挪进来） | 1990.9 us | 2051.5 us |
| 三段合计 | 2452.8 us | **2305.2 us（−148 us）** |

来源：`eplb_runs/swameta_ab/{base,pr}/traces`（`scripts/draft_prep_from_traces.py`）。

**解读**：profiler 口径的 −148 us 偏高。按 graph replay 估：每个 group 省约 10–11 us，target 4 个加 draft 3 个共 7 个 group，约 −75 us（估算）；另外每步少下发约 50 次 eager launch，省下的是 CPU 开销。gsm8k（0.9166/0.9272 vs 0.9212/0.9219）和接受长度（3.440 vs 3.433）不变；bench 吞吐在噪声内略高。

**合入测试中的实测**（第 7 章，按 kernel 分桶）：draft 前 eager 准备 **156.6 → 44.9 us**，挪进 draft graph 的 SWA 元数据 kernel **+38.5 us**，target 前 eager 准备 **238.0 → 135.2 us**；B 合计 **−176 us/步**（draft 侧 −73，target 侧 −103）。和单项 A/B 的 −148 us 是同一量级；两者都是 profiler 口径，绝对值偏高。

> **一句话记住**：把工作录进 graph 只能省 CPU 下发，省不了 GPU 时间；要省 GPU 时间，得把 8 个小 kernel 真正合成 2 个。

---

## 5. 优化 C：上下文 KV 预计算，一个 GEMM 加只插入 KV

### 5.1 Motivation：为什么需要它

**现象**：draft graph 开头的「上下文 KV」段每步 176 us（profiler，26 个 kernel），ATOM 只要 55 us（7 个 kernel）。逐个 kernel 看，vLLM 每个 draft 层都有：
- 一次激活量化，加一个 `bmm_a8w8` GEMM；
- 一个 `add_rmsnorm_quant`（kv_norm）；
- **两个 Fill**；
- 一个 `fusedDeepseekV4FullCacheKernel`。

**根因**：`precompute_and_store_context_kv` 的写法有两处浪费：

```python
for i, layer in enumerate(self.layers):
    qr_kv, _ = attn.fused_wqa_wkv(main_x)   # 算 1280+512=1792 列……
    kv = qr_kv[..., attn.q_lora_rank :]      # ……只用后 512 列
    kv = attn.kv_norm(kv)
    _insert_context_kv(attn, kv, ...)

def _insert_context_kv(...):
    dummy_q = torch.zeros((n_ctx, 64, 512), ...)          # 清零一个用不上的 query
    dummy_q_fp8 = torch.zeros_like(dummy_q, dtype=fp8)    # 再清零一个
    torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert(
        dummy_q, kv, dummy_q_fp8, ...)                    # 给 dummy q 做 norm + rope + 量化，再丢掉
```

1. **GEMM 浪费**：上下文 token 没有 query，却算了完整的 `wq_a|wkv`（1792 列），其中 1280 列 q 被丢掉。3 层就是 3 个小 GEMM、3 次激活量化。
2. **插入浪费**：融合插入 op 同时处理 Q 和 KV。为了调用它，每层要清零一个 `[T, 64, 512]` 的 bf16 dummy query 和它的 fp8 输出，op 内部还要白白对 64 个 head 做 norm 和 RoPE。

**机会**：NVIDIA 的 DSpark 早就是另一种写法：3 层 wkv 合成一个 `context_wkv_proj`（#54674 / #63063），插入用只处理 KV 的 `fused_deepseek_v4_kv_rope_insert`（#56441，ROCm 也编译）。

### 5.2 怎么做的

```mermaid
flowchart LR
    subgraph BEFORE["基线：每层各做一遍"]
        M["main_x"] --> G1["量化 + GEMM [5120→1792]"] --> S1["丢掉 q 的 1280 列"] --> N1["kv_norm"] --> Z1["清零 dummy q ×2"] --> I1["Q+KV 融合插入"]
        M --> G2["…第 2 层同上…"]
        M --> G3["…第 3 层同上…"]
    end
    subgraph AFTER["优化后"]
        M2["main_x"] --> GG["量化 + 一个 GEMM [5120→3×512]<br/>context_wkv_proj"] --> U["unbind 成 3 份 kv"] --> N2["每层 kv_norm"] --> I2["每层只插入 KV<br/>fused_deepseek_v4_kv_rope_insert"]
    end
    style GG fill:#ffe0b2
    style I2 fill:#ffe0b2
```

关键代码（`vllm/models/deepseek_v41/amd/dspark.py`）：

```python
# 3 层 wkv 叠成一个 replicated 线性层：每层一个 head_dim(512) 的 shard
self.context_wkv_proj = MergedColumnParallelLinear(
    config.hidden_size,
    [config.head_dim] * self.num_dspark_layers,
    bias=False, return_bias=False,
    quant_config=context_wkv_quant_config(vllm_config.quant_config, ...),
    prefix=maybe_prefix(prefix, "context_wkv_proj"),
    disable_tp=True,
)

# 一次 GEMM 算出所有层的 kv，再按层拆开
all_kv = self.context_wkv_proj(main_x).view(
    main_x.shape[0], self.num_dspark_layers, self.config.head_dim
)
for i, (layer, kv) in enumerate(zip(self.layers, all_kv.unbind(1), strict=True)):
    kv = layer.attn.kv_norm(kv)
    ...
    _insert_context_kv(layer.attn, kv, context_positions, slot_mapping)

def _insert_context_kv(attn, kv, positions, slot_mapping) -> None:
    cache = attn.swa_cache_layer.kv_cache
    torch.ops._C.fused_deepseek_v4_kv_rope_insert(
        kv, cache, slot_mapping, positions,
        attn.rotary_emb.cos_sin_cache, attn.swa_cache_layer.block_size,
        attn._flashinfer_fp8_kv_scale if cache.dtype == torch.float8_e4m3fn else None,
        attn.kv_mxfp8,
    )
```

**权重加载**：checkpoint 里只有每层的 `mtp.{i}.attn.wkv`，没有合并后的权重。`duplicate_context_wkv_weights` 在加载时把每层的 wkv（和 scale）多 yield 一份，标上 `shard_id = i`，加载进 `context_wkv_proj` 的第 $i$ 个 shard；每层原来的 `fused_wqa_wkv` 照常加载（draft forward 还要用）。代价是 draft wkv 多存一份，每 rank $3 \times 512 \times 5120$ 个 fp8 值，约 7.5 MiB。两个 helper 从 NVIDIA 模块挪到了 `deepseek_v4/common/spec_decode.py`，ROCm 代码就不用 import NVIDIA 模块。

**来源与协作**：这个 PR 合并了两位同事的两个 open PR：#68865 的 DSv4.1 部分（合并 wkv GEMM）和 #60076（只插入 KV）。已和作者商定，commit 里带了两人的 `Co-authored-by`。

**正确性**：
- `test_dspark_context_kv_matches_query_insert` 现在也跑 ROCm 模型的插入函数：4 种 cache 格式，eager 和 graph replay，结果和带 query 的融合 op **逐字节相同**；
- 加载和 forward 的测试也覆盖 ROCm 模型；
- 这 34 个 AMD 用例在 main 的代码上全部失败，在 PR 上全部通过。
- 拆出来的 kv 是非连续的（行步长 3 × 512）；trace 显示 `kv_norm` 能正确处理，耗时不变。

### 5.3 效果如何

**插入部分**（3 层，graph replay，per-tensor fp8 SWA cache，和服务配置一致）：

![优化 C：插入](images/c_insert.svg)

| 上下文行数 | 32 | 130 | 200 | 640 | 2048 |
|---|---:|---:|---:|---:|---:|
| dummy query + Q+KV op（us） | 23.7 | 39.8 | 53.4 | 90.5 | 231.6 |
| 只插入 KV（us） | 8.2 | 8.4 | 8.5 | 8.4 | 8.6 |

来源：`scripts/bench_ctx_kv_insert.py`，两边写入的 cache 逐字节相同。旧路径随行数线性增长，因为要处理 64 个 dummy head；新路径基本是 3 次 launch 的固定开销。

**服务中的上下文 KV 段**（DEP8，profiler）：

![优化 C：服务](images/c_e2e.svg)

| | main | 优化 C |
|---|---:|---:|
| 上下文 KV 段（rank 中位数） | 176.1 us，26 个 kernel | **104.3 us，16 个 kernel** |
| WKV GEMM（rank0） | 3 × `bmm_a8w8`，28.7 us | 1 × FlyDSL，6.3 us |
| dummy q 清零（rank0） | 6 次，31.8 us | 无 |
| 插入 kernel（rank0） | 21.4 us | 14.0 us |

来源：`eplb_runs/ctxkv_ab/{base,pr}/traces`。gsm8k 0.9318/0.9242（main 0.9348/0.9219），接受长度都是 3.442。

**合入测试中的实测**（第 7 章）：上下文 KV 段（draft graph 里第一个 mHC 之前的 kernel）**160.7 → 95.9 us（−64.8 us）**，和单项 A/B 的 −71.8 us 一致。

> **一句话记住**：上下文 token 没有 query，就不要算 q、也不要造 q；3 层同样的输入，就一次 GEMM 算完。

---

## 6. 优化 D：draft 末尾的 post-mix 改用 MHCPostOp

### 6.1 Motivation：为什么需要它

**现象**：draft 末尾「hc 收拢 + final norm」每步 60 us（9 个 kernel），ATOM 只要 8 us（2 个 kernel）。其中 6 个 kernel 是 torch 的通用运算：2 次 bf16→fp32 拷贝、一个 `Cijk_..._S_B` fp32 GEMM、一次乘法、一次加法、一次 fp32→bf16 拷贝。

**根因**：最后一层的 post-mix（见 1.3）在 ROCm DSv4.1 的 draft 里写成了纯 torch 的参考实现：

```python
def mhc_post_torch(x, residual, post_layer_mix, comb_res_mix):
    mixed_residual = torch.einsum("...ij,...ih->...jh",
                                  comb_res_mix.to(torch.float32), residual.to(torch.float32))
    post_term = post_layer_mix.to(torch.float32) * x.unsqueeze(-2).to(torch.float32)
    return (mixed_residual + post_term).to(residual.dtype)
```

而 target 模型在同一位置用的是 `MHCPostOp`（ROCm 上调 AITER 的单个 `mhc_post` kernel），NVIDIA 的 draft 用的是融合的 `mhc_post_tilelang`。只有 ROCm 的 DSv4.1 draft 用了 torch 版本。

**机会（估算）**：post-mix 本身每行只有 $4 \times 5120$ 个输出，ATOM 用一个 kernel 约 4.4 us 完成。

### 6.2 怎么做的

改动只有 3 行：直接用最后一层 decoder 自带的 `MHCPostOp`。

```diff
-        hidden_states = mhc_post_torch(hidden_states, residual, post_mix, res_mix)
+        hidden_states = self.layers[-1].mhc_post(
+            hidden_states, residual, post_mix, res_mix
+        )
```

`MHCPostOp.forward_hip` 的分发：AITER mHC 可用时（hidden 能被 256 整除、`hc_mult == 4`）走 AITER；否则走 TileLang；再不行回退到同一个 torch 参考实现。所以没有 AITER 的平台行为不变。

```mermaid
flowchart LR
    subgraph BEFORE["基线：6 个 kernel"]
        A1["bf16→fp32 ×2"] --> A2["fp32 GEMM<br/>(comb_res_mix × residual)"] --> A3["乘 post_mix"] --> A4["相加"] --> A5["fp32→bf16"]
    end
    subgraph AFTER["优化后：1 个 kernel"]
        B1["aiter::mhc_post_kernel"]
    end
    style B1 fill:#ffe0b2
```

**正确性**：
- 新增 `test_mhc_post_rocm_aiter`：在 draft 的行数下（1/5/160/640 行）把 AITER post-mix 和参考实现对比，容差 1 个 bf16 ulp。此前没有任何测试覆盖 AITER 的 post-mix；故意把 comb mix 转置后传入，测试会失败。
- 和 torch 版本相比，只有约 0.0035% 的元素差 1 个 bf16 ulp（fp32 求和顺序不同）。

### 6.3 效果如何

**post-mix 单独计时**（MI355X，graph replay，20 组输入，5 轮交替）：

![优化 D：post-mix](images/d_post_mix.svg)

| 行数 | 5 | 40 | 80 | **160** | 320 | 640 |
|---|---:|---:|---:|---:|---:|---:|
| `mhc_post_torch`（us） | 14.76 | 23.78 | 33.18 | **41.44** | 73.31 | 122.47 |
| `MHCPostOp`（us） | 2.17 | 2.79 | 3.35 | **4.36** | 6.78 | 11.30 |
| 加速 | 6.8x | 8.5x | 9.9x | **9.5x** | 10.8x | 10.8x |

来源：`scripts/bench_draft_mhc_post.py`（在 GPU 3 上运行）。

**服务中 draft 末尾整段**（post-mix + collapse + gather + norm，profiler）：

![优化 D：服务](images/d_e2e.svg)

63.7 → 20.9 us，kernel 数 9 → 4；8 个 rank 的范围：main 62.2–64.4 us，PR 19.9–21.4 us。来源：`eplb_runs/mhc_post_ab2/{base,pr}/traces`（`scripts/draft_tail_from_traces.py`）。gsm8k 三次均值两边都是 0.9259，接受长度 3.445 vs 3.449。

**合入测试中的实测**（第 7 章）：draft 末尾 **50.4 → 17.6 us（−32.8 us）**，和单项 A/B 的 −42.8 us 同一量级（合入测试里 batch 更小）。

> **一句话记住**：同一个计算，target 用了融合 kernel，draft 却还在用 torch 参考实现。统一到同一个 op，就是 10 倍。

---

## 7. 综合效果

### 7.1 合入测试怎么测

前几章的数都来自单项 A/B。为了看四项叠在一起到底省了多少，把它们合进同一个分支，和**同一分支去掉这四项**的基线在同一台机器、同一负载下各抓一次 decode profile：

| 组 | vLLM | amd-kernels |
|---|---|---|
| R1 基线 | `dsv41f-hold-dspark-base` @ `8d54edb4f2` | `ba58826`（Docker pin，无 top-3 包） |
| R2 合入 A/B/C/D | `dsv41f-hold-dspark-abcd` @ `9565d59f98`（B、C、D 三个 commit） | `local-ba58826-draft-top3` @ `f19fc85`（`ba58826` + PR #32） |

- **负载**：#5195 c512 recipe + 跨 DP prefill hold，vllm-router，不开 EPLB，`expert_plan_S49`；拒绝采样用 synthetic，接受长度固定 3.51，让两组请求推进的节奏一样；AgentX c512 agentx-fast 1200 s。
- **采样**：profiling 阶段第 600 / 690 / 780 s 各抓一个 60 步的 torch profiler 窗口（CPU+CUDA），每组 3 个窗口、约 165 个 decode-only 步。
- **口径**：和第 2 章一样，graph 内 kernel 跨 rank 取 min（skew-free），eager kernel 取 8 个 rank 的中位数；再按 kernel 名把 draft 一步切成 A/B/C/D 各自的段（脚本 `scripts/abcd_trace_compare.py`）。
- **对齐 batch**：两组窗口里的 batch 不一样（最大 rank 平均 28.7 vs 24.8 个请求），而每段耗时都随请求数增长。所以对每一段用「两组共享一个斜率、各自一个截距」的线性拟合，在同一个请求数（26）上读数。三个窗口分开对比，结论一致（DSpark −497 / −481 / −502 us）。

### 7.2 结果

![A/B/C/D 合入后各部分每步耗时](images/abcd_combined_parts.svg)

| 每步（us，对齐到最大 rank 26 个请求） | R1 基线 | R2 合入 A/B/C/D | 变化 |
|---|---:|---:|---:|
| A：draft MoE（router + dispatch + experts + combine） | 607.3 | 307.8 | **−299.5** |
| B：draft 前 eager 元数据准备 | 156.6 | 44.9 | −111.7 |
| B：挪进 draft graph 的 SWA 元数据 kernel | 0 | 38.5 | +38.5 |
| B：target 前 eager 元数据准备 | 238.0 | 135.2 | −102.8 |
| C：上下文 KV 段 | 160.7 | 95.9 | −64.8 |
| D：draft 末尾 | 50.4 | 17.6 | −32.8 |
| draft 其余（各层 attention / 共享专家 / lm_head / Markov 采样等） | 736.2 | 725.1 | −11.1 |
| **DSpark 合计** | **1711.0** | **1229.8** | **−481.2（−28.1%）** |
| target 主体（graph） | 14130.7 | 14184.7 | +54.0（噪声） |
| **整个 decode 步的 GPU 工作量（skew-free）** | **16425.3** | **15895.8** | **−529.5（−3.2%）** |

来源：`vllm-work-files/tasks/dsv41_flash_dspark_decode/results/abcd_decode_trace/`（`r1_r2.txt`、`README.md`），本目录 `data/abcd_r1_r2.txt`。

**解读**：

- **A 占了大头**：−300 us，占 DSpark 收益的六成多。
- **B 两头都省**：draft 侧净省 73 us（eager 省 112、graph 里多 39），target 侧省 103 us，合计 −176 us；后者不在 DSpark 段里，算在整个 decode 步里。
- **C、D 和单项 A/B 吻合**：−65 us 和 −33 us，与第 5、6 章的 −72 us、−43 us 同一量级。
- **整个 decode 步只省 3.2%**：DSpark 本身只占一步的约 10%，target 的 40 层才是大头（约 14 ms）。四项把 DSpark 削掉了 28%，折到整步就是 3% 左右。
- **step period 不作为结论**：每步墙钟时间从 22.8 降到 19.6 ms，但它还包含跨 rank 等待、CPU 下发和 profiler 开销，波动远大于 0.5 ms，只作参考。

> **注意**：这些是 torch profiler 口径，小 kernel 被放大（见 1.7 节），B、D 的绝对值偏高；两组都在 profiler 下测，差值可比。−3.2% 是 GPU 工作量，不能直接当成吞吐提升；端到端的实测见 7.3 节。

### 7.3 端到端：AgentX c512 3600 s

decode profile 只说明「每步省了多少 GPU 时间」，用户真正关心的是吞吐和交互性。所以又按 InferenceX #5323（vLLM 带 prefill hold 的 DEP8 c512 配置）在本机跑了两组完整的 AgentX c512 3600 s：

| 组 | vLLM | amd-kernels |
|---|---|---|
| L0 | `dsv41f-hold-l0` @ `702c85eb6a`：#5323 镜像的等价代码（amd_kernels 路由 + 跨 DP prefill hold，没有 delayer） | `ba58826` |
| L1 | `dsv41f-hold-l1` @ `d4eda9b4f0`：L0 + B + C + D 三个 commit | `local-ba58826-draft-top3`（`ba58826` + A） |

和 #5323 CI 对齐的要点（漏了任何一项，本地结果都和 CI 对不上）：

- **synthetic rejection，接受长度 3.51**：#5323 的 recipe 里写的是 `block`，但 InferenceX 跑 AgentX 吞吐测试时，会按 golden 曲线（`deepseek-v4.1-flash__dspark__native__probabilistic-block.yaml`，thinking_on、5 个 draft token）把它换成 `synthetic` + 3.51。之前本地复现 prefill hold 基线时漏了这一项，p90 只有 112，比 CI 的 130.6 低一截。
- **`agentx-harness==1.0.14`**：和 InferenceX 的 `requirements.txt` 一致，本地之前一直用的是 1.0.12；1.0.14 带有高并发下的内存和调度修复。
- 其余引擎参数、环境变量和 router 与 #5323 的 `override_dep8_c512` 逐项相同；完整 warmup（5,677 个请求）；跑满 3600 s，不开 profiler。

![AgentX c512 交互性：L0 / L1 / ATOM CI](images/abcd_agentx_c512.svg)

| c512，3600 s | Requests/s | Output tok/s/GPU | 总 tok/s/GPU | TTFT p50 / p90（s） | 交互性 p50 / p90 | TPOT p50 / p90（ms） |
|---|---:|---:|---:|---:|---:|---:|
| L0（本地 #5323 配置） | 20.25 | 2601.9 | 355,434 | 1.51 / 4.82 | 149.9 / 127.0 | 6.67 / 7.87 |
| **L1（+ A/B/C/D）** | **20.50** | **2638.1** | **361,270** | **1.50 / 4.35** | **156.6 / 134.1** | **6.38 / 7.46** |
| L1 相对 L0 | +1.2% | +1.4% | **+1.6%** | −0.7% / −9.8% | +4.5% / **+5.6%** | −4.3% / −5.2% |
| vLLM #5323 CI（参照） | 20.36 | 2616 | 约 358.3K | 1.50 / 4.50 | 151.6 / 130.6 | — |
| ATOM #5271 CI（`nightly_202611290027-perf`） | 20.89 | 2727.4 | 371,703 | 1.45 / 5.18 | 183.2 / 158.8 | 5.46 / 6.30 |

来源：`vllm-work-files/tasks/dsv41_flash_dspark_decode/results/agentx_c512_3600/`（`README.md`，`l1/try1`、`l0/try1`），脚本 `scripts/run_agentx_l1_l0.sh`。

**解读**：

- **本地基线可信**：L0 和 #5323 CI 的各项差距都在 3% 以内（p90 127.0 vs 130.6），本地数可以直接和 CI 比。
- **四项的端到端收益**：吞吐 +1.6%，p90 交互性 +5.6%，TPOT 降 4–5%。TPOT 的降幅略大于 7.2 节 GPU 工作量的 −3.2%，因为 B 还省掉了一批 eager launch 的 CPU 开销，这部分 profile 的 GPU 口径算不到。
- **和 ATOM 还差多少**：吞吐 −2.8%（之前 −4.4%），p90 交互性 −15.6%（之前 −20.0%）。剩下的差距主要在 decode 速度：TPOT p50 6.38 vs 5.46 ms，ATOM 快约 14%；TTFT 上 vLLM 反而更好（p90 4.35 vs 5.18 s）。DSpark 只占 decode 步的约 10%，要继续追 ATOM，重点要转到 target 的 40 层上。

> **注意**：两组各只跑了一次，单次 3600 s 的 p90 以前见过约 10% 的波动，+5.6% 需要重复测试确认。ATOM #5271 在 12-03 换了新镜像 `nightly_202612031117`，还没有 CI 结果（PR 描述里的本地参考值是 379,504 / p90 165.9），出了 CI 结果后差距要重算。

---

## 8. 踩过的坑与被否决的方案

1. **B 第一版「只录进 graph」**：正确但不省 GPU 时间（2088 → 2085 us）。教训是 graph 省的是 CPU 下发，不是 kernel 本身。
2. **B 的「单 program 按行块循环」**：保持一次 launch，但每行约 0.15–0.2 us 串行，超过约 80 行就比原路径慢，被两次 launch 的并行版本取代。补丁留在 `tasks/dsv41_flash_dspark_decode/swa_decode_meta_tile_loop.patch`。
3. **profiler 放大小 kernel**：profiler 下约 4.5 us 的 kernel，在 graph replay 里只有约 2 us。凡是靠「合并小 kernel」省时间的优化，都要用不开 profiler 的 graph replay 复核。
4. **按请求数分组的步周期不可信**：三轮 A/B 里，同一个指标在 D 那轮甚至显示 PR 快了 1.3 ms，远超 D 本身 43 us 的作用。这个指标反映的是 profile 窗口之间的差异（上下文长度、各 rank 的 batch），不能用来判断百 us 级的改动。
5. **GPU 2 硬件故障**：A 的 8 卡逐位一致性测试一开始失败，现象是个别 slot 差 1 ulp。逐 slot 定位发现，所有不一致都来自专家在 GPU 2 上的 slot；单卡 experts 测试在 GPU 2 上 54/127 失败、其余卡全过。这不是 kernel 问题，main 上原来的 top-6 包也一样失败。
6. **C 的查重**：动手前发现 upstream 已有 #68865、#60076、#66283、#63182 覆盖 C。按 vLLM 规则没有开重复 PR；之后由用户和作者商定，把 #68865 的 DSv4.1 部分和 #60076 合进一个新 PR，署上两位作者。
7. **E（draft graph 后的 eager 尾巴、draft 的 `_remap_kernel`）没做**：profiler 下合计约 40 us，真实约 15–20 us（约 0.1%）；`_remap_kernel` 在 A 之后很可能是 fused EP 需要的。不值得做。
8. **A/B 期间占用 GPU**：一次 A/B 启动时，在一张 GPU 上同时跑了微基准，可能影响服务启动时的显存 profiling，那一轮作废重跑。以后 A/B 期间不跑任何其他 GPU 任务。
9. **合入测试的 batch 对齐**：同一负载下，两组 profile 窗口里的 batch 也会差不少（最大 rank 平均 28.7 vs 24.8 个请求），而且单个窗口内请求数只在 3–5 个之间变化，各自拟合再外推会得出负值。改成两组共享斜率的拟合（每组一个截距）后，三个窗口分开比较的结果一致。另外 R1 的 AgentX 在第约 1020 s 因 DP2（GPU 2）的 worker 意外退出而中断，三个 profile 窗口都在此之前采完，不影响结论，但 R1 的吞吐数据作废。
10. **ATOM 的「词表切分 draft lm_head」不用抄**：它的 GEMM 167 us 加 allgather 64 us，和 vLLM 全词表的 235 us 基本持平。

---

## 9. 遗留问题与后续方向

- **合并测试**：decode profile（DSpark −28.1%，整步 GPU 工作量 −3.2%）和 AgentX c512 3600 s（吞吐 +1.6%，p90 交互性 +5.6%）都已测，见第 7 章。两组各只跑了一次，需要重复测试确认波动范围。
- **和 ATOM 的剩余差距**：吞吐 −2.8%，p90 交互性 −15.6%，主要在 decode 速度（TPOT p50 慢约 14%）。DSpark 之外，下一步要看 target 40 层的 decode 开销。
- **gfx942**：B 只在 gfx950 上启用；gfx942 上是否同样受益，需要在 MI300/MI325 上测过再决定。
- **跨 group 合并**：B 之后每个 SWA group 仍然各自 1~2 次 launch，共 7 个 group。像 NVIDIA 的 #64253 那样把同 spec 的 group 合进一次 launch，还能再省一些。
- **重叠的 open PR**：#66283、#63182 和 C 的插入部分重叠，需要和作者沟通。

---

## 附录

### A. 关键代码位置

| 优化 | 文件 | 函数 / 符号 | 作用 |
|---|---|---|---|
| A | `amd-kernels/amd_kernels/moe/fused_ep_mxfp4_h5120_i2304_e16_top3_ranks8/kernel.py` | `compile_fused`、`_dispatch_phase`、`_gemm1_tile`、`_gemm2_tile` | 一次 launch 的 EP MoE |
| A | 同目录 `host.py` | `DISPATCH`、`sized_tokens`、`ExpertParallel` | 分档选择、IPC pool、launch |
| A | `amd_kernels/moe/mxfp4_experts_common/host.py` | `_FUSED_EP` | 形状 → 包的路由表 |
| A | vLLM `vllm/models/deepseek_v41/amd/akr_experts.py` | `post_load` | 给 MegaMoE 层挂 fused EP（draft 也会尝试） |
| B | `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py` | `_decode_swa_meta_kernel`、`_decode_swa_ragged_kernel`、`launch`、`build`、`update`、`_max_rows` | 1~2 次 launch 的 SWA decode 元数据 |
| B | `vllm/models/deepseek_v41/amd/rocm.py` | `DeepseekV41ROCMAiterSparseSWAMetadataBuilder` | counts buffer、`update_draft_decode_metadata`、gfx950 开关 |
| B | `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py` | `propose`、`_prepare_graph_forward` | draft 元数据是 eager 构建还是录进 graph |
| C | `vllm/models/deepseek_v41/amd/dspark.py` | `context_wkv_proj`、`precompute_and_store_context_kv`、`_insert_context_kv`、`load_weights` | 合并 GEMM、只插入 KV |
| C | `vllm/models/deepseek_v4/common/spec_decode.py` | `duplicate_context_wkv_weights`、`context_wkv_quant_config` | 从 NVIDIA 模块挪过来的 helper |
| D | `vllm/models/deepseek_v41/amd/dspark.py` | `DSparkDeepseekV4Model.forward` | 最后一层 post-mix 改用 `mhc_post` |
| D | `vllm/model_executor/layers/mhc.py` | `MHCPostOp.forward_hip` | AITER / TileLang / torch 分发 |

### B. 复现命令

脚本都在本目录的 `scripts/` 下，原始数据在 `data/`（图表规格）和 `vllm-work-files/tasks/dsv41_flash_dspark_decode/results/`。

```bash
# A：draft MoE 单层对比（8 卡，amd-kernels 环境）
cd ~/vllm/amd-kernels && source env.sh
torchrun --nproc-per-node 8 scripts/bench_draft_moe.py --impl megamoe --out base.json
torchrun --nproc-per-node 8 scripts/bench_draft_moe.py --impl fused   --out fused.json
python3 -m pytest tests/moe/fused_ep_mxfp4_h5120_i2304_e16_top3_ranks8 -q

# B / C / D：单项微基准（vLLM 根目录下执行）
.venv/bin/python scripts/bench_swa_decode_meta.py
.venv/bin/python scripts/bench_ctx_kv_insert.py
.venv/bin/python scripts/bench_draft_mhc_post.py

# 服务 A/B（DEP8 + DSpark，gsm8k × 2 + bench × 2 + profile）
PROFILE=1 GSM8K_RUNS=2 OUT=<dir> bash scripts/run_mhc_post_ab.sh base:<base-branch> pr:<pr-branch>
python3 scripts/draft_prep_from_traces.py <dir>/pr/traces    # target/draft 准备、上下文 KV 段、draft graph
python3 scripts/draft_tail_from_traces.py <dir>/pr/traces    # draft 末尾 hc 收拢

# A+B+C+D 合入 decode profile（R1 基线 vs R2 合入；AgentX c512 + 3 个 profiler 窗口）
OUT=<dir> bash scripts/run_abcd_trace.sh \
  "r1:dsv41f-hold-dspark-base:git+https://github.com/Inferact/amd-kernels.git@ba588260923c62358a9bd621eba09004e3d8e245" \
  "r2:dsv41f-hold-dspark-abcd:/home/shashen/vllm/amd-kernels"
python3 scripts/abcd_trace_compare.py out.json r1=<dir>/r1/w600,<dir>/r1/w690,<dir>/r1/w780 \
  r2=<dir>/r2/w600,<dir>/r2/w690,<dir>/r2/w780 --at 26

# A+B+C+D 合入 AgentX c512 3600 s（先 L1 后 L0；harness 1.0.14 的运行环境）
OUT=<dir> bash scripts/run_agentx_l1_l0.sh \
  "l1:dsv41f-hold-l1:/home/shashen/vllm/amd-kernels" \
  "l0:dsv41f-hold-l0:git+https://github.com/Inferact/amd-kernels.git@ba588260923c62358a9bd621eba09004e3d8e245"

# 重新生成本文图表
for f in data/*.json; do python3 ~/.claude/skills/vllm-perf-optimize-report-writer/scripts/plot_perf.py $f images/$(basename $f .json).svg; done
```

### C. 术语表

| 术语 | 含义 |
|---|---|
| DSpark | DSv4.1 的半自回归并行 draft：一次 forward 处理 5 个 query，再用 Markov head 顺序采样 |
| draft layer | DSpark 的 3 层 decoder（第 40–42 层）：只用 SWA，MoE 128 专家 top-3 |
| 上下文 KV 预计算 | 用 target 最后几层的 hidden state，给每个 draft 层算出上下文 token 的 KV 并写入 SWA cache |
| mHC / hyper-connections | 4 份残差流；pre-mix 合成 1 份进子层，post-mix 写回 4 份，最后收拢 |
| DEP8 | 8 路 data parallel 加 8 路 expert parallel |
| skew-free | 同一 kernel 跨 rank 取最小值，剔除等待最慢 rank 的时间 |
| KV cache group | 共享块表的一组层；每个 group 各自构建 attention 元数据 |
| ragged 索引 / indptr | 每行有效索引紧凑排列的一维数组，以及每行起点的前缀和 |
| FULL CUDA graph | 把一整步（含 attention）录成一个 graph 回放 |
| AL | acceptance length，每次 verify 平均产出的 token 数 |

### D. 思考题

1. DSpark 一次 forward 就产出 5 个 draft token，为什么还需要最后的 Markov head？
2. 为什么 A 里 draft 的 MoE 会「悄悄」变慢，而不是报错？如果以后 draft 的专家数又变了，会发生什么？
3. B 的第一版把 draft 元数据录进了 CUDA graph，eager kernel 从 33 个降到 6 个，为什么每步合计时间几乎不变？
4. C 里，为什么合并后的 GEMM 只算 3 × 512 列，而原来每层要算 1792 列？
5. 一个改动在 profile 里显示每步省了 148 us，为什么不能直接说「吞吐提升 0.7%」？

<details>
<summary>参考答案</summary>

1. backbone 一次算完 5 个位置，每个位置都看不到「前面几个 draft 位置最终采样出了哪个 token」。Markov head 按顺序采样，每一步根据上一个已采样的 token 给 logits 加一个低秩（rank 256）的 bias，把 token 之间的依赖补回来，同时只增加很少的计算。
2. vLLM 的挂载逻辑会先问 kernel 库「这个形状有没有 fused 版本」，没有就记一条 info 日志，回退到 AITER MegaMoEV2，功能完全正确，只是慢。如果 draft 的专家数变了（例如每 rank 不是 16 个），只要 top-k 还是 3、每 rank 专家数不超过 63，这个包仍然能用（`epr` 是参数）；top-k 或 hidden 变了，就会再次回退，需要再加一个形状包。
3. 那 24 个小 kernel 只是从 graph 外挪到了 graph 内，GPU 上照样一个一个执行，每个约 2 us；graph 省掉的只是 CPU 下发的开销。要省 GPU 时间，必须减少 kernel 数，也就是第二版的融合 kernel。
4. 上下文 token 只需要 KV，不需要 query。原来每层调用的是 `wq_a|wkv` 合在一起的线性层，会把 q 的 1280 列也算出来再丢掉；合并后的 `context_wkv_proj` 只包含 3 层的 wkv，每层 512 列。
5. 一是 profiler 会放大小 kernel 的耗时（本次约 2 倍）；二是服务里的步时间还受 DP 锁步、上下文长度、batch 组成等影响，百 us 级的变化落在 ±2.5% 的 bench 噪声里。单项收益要用 graph replay 微基准确认，端到端收益要靠更长、更多次的合并测试（如 AgentX 3600 s）来确认。

</details>
