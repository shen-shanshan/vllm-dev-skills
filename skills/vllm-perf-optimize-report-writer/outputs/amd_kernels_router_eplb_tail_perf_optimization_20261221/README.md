# amd-kernels router 中 EPLB 放置的尾部优化复盘：把 top-k 之后的依赖链缩短到一次访存

> **优化对象**: `amd_kernels` 的 sqrt-softplus router top-k kernel（DeepSeek-V4.1-Flash 主模型 top-6 / 384 专家，DSpark draft top-3 / 128 专家）中可选的 EPLB 放置，MI355X（gfx950），DEP8 decode（每卡 132 / 198 行）
> **代码版本**: Inferact/amd-kernels#52 分支 `eplb-router-place` @ `687afaa`（基线：`d9bb8c7` = 初版 `dc3d30f` + benenzhu 的修复 shen-shanshan/amd-kernels#1）
> **相关 PR / 分支**: [Inferact/amd-kernels#52](https://github.com/Inferact/amd-kernels/pull/52)（本次改动 = whx-sjtu review 第 3 条）、vllm-project/vllm#75197（vLLM 侧调用）、vllm-project/vllm#75188（vLLM 自己的放置 kernel 向量化）
> **最后更新**: 2026-12-21

本文只讲 review 第 3 条里的三处改动，以及改完后测出来的「剩下的开销主要是 atomic」。三处改动是一起实现、一起测量的，**没有单独测过每一处的收益**。文中每一处的收益分析都基于汇编（ISA）对比和推理，凡是估算都标了 `（估算）`。

---

## 0. 一图看懂（TL;DR）

```mermaid
flowchart LR
    G["router GEMM kernel<br/>x · Wᵀ → partials"] --> K
    subgraph K["top-k kernel（一个 wave 负责一个 token）"]
        direction TB
        L["入口：加载 partials、bias"] --> R["6 轮 wave argmax<br/>选出 6 个专家"]
        R --> T["尾部：EPLB 放置<br/>logical id → physical slot<br/>atomic 计数 load"]
        T --> S["写出 ids / weights"]
        P1["A：replica count 随 bias 预加载<br/>每轮用 readlane 取出"]:::opt
        P3["C：record / unpadded<br/>在入口加载"]:::opt
        P2["B：32 位无符号取模"]:::opt
        P1 -.-> L
        P3 -.-> L
        P2 -.-> T
    end
    classDef opt fill:#ffe0b2,stroke:#e65100
```

| 优化 | 解决的问题 | 做法一句话 | 收益 |
|---|---|---|---|
| A. replica count 预加载 + `readlane` 选取 | top-k 结束后要先读 `replica_count[id]`，再读映射表：两次串行访存 | 每个 lane 在入口顺手读入自己负责的 6 个专家的副本数，选中专家时和权重一样用 `readlane` 取出 | 三处合计（record 关）：132 / 198 行 **+0.43 → +0.32 / +0.56 → +0.44 us/层**；record 开：**+0.84 → +0.75 / +1.17 → +1.06 us/层** |
| B. 32 位无符号取模 | `hash % rc` 用 64 位有符号取模，编译出约 100 条指令的展开和一个运行时分支 | 证明 hash < 2³²、0 < rc < 2³¹，改用 32 位 `remui` | 同上（合计） |
| C. 标量入口加载 | `record` 标志要等取模算完才发出加载 | 与 partials 一起在入口发出 | 同上（合计） |
| 剩余开销分析 | — | record 开减 record 关 = 计 load 的 atomic | atomic：132 / 198 / 1024 行约 **0.43 / 0.62 / 4.26 us/层** |

![record 开](images/record_on.svg)

> **一句话记住**：在一个只有一百多个 wave、每个 wave 都要走完同一条关键路径的小 kernel 里，**省掉一次串行的访存往返**，比省掉一百条算术指令更值钱。

---

## 1. 基础知识

### 1.1 EPLB 的「放置」做什么

MoE 的 router 选出的是**逻辑专家** id（0–383）。开启 EPLB（Expert Parallelism Load Balancer）后，热门专家会在多张卡上各放一份副本，于是每个逻辑专家对应 1 到 R+1 个**物理 slot**。每一步都要为每个 token 的每个选择决定用哪一份副本，这一步就是「放置」（placement）。vLLM 的 `eplb_map_and_record` 定义了它的语义：

$$
\text{phys} = \text{map}\big[\text{id},\ \text{hash}(t) \bmod \text{replica\_count}[\text{id}]\big],\qquad
\text{hash}(t) = (t \times 2654435769) \bmod 2^{32}
$$

- `t` 是 token 在 batch 里的行号，2654435769 = ⌊2³²/φ⌋，是 Knuth 乘法哈希的常数。同一行总选同一份副本，不同行均匀地分散到各份副本上。
- `record` 打开时，还要把每个选择计入该物理 slot 的负载 `expert_load[phys] += 1`。EPLB 之后据此重新排布专家。多个 token 会同时写同一个 slot，所以要用 **atomic add**。
- `unpadded`：只统计真实 token 的行，CUDA graph padding 出来的行不计入。

两张表都是 vLLM 的 int64 tensor：`logical_to_physical_map [E, R+1]` 和 `logical_replica_count [E]`。动态 EPLB 会原地改写它们。

**和本次优化的关系**：放置要依次读 `replica_count[id]` 和 `map[id, slot]` 两张表，中间还要算一次取模。这三步首尾相接，后一步要用前一步的结果。

### 1.2 router top-k kernel 的结构

这个 kernel 一个 workgroup 只有一个 wave（64 个 lane），负责一个 token：

```
384 个专家平均分给 64 个 lane，每个 lane 6 个连续专家（EPL = 6）：
lane 0: 专家 0..5    lane 1: 专家 6..11   ...   lane 63: 专家 378..383

1. 入口：每个 lane 读自己 6 个专家的 ksp 份 GEMM partials 和 6 个 bias
2. 算 score = sqrt(softplus(logit))，候选值 ch[i] = score + bias
3. 做 6 轮（TOPK=6）wave 内 argmax：
   - lane 内：6 个候选里取最大，记下下标 bi
   - 跨 lane：DPP 归约树求出全 wave 的最大值 vmax
   - ballot + cttz：找出持有 vmax 的最小 lane 号 win（同值时取 id 最小）
   - readlane(…, win)：从赢家 lane 取出 专家 id、权重 w 等，广播给全 wave
   - 第 k 轮的结果放在 lane k（out_id / out_w），赢家把该候选置为 -inf
4. 尾部：lane 0..5 各自持有一个选中的专家，做 EPLB 放置、写出结果
```

`v_readlane_b32 sdst, vsrc, lane` 把某一个 lane 的寄存器值读到标量寄存器，相当于「把赢家手里的数据广播出来」。这个 kernel 原本就用它取赢家的权重：先在 lane 内用 `bi` 选出对应 bias（`bsel`），再 `readlane(mv - bsel, win)`。**优化 A 就是照搬这个现成的模式。**

### 1.3 GPU 的访存是「发出后不等」，等待发生在使用时

AMD GPU 上，`buffer_load` / `global_load` 发出后 wave 继续执行，直到某条指令要用到加载结果，前面才会有一条 `s_waitcnt vmcnt(N)`，等待未完成的向量访存降到 N 个以下。这带来两个推论：

- **彼此独立的加载可以同时在路上**，总等待时间约等于一次往返延迟。
- **有依赖的加载只能串行**：第二次加载的地址依赖第一次的结果，就必须等第一次返回后才能发出。总等待 = 往返延迟 × 链长。

所以分析一个延迟受限的 kernel 时，关键是数**关键路径上有几次串行的访存往返**，而不是数总共有几次访存。

### 1.4 为什么这个 kernel 是延迟受限的

DEP8 decode 时每卡 132 / 198 行，top-k kernel 就只有 132 / 198 个 workgroup，每个只有 1 个 wave。MI355X 有 256 个 CU，所有 wave 一次就能全部铺上，不存在排队。于是：

$$
T_\text{kernel} \approx T_\text{launch} + T_\text{一个 wave 的关键路径}
$$

吞吐（带宽、ALU 利用率）在这里几乎不起作用，起作用的是单个 wave 从开始到结束要串行等待多少次。README 中这个 top-k launch 本身约 3.6 us。EPLB 放置接在它的尾部，正好加长了这条关键路径。

### 1.5 GPU 没有整数除法指令

CDNA 没有整数除法和取模的硬件指令。编译器会把 `a % b` 展开成「浮点倒数近似 + 牛顿迭代 + 乘法修正」：
- 32 位版本约 15–20 条指令；
- 64 位版本要拼出 64 位乘法，约 100 条。

LLVM 还有一个 **BypassSlowDivision** 优化：对 64 位除法先在运行时检查两个操作数的高 32 位是否都为 0。都为 0 就跳到 32 位快路径，否则走 64 位慢路径。第 4 章会看到它在旧代码里实际生效了。

---

## 2. 基线：改动前的尾部长什么样

### 2.1 代码（`d9bb8c7`）

`amd_kernels/moe/router_sqrtsoftplus_top6_h5120_e384/kernel.py` 的 `_eplb_place` 在 6 轮 argmax **之后**才被调用：

```python
def _eplb_place(out_id, keep, t, arg_map, arg_rc, arg_rec, arg_unpad, i32_stride, i32_nphys, eplb):
    valid = keep & (out_id >= 0) & (out_id < E)
    sid = valid.select(out_id, fx.Int32(0))
    ...
    rc = fx.Int32(buffer_ops.buffer_load(rcr, sid * 2, ...))          # ① 依赖 out_id 的加载
    valid = valid & (rc > 0)
    rc = valid.select(rc, fx.Int32(1))
    slot = fx.Int32(((fx.Int64(t) * fx.Int64(KNUTH)) & 0xFFFFFFFF) % fx.Int64(rc))   # ② 64 位取模
    phys = fx.Int32(buffer_ops.buffer_load(mr, (sid * i32_stride + slot) * 2, ...))  # ③ 依赖 slot 的加载
    ...
    count = (buffer_load(rr, 0, dtype=fx.Int8) != 0) & ...            # ④ record 标志此时才加载
    if eplb == 2:
        count = count & (t < buffer_load(ur, 0, ...))                  # ④ unpadded 同上
    return phys, count
```

依赖关系：

```mermaid
flowchart LR
    A["6 轮 argmax 结束<br/>lane k 得到 out_id"] --> B["① load replica_count[id]"]
    B -->|"等一次访存往返"| C["② 64 位 hash % rc<br/>（含运行时分支）"]
    C --> D["③ load map[id, slot]"]
    D -->|"再等一次访存往返"| E["atomic add load[phys]"]
    C --> F["④ load record / unpadded"]
    F --> E
    style B fill:#ffcdd2
    style C fill:#ffcdd2
    style D fill:#ffcdd2
```

**top-k 之后有两次串行的访存往返，中间夹着一段取模。**

### 2.2 review 意见

whx-sjtu 在 `kernel.py:199` 指出：132/198 行时这个 launch 是延迟受限的，这条依赖链很可能就是 EPLB 额外 +0.9/+1.3 us 的主要来源。他建议了三处便宜的改动，也就是本文的 A、B、C。

### 2.3 基线数字

测量方法：MI355X GPU 0，脚本 `data/bench_router_eplb.py`。
- 40 个 router 层录成一张 CUDA graph 回放，每层的输入和 EPLB 表各自独立，gate 是 shuffled 布局。
- 每层计时取 5 次的中位数。
- 「EPLB 开销」= `router_topk(..., eplb=...)` 减去不带 eplb 的 router，单位 us/层。

| 行数 | record 开 | record 关 |
|---:|---:|---:|
| 132 | +0.84 | +0.43 |
| 198 | +1.17 | +0.56 |
| 1024 | +4.67 | +0.57 |

来源：本会话的测量输出，汇总在 `vllm-work-files/tasks/dsv41_flash_eplb_place_vec/results/pr52_review_fixes.md`。作为参照，vLLM 自己单独的放置 kernel（已向量化，#75188）在同样条件下是 +3.36 / +3.58 us。

---

## 3. 优化 A：replica count 随 bias 预加载，用 `readlane` 选取

### 3.1 Motivation

① `load replica_count[id]` 的地址依赖 `out_id`，而 `out_id` 要等第 k 轮 argmax 结束才知道。这次加载只能放在 top-k 之后，于是成了关键路径上的第一次往返。

换个角度看：**每个 lane 负责的专家是固定的**（lane l 负责 6l..6l+5），它们的副本数和要选出哪个专家无关，可以一开始就读进来。这和 bias 完全一样：bias 也是每个 lane 先读自己 6 个专家的值，选中时再从赢家 lane 取出。

### 3.2 怎么做的

**思路**：把「选中后再去内存里查」改成「先把自己那份全部读进寄存器，选中时从赢家寄存器里取」。

```mermaid
flowchart TB
    subgraph Before["改前"]
        b1["入口：partials, bias"] --> b2["6 轮 argmax"] --> b3["load rc[out_id]"] --> b4["取模"] --> b5["load map"] --> b6["atomic"]
    end
    subgraph After["改后"]
        a1["入口：partials, bias,<br/>rc[6l..6l+5], record, unpadded"] --> a2["6 轮 argmax<br/>每轮多一个 readlane 取 rc"] --> a4["取模（32 位）"] --> a5["load map"] --> a6["atomic"]
    end
    style b3 fill:#ffcdd2
    style a1 fill:#c8e6c9
    style a2 fill:#c8e6c9
```

**① 入口预加载**（新函数 `_eplb_preload`）：

```python
def _eplb_preload(lane, epl, arg_rc, arg_rec, arg_unpad, eplb):
    # int64 tables: the low word holds the value (little endian, |value| < 2^31)
    rcr = buffer_ops.create_buffer_resource_from_addr(arg_rc, num_records_bytes=E * 8)
    v = [Vec(buffer_ops.buffer_load(rcr, lane * (2 * epl) + 4 * j, vec_width=4, dtype=fx.Int32))
         for j in range(epl // 2)]
    rcs = [fx.Int32(v[i // 2][2 * (i % 2)]) for i in range(epl)]
    ...
```

逐行解释：
- `replica_count` 是 int64。一个 lane 的 6 个专家是连续的 6 × 8 = 48 字节，正好 3 次 16 字节（dwordx4）向量加载。top-3 包每个 lane 只有 2 个专家，16 字节，1 次加载。
- 偏移以 int32 为单位：lane l 从第 `l × 12` 个 int32 开始，第 j 次加载往后再偏 `4j`。
- 每个 int64 的值只取低 32 位（小端序下排在前面），所以第 i 个专家的值是第 `i // 2` 个向量里的第 `2 × (i % 2)` 个元素。值小于 2³¹，丢掉高位不会出错。
- 实际 ISA 中编译器发现每个向量的第 4 个元素（第二个 int64 的高位）没被用到，把它缩成了 `buffer_load_dwordx3`（见 `data/isa_full_new.s`，入口处的三条 `buffer_load_dwordx3 ... offset:0/16/32`）。

**② 每轮 argmax 后用 `readlane` 取出**（与权重 `w` 完全同构）：

```python
w = fx.Int32(fx.rocdl.readlane(T.i32, (mv - bsel).bitcast(fx.Int32), win)).bitcast(fx.Float32)
if const_expr(eplb):
    rsel = rcs[0]
    for i in range_constexpr(1, EPL):
        rsel = (bi == i).select(rcs[i], rsel)       # lane 内：按 bi 选出候选专家的副本数
    out_rc = (lane == k).select(fx.Int32(fx.rocdl.readlane(T.i32, rsel, win)), out_rc)  # 广播赢家的，存到 lane k
```

- `bi` 是每个 lane 内部最大候选的下标，和选 `bsel`（bias）时用的是同一个。
- `readlane(rsel, win)` 取的是赢家 lane 的那个值，正好就是本轮选中专家的副本数。
- 第 k 轮的结果放进 lane k 的 `out_rc`，和 `out_id`、`out_w` 的约定一致。

**代价**：
- 每轮多 5 次 `v_cndmask`（select）、1 次 `v_readlane`、1 次 select，6 轮约 40 条 VALU（估算）。readlane 总数从 18 次增加到 24 次（ISA 计数）。
- 多占几个寄存器：VGPR 从 63 增加到 68（ISA 中的 `.vgpr_count`），对一个 wave/CU 的 kernel 没有占用率影响。

### 3.3 正确性

- 两个包 164 个测试全部通过，与 `eplb_place_reference`（vLLM `eplb_map_and_record` 的 torch 版本）逐位一致，覆盖 padding 行、record 开关、unpadded 计数、副本数为 0、4 副本的热点专家，以及在 CUDA graph 回放之间原地改表。
- 原地改表这一项尤其重要：预加载读的仍然是每次 launch 时的表内容，不是捕获时的快照，所以动态 EPLB 改写 `replica_count` 之后照样正确。

### 3.4 效果

三处改动没有单独测量，合计效果见第 6 章。从 ISA 看，A 去掉的是**一次完整的串行访存往返**：旧版那条 `buffer_load_dword v19`（`rc[id]`）紧跟一个 `s_waitcnt vmcnt(0)` 才能开始取模，新版尾部已经没有它了。

> **一句话记住**：bias 早就是「先全读、后挑选」，副本数照做就行。表的内容和选哪个专家无关，就不该等选完再去查。

---

## 4. 优化 B：32 位无符号取模替代 64 位有符号取模

### 4.1 Motivation

旧代码为了和 vLLM 的 Python/Triton 语义逐字对应，写成了 64 位：

```python
slot = fx.Int32(((fx.Int64(t) * fx.Int64(KNUTH)) & fx.Int64(0xFFFFFFFF)) % fx.Int64(rc))
```

64 位有符号取模（`srem i64`）没有硬件指令。旧版 ISA（`data/isa_tail_old.s`）里，最后一个 `v_readlane` 之后有一段约 110 条指令的 64 位取模展开，满屏 `v_mad_u64_u32`、`v_addc_co_u32`、`v_subb_co_u32`。

但取值范围其实很窄：
- `hash = (t × KNUTH) mod 2³²`，一定小于 2³²，32 位无符号就能装下；
- `rc` 在使用前已被限定为 0 < rc < 2³¹。

在这个范围里，**32 位无符号取模和 64 位有符号取模的结果完全相同**。

### 4.2 怎么做的

```python
KNUTH = 2654435769 - 2**32  # floor(2^32 / phi) as int32

# the hash is below 2^32 and 0 < rc < 2^31: a wrapping 32-bit multiply and an unsigned remainder
hashed = _arith.MulIOp(fx.as_ir_value(fx.Int32(t)), fx.as_ir_value(fx.Int32(KNUTH))).result
slot = fx.Int32(_arith.RemUIOp(hashed, fx.as_ir_value(rc)).result)
```

- **乘法**：32 位整数乘法（`arith.muli`）本身就是对 2³² 回绕的，所以 `t × KNUTH` 的低 32 位就是 `(t × KNUTH) mod 2³²`，不再需要 `& 0xFFFFFFFF`。KNUTH 大于 2³¹，放不进 int32 常量，就写成同一组比特的负数 `2654435769 − 2³²`；对回绕乘法来说两者完全一样。
- **取模**：用 MLIR 的 `arith.remui`（无符号）。`hashed` 的最高位可能是 1，如果按有符号数理解会被当成负数，取模结果就错了，所以必须用无符号版本。

### 4.3 一个诚实的发现：旧代码运行时其实已经走了 32 位快路径

细看旧版 ISA，这段 64 位展开前面有一个分支：

```asm
v_ashrrev_i32_e32 v2, 31, v19          ; rc 的符号扩展 = 高 32 位
v_cndmask_b32_e64 v5, 0, v2, s[6:7]
v_cmp_ne_u32_e64 s[10:11], 0, v5       ; 高 32 位 != 0 ?
s_and_saveexec_b64 s[20:21], s[10:11]
s_xor_b64 s[22:23], exec, s[20:21]
s_cbranch_execz .LBB0_3                ; 没有 lane 需要 64 位路径就整段跳过
  ... ~110 条 64 位展开 ...
s_andn2_saveexec_b64 s[20:21], s[22:23]
s_cbranch_execz .LBB0_5
  ... ~18 条 32 位快路径（v_rcp_iflag_f32 / v_mul_hi_u32 ...）...
```

这就是 1.5 节说的 BypassSlowDivision。`rc` 的高 32 位总是 0，所以运行时 exec 掩码为空，**那 110 条指令一条都没有执行**。真正执行的是：
- 符号扩展；
- 两次 exec 掩码切换和两次分支判断；
- 32 位快路径。

因此 B 的实际收益比「省掉 100 条指令」小得多，主要省下的是：
- 分支和 exec 掩码的开销（几条 SALU 加一次跳转）；
- 符号扩展和 64 位寄存器对的搬运；
- 指令缓存占用（静态代码少约 110 条；新版整个 kernel 共 963 条，旧版 1060 条，见 ISA 计数）。

新版尾部里，取模已经被编译器挪到 map load 之前、和最后一轮的权重计算交错在一起，单独看不出明显的一段。

> **常见误区**：看到 ISA 里有一大段 64 位除法展开，就以为每次都会执行。要先看它是不是在一个可能被跳过的分支里。

> **一句话记住**：先证明数值范围，再选最窄的整数类型。这里能稳定省下一个分支，但不是数量级的收益。

---

## 5. 优化 C：`record` / `unpadded` 标量在入口加载

### 5.1 Motivation

`record`（1 字节 bool）和 `unpadded`（int32）都是标量，**和 token、和选中哪个专家都无关**，但旧代码写在 `_eplb_place` 的末尾。旧版 ISA 里，`buffer_load_ubyte v3`（record）在取模算完之后才发出，然后要单独 `s_waitcnt vmcnt(1)` 等它：

```asm
buffer_load_ubyte v3, off, s[52:55], 0           ; record，取模之后才发出
v_add_lshl_u32 v1, v1, v2, 3
buffer_load_dword v1, v1, s[44:47], 0 offen      ; map
s_waitcnt vmcnt(1)                               ; 等 record
v_readfirstlane_b32 s0, v3
...
s_waitcnt vmcnt(0)                               ; 等 map
```

好在它和 map load 几乎同时发出，所以并没有多出一整次往返（两次加载同时在路上）。C 的作用主要是让尾部只剩一个等待对象，并把这次加载彻底移出关键路径。

### 5.2 怎么做的

两个标量放进 `_eplb_preload`，和 partials、bias、副本数一起在入口发出：

```python
rr = buffer_ops.create_buffer_resource_from_addr(arg_rec, num_records_bytes=1)
rec = fx.Int32(buffer_ops.buffer_load(rr, 0, vec_width=1, dtype=fx.Int8)) != 0
unpad = None
if eplb == 2:
    ur = buffer_ops.create_buffer_resource_from_addr(arg_unpad, num_records_bytes=4)
    unpad = fx.Int32(buffer_ops.buffer_load(ur, 0, vec_width=1, dtype=fx.Int32))
```

`num_records_bytes=1` 加 `Int8` 这一组是 benenzhu 在 #1 里修的：旧代码按 4 字节读 1 字节的 bool，如果它是某个大 tensor 的最后一个元素（例如 `flags[-1]`），就会多读 3 字节，越界。本次只是把这次加载的位置挪到了入口。

新版 ISA 里，`buffer_load_ubyte v33` 排在第 35 条指令左右，和 partials 的加载挨在一起。这一段本来就要等 partials 返回，record 搭便车，不增加任何等待。

---

## 6. 综合效果

### 6.1 汇编层面：尾部从两次往返变成一次

| | 改前 `d9bb8c7` | 改后 `687afaa` |
|---|---|---|
| 整个 top-k kernel 指令数（静态） | 1060 | 963 |
| 最后一个 `v_readlane` 之后的指令数（静态） | 216 | 59 |
| top-k 之后的串行访存往返 | 2（`rc[id]` → `map[id, slot]`） | 1（`map[id, slot]`） |
| 取模 | 64 位，带 BypassSlowDivision 分支 | 32 位 `remui`，无分支 |
| `record` 加载位置 | 取模之后 | 入口，与 partials 同时 |
| VGPR | 63 | 68 |

数据来自 `FLYDSL_DEBUG_DUMP_ASM=1`，变体为 `router_sqrtsoftplus_top6_e384_s5_eplb`（132 行、shuffled gate 时用的 `ksp=5`）。尾段原文见 `data/isa_tail_old.s` 和 `data/isa_tail_new.s`，导出脚本是 `data/dump_eplb.py`。

新版里，编译器把 map load 提到了最后一轮权重的 `readlane` **之前**，和权重的归一化计算重叠。尾部从 `s_waitcnt vmcnt(0)` 到 `global_atomic_add` 只剩十来条指令。

下面是关键路径的时间线示意（**不是实测**，长度只表示先后和重叠关系）：

```mermaid
gantt
    title 一个 wave 的尾部（示意，非实测）
    dateFormat x
    axisFormat %L
    section 改前
    6 轮 argmax             :a1, 0, 60
    load rc[id] 往返        :crit, a2, after a1, 25
    64 位取模（走 32 位快路径）:a3, after a2, 8
    load map + record 往返  :crit, a4, after a3, 25
    atomic + 写出           :a5, after a4, 6
    section 改后
    6 轮 argmax（多 6 个 readlane）:b1, 0, 63
    load map 往返（与最后一轮重叠）:crit, b2, 58, 25
    atomic + 写出           :b3, after b2, 6
```

### 6.2 实测：每层 EPLB 开销

同一脚本、同一 GPU。record 开：新旧两版交替各跑两轮，取平均，同一版本两轮之间最多相差 0.05 us。record 关：改后跑两轮（两轮相同到 0.01 us），改前跑一轮。

| 行数 | record 开：改前 | record 开：改后 | 变化 | record 关：改前 | record 关：改后 | 变化 |
|---:|---:|---:|---:|---:|---:|---:|
| 132 | +0.84 | **+0.75** | −0.09 | +0.43 | **+0.32** | −0.11（−26%） |
| 198 | +1.17 | **+1.06** | −0.11 | +0.56 | **+0.44** | −0.12（−21%） |
| 1024 | +4.67 | +4.73 | 持平（噪声内） | +0.57 | +0.47 | −0.10（−18%） |

![record 关](images/record_off.svg)

top-3 包（draft 层，`data/bench_router_fused.py`，record 开）：132 / 198 / 1024 行 +0.90 → +0.86、+1.30 → +1.24、+6.21 → +6.13 us/层（两轮平均）。每个 lane 只有 2 个专家，读副本数原本也只要一次，所以收益更小。

### 6.3 解读：和「省掉一次往返」对得上吗

- record 关时，三种行数都稳定省下约 **0.10–0.12 us/层**，和行数无关。这正是「关键路径上少一次串行访存往返」应有的特征：每个 wave 省同样一段延迟，而所有 wave 是并行的。
- 0.11 us 在约 2.4 GHz 下约 260 个周期，量级和一次命中 L2 或 MALL 的访存往返相当（估算）。`replica_count` 表只有 3 KB，40 层反复回放，大概率命中缓存。
- 原 review 估计这条链是「+0.9/+1.3 us 中的大头」。实测下来，映射链（record 关）在改前只占 0.43/0.56 us，**大头其实是 atomic**（见第 7 章）。所以总开销只降了约 10%。

---

## 7. 剩下的开销：计 load 的 atomic

### 7.1 怎么得出的

同一份代码，`record` 开和关的唯一区别是要不要执行 `global_atomic_add`（关的时候整段被 `s_cbranch_execz` 跳过）。两者相减就是 atomic 的代价：

| 行数 | record 开 | record 关 | atomic 部分 |
|---:|---:|---:|---:|
| 132 | +0.75 | +0.32 | **≈ 0.43** |
| 198 | +1.06 | +0.44 | **≈ 0.62** |
| 1024 | +4.73 | +0.47 | **≈ 4.26** |

（改后 `687afaa` 的数据；改前同样是 0.41 / 0.61 / 4.10，说明本次改动没有碰这部分。）

### 7.2 为什么 atomic 贵，而且随行数迅速变贵

- **atomic 在 L2 执行，同一地址只能串行。** 每个 token 选 6 个不同专家，每次选择都要对 `expert_load[phys]` 加 1。1024 行一共 6144 次 atomic，落到 392 个物理 slot 上，平均每个 slot 约 16 次；热门专家的 slot 更多。同一地址的 atomic 在 L2 里排队依次执行（估算）。
- **kernel 结束前要等所有写操作完成。** `global_atomic_add` 不返回值，wave 发出后不用等它；但 kernel 要等全部写操作对设备可见才算结束，所以排在最后的 atomic 决定了 kernel 的结束时间。
- **draft 层（top-3、128 专家、136 个 slot）更明显。** 1024 行时 3072 次 atomic 落在 136 个 slot 上，平均每个约 23 次，所以总开销（+6.1 us）比 top-6（+4.7 us）还大，虽然 atomic 总数只有一半。这一点和「同地址竞争」的解释一致（推断）。
- 132/198 行时竞争少，atomic 的代价主要是在关键路径末尾多了一次写操作，所以约 0.4–0.6 us。

> **注意**：这部分开销不是「融合进 router」带来的新成本。vLLM 单独的放置 kernel 同样要做这些 atomic，它的 +3.4 us 里也包含这一项。把放置融进 router 省掉的是一次 launch 和映射链。

### 7.3 能不能再降（后续方向，均未实现、未测量）

- **先在 workgroup 内聚合，再做全局 atomic**：一个 workgroup 处理多个 token，先在 LDS 里做直方图，每个 slot 只发一次 global atomic。代价是要改这个 kernel「一个 wave 一个 token」的结构。
- **只在 EPLB 需要统计的步骤打开 `record`**：vLLM 的 `record` 是一个设备端标志，可以在不需要统计负载的 step 关掉。这样开销就降到 record 关的 0.3–0.4 us。这是 vLLM 侧的策略问题。
- **不在线计数**：只写出 physical id，需要时再从 `topk_ids` 统计。这会把统计挪到别的 kernel，需要评估总收益。

---

## 8. 踩过的坑与被否决的方案

- **原以为 64 位取模是大头。** ISA 显示 BypassSlowDivision 已经在运行时走了 32 位快路径。B 的收益主要来自去掉分支，而不是去掉那 110 条指令。
- **原以为这条依赖链是 EPLB 开销的主体。** 用 record 开关相减，才发现 atomic 占了一半以上（132/198 行）乃至九成（1024 行）。如果当时先做这个拆分，会更早知道这次改动的收益上限大约是 0.1 us/层。
- **benchmark 要交替运行。** 收益只有 0.1 us，和噪声在同一量级，所以新旧两版交替、各跑两轮。同一版本两轮之间最多差 0.05 us，而 record 关时的差值（0.10–0.12 us）在三种行数下方向一致，结论才可信。
- **测试要能抓住回退。** 为了确认新测试真的覆盖了 `rc > 2`，临时把 kernel 里的 `rc` 钳到 2，新测试失败 21 个，再恢复。这和性能无关，但它保证了上面的优化没有悄悄改变结果。

---

## 9. 思考题

1. 为什么副本数可以预加载，而映射表 `map[id, slot]` 不能用同样的方法预加载？
2. 如果把 `KNUTH` 写成正数 `2654435769` 并用 `fx.Int32` 构造，会发生什么？为什么负数写法是对的？
3. 把 `remui` 换成 `remsi`（有符号），哪些行会算错？
4. 为什么 record 关时三种行数省下的时间几乎一样（约 0.1 us），而不是随行数增加？
5. 1024 行时 draft 层（top-3）的 atomic 总数只有主模型层（top-6）的一半，为什么开销反而更大？

<details>
<summary>参考答案</summary>

1. 一个 lane 的副本数只有 6 个 int64（48 字节），和选中谁无关，读进寄存器很便宜。映射表每个专家有 R+1 = 9 列，要读哪一列取决于 `hash(t) % rc`，而 rc 要等选中专家后才知道。全读的话每个 lane 要 6 × 9 × 8 = 432 字节，寄存器放不下，也不划算。
2. 2654435769 大于 int32 的最大值 2³¹−1，构造 int32 常量会溢出或报错。`2654435769 − 2³²` 和它的 32 位二进制完全相同，32 位回绕乘法只看比特，所以结果一样。
3. hash 的最高位为 1 的行（约一半的行号）。有符号取模会把这样的 hash 当成负数，余数为负或者与 vLLM 的结果不同，最后读到错误的列，甚至越界。
4. 每个 wave 都是少了同一段关键路径（一次访存往返），而所有 wave 并行执行，kernel 时间约等于一个 wave 的关键路径，和 wave 的个数关系不大。
5. 它的 3072 次 atomic 集中在 136 个 slot 上（每个约 23 次），主模型层的 6144 次分散在 392 个 slot 上（每个约 16 次）。同一地址的 atomic 要串行执行，单个 slot 上排的队越长，越晚结束。

</details>

---

## 附录

### A. 关键代码位置

| 文件 | 函数 / 位置 | 作用 |
|---|---|---|
| `amd_kernels/moe/router_sqrtsoftplus_top6_h5120_e384/kernel.py` | `_eplb_preload` | 入口加载副本数、`record`、`unpadded` |
| 同上 | `compile_router_topk` 的 top-k 循环 | 每轮 `rsel` 加 `readlane` 得到 `out_rc` |
| 同上 | `_eplb_place` | 32 位哈希与 `remui`，map 加载，计数条件 |
| `amd_kernels/moe/router_sqrtsoftplus_top3_h5120_e128/kernel.py` | 同上 | top-3 包，`EPL = 2`，一次 dwordx4 |
| `amd_kernels/moe/*/reference.py` | `eplb_place_reference` | 语义基准（vLLM `eplb_map_and_record`） |
| `tests/moe/router_sqrtsoftplus_top{6,3}_*/test_router.py` | `test_eplb_*` | 逐位对比、graph 回放、原地改表、4 副本 |

### B. 复现命令

```bash
cd ~/vllm/amd-kernels-eplb-router && source env.sh
# 正确性
HIP_VISIBLE_DEVICES=0 python3 -m pytest -q tests/moe/router_sqrtsoftplus_top6_h5120_e384 tests/moe/router_sqrtsoftplus_top3_h5120_e128   # 164 passed
# 性能（需要 vLLM checkout 在 rocm-dsv41-eplb-place-vec 分支上，用它的 venv）
HIP_VISIBLE_DEVICES=0 ~/vllm/vllm/.venv/bin/python data/bench_router_eplb.py --record 1   # 再跑 --record 0
HIP_VISIBLE_DEVICES=0 python3 data/bench_router_fused.py                                  # 含 top-3，不依赖 vLLM
# 汇编（用一个空的 JIT 缓存目录，否则命中缓存就不会重新编译）
FLYDSL_RUNTIME_CACHE_DIR=/tmp/fly_new FLYDSL_DEBUG_DUMP_ASM=1 FLYDSL_DUMP_DIR=/tmp/asm_new python3 data/dump_eplb.py
```

旧版本的对照：`git archive d9bb8c7 | tar -x -C /tmp/ak_old`，然后把 `/tmp/ak_old` 放到 `PYTHONPATH` 最前面。

### C. 术语表

| 术语 | 含义 |
|---|---|
| wave / lane | AMD GPU 的执行单位，一个 wave 有 64 个 lane，同步执行同一条指令 |
| `v_readlane_b32` | 读某一个 lane 的向量寄存器到标量寄存器，相当于广播 |
| DPP | Data Parallel Primitives，lane 之间直接交换数据的指令修饰，用来做 wave 内归约 |
| `s_waitcnt vmcnt(N)` | 等待未完成的向量访存降到 N 个以下 |
| exec 掩码 | 决定哪些 lane 执行当前指令；`s_cbranch_execz` 在没有 lane 活跃时跳过一段代码 |
| BypassSlowDivision | LLVM 的优化：64 位除法在运行时检查高位，能用 32 位就走快路径 |
| EPLB | Expert Parallelism Load Balancer，为热门专家复制副本并统计负载 |
| logical / physical expert | 模型里的专家编号 / 部署后的副本 slot 编号 |
| MALL | MI300/MI355 的 Infinity Cache（L2 之后、HBM 之前的一级缓存） |
