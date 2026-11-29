# rules

## Code
These rules apply to every problem, including sorting problems. Implement the computation in your own kernel; Run and Submit reject prohibited code.

Triton: tl.sort and tl.topk are prohibited. Implement sorting and selection with your own comparisons.
Python kernels: PyTorch imports and operations are prohibited; use the input and output tensors supplied to solution().
CUDA: Thrust, std::sort, std::stable_sort and qsort are prohibited.
Python kernels must not use dynamic code execution, file access or external processes.
Evaluations

Each Run and Submit has 5 minutes (10 minutes for fp8-moe-training-example-v1) for compilation, correctness checks and benchmark; waiting for a GPU does not count. Each evaluation has 32 GiB of memory, and code is limited to 524,288 characters.

## Languages: CUDA C++, Triton and CuTe DSL, on H20.

# Grouped GEMM + SwiGLU 反向融合：计算 dP 与 dU

[preliminary-round](https://competition.iquestlab.com/contests/preliminary-round) · Problem A

Contest base points

**1000**

Maximum points

**1500**

Equally scored cases

**8**

**Hard**

> 目标 GPU：**H20**。本题考察 MoE 反向中 FC2 输入梯度与 SwiGLU 反向的单 kernel 融合。

### 任务

输入 token 已按专家排列。请在一个 GPU 计算 kernel 中完成各专家 FC2 的输入梯度 GEMM 与 SwiGLU 反向，写入两块独立的 dP、dU 输出。不计算权重梯度或 FC1 输入梯度。



专家 e 对应 `lo=cu_seqlens[e]`、`hi=cu_seqlens[e+1]`：
```text
D_e = dy[lo:hi] @ wd[e].T
S   = sigmoid(p[lo:hi])
V   = p[lo:hi] * S
dp[lo:hi] = D_e * u[lo:hi] * (S + V * (1-S))
du[lo:hi] = D_e * V

```

`@` 是矩阵乘，`*` 是逐元素乘。输入和输出使用 BF16；GEMM 使用 FP32 累加，后处理使用 FP32，中间 D、S、V 不额外舍入至 BF16，最终输出再舍入。

### 接口

提交语言支持 CUDA C++、Triton 和 CuTe DSL。所有张量位于同一 CUDA 设备，连续存储：
```text
dy          BF16 [M,H]       row-major
wd          BF16 [E,I,H]     各专家独立权重，row-major
p, u        BF16 [M,I]       两个独立输入
cu_seqlens  int32 [E+1]      GPU 专家累计行偏移
dp, du      BF16 [M,I]       两个独立、预分配的输出

```
```cpp
extern "C" void solution(
    const __nv_bfloat16* dy, const __nv_bfloat16* wd,
    const __nv_bfloat16* p, const __nv_bfloat16* u,
    const int* cu_seqlens,
    __nv_bfloat16* dp, __nv_bfloat16* du,
    int m, int h, int i, int e);

```
```python
def solution(dy, wd, p, u, cu_seqlens, dp, du,
             m: int, h: int, i: int, e: int):
    ...

```

`cu_seqlens[0]=0`、`cu_seqlens[E]=M`，偏移单调不减。允许空专家、单行专家、不对齐边界以及 M=0。输入只读，输入与输出、两个输出之间均不别名。不能假定专家长度相等。

### 融合要求

- 每次非空调用只启动一个计算 kernel；空输入可不启动 kernel。
- GEMM 的 D 及其部分结果只在片上保存，禁止全局 D workspace、把输出当中间缓存或对输出做部分结果原子累加。
- 禁止把 GPU 专家偏移复制到 CPU 后逐专家启动。
- 全部数据相关计算和输出写回须在当次调用内完成。即使 `cu_seqlens` 在相邻样本间取值相同，由它派生的专家分段和调度也须在当次调用的计算 kernel 内生成。允许跨调用复用仅由公开形状、题目常量、张量地址或 stride 决定的描述信息。
- 数值通过后仍须满足融合要求，主办方通过源码和 GPU launch 复核。

实现可以把一个 `D` tile 的 FP32 累加结果留在片上，在同一 kernel 的 epilogue 读取对应的 `p/u`，计算 `S/V` 和梯度，再将最终的 BF16 `dp/du` 写入评测器预分配的输出。

### 性能用例

固定单卡 32 个本地专家，使用两组矩阵尺寸：尺寸组 A 的 H/I=1536/1536，尺寸组 B 的 H/I=3072/2560。激活函数为 SwiGLU，本题不涉及跨卡路由。

| **尺寸组** | **H** | **I** | **专家分布** | **平均 tokens/专家** | **M** |
| :------ | ----: | ----: | :------- | ---------------: | ----: |
| A       |  1536 |  1536 | 接近均匀     |              256 |  8192 |
| A       |  1536 |  1536 | 接近均匀     |             2048 | 65536 |
| A       |  1536 |  1536 | 严重倾斜     |              256 |  8192 |
| A       |  1536 |  1536 | 严重倾斜     |             2048 | 65536 |
| B       |  3072 |  2560 | 接近均匀     |              256 |  8192 |
| B       |  3072 |  2560 | 接近均匀     |             2048 | 65536 |
| B       |  3072 |  2560 | 严重倾斜     |              256 |  8192 |
| B       |  3072 |  2560 | 严重倾斜     |             2048 | 65536 |

接近均匀：各专家长度在平均值约 ±10% 内波动，精确保持总行数。严重倾斜：4 个热专家承载 floor(80%×M) 行，4 个空专家，4 个专家长度为 1/7/17/63，其余专家分配剩余行；专家顺序随机打乱。

### 正确性

评测器将实际 BF16 输入提升至 FP64，逐专家计算数学参考，最终舍入 BF16。dP、dU 的全部元素均须满足：
```text
abs(actual-reference) <= 0.01 + 0.01*abs(reference)

```

同时检查输出 shape、BF16 dtype、连续布局和有限值。额外检查输入不可变与结构性零梯度：零权重列、预置零 dY 行应输出零；P=0 时 dU=0，U=0 时 dP=0。



另有两组 H/I × 12 类边界 × 2 个种子共 48 个不计时的精度用例，覆盖空输入、空专家、单行、尾块、单热专家、四类零分支、饱和 gate、不同数值尺度、点积抵消和专家排列；每个性能 case 还会检查两组不同数值与不同专家偏移的输入。只对八个性能用例计时，附加检查不计性能分，任一正确性检查失败均不得分。

### 计时与排名

每个性能用例在预热后采集 100 个 GPU 时间样本，取中位数作为实测耗时。CUDA Event 测量一次提交调用的 GPU 时间跨度，覆盖 GEMM、SwiGLU 反向及 `dp/du` 写回。输入生成、数学参考、输出预分配、编译、预热和排队不计时。



各用例的计分基准 `baselineMs` 由主办方测定并公布为固定值，计分方式见下节。

### 计分

本题基础分为 **1000 分**，上限 **1500 分**。八个性能用例各分配 `1000/8=125` 基础分，单个用例上限为 `187.5` 分。



对第 `t` 个计分 case（`t=1,...,N`），先计算该 case 的得分，再求和得到本题总分：
```text
score_t = totalPoints / N * min(1.5, baselineMs_t / runTime_t)
score = Σ score_t

```

- `totalPoints`：本题基础总分，本题为 `1000`。
- `N`：参与计分的 case 数，本题为 `8`；额外的正确性检查不参与计分。
- `baselineMs_t`：主办方公布的第 `t` 个 case 的固定计分基准，单位为毫秒。
- `runTime_t`：本次提交在同一个 case 上的实测 GPU 耗时中位数，单位为毫秒。

各 case 等权分配基础分。代入本题参数，并令 `b_i = baselineMs_i`、`t_i = runTime_i`，最终分数的等价公式为：
```text
Score = round_half_up((1000 / 8) * Σ_i min(1.5, b_i / t_i), 4)

```

`b_i / t_i` 表示第 i 个用例的加速比。先对每个用例的加速比封顶为 1.5，再按相同预算相加；`round_half_up(..., 4)` 表示最后只四舍五入一次，保留 4 位小数。所有用例均与基准同速时得 1000 分，均达到 1.5 倍加速时得 1500 分。

### 样例

Run 使用尺寸组 A 的 H/I，三个专家分别有 1、0、2 行，`cu_seqlens=[0,1,1,3]`。输出的每一行使用其所属专家的 Wd，空专家不产生输出行。样例不计入性能成绩。

### 参考实现

下面是完整的非融合 PyTorch 参考实现，逐专家直算，用于理解数学定义。它在调用内完成全部计算，但不满足上面的单 kernel 融合要求，也不满足性能要求，不能原样提交。
```python
import torch


def solution(dy, wd, p, u, cu_seqlens, dp, du,
             m: int, h: int, i: int, e: int):
    offsets = cu_seqlens.cpu().tolist()
    for expert, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
        if lo == hi:
            continue
        d = dy[lo:hi].float() @ wd[expert].float().T
        gate, up = p[lo:hi].float(), u[lo:hi].float()
        s = gate.sigmoid()
        v = gate * s
        dp[lo:hi].copy_((d * up * (s + v * (1-s))).bfloat16())
        du[lo:hi].copy_((d * v).bfloat16())
```

# Sink Attention：基于 FA3 融合 8 个 Sink Token

[preliminary-round](https://competition.iquestlab.com/contests/preliminary-round) · Problem B

Contest base points

**1000**

Maximum points

**1500**

Equally scored cases

**6**

**Expert**

## Sink Attention：8 个 Sink Token 的前向计算

> 目标 GPU：**H20**。本题只评测前向，考察 sink token 融入变长 causal attention 的计算与融合。

### 任务

将 8 个 sink token 融入 causal、变长序列的 attention 前向计算。每个 KV head 有 8 个额外的 sink key，所有序列共享；sink 始终可见，value 为零。

对 query head $h$，使用 KV head $g(h) = h // (H_q / H_{kv})$。序列内 query $i$ 只能访问普通 key 中满足 $j \leq i + L_k - L_q$ 的位置，即右下对齐 causal mask。令

$$
A_{ij}=\frac{q_i^T k_j}{\sqrt{D}},
\qquad
T_{ir}=\frac{q_i^T k_{\mathrm{sink},r}}{\sqrt{D}},
\qquad r=0,\ldots,7.
$$

需要计算：

$$
Z_i=\sum_{j\,\mathrm{visible}}e^{A_{ij}}
+\sum_{r=0}^{7}e^{T_{ir}},
\qquad
O_i=\frac{\sum_{j\,\mathrm{visible}}e^{A_{ij}}v_j}{Z_i},
\qquad
\mathrm{LSE}_i=\log Z_i.
$$

LSE 使用自然对数。sink 恒可见，因此分母永不为零：没有可见普通 key 时，O 为零，LSE 由 8 个 sink 分数计算。本题不涉及 dropout、softcap 与 backward。

### 接口

```cpp
#include <cuda_bf16.h>
extern "C" void solution(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sink_key, const int* cu_seqlens_q, const int* cu_seqlens_k,
    __nv_bfloat16* out, float* lse,
    int batch, int total_q, int total_k, int hq, int hkv, int d,
    int max_seqlen_q, int max_seqlen_k);
```

```python
def solution(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse,
             batch: int, total_q: int, total_k: int, hq: int, hkv: int, d: int,
             max_seqlen_q: int, max_seqlen_k: int):
    ...
```

评测器预分配 `out`、`lse`，实现必须原地写满全部元素，不返回新张量。参数顺序为输入、输出、32-bit 标量。输入只读，所有张量位于同一 CUDA 设备、连续且互不别名。

| 张量 | 形状 | dtype |
| :--- | :--- | :--- |
| `q` | `[total_q, Hq, D]` | BF16 |
| `k / v` | `[total_k, Hkv, D]` | BF16 |
| `sink_key` | `[Hkv, 8, D]` | BF16 |
| `cu_seqlens_q / cu_seqlens_k` | `[batch + 1]` | int32 |
| `out` | `[total_q, Hq, D]` | BF16 |
| `lse` | `[Hq, total_q]` | FP32 |

`batch` 为序列数；`cu_seqlens` 给出各序列在 packed 张量中的起止位置，`total_q/total_k` 为 packed token 总数，`max_seqlen_q/k` 为对应最大序列长度。Hq 能被 Hkv 整除，支持 MHA、GQA、MQA；D 为 64、128 或 256。规模约束：单序列长度不超过 8192，`batch <= 64`，单次调用的 Q/K token 总数各不超过 8192，`Hq <= 48`、`Hkv <= 8`；允许单条序列为空、K 总数为零。

允许平台支持的 CUDA C++、Triton 和 CuTe DSL 提交，遵守平台全局限制：不得使用 PyTorch 计算、动态导入/执行、文件与子进程调用、Thrust，或被禁用的排序/TopK 接口。

### 正确性

评测器以实际输入值计算 FP32 数学参考（完整实现见题目末尾），再将 `out` 转换为 BF16、`lse` 保持 FP32。每个元素使用固定阈值检查：

```text
abs(out - out_ref) <= 5e-3 + 2e-2 * abs(out_ref)
abs(lse - lse_ref) <= 1e-3 + 1e-3 * abs(lse_ref)
```

阈值不随实现精度放宽。输出的 shape、dtype 和连续布局必须符合接口，且元素均为有限值。任一用例精度不达标，提交判定失败，不进入有效排名。

### 性能用例

Submit 共检查十二个场景：下面六个性能用例，加六个只判正确性的边界场景。边界检查覆盖空 KV、零 sink key、强 sink、零 Q/零分数、变长与尾块，以及 MHA/GQA/MQA head 映射；任一失败均使整次提交无效。全部通过后，只对六个性能用例计时，边界场景不产生性能分。

六个性能用例均固定 Hq/Hkv=48/8、8 个 sink key，sink 强度为 1；每组 Q/K 长度相同：

| **用例** | **D** | **Q/K 长度列表** |
| :--- | ---: | :--- |
| `prefill_b64_s128_d64` | 64 | [128] × 64 |
| `prefill_b64_short_varlen_d64` | 64 | [63, 65, 191, 193] × 16 |
| `prefill_b1_s4096_d128` | 128 | [4096] |
| `prefill_b1_s8192_d128` | 128 | [8192] |
| `prefill_b1_s4097_d256` | 256 | [4097] |
| `prefill_b1_s8191_d256` | 256 | [8191] |

表中 × n 表示将长度列表依次重复 n 次；两组 D=64 用例均为 64 条序列、8192 个 token，继续使用 packed varlen 接口。D=64 的短序列组合考察 sink 融合与减少中间张量读写的收益，并覆盖规则长度和非对齐尾块；D=128/256 的四组长序列考察 attention 吞吐。

### 计时与排名

每个性能用例在预热后采集 100 个 GPU 时间样本，取中位数作为实测耗时。CUDA Event 测量一次提交调用的 GPU 时间跨度，覆盖普通 attention、sink 计算、结果合并及两路输出写回。输入生成、数学参考、输出预分配、编译、预热和排队不计时。不提供额外的输入转换或预处理接口。

评测器只预分配 `out/lse`。融合实现可以把 sink 分数纳入 online softmax 的归一化统计量，输出分子仍只累加普通 value 的贡献。分两步时可以暂存普通 attention 的输出与 LSE，再与 sink 的 LSE 合并。没有可见普通 key 的行直接写零输出和 sink 的 LSE。

实现自行管理所需的 workspace，可在预热时按容量分配，并跨调用复用存储和仅由公开形状、题目常量、张量地址或 stride 决定的描述信息。由 `cu_seqlens_q/cu_seqlens_k` 等设备输入内容派生的序列调度和 attention 中间值须在当次调用内生成，即使相关字段在相邻样本间取值相同。GPU 上的 workspace 初始化和中间数据读写均计时。

各用例的计分基准 `baselineMs` 由主办方测定并公布为固定值，计分方式见下节。

### 计分

本题基础分为 **1000 分**，上限 **1500 分**。六个性能用例各分配 `1000/6` 基础分（约 166.67 分），单个用例上限为 `250` 分。

对第 `t` 个计分 case（`t=1,...,N`），先计算该 case 的得分，再求和得到本题总分：

```text
score_t = totalPoints / N * min(1.5, baselineMs_t / runTime_t)
score = Σ score_t
```

- `totalPoints`：本题基础总分，本题为 `1000`。
- `N`：参与计分的 case 数，本题为 `6`；额外的正确性检查不参与计分。
- `baselineMs_t`：主办方公布的第 `t` 个 case 的固定计分基准，单位为毫秒。
- `runTime_t`：本次提交在同一个 case 上的实测 GPU 耗时中位数，单位为毫秒。

各 case 等权分配基础分。代入本题参数，并令 `b_i = baselineMs_i`、`t_i = runTime_i`，最终分数的等价公式为：

```text
Score = round_half_up((1000 / 6) * Σ_i min(1.5, b_i / t_i), 4)
```

`b_i / t_i` 表示第 i 个用例的加速比。先对每个用例的加速比封顶为 1.5，再按相同预算相加；`round_half_up(..., 4)` 表示最后只四舍五入一次，保留 4 位小数。所有用例均与基准同速时得 1000 分，均达到 1.5 倍加速时得 1500 分。计算时使用精确的 `1000/6`，不提前舍入为 166.67。

### 样例

Run 只检查样例，不计入成绩。手算例子：Q、K、sink key 全零，某序列两个普通 KV 的 value 分别为全 1、全 3。第一个 causal query 可见 1 个普通 key 加 8 个 sink，共 9 个相等分数，输出各元素为 1/9、LSE 为 log(9)；第二个 query 可见 2 个普通 key，输出各元素为 (1+3)/10 = 4/10、LSE 为 log(10)。

### 参考实现

下面是完整的 PyTorch FP32 参考实现，逐序列、逐 head 直算，包含变长序列、右下对齐 causal mask、GQA 映射和 8 个 sink key，用于理解数值语义。它不满足性能要求，且 PyTorch 代码不能作为实现直接提交。

```python
import math

import torch


@torch.inference_mode()
def solution(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse,
             batch, total_q, total_k, hq, hkv, d,
             max_seqlen_q, max_seqlen_k):
    group = hq // hkv
    scale = 1.0 / math.sqrt(d)
    cq, ck = cu_seqlens_q.cpu().tolist(), cu_seqlens_k.cpu().tolist()
    for qs, qe, ks, ke in zip(cq[:-1], cq[1:], ck[:-1], ck[1:]):
        lq, lk = qe - qs, ke - ks
        rows = torch.arange(lq, device=q.device)[:, None]
        cols = torch.arange(lk, device=q.device)[None, :]
        invisible = cols > rows + (lk - lq)                # 右下对齐 causal mask
        for h in range(hq):
            g = h // group
            qq = q[qs:qe, h].float()                       # [Lq, D]
            kk = k[ks:ke, g].float()                       # [Lk, D]
            scores = (qq @ kk.T * scale).masked_fill(invisible, -math.inf)
            sink = qq @ sink_key[g].float().T * scale      # [Lq, 8]，sink 始终可见
            z = torch.cat((scores, sink), dim=1)
            weights = z.softmax(dim=1)                     # sink 的 value 为零
            out[qs:qe, h] = (weights[:, :lk] @ v[ks:ke, g].float()).bfloat16()
            lse[h, qs:qe] = z.logsumexp(dim=1)
```

# ISA Block-Mean Indexer：稀疏选择的打分与 Top-K

[preliminary-round](https://competition.iquestlab.com/contests/preliminary-round) · Problem C



Contest base points



**1500**



Maximum points



**2250**



Equally scored cases



**4**



**Expert**

> 目标 GPU：**H20**。本题考察完整的 indexer 计算与选择流程。

### 背景

Indexer-based Sparse Attention（ISA）是一类长上下文稀疏 attention 结构：一个轻量的 **Indexer** 先对历史位置打分，为每个 query 选出 top-k 个该读的 KV 位置；主 attention 再用自己的 Q/K/V 只在选中的位置上计算输出。



本题**只考察 Indexer**，不涉及主 attention。稀疏粒度为 **Block Mean**（按块均值打分）；选择结果为 **shared top-k**：每个 query 只产生一份 token 选择列表，供主 attention 的所有 head 共用。

### 任务

给定若干新 token 的 hidden states，以及这些 token 之前已缓存的**原始** indexer key，为每个 query 计算它应当选中的 token id 列表。



"原始"指 **norm 和 RoPE 之前**的 indexer key。这是必须的：块均值要在归一化之前做，所以缓存里不能存归一化后的 key。

#### 符号

| **符号** | **含义**                    | **取值** |
| :----- | :------------------------ | :----- |
| `B`    | batch 中的序列数               | 见用例    |
| `Tq`   | 每条序列的新 token 数（即 query 数） | 见用例    |
| `Tc`   | 每条序列已缓存的 token 数          | 见用例    |
| `E`    | hidden size               | 3072   |
| `H`    | indexer head 数            | 8      |
| `D`    | indexer head dim          | 128    |
| `Bk`   | 逻辑选择块大小                   | 4      |
| `K`    | top-k 预算（token 槽位数）       | 2176   |

本题所有序列**等长**，KV **连续存放**（不分页）。`K / Bk = 544`：每个 query 固定保留最近 32 个可见块，再从这段后缀之外按分数选择最多 512 个块。

#### 计算流程

**1）投影。** 对新 token 的 hidden states `x`（`[Tq, E]`）：
```
iq     = x @ Wq^T   →  [Tq, H, D]
ik_new = x @ Wk^T   →  [Tq, D]      # 每个 token 只有一个 indexer key，不分 head
ik     = concat(cached_ik, ik_new)  →  [Tc+Tq, D]    # 原始，未 norm 未 RoPE

```

**2）Query 侧。** query `i` 的绝对位置是 `p = Tc + i`，它可见的 key 范围是 `[0, p]`。
```
iq = partial_rope(rmsnorm(iq, q_norm_w), p)

```

**3）块均值与 Key 侧。** 逻辑块 `n` 覆盖 token `[n·Bk, n·Bk + Bk)`。对 query `i`：
```
end  = min(n·Bk + Bk, p + 1)
cnt  = max(end - n·Bk, 1)
mean = (Σ_{t=n·Bk}^{end-1} ik[t]) / cnt       # FP32 累加
mean = bf16(mean)                             # 除法后强制回舍一次 BF16
key  = partial_rope(rmsnorm(mean, k_norm_w), n·Bk)

```

**4）打分。**
```
score[i][n] = (Σ_h relu(iq[i,h] · key_n)) · D^(-1/2)
score[i][n] = -inf    若 n·Bk > p            # 该块尚不可见

```

各 head 权重固定为 1，不含逐 head 加权投影，也不额外乘 `H^(-1/2)`；保留上式中的 `D^(-1/2)`。



**5）Top-k 选择与展开。** top-k 在**块**粒度进行，每个 query 的块预算为 `K / Bk = 544`：最近 32 个可见块构成固定后缀，其余 512 个名额由分数竞争产生。先确定固定后缀：
```
visible_blocks = floor(p / Bk) + 1
suffix_start   = max(0, visible_blocks - 32)
forced_blocks  = [suffix_start, visible_blocks)
competitive    = [0, suffix_start)

```

`forced_blocks` 全部必选；再对 `competitive` 中的块按 `score[i][n]` 取 top-`min(512, suffix_start)`，**同分时块索引小的优先**。固定后缀不占用这 512 个竞争名额，不会与竞争块重复。可见块不超过 544 个时全选。



每个选中的块展开为可见 token：块 `n` 贡献 `[n·Bk, min(n·Bk+Bk, p+1))`。 最后**按 token id 升序**排列，不足 `K` 个用 `-1` 补齐。

#### 固定常量
```
rope_dim    = D × 0.5 = 64           # partial RoPE，只旋转前 64 维，其余原样保留
rope_base   = 1e4                     # 与主 attention 的 RoPE 相互独立
norm_eps    = 1e-5                    # q_norm 与 k_norm 共用
fixed_suffix_blocks = 32              # 必选的最近可见块数

```

**RMSNorm**：`x · rsqrt(mean(x²) + eps) · weight`，方差在 FP32 下计算。



**Partial RoPE**：设 `inv_freq[j] = rope_base^(-2j/rope_dim)`，`j = 0..rope_dim/2-1`； `freqs = outer(pos, inv_freq)`，`emb = cat(freqs, freqs)`；对前 `rope_dim` 维做 `x·cos(emb) + rotate_half(x)·sin(emb)`，其中 `rotate_half(x) = cat(-x[half:], x[:half])`、`half = rope_dim/2`；第 `rope_dim` 维之后的通道**不旋转、原样拼回**。



三处容易写错的地方：

- **块均值是按 query 因果截断的**。含 `p` 的那个块只平均可见部分，所以它的 key 依赖于 `i`；而更早的块与 query 无关。这正是"整块均值 + 块内前缀均值"两张表值得拆开算的原因。
- **均值在 FP32 除法后要回舍一次 BF16**。
- **Key 的 RoPE 用块起点位置 `n·Bk`，不是 token 位置**；Query 的 RoPE 用它自己的绝对位置 `p`。

### 接口
```cpp
#include <cuda_runtime.h>
#include <cuda_bf16.h>

extern "C" void solution(
    const __nv_bfloat16* hidden_new,   // [B, Tq, E]
    const __nv_bfloat16* cached_ik,    // [B, Tc, D]   原始 indexer key
    const __nv_bfloat16* w_q,          // [H*D, E]
    const __nv_bfloat16* w_k,          // [D, E]
    const __nv_bfloat16* q_norm_w,     // [D]
    const __nv_bfloat16* k_norm_w,     // [D]
    int* out,                          // [B, Tq, K]
    int batch, int t_q, int t_c, int hidden, int n_heads, int head_dim,
    int block_size, int topk);

```
```python
def solution(hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w, out,
             batch: int, t_q: int, t_c: int, hidden: int, n_heads: int,
             head_dim: int, block_size: int, topk: int):
    ...

```

评测器预分配 `out`，实现必须原地写满全部元素，不返回新张量。参数顺序为输入、输出、32-bit 标量。输入只读，所有张量位于同一 CUDA 设备、连续且互不别名。权重为全 batch 共享。

| **张量**              | **形状**                         | **dtype** |
| :------------------ | :----------------------------- | :-------- |
| hidden_new          | `[B, Tq, 3072]`                | BF16      |
| cached_ik           | `[B, Tc, 128]`                 | BF16      |
| w_q / w_k           | `[1024, 3072]` / `[128, 3072]` | BF16      |
| q_norm_w / k_norm_w | `[128]`                        | BF16      |
| out                 | `[B, Tq, 2176]`                | INT32     |

允许平台支持的 CUDA C++、Triton 和 CuTe DSL 提交，遵守平台库白名单。 输入值均有限；固定参数采用本题配置，不要求对应某个模型 checkpoint。

### 正确性

评测器的规范参考将输入 BF16 的实际值提升到 FP32，投影、RMSNorm、RoPE、点积及 head 求和均在 FP32 下计算，关闭 TF32 和 autocast。唯一强制的低精度中间回舍是步骤 3 的块均值： FP32 均值转 BF16（round-to-nearest-even）后再提升为 FP32。 Norm 的权重乘法、RoPE 的三角函数值及投影结果不额外回舍 BF16。



实现内部可以使用 BF16、FP8 等任意精度，但均按同一固定标准判定，不因计算精度放宽容差。 判定分三步：



**1）结构检查。** `out` 每行必须满足：

- 按 token id 严格升序，`-1` 只出现在尾部；除合法 token id 外只允许出现 `-1` 填充；
- 所有非 `-1` 的 id 落在 `[0, p]` 内；
- id 恰好构成若干**完整的可见块**：若块 `n` 出现，则 `[n·Bk, min(n·Bk+Bk, p+1))` 的 token 必须全部出现，不能只出现一部分；
- 不同块的个数等于 `min(544, floor(p/Bk) + 1)`；
- 最近 `min(32, floor(p/Bk) + 1)` 个可见块全部出现，不能用其他块替代。

**2）块集合比对。** 由 id 反推出块集合，与参考的块集合完全一致则通过。



**3）截断带豁免。** 若存在差异，则对称差中的每个块 `n` 必须满足
```
|score[n] - score_cutoff| <= 1e-2 + 1e-2 · max|score_visible|

```

其中 `score_cutoff` 是**后缀之外竞争块**中参考选中的最低分（即第 512 名分数）；固定后缀不参与截断位的确定。 可竞争块不足 512 个时全选。`max|score_visible|` 是该 query **所有可见块**参考分数的最大绝对值，包含固定后缀和按因果前缀计算的当前块。



容差带用于容纳低精度实现对选择边界的扰动。它只约束最终的选择集合，不等于承认内部每一步 分数都正确——分数仍以上面的 FP32 规范参考为准。



参考选择按块编号打破同分。若该 query 所有可见块的参考分数完全相同，必须与参考集合完全一致， 不使用容差带豁免：例如所有分数均为零时，应保留固定后缀，并从后缀之外优先选择编号最小的最多 512 个可见块。 其余 query 按上述容差带判断，包括截断位附近的部分同分——舍入可能改变某些点积经过 ReLU 后是否为零。



**注意**：含 `p` 的最后一个可见块属于固定后缀，因此必选，但仍只能展开到 `p`。 每行的有效 token 数由可见块数、块预算和末块长度共同决定；判定始终在**块**粒度进行，并检查每个已选块是否完整展开。

### 性能用例

下列四个正式用例均检查正确性并参与计时。权重在 batch 内共享。 投影、块 key 准备、打分、选择、排序及写出结果均包含在调用计时内，不提供任何预计算的 indexer 数据。

| **用例**               | **B** | **Tq** | **Tc** | **场景**                                |
| :------------------- | :---- | :----- | :----- | :------------------------------------ |
| prefill_8k           | 1     | 8192   | 0      | 整段 prefill，seq_kv = 8k                |
| prefill_chunk_8k_32k | 1     | 8192   | 24576  | chunked prefill，seq_kv = 32k，偏移 24k   |
| decode_b8_16k        | 8     | 8      | 16384  | 低并发 decode，每序列 8 个 query（多 token 预测）  |
| decode_b32_128k      | 32    | 8      | 131072 | 长上下文 decode，每序列 8 个 query（多 token 预测） |

`prefill_8k` 中位置 0..2175 的 query 可见块不超过 544 个，按规则全选；从位置 2176 起才需要筛掉部分竞争块。



另有不计时的正确性检查：非 4 对齐的历史长度、544 块总预算边界、固定后缀必选、全同分行（零分与非零同分），以及带符号的 norm 权重。 正式用例与这些附加检查均在计时外校验输入原始字节不被修改。

### 计时与排名

每个性能用例在预热后采集 100 个 GPU 时间样本，取中位数作为实测耗时。CUDA Event 测量一次提交调用的 GPU 时间跨度，覆盖投影、块 key 准备、打分、选择、排序与结果写出。输入生成、规范参考、输出预分配、编译、预热和排队不计时。



评测器只预分配最终的 `out`。块均值可按通道在寄存器内完成，再接续 RMSNorm 和 RoPE。若把块 key 准备、打分或选择拆到不同 kernel，实现自行管理所需的 workspace，可在预热时按容量分配，并跨调用复用存储和仅由公开形状、题目常量、张量地址或 stride 决定的描述信息。块 key、分数、选择结果和依赖设备输入内容的元数据须在当次调用内生成，即使相关字段在相邻样本间取值相同。相关的 GPU 计算、workspace 初始化和中间数据读写均属于当次调用的计时工作。



各用例的计分基准 `baselineMs` 由主办方测定并公布为固定值，计分方式见下节。

### 计分

本题基础分为 **1000 分**，上限 **1500 分**。四个性能用例各分配 `1000/4=250` 基础分，单个用例上限为 `375` 分。



对第 `t` 个计分 case（`t=1,...,N`），先计算该 case 的得分，再求和得到本题总分：
```text
score_t = totalPoints / N * min(1.5, baselineMs_t / runTime_t)
score = Σ score_t

```

- `totalPoints`：本题基础总分，本题为 `1000`。
- `N`：参与计分的 case 数，本题为 `4`；额外的正确性检查不参与计分。
- `baselineMs_t`：主办方公布的第 `t` 个 case 的固定计分基准，单位为毫秒。
- `runTime_t`：本次提交在同一个 case 上的实测 GPU 耗时中位数，单位为毫秒。

各 case 等权分配基础分。代入本题参数，并令 `b_i = baselineMs_i`、`t_i = runTime_i`，最终分数的等价公式为：
```text
Score = round_half_up((1000 / 4) * Σ_i min(1.5, b_i / t_i), 4)

```

`b_i / t_i` 表示第 i 个用例的加速比。先对每个用例的加速比封顶为 1.5，再按相同预算相加；`round_half_up(..., 4)` 表示最后只四舍五入一次，保留 4 位小数。所有用例均与基准同速时得 1000 分，均达到 1.5 倍加速时得 1500 分。

### 样例

Run 使用 `B=1、Tq=3、Tc=5` 的随机样例，不计入成绩。三个 query 的绝对位置分别为 5、6、7，可见块均不超过 544 个，按规则全选：输出三行分别为 `0..5`、`0..6`、`0..7` 的连续 token id，随后用 `-1` 补齐到 2176。

### 参考实现

下面是完整的 PyTorch FP32 参考实现，逐 query 直算，用于理解数学定义与选择规则（选择结果与评测器的规范参考逐位一致）。它不满足性能要求，不能原样提交。
```python
import torch


def rms_norm(x, weight, eps=1e-5):
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(variance + eps) * weight


def partial_rope(x, position, rope_dim=64, base=1e4):
    j = torch.arange(0, rope_dim, 2, dtype=torch.float32)
    inv_freq = 1.0 / base ** (j / rope_dim)
    freqs = position * inv_freq
    emb = torch.cat((freqs, freqs))
    half = rope_dim // 2
    rotary, rest = x[..., :rope_dim], x[..., rope_dim:]
    rotated = torch.cat((-rotary[..., half:], rotary[..., :half]), dim=-1)
    return torch.cat((rotary * emb.cos() + rotated * emb.sin(), rest), dim=-1)


@torch.inference_mode()
def indexer_one(hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w,
                block_size=4, topk=2176, n_suffix=32, n_competitive=512):
    hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w = (
        t.float() for t in (hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w))
    head_dim = w_k.shape[0]
    n_heads = w_q.shape[0] // head_dim
    t_q = hidden_new.shape[0]
    t_c = cached_ik.shape[0]

    ik = torch.cat((cached_ik, hidden_new @ w_k.T))                # 原始 key，未 norm 未 RoPE
    iq_all = (hidden_new @ w_q.T).view(t_q, n_heads, head_dim)
    out = torch.full((t_q, topk), -1, dtype=torch.int32)
    for i in range(t_q):
        p = t_c + i                                                # query 的绝对位置
        iq = partial_rope(rms_norm(iq_all[i], q_norm_w), p)        # [H, D]
        num_blocks = p // block_size + 1                           # 可见块数
        scores = torch.empty(num_blocks)
        for n in range(num_blocks):
            start = n * block_size
            end = min(start + block_size, p + 1)                   # 含 p 的块按因果截断
            mean = ik[start:end].mean(dim=0)                       # FP32 累加
            mean = mean.bfloat16().float()                         # 除法后回舍一次 BF16
            key = partial_rope(rms_norm(mean, k_norm_w), start)    # 位置用块起点
            scores[n] = (iq @ key).relu().sum() * head_dim ** -0.5
        suffix_start = max(0, num_blocks - n_suffix)
        order = sorted(range(suffix_start), key=lambda n: (-scores[n], n))
        chosen = sorted(order[:n_competitive] + list(range(suffix_start, num_blocks)))
        ids = [t for n in chosen
               for t in range(n * block_size, min(n * block_size + block_size, p + 1))]
        out[i, :len(ids)] = torch.tensor(ids, dtype=torch.int32)
    return out


def solution(hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w, out,
             batch, t_q, t_c, hidden, n_heads, head_dim, block_size, topk):
    for b in range(batch):
        out[b] = indexer_one(hidden_new[b], cached_ik[b], w_q, w_k,
                             q_norm_w, k_norm_w, block_size, topk)

```

# Batch-invariant GQA

[preliminary-round](https://competition.iquestlab.com/contests/preliminary-round) · Problem D

Contest base points

**1000**

Maximum points

**1500**

Equally scored cases

**8**

**Expert**

> 在 H20 上实现 causal GQA forward。vLLM 的连续组批下，同一个请求可能单独执行，也可能与其他 prefill、decode 请求一起执行；较长的 prefill 还会被切成多轮，每轮只处理其中一段连续 query（chunked prefill）。本题要求：同一个逻辑 query 无论以哪种方式执行，O 与 LSE 都逐位一致；在满足一致性与数学精度的前提下，优化低并发下各种请求组合的性能。

### 输入与接口

所有张量位于同一 CUDA 设备，连续、row-major、packed varlen 布局，输入只读。head 维固定 D=128，Q/K/V 为 BF16，GQA 比例固定 6:1。性能用例使用 Hq/Hkv=48/8，正确性检查还包含 6/1。

| **输入** | **shape** | **dtype** | **含义** |
| :--- | :--- | :--- | :--- |
| `Q` | `[total_q,Hq,128]` | BF16 | query |
| `K / V` | `[total_k,Hkv,128]` | BF16 | 各请求的 KV |
| `cu_q / cu_k` | `[batch+1]` | INT32 | 各请求起止偏移 |
| `q_pos` | `[total_q]` | INT32 | query 在所属请求中的绝对 token 位置 |
| `is_decode` | `[batch]` | INT32 | 调度器给出的请求阶段：1=decode，0=prefill |

规模约束：单请求 query 长度不超过 8192，KV 长度不超过 65536；`batch <= 7`、`total_q <= 8196`、`total_k <= 262144`。`cu_q/cu_k` 非递减，首项为 0，末项分别等于 `total_q/total_k`。空 KV 与负 `q_pos` 均为合法输入。

`is_decode` 给出每个请求的调度阶段：真正的 decode 为 1，prefill 的所有 chunk（包括单 token 尾段）为 0，因此阶段不能只凭 `seq_q=1` 推断。它是只读的提示信息，不改变 attention 的数学定义；实现可以按阶段选择不同的执行策略，但输出仍须满足全部一致性要求。同一逻辑 query 在所有一致性比较中保持相同阶段。

评测器预分配连续的 BF16 `o[total_q,Hq,128]` 与 FP32 `lse[total_q,Hq]`，实现必须写满两路输出。入口签名：

```cpp
#include <cuda_bf16.h>

extern "C" void solution(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const int* cu_q, const int* cu_k, const int* q_pos, const int* is_decode,
    __nv_bfloat16* o, float* lse,
    int batch, int total_q, int total_k, int hq, int hkv, int d);
```

```python
def solution(q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse,
             batch: int, total_q: int, total_k: int,
             hq: int, hkv: int, d: int):
    # Write the supplied o and lse buffers.
    ...
```

### 计算定义

对 query 行 `t` 与 head `h`，设其所属请求的 KV 段长度为 `Lk`、`j` 为段内 key 下标，令 `g=h//6`：

```text
visible = { j | 0 <= j < Lk, j <= q_pos[t] }
s[j] = dot(Q[t,h], K[j,g]) / sqrt(128)
O[t,h] = sum_j softmax(s)[j] * V[j,g]
LSE[t,h] = log(sum_j exp(s[j]))
```

LSE 使用自然对数。`q_pos` 是 query 在源请求中的绝对位置，与 packed 偏移无关；可见集为空时统一输出 `O=0`、`LSE=-inf`。本题不涉及 sink、dropout、backward、滑动窗口、paged KV 与 AppendKV。

### 逐位一致性

评测器固定目标请求的 Q、可见 K/V 的原始位模式与逻辑顺序、绝对位置、scale 和 head 映射，只改变同伴请求的数量、prefill/decode 构成、请求顺序和 packed 偏移。此时每个逻辑 query 的 O 与 LSE，必须与同一实现单独执行完整源请求得到的对应行**逐字节相同**。比较区分 `+0/-0`，没有 ULP 容差；只要求与自身一致，不要求复现任何参考实现的位模式。

chunked prefill 的各片段保留源请求的 Q、绝对位置和阶段信息，并提供该片段所需的 KV 前缀；同一个 query 的可见 K/V 及其顺序保持不变，其 O 和 LSE 必须与完整源请求的对应行逐字节相同。检查覆盖不同长度的首段、中间段和尾段，尾段可能只有一个 query；片段同样会与其他请求组批并改变顺序。

### 数学精度

逐位一致不能代替数学正确性。评测器以实际输入值计算 FP64 参考，再将 O 转换为 BF16、LSE 转换为 FP32，对有限元素检查：

```text
abs(O - O_ref) <= 5e-3 + 2e-2 * abs(O_ref)
abs(LSE - LSE_ref) <= 1e-3 + 1e-3 * abs(LSE_ref)
```

另外检查输出形状、dtype、连续布局、O 为有限值、空行 LSE 的位置、重复执行结果一致，以及输入原始字节不被修改。任一数学精度、一致性或输入只读检查失败，提交均不进入有效排名。

### 八个性能用例

下表中的请求均使用 Hq/Hkv=48/8、D=128，K 表示 1024 个 token。64K decode 与 8K-query prefill 还会出现在其他组批与一致性场景中。一致性校验对同一逻辑 query 保持 Q 和可见 K/V 的位模式一致。全部用例满足低并发 `batch < 8`。

| **名称** | **组批内容** |
| :--- | :--- |
| `decode_b2_k512` | B=2、各 Q=1、KV=512 |
| `decode_b1_k8192` | B=1、Q=1、KV=8K |
| `decode_b1_k65536` | B=1、Q=1、KV=64K |
| `decode_b4_varlen` | B=4、各 Q=1、KV=4K/16K/32K/64K |
| `mixed_decode_prefill4096` | 同一条 64K decode＋Q=4096、KV=8K chunked prefill |
| `mixed_decode_dominant` | 上述四条不同 KV 长度的 decode＋Q=16、KV=512 的 prefill 尾段 |
| `prefill_b1_q8192` | B=1、Q=KV=8192；完整初始 prefill |
| `prefill_b4_q2048` | B=4、各 Q=2048、KV=8K |

八个性能用例等分分数预算，按数学精度、逐位一致性与实测性能评判，不限制实现策略。

### 八个一致性与边界场景

本题共十六个命名场景：上面八个性能用例，加下表八个正确性场景。一致性比较所需的"单独执行完整源请求"锚点调用与重复执行调用只用于关系校验，不新增用例或分数预算。

| **场景类型** | **检查内容** |
| :--- | :--- |
| 请求换序 | prefill 与 decode 交换在 packed batch 中的位置 |
| decode 的同伴变化 | 同一 decode 与多个 prefill 组批 |
| prefill 的同伴变化 | 同一 prefill 与多个 decode 组批 |
| 空行与短序列 | 6/1 GQA 的空 KV、负位置、全 mask 行与短序列尾块 |
| 不同 KV 长度 | 多种长度的请求共同组批 |
| prefill 首段 | 使用对应 KV 前缀，与 decode 组批 |
| prefill 中间段 | 保留绝对位置，与 decode 组批并换序 |
| prefill 尾段 | 包含单 query 尾段，并与 decode 组批 |

全部十六个场景及关系校验通过后，才对八个性能用例计时；八个正确性场景只作准入，不贡献性能分。

### 计时与排名

每个性能用例在预热后采集 100 个样本，取中位数作为实测耗时。每次采样前刷新 Q/K/V 的值，请求布局和阶段标记保持不变。CUDA Event 测量一次提交调用的 GPU 时间跨度，覆盖调用发起的 GPU 元数据处理、attention 计算、partial 写回与归并、workspace 操作和 O/LSE 写回。若调用内的同步推迟了后续 GPU 工作入队，两次 Event 之间的等待也会计入。评测器的输入准备、输出预分配、L2 刷新、数学参考和校验，以及编译、预热和排队均在计时区间外。

各用例的计分基准 `baselineMs` 由主办方测定并公布为固定值，计分方式见下节。

允许跨调用复用 workspace 存储和仅由公开形状、题目常量、张量地址或 stride 决定的描述信息。由设备输入内容（如 `cu_q/cu_k`、`q_pos`、`is_decode`）派生的调度元数据，以及 attention 的中间值和结果，须在当次调用内生成，即使相关字段在相邻样本间取值相同。

### 计分

本题基础分为 **1500 分**，上限 **2250 分**。八个性能用例各分配 `1500/8=187.5` 基础分，单个用例上限为 `281.25` 分。

对第 `t` 个计分 case（`t=1,...,N`），先计算该 case 的得分，再求和得到本题总分：

```text
score_t = totalPoints / N * min(1.5, baselineMs_t / runTime_t)
score = Σ score_t
```

- `totalPoints`：本题基础总分，本题为 `1500`。
- `N`：参与计分的 case 数，本题为 `8`；额外的正确性检查不参与计分。
- `baselineMs_t`：主办方公布的第 `t` 个 case 的最优 baseline GPU 耗时，单位为毫秒，作为该 case 的固定计分基准。
- `runTime_t`：本次提交在同一个 case 上的实测 GPU 耗时，单位为毫秒，按平台计时协议取中位数。

各 case 等权分配基础分。代入本题参数，并令 `b_i = baselineMs_i`、`t_i = runTime_i`，最终分数的等价公式为：

```text
Score = round_half_up((1500 / 8) * Σ_i min(1.5, b_i / t_i), 4)
```

`b_i / t_i` 表示第 i 个用例的加速比。先对每个用例的加速比封顶为 1.5，再按相同预算相加；`round_half_up(..., 4)` 表示最后只四舍五入一次，保留 4 位小数。所有用例均与基准同速时得 1500 分，均达到 1.5 倍加速时得 2250 分。

### 样例

Run 使用 `Lq=1`、`Lk=127`、`Hq/Hkv=6/1` 的随机 decode 样例，不计入成绩。

下面的手算例子用于说明可见集合与空行输出。设 `batch=1`、`Hq=6`、`Hkv=1`、`D=128`，Q、K 全零：

```text
cu_q = [0, 2]
cu_k = [0, 2]
q_pos = [-1, 1]
V[0,0,:] = 1
V[1,0,:] = 3
```

对全部 6 个 query head：

- 第 0 行的 `q_pos=-1`，没有可见 key，因此 `O[0,h,:]=0`、`LSE[0,h]=-inf`。
- 第 1 行可见 key 0、1，两者分数均为 0，softmax 权重各为 1/2，因此 `O[1,h,:]=2`、`LSE[1,h]=ln(2)`，后者存为 FP32，约为 0.69314718。

### 参考实现

下面是完整的 PyTorch FP32 参考实现，用于理解数学定义，不满足性能要求，不能原样提交。

```python
import math

import torch


@torch.inference_mode()
def attention(q, k, v, cu_q, cu_k, q_pos, *, dtype=torch.float32):
    q_offsets, k_offsets = cu_q.cpu().tolist(), cu_k.cpu().tolist()
    positions = q_pos.cpu().tolist()
    total_q, hq, d = q.shape
    hkv = k.shape[1]
    group = hq // hkv
    output = torch.zeros((total_q, hq, d), dtype=dtype, device=q.device)
    lse = torch.full((total_q, hq), -math.inf, dtype=dtype, device=q.device)
    scale = 1.0 / math.sqrt(d)
    for b in range(len(q_offsets) - 1):
        k_start, k_end = k_offsets[b:b + 2]
        for row in range(q_offsets[b], q_offsets[b + 1]):
            visible = max(0, min(k_end - k_start, positions[row] + 1))
            if not visible:
                continue
            for head in range(hkv):
                heads = slice(head * group, (head + 1) * group)
                qq = q[row, heads].to(dtype).contiguous()
                kk = k[k_start:k_start + visible, head].to(dtype).contiguous()
                vv = v[k_start:k_start + visible, head].to(dtype).contiguous()
                scores = (qq @ kk.T) * scale
                output[row, heads] = scores.softmax(-1) @ vv
                lse[row, heads] = scores.logsumexp(-1)
    return output, lse


def forward(q, k, v, cu_q, cu_k, q_pos):
    output, lse = attention(q, k, v, cu_q, cu_k, q_pos)
    return output.bfloat16().contiguous(), lse.float().contiguous()


def solution(q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse,
             batch, total_q, total_k, hq, hkv, d):
    output, logs = forward(q, k, v, cu_q, cu_k, q_pos)
    o.copy_(output)
    lse.copy_(logs)
```

# FP8 MoE 正反向加速

[preliminary-round](https://competition.iquestlab.com/contests/preliminary-round) · Problem E



Contest base points



**1500**



Maximum points



**2250**



Equally scored cases



**4**



**Expert**



在 H20 上实现 routed expert MLP 的完整正向与反向，用 blockwise FP8 加速其中的 GEMM。输入与输出为 BF16（权重梯度为 FP32），精度以 FP32 数学参考判定。



本题的计算范围为 **DeepEP dispatch 之后、combine 之前**：输入是本 rank 收到的 token 行，输出是按路由概率加权的本地结果及其全部梯度。通信、router/top-k、attention 与 dense 投影、optimizer 均不在本题范围内。

### 规模与并行配置

题目规模由训练并行配置推导，固定为 `seq=8192、micro_batch=1、TP/SP=2、EP=16、ETP=1、router_topk=12`。本 rank 的路由行数 `R = seq * mbs / TP * topk = 49152`，路由大致均匀但非严格均匀。



本题使用两组矩阵尺寸，用例名沿用尺寸组标号：

| **尺寸组** | **E_local** | **M（每专家行数）** | **H** | **F** | **x**          | **w1**           | **w2**           |
| :------ | ----------: | -----------: | ----: | ----: | :------------- | :--------------- | :--------------- |
| **A**   |          32 |       \~1536 |  1536 |  1536 | `[49152,1536]` | `[32,3072,1536]` | `[32,1536,1536]` |
| **B**   |          48 |       \~1024 |  3072 |  2560 | `[49152,3072]` | `[48,5120,3072]` | `[48,3072,2560]` |

`E_local = num_experts / EP`。每个专家的实际行数随路由波动，**不等于 `R/E_local`，也不保证是 128 的倍数**，必须从 `tokens_per_expert` 读取；行按专家号升序排列（expert-major）。两组尺寸的 `R` 相同，尺寸组 B 的 H/F 更大；`H`、`F` 均为 128 的倍数。

### 输入与输出

所有张量位于同一 CUDA 设备、contiguous；输入只读，且与输出互不别名。评测器预分配五路输出，实现必须写满，返回新张量不能代替写回。尺寸标量为 INT32。



本题接口固定 `k=1`：router 的 topk=12 在 dispatch 时已展开为 R 行，每行只对应一个本地专家 slot，`indice`、`probs` 形状均为 `[R,1]`，不要再按 topk 展开。`indice == -1` 的行是容量 padding，集中在尾部；有效行数等于 `tokens_per_expert` 之和，可能小于 `R`。

| **名称**                  | **Shape**   | **dtype** | **说明**                                                      |
| :---------------------- | :---------- | :-------- | :---------------------------------------------------------- |
| `x`                     | `[R,H]`     | BF16      | dispatch 后的 token 行，expert-major 排列                         |
| `indice`                | `[R,1]`     | INT32     | 本地专家号，`-1` 表示无效 slot                                        |
| `probs`                 | `[R,1]`     | FP32      | 与 route-slot 对齐的路由概率                                        |
| `tokens_per_expert`     | `[E_local]` | INT32     | 每个本地专家的有效路由数                                                |
| `w1`                    | `[E,2F,H]`  | BF16      | **gate/up 逐行交替**（SonicMoE 布局）：第 `2j` 行为 gate、第 `2j+1` 行为 up |
| `w2`                    | `[E,H,F]`   | BF16      |                                                             |
| `dy`                    | `[R,H]`     | BF16      | 上游梯度                                                        |
| `dw1_prev` / `dw2_prev` | 同 w1/w2     | FP32      | 旧权重梯度，只读                                                    |
| `y`（输出）                 | `[R,H]`     | BF16      |                                                             |
| `dx`（输出）                | `[R,H]`     | BF16      |                                                             |
| `dprobs`（输出）            | `[R,1]`     | FP32      |                                                             |
| `dw1` / `dw2`（输出）       | 同 w1/w2     | FP32      | 等于对应 prev 加本次梯度                                             |

入口签名：
```cpp
#include <cuda_bf16.h>
extern "C" void solution(
    const __nv_bfloat16* x, const int* indice, const float* probs,
    const int* tokens_per_expert,
    const __nv_bfloat16* w1, const __nv_bfloat16* w2, const __nv_bfloat16* dy,
    const float* dw1_prev, const float* dw2_prev,
    __nv_bfloat16* y, __nv_bfloat16* dx, float* dprobs, float* dw1, float* dw2,
    int r, int h, int f, int e, int k);

```
```python
def solution(x, indice, probs, tokens_per_expert, w1, w2, dy, dw1_prev, dw2_prev,
             y, dx, dprobs, dw1, dw2,
             r: int, h: int, f: int, e: int, k: int):
    # Write the five preallocated outputs; dw1/dw2 accumulate onto dw*_prev.
    ...

```

### 计算流程

#### 正向

对每个专家 `e` 及其行集合 `rows(e)`：
```text
pre        = x[rows] @ w1[e].T              # [M, 2F]
gate, up   = pre[:, 0::2], pre[:, 1::2]     # 交替行 -> 交替列
a          = situglu(gate, up)              # [M, F]
z          = a @ w2[e].T                    # [M, H]
y[r]       = probs[r] * z[r]                # 每行按其 route 概率缩放

```

SiTU-GLU（`beta1=beta2=10.0`，FP32 计算）：
```text
situglu(g,u) = (beta1 * tanh(g/beta1) * sigmoid(g)) * (beta2 * tanh(u/beta2))

```

#### 反向（给定 `dy [R,H]`）
```text
dprobs[r] = sum_h( dy[r,h] * z[r,h] )            # FP32
dz        = probs * dy
da        = dz @ w2[e]                            # [M, F]
w2.main_grad[e] += dz.T @ a                       # FP32 累加
dgate, dup = dsitu(gate, up, da)                  # FP32 逐元素
dpre      = interleave(dgate, dup)                # [M, 2F]，与 w1 同为交替列
dx[rows]  = dpre @ w1[e]                          # [M, H]
w1.main_grad[e] += dpre.T @ x[rows]               # FP32 累加

```

`dsitu` 是 `situglu` 对 gate、up 的解析偏导，与 SiTU-GLU 正向一样在 FP32 下逐元素计算。



无效行（`indice == -1`）不参与任何计算，其 `dprobs` 及对应行的 `y/dx` 必须严格为零。`R=0` 时 `y/dx/dprobs` 为空张量，`dw1/dw2` 仍为权重形状，必须逐元素等于传入的 prev。

### 量化要求

FP8 仅用于六个 GEMM 的操作数：正向 FC1/FC2，反向两个 dgrad、两个 wgrad。其余计算——SiTU-GLU 内部、路由概率乘法、`dprobs` 归约、wgrad 向 FP32 `main_grad` 的累加——**一律不得降到 FP8**。FC2 前对 SiTU 的 BF16 输出做激活量化，以及对 `dy`、`dpre` 做激活量化，都属于合法的 GEMM 输入量化。



基准 recipe 如下，判定门槛按它标定：

- 格式 E4M3FN；激活与梯度沿归约轴按每行连续 `1×128` 分块，权重按 `128×128` 分块。
- 每块一个 FP32 scale：`scale = max(absmax(block), 1e-4) / 448`，量化值为 `FP8(block / scale)`。
- GEMM 以 FP32 累加并还原 scale；正向中间结果存 BF16。

量化块的逻辑粒度上限为 128：激活与梯度允许细分为 `1×B`（`B<=128`）的连续分块，权重块的两个轴均不得超过 128。禁止 256-block、跨多个 128 段共用 scale，以及覆盖更大范围的 per-tensor / per-row 整 K 缩放。



分块规则：

- 逻辑分块从对应轴的索引 0 开始；不满的尾块按实际有效元素计算 absmax，padding 部分视为 0。
- 反向的 dgrad/wgrad 需要权重与激活的转置（k-major）布局。按同一 recipe 重新量化转置操作数，或复用正向的量化结果，均允许。
- 两个 wgrad GEMM 的两个操作数均按激活处理：沿归约维 `K=M` 用 `1×128` 分块，不因操作数转置而改用权重的 `128×128` 分块。行序取每个专家在输入中的原始行序，并在专家边界重新开始分块。
- 允许调整计算调度与数据布局，但 scale 所属的逻辑分块必须保留：不能先把不同 128 段的行混排，再把混排后的物理 128 行当作同一个量化块。

量化要求由数值检查与源码审核共同验证；kernel tile 取 128 不等于量化粒度符合要求。

### 性能用例与校验用例

仅以下四个用例计时，每项独立取 GPU 耗时中位数并等权计分：

| **用例**            | **R** | **E** | **H** | **F** | **路由分布**            |
| :---------------- | ----: | ----: | ----: | ----: | :------------------ |
| `train-A-uniform` | 49152 |    32 |  1536 |  1536 | 各专家等概率抽样，实际行数不相等    |
| `train-A-hot`     | 49152 |    32 |  1536 |  1536 | 前 4 个专家抽样权重为其余的 6 倍 |
| `train-B-uniform` | 49152 |    48 |  3072 |  2560 | 各专家等概率抽样，实际行数不相等    |
| `train-B-hot`     | 49152 |    48 |  3072 |  2560 | 前 4 个专家抽样权重为其余的 6 倍 |

校验用例不计时，检查数学精度、量化粒度与输入只读；任何一项失败，提交均不能进入有效排名。基础校验为 `check-A-padding`、`check-empty`、`check-situ-precision`、`check-small`；另有六个量化粒度用例，均使用 `H=F=1536、E=32`：

| **用例**                    | **R** | **检查目标**                            |
| :------------------------ | ----: | :---------------------------------- |
| `check-fp8-x-channels`    |  1024 | 相邻 128 个输入通道尺度不同，权重反向补偿，检查 FC1      |
| `check-fp8-a-channels`    |  1024 | SiTU 输出通道尺度不同，FC2 权重补偿              |
| `check-fp8-dz-channels`   |  1024 | 上游梯度通道尺度不同，检查 FC2 dgrad             |
| `check-fp8-dpre-channels` |  1024 | 交替 gate/up 梯度的 128 通道段，检查 FC1 dgrad |
| `check-fp8-wgrad-x-rows`  |  8192 | 每专家内部的 128 行段，检查 FC1 wgrad 的两个转置操作数 |
| `check-fp8-wgrad-a-rows`  |  8192 | 激活与梯度沿行轴的反向尺度变化，检查 FC2 wgrad        |

量化粒度用例使用检查动态范围的合成输入，不代表真实训练数据的统计分布，不增加计分项。

### 计时边界

单步为一次正向加一次反向（含延迟 wgrad 的全部排空），整个调用以 CUDA Event 包住，取 GPU 耗时。编译与预热在计时外；每个性能用例预热后采集 100 个时间样本，取中位数，每个样本前刷新 L2。每个计时样本前，评测器原地刷新输入激活、权重、上游梯度和路由概率。同一性能用例的路由布局保持固定。



**计入**：路由整理、当次激活与权重量化（含转置布局）、scale 计算、六个 GEMM、SiTU-GLU 正反向、路由概率乘法与 `dprobs` 归约、FP32 `main_grad` 累加、延迟 wgrad 队列的排空。



**不计入**：输入/权重/prev 的构造与传输、评测器对五路输出的预分配、JIT 编译、预热、校验。



实现自行管理中间存储，可在预热时按容量分配 workspace，并跨调用复用存储和仅由公开形状、题目常量、张量地址或 stride 决定的描述信息。由 `indice`、`tokens_per_expert` 等设备输入内容派生的路由分段、偏移和调度须在当次调用内生成，即使路由字段在相邻样本间取值相同。激活、量化结果和 scale 也须根据当次输入生成。GPU 上的 workspace 初始化和中间数据读写都属于本次调用的计时工作。



分离 forward 和 backward 时，`pre` 中的 gate/up 要保留到 SiTU 反向，`a` 或用于 `dw2` 的量化操作数要保留到对应 wgrad。wgrad 的激活沿专家内 token 行轴分块，使用该布局的 FP8 数据时要一并保留对应的 scale。`dprobs` 若在反向计算，就保留 `z` 到归约完成。由于 `dy` 在入口已可用，也可以在生成 `z` 时计算 `dprobs`，省去单独保存 `z`。延迟 wgrad 使用的操作数、scale 和中间存储要保留到相应 GEMM 消费完毕。



将传入的 prev 写入输出并在其上累加本次梯度，属于调用内成本；不得复用上次调用的输出作为前值。不使用 CUDA Graph，不做 FC1 重算，不要求确定性，不复用 BF16 权重存储。

### 精度门槛

参考值按专家逐块在 FP32 下计算，关闭 TF32/autocast（`dw1/dw2` 保持 FP32，`y/dx` 回落到 BF16）。五路输出各自满足：
```text
relative_l2        = ||out - ref||_2 / ||ref||_2   <= L
max_normalized_abs = max|out - ref| / RMS(ref)     <= M

```

普通用例（含 padding、empty、small）取 `L = 0.12`、`M = 1.3`，按合法 blockwise FP8 实现的实测误差留有余量标定。普通随机输入不足以约束量化粒度，因此另设六个量化粒度用例：`L` 同为 0.12，`M` 放宽为 3.0——零初始梯度与通道间的尺度差会放大局部误差相对整体 RMS 的比例，不能沿用普通高斯输入的峰值门槛。过粗的量化在这些用例上由相对 L2 误差拒绝；64/128-block 的合法实现通过同一门槛。



`check-situ-precision` 的 GEMM 操作数在 blockwise FP8 下可精确表示，量化本身不引入误差，因此由它承担**结构正确性**判定，门槛收紧为：

| **输出**   | **relative_l2** | **max_normalized_abs** |
| :------- | --------------: | ---------------------: |
| `y`      |            8e-3 |                   0.05 |
| `dx`     |            4e-2 |                    2.0 |
| `dprobs` |            5e-3 |                    0.5 |
| `dw1`    |            5e-3 |                    1.0 |
| `dw2`    |            5e-3 |                    1.0 |

`y` 的门槛不取零，因为 `y` 以 BF16 存储，1 个 ulp 即对应约 2e-3 的 `relative_l2`，不要求位精确。



`main_grad` 为累加语义，校验比对的是**累加后的最终缓冲**。普通用例的 `dw1_prev = 0.25`、`dw2_prev = -0.125` 与真实增量同量级，覆盖写而非累加会直接判挂；NaN/Inf 一律不通过。六个量化粒度用例将 prev 置零，直接检查本次梯度增量，避免旧梯度掩盖量化误差。

### 计分

本题基础分为 **1000 分**，上限 **1500 分**。四个性能用例各分配 `1000/4=250` 基础分，单个用例上限为 `375` 分。



对第 `t` 个计分 case（`t=1,...,N`），先计算该 case 的得分，再求和得到本题总分：
```text
score_t = totalPoints / N * min(1.5, baselineMs_t / runTime_t)
score = Σ score_t

```

- `totalPoints`：本题基础总分，本题为 `1000`。
- `N`：参与计分的 case 数，本题为 `4`；额外的正确性检查不参与计分。
- `baselineMs_t`：主办方公布的第 `t` 个 case 的最优 baseline GPU 耗时，单位为毫秒，作为该 case 的固定计分基准。
- `runTime_t`：本次提交在同一个 case 上的实测 GPU 耗时，单位为毫秒，按平台计时协议取中位数。

各 case 等权分配基础分。代入本题参数，并令 `b_i = baselineMs_i`、`t_i = runTime_i`，最终分数的等价公式为：
```text
Score = round_half_up((1000 / 4) * Σ_i min(1.5, b_i / t_i), 4)

```

`b_i / t_i` 表示第 i 个用例的加速比。先对每个用例的加速比封顶为 1.5，再按相同预算相加；`round_half_up(..., 4)` 表示最后只四舍五入一次，保留 4 位小数。所有用例均与基准同速时得 1000 分，均达到 1.5 倍加速时得 1500 分。

### 参考实现

下面是完整的 PyTorch FP32 参考实现，用于理解数学定义。它不做 FP8 量化、不满足性能要求，不能原样提交；判定门槛按量化要求一节的基准 recipe 标定，纯 FP32 实现能通过精度检查，但不会快。
```python
import torch

BETA1 = BETA2 = 10.0


def situglu(gate, up):
    return (BETA1 * torch.tanh(gate / BETA1) * torch.sigmoid(gate)) * (
        BETA2 * torch.tanh(up / BETA2)
    )


def dsitu(gate, up, dout):
    tg, tu = torch.tanh(gate / BETA1), torch.tanh(up / BETA2)
    s = torch.sigmoid(gate)
    dgate = dout * (BETA2 * tu) * ((1 - tg * tg) * s + BETA1 * tg * s * (1 - s))
    dup = dout * (BETA1 * tg * s) * (1 - tu * tu)
    return dgate, dup


@torch.inference_mode()
def reference(x, indice, probs, w1, w2, dy, dw1_prev, dw2_prev):
    r, h = x.shape
    e_local = w1.shape[0]
    y = torch.zeros((r, h), dtype=torch.float32, device=x.device)
    dx = torch.zeros((r, h), dtype=torch.float32, device=x.device)
    dprobs = torch.zeros_like(probs, dtype=torch.float32)
    dw1 = dw1_prev.clone()
    dw2 = dw2_prev.clone()
    for expert in range(e_local):
        token, slot = torch.where(indice == expert)
        if token.numel() == 0:
            continue
        xe = x.index_select(0, token).float()
        pre = xe @ w1[expert].float().T
        gate, up = pre[:, 0::2], pre[:, 1::2]
        a = situglu(gate, up)
        z = a @ w2[expert].float().T
        p = probs[token, slot]
        y.index_add_(0, token, z * p[:, None])
        dye = dy.index_select(0, token).float()
        dprobs.index_put_((token, slot), (dye * z).sum(dim=-1), accumulate=True)
        dz = dye * p[:, None]
        da = dz @ w2[expert].float()
        dw2[expert] += dz.T @ a
        dgate, dup = dsitu(gate, up, da)
        dpre = torch.empty_like(pre)
        dpre[:, 0::2], dpre[:, 1::2] = dgate, dup
        dx.index_add_(0, token, dpre @ w1[expert].float())
        dw1[expert] += dpre.T @ xe
    return y.bfloat16(), dx.bfloat16(), dprobs, dw1, dw2


def solution(x, indice, probs, tokens_per_expert, w1, w2, dy, dw1_prev, dw2_prev,
             y, dx, dprobs, dw1, dw2, r, h, f, e, k):
    out = reference(x, indice, probs, w1, w2, dy, dw1_prev, dw2_prev)
    for buf, val in zip((y, dx, dprobs, dw1, dw2), out):
        buf.copy_(val)

```

无效行（`indice == -1`）不会被任何 `torch.where(indice == expert)` 选中，因此其 `y/dx/dprobs` 保持初始化的零；`R=0` 时循环选不到任何行，`dw1/dw2` 即为 prev 的拷贝。

### Blockwise FP8 示例

下面的 PyTorch 示例对六个 GEMM 的操作数分块量化到 E4M3FN，再反量化为 FP32 进行矩阵乘法。运行时关闭 TF32 和 autocast。实际 FP8 加速需要让 GEMM 直接读取 FP8 数据和对应的 scale。评测仍以上面的 FP32 数学参考为准。



前向和 dgrad 的激活沿归约轴按 `1×128` 分块，权重按 `128×128` 分块。wgrad 先转置两个操作数，再将二者都按激活处理。此时归约轴是该专家的 token 行轴，行数不足 128 的尾块以零补齐后计算 scale。
```python
import torch
import torch.nn.functional as F


def quantize_dequantize(x, block_rows):
    rows, cols = x.shape
    pad_rows = (-rows) % block_rows
    pad_cols = (-cols) % 128
    padded = F.pad(x.float(), (0, pad_cols, 0, pad_rows))
    blocks = padded.reshape(
        (rows + pad_rows) // block_rows, block_rows, (cols + pad_cols) // 128, 128
    )
    scale = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-4) / 448.0
    fp8 = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    dequantized = (fp8.float() * scale).reshape(padded.shape)
    return dequantized[:rows, :cols]


def fp8_gemm_example(lhs, rhs, *, rhs_block_rows=1):
    lhs_fp32 = quantize_dequantize(lhs, 1)
    rhs_fp32 = quantize_dequantize(rhs, rhs_block_rows)
    return lhs_fp32 @ rhs_fp32.T


@torch.inference_mode()
def solution(x, indice, probs, tokens_per_expert, w1, w2, dy, dw1_prev, dw2_prev,
             y, dx, dprobs, dw1, dw2, r, h, f, e, k):
    y.zero_()
    dx.zero_()
    dprobs.zero_()
    dw1.copy_(dw1_prev)
    dw2.copy_(dw2_prev)

    # 只遍历有效行。专家行数为 0 时保留对应的 prev 梯度。
    offsets = [0] + tokens_per_expert.cpu().cumsum(dim=0).tolist()
    for expert, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if start == end:
            continue
        rows = slice(start, end)
        xe, p = x[rows], probs[rows]

        pre = fp8_gemm_example(xe, w1[expert], rhs_block_rows=128).bfloat16()
        gate, up = pre[:, 0::2].float(), pre[:, 1::2].float()
        tg, tu = torch.tanh(gate / 10.0), torch.tanh(up / 10.0)
        s = gate.sigmoid()
        gate_act, up_act = 10.0 * tg * s, 10.0 * tu
        a = (gate_act * up_act).bfloat16()
        z = fp8_gemm_example(a, w2[expert], rhs_block_rows=128).bfloat16().float()
        y[rows].copy_(z * p)

        dye = dy[rows].float()
        dprobs[rows].copy_((dye * z).sum(dim=1, keepdim=True))
        dz = (dye * p).bfloat16()
        da = fp8_gemm_example(dz, w2[expert].T, rhs_block_rows=128).bfloat16().float()
        dw2[expert].add_(fp8_gemm_example(dz.T, a.T))

        dgate = da * up_act * ((1 - tg.square()) * s + gate_act * (1 - s))
        dup = da * gate_act * (1 - tu.square())
        dpre = torch.stack((dgate, dup), dim=-1).flatten(1).bfloat16()
        dx[rows].copy_(fp8_gemm_example(dpre, w1[expert].T, rhs_block_rows=128))
        dw1[expert].add_(fp8_gemm_example(dpre.T, xe.T))
```
