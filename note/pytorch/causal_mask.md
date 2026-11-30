# Causal Mask

对应实验：`notebooks/day52_causal_mask.ipynb`

核心实现：`agent_study/pytorch/attention.py`

## Q1: Causal Mask 的定义是什么？

Causal Mask（因果掩码）是一个 $\text{seq\_len}\times\text{seq\_len}$ 的**布尔矩阵**，用于规定序列中每个位置可以"看到"哪些位置。

在自注意力中，注意力权重矩阵 $A$ 的形状是 $[N,N]$，其中：

- **行索引 $i$**：Query 的位置，代表"我在问什么"。
- **列索引 $j$**：Key 的位置，代表"我在看谁"。

Causal Mask 就是这个 $N\times N$ 矩阵上的一个布尔约束表：

$$
M_{ij}=
\begin{cases}
\text{True} & j\le i \quad \text{(允许注意)}\\
\text{False} & j>i \quad \text{(禁止注意)}
\end{cases}
$$

对长度为 4 的序列：

```python
mask = causal_mask(4)
# tensor([[ True, False, False, False],
#         [ True,  True, False, False],
#         [ True,  True,  True, False],
#         [ True,  True,  True,  True]])
```

矩阵中 `True` 的含义是"这一行可以关注这一列"，`False` 表示"这一行禁止关注这一列"。

核心约束是：**位置 $i$ 的表示只能由位置 $0\ldots i$ 的信息计算得到，不能包含任何位置 $i+1$ 之后的信息。** 这与自回归语言模型"逐 token 由左向右生成"的机制完全一致。

实现上使用 `torch.tril` 取下三角（保留主对角线及其下方）：

```python
def causal_mask(seq_len, device=None):
    return torch.tril(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
    )
```

`torch.ones` 先生成一个全 1 矩阵，`torch.tril` 再把主对角线以上的部分置 0；由于 PyTorch 用 `1/0` 存储布尔值，置 0 即 `False`。

Day52 实验验证了该掩码作用后的注意力权重（`torch.manual_seed(42)`）：

```text
[[[1.0000, 0.0000, 0.0000, 0.0000],
  [0.0585, 0.9415, 0.0000, 0.0000],
  [0.2114, 0.4180, 0.3706, 0.0000],
  [0.1926, 0.1803, 0.1955, 0.4316]]]
```

每一行的右上三角严格为 0，即"未来位置的权重恒为 0"。

## Q2: 为什么矩阵是下三角，而不是上三角？

关键在于**行、列各自的含义不能混淆**。

在代码中，注意力分数由 `query @ key.transpose(-2, -1)` 计算得到，因此：

$$
S_{ij}=q_i\cdot k_j
$$

- $i$ 是 **Query（下标）** 的位置，即"当前正在做预测的 token"。
- $j$ 是 **Key（下标）** 的位置，即"被参考的 token"。

语言模型在位置 $i$ 做 next-token prediction 时，只能使用已经出现过的 token，即 $x_0,x_1,\ldots,x_i$。翻译成矩阵条件就是：

$$
j\le i \quad\Longleftrightarrow\quad j<i \text{ 或 } j=i
$$

满足 $j\le i$ 的所有 $(i,j)$ 组合，恰好位于**主对角线及其下方**，也就是**下三角**。

三个细节：

1. **主对角线必须保留**（`torch.tril` 而非 `torch.tril(diagonal=-1)`）。$j=i$ 表示 token 注意自己，这对每个位置的表示都是必要的。
2. **行索引是 Query，不是 Key**。很多人直觉上会写成"第 $j$ 个 key 决定自己能看到谁"，从而得到上三角——这是把行列含义搞反了。判断依据永远是：**行是提问者（Query），列是被看者（Key）**。
3. **三角掩码只出现在 Query 与 Key 共享同一套下标空间的地方**，也就是 self-attention。上三角（$j\ge i$）同样是一种合法的 self-attention 掩码，语义是"位置 $i$ 只看它右侧的后缀"，等价于把序列倒过来再做一次因果注意力。这类掩码出现在特定研究设定中，例如 XLNet 排列语言模型里的 right-to-left 目标，或某些检索增强场景中让当前位置关注已知的后缀内容。它不是标准 Transformer 的默认配置。

   所以"下三角"不是唯一正确的掩码，而是**因果语言模型**所要求的那一种。

   **需要特别澄清：标准的 Encoder-Decoder Cross-Attention 并不使用上三角掩码。** 在 cross-attention 中，Query 来自 Decoder（长度 $N_{\text{dec}}$），Key/Value 来自 Encoder（长度 $N_{\text{enc}}$），二者是不同的序列、不同的下标空间。Decoder 的第 $i$ 个 query 通常可以关注 Encoder 输出的**全部**有效位置（通常只叠加 padding mask），根本不存在"Decoder 位置与 Encoder 位置之间必须满足的三角约束"。

   Decoder 内部用的是两套不同的掩码：
   - **Decoder 自注意力**：下三角 causal mask（与本文讨论的完全一致）。
   - **Decoder → Encoder 的 cross-attention**：通常不加三角掩码，只加 padding mask。

   把"Decoder 自注意力的下三角因果掩码"错记成"Cross-Attention 的上三角掩码"是一个常见混淆，根源正是没有分清 self-attention 与 cross-attention 中 Query/Key 的来源不同。

一句话概括：**行是"谁在看"，列是"看谁"；因果约束 $j\le i$ 在"行看列"的布局下就落在下三角。**

## Q3: `masked_fill()` 做了什么？

`Tensor.masked_fill(mask, value)` 的语义是：**用 `value` 替换 `mask` 中为 `True` 的位置上的元素，其余位置保持不变。**

```python
scores = scores.masked_fill(~mask, float("-inf"))
```

这里有两处关键：

### 1. `~mask` 是取反

`mask` 的语义是"**允许**注意的位置为 `True`"，但 `masked_fill` 的语义是"**要替换**的位置为 `True`"。两者相反，所以必须用 `~` 取反：

```text
mask:        [[True,  False, False, False], ...]   # 允许关注
~mask:       [[False, True,  True,  True],  ...]   # 要屏蔽
```

因此 `masked_fill(~mask, -inf)` 的效果是：**所有不可见的 $(i,j)$ 位置的分数被替换为 $-\infty$，可见位置的分数原样保留。**

### 2. 用 `-inf` 而不是其他数值

被屏蔽的分数最终要在 softmax 中变成 0，而 $\exp(-\infty)=0$。这是唯一一个能同时满足"参与运算但贡献恰好为零"的值：

- 用 `0` 替换：分数 0 是一个**有限且可能很高**的值，softmax 后仍然会有可观的权重。
- 用一个很大的负数（如 `-1e9`）：近似有效，但会引入数值误差，且在 float32 精度下不完全精确。
- 用 `-inf`：`exp(-inf)` 精确为 0，没有任何近似。

其他要点：

- **形状广播**：`masked_fill` 支持广播。本实现中 `mask` 是 $[N,N]$，而 `scores` 是 $[B,N,N]$，广播到 batch 维，因此整个 batch 共享同一份掩码。
- **梯度行为**：`masked_fill` 是原地或非原地版本，但对被替换位置的梯度为 0——因为该位置的值是常量 `-inf`，不参与梯度计算。这正是我们想要的：不可见位置不应该影响梯度。
- **就地修改的副作用**：`Tensor.masked_fill_` 会直接修改原张量。本实现使用的是非原地版本 `masked_fill`，不会破坏传入的 `scores` 的其他引用。

另外，本实现对掩码类型做了显式校验：

```python
if mask.dtype != torch.bool:
    raise TypeError("mask must be a boolean tensor")
```

因为 `~mask` 对整数张量是按位取反（0→全 1，1→0），对浮点张量则根本无意义——如果放任非布尔掩码通过，会得到完全错误的可见性判断。强制布尔类型把这类错误在早期就拦下来。

## Q4: 为什么必须在 Softmax 之前应用 Mask？

因为**归一化的范围必须只包含可见位置**。这是数学上的硬要求，不是风格偏好。

### 1. Softmax 之后 mask 会破坏概率归一化

softmax 的定义是：

$$
p_i=\frac{e^{s_i}}{\sum_{j=1}^{N}e^{s_j}}
$$

分母 $\sum_j e^{s_j}$ 对**整行**所有位置求和。如果先做 softmax 再把未来位置置 0：

$$
p'_i=\begin{cases}p_i & j\le i\\ 0 & j>i\end{cases}
$$

此时 $\sum_j p'_i < 1$，权重不再是概率分布。输出 $\sum_j p'_j v_j$ 的尺度随被屏蔽位置的数量而漂移，训练目标（交叉熵等基于对数概率的损失）也会因为概率和不为 1 而失真。

在 softmax **之前** mask，则 $-\infty$ 项的 $e^{-\infty}=0$ 既不进分子也不进分母，softmax 内部自然完成重新归一化：

$$
\sum_j p_j = 1
$$

Day52 实验的第二条断言正是在检查这一点：

```python
assert torch.allclose(
    weights.sum(dim=-1),
    torch.ones_like(weights.sum(dim=-1)),
    atol=1e-6,
)
```

实测行和为 `[1., 1., 1., 1.]`。

### 2. 未来信息已经通过分母泄漏进了可见位置

更隐蔽的问题：softmax 的分母是全行共享的。如果未来位置的分数参与了分母计算，那么即使最后把它们的权重置 0，可见位置的权重也会被一个"含有未来信息"的量缩放了。

举例，假设某行可见位置的分数为 $[0, 0]$，未来位置分数为 $[10, 10]$：

- 正确做法（先 mask）：$\exp(0)=1$，分母 $=1+1=2$，权重为 $[0.5, 0.5]$。
- 错误做法（先 softmax）：softmax 得 $[0.009, 0.009, 0.491, 0.491]$，把后两项置 0 后剩下 $[0.009, 0.009]$，和只有 $0.018$。可见位置的相对比例没错，但**整体权重被缩小了约 55 倍**，而这个缩小因子恰恰是由未来的分数决定的。

所以"先 softmax 再置 0"并不能真正隔离未来信息，只是把它从加权求和里删掉，却让它继续通过归一化因子影响输出。

### 3. 顺序也影响数值稳定性

`-inf` 必须在 softmax 内部被消化。如果在 softmax 之后再乘 0，虽然不会产生 NaN，但会引入上面说的尺度问题。而若采用"softmax 内部置 -inf"的做法，PyTorch 的 softmax 实现专门对 `-inf` 做了处理，结果精确且稳定。

### 4. 边界情况：整行被屏蔽

如果某一行**所有**位置都被屏蔽（掩码整行为 `False`），softmax 的分子和分母都是 0，会产生 `NaN`：

$$
\text{softmax}([-\infty,-\infty])=\text{NaN}
$$

因此在真实模型中，padding mask 与 causal mask 组合使用时，必须保证每行至少有一个可见位置（例如允许注意自身位置）。Day52 实验中每行的对角线始终为 `True`，因此不会出现该问题。

一句话概括：**Mask 必须在 Softmax 之前应用，因为 softmax 是"在可见集合内部做归一化"，只有把不可见位置在归一化之前就排除，才能保证权重和为 1 且未来信息不会通过分母泄漏。**

## Q5: 为什么 Causal Language Model 必须使用 Causal Mask？

因为**训练方式与推理方式必须一致**，而只有加了 causal mask 才能一致。

### 1. 训练时存在"信息泄漏"

因果语言模型的训练目标是 next-token prediction。采用标准的**移位标签**（shifted labels）写法：输入序列的第 $t$ 个位置放 $x_t$，该位置的输出负责预测 $x_{t+1}$。

$$
\mathcal{L}=-\sum_{t=0}^{N-2}\log P(x_{t+1}\mid x_0,\ldots,x_t)
$$

这与常写作 $P(x_t\mid x_{<t})$ 的形式只是下标平移，含义相同：**只允许用左侧历史预测下一个 token。**

训练时为了效率，会用 **teacher forcing** 把整个序列一次性送入模型，并行计算所有位置的 loss，而不是真的一个 token 一个 token 地生成。

具体例子。设一个长度为 4 的 token 序列，标准的数据组织方式是：

```text
Input:  [x0, x1, x2, x3]
Label:  [x1, x2, x3, x4]
```

即位置 $t$ 的输出预测标签位置 $t$ 的 token：

| 位置 | 输入（Query 所在位置） | 该位置要预测的标签 | 标签在输入中的位置 |
|---|---|---|---|
| 0 | $x_0$ | $x_1$ | 输入位置 1 |
| 1 | $x_1$ | $x_2$ | 输入位置 2 |
| 2 | $x_2$ | $x_3$ | 输入位置 3 |
| 3 | $x_3$ | $x_4$ | 不在输入中 |

**如果没有 causal mask，位置 1 的 Query 可以关注输入位置 2，而输入位置 2 装的正是 $x_2$——恰好就是位置 1 自己的标签。** 模型不需要任何语言理解，只要把右边那一格的 token 复制过来，就能得到接近 0 的 loss。

在这个 4-token 的例子中，位置 0、1、2 的标签（$x_1,x_2,x_3$）都原封不动地出现在输入序列的右边一格，因此这 3 个位置都可以被"直接抄答案"；只有位置 3 的标签 $x_4$ 确实不在输入里。序列越长，可被抄走的比例越高。

这说明泄漏不是模糊的"学到了不该学的捷径"，而是**目标 token 的原文就躺在输入里**。加 causal mask 后，位置 $t$ 只能看到 $x_0,\ldots,x_t$，而它的标签 $x_{t+1}$ 位于输入位置 $t+1$，正好落在被屏蔽的区域，泄漏被彻底切断。

即使目标 token 本身不在输入中（序列最后一个位置），更远的后续 token 也常常会暴露答案。例如"中国的首都是 ___"中，如果句尾恰好出现了"北京"，不加掩码时模型可以直接从后面把它读出来；这属于第二层泄漏。

这种能力在训练 loss 上表现为**异常低**，但它是无用的，因为推理时不存在这种能力。

### 2. 推理时无法提供未来信息

自回归生成的实际过程是：

```text
输入 "我今天"      → 预测 "很"
输入 "我今天很"    → 预测 "开"
输入 "我今天很开"  → 预测 "心"
```

每一步，模型能看到的只有 prompt + 已生成的 token，**不存在任何未来位置**。因此推理时位置 $t$ 的注意力只能覆盖 $0\ldots t$，天然是因果的。

### 3. 不加掩码会造成 Train/Inference Mismatch

把两者放在一起对比：

| | 训练（teacher forcing） | 推理（逐 token 生成） |
|---|---|---|
| 不加 causal mask | 位置 $t$ 能看到 $0\ldots N$，含未来 | 位置 $t$ 只能看到 $0\ldots t$ |
| 加 causal mask | 位置 $t$ 只能看到 $0\ldots t$ | 位置 $t$ 只能看到 $0\ldots t$ |

不一致的直接后果：

1. **训练指标虚高、推理表现崩塌。** 模型在训练中学到"依赖右侧上下文"这种捷径，部署时右侧根本不存在，输出质量急剧下降。
2. **模型学到的不是语言模型。** 由于标签 token 原文就在输入的下一格，模型甚至不需要学习真实条件概率 $P(x_{t+1}\mid x_{\le t})$，只需学会"把右边一格复制过来"。而这恰恰是自回归生成在推理时完全用不上的能力。
3. **暴露偏差（exposure bias）。** 模型在训练时看到的是"真实历史"，推理时看到的是"自己生成的历史"。加上 causal mask 后，模型在每个位置接收到的信息分布与推理时一致，才能在自举生成时保持稳定。

### 4. 不加掩码，KV Cache 也没有意义

增量推理依赖 KV Cache：每生成一个新 token，只计算这个 token 的 Query/Key/Value，复用之前所有位置的 K/V。这在数学上等价于"用完整序列做一次前向，但只保留到当前位置的注意力"——**前提就是因果性**。

如果 attention 不是因果的，缓存下来的旧位置的 K/V 会随新 token 的加入而需要重算，KV Cache 机制直接失效。

### 5. 与其他掩码的关系

实际模型中往往需要组合多种掩码：

- **Causal Mask**：语言模型内部，防止看未来。
- **Padding Mask**：忽略 batch 中补齐的无效位置（否则 padding 的 embedding 会污染注意力）。
- **Combined Mask**：`causal & padding`，通常用 `masked_fill` 一次性合成。

但要记住一个约束：**causal mask 的最后一行必须是全 `True` 或至少有一个 `True`**，否则该行 softmax 会产生 NaN。在实际实现中，padding mask 一般只屏蔽 padding 位置而不屏蔽真实位置的对角线，因此不会出现该问题（另见 Q4 第 4 点）。

一句话概括：**Causal LM 必须使用 Causal Mask，因为训练时（teacher forcing 并行喂入整句）和推理时（逐 token 生成）的可见范围不同；只有加掩码把训练时的可见范围也限制为"只看左侧"，才能切断"标签原文就在输入下一格"这种直接泄漏、消除 train/inference mismatch，让模型真正学到 $P(x_{t+1}\mid x_{\le t})$。**
