# Scaled Dot-Product Attention

对应实验：`notebooks/day51_scaled_dot_product_attention.ipynb`

核心实现：`agent_study/pytorch/attention.py`

## Q1: Attention 的完整公式是什么？

Scaled Dot-Product Attention 的公式为：

$$
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

在 Self-Attention 中，Q、K、V 都由同一个输入 $X$ 经过不同的可学习线性投影得到：

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

其中，$d_k$ 是 Query 和 Key 的特征维度，也就是 `key` 的最后一维；它不是 $d_{\text{model}}$，也不是 Value 的维度 $d_v$。

完整计算可以拆成四步：

$$
S=QK^T
$$

$$
\widetilde{S}=\frac{S}{\sqrt{d_k}}
$$

$$
A=\operatorname{softmax}(\widetilde{S})
$$

$$
O=AV
$$

各符号的含义如下：

1. $S$：原始注意力分数，$S_{ij}=q_i\cdot k_j$ 表示第 $i$ 个 Query 与第 $j$ 个 Key 的匹配程度。
2. $\widetilde{S}$：缩放后的注意力分数，避免分数的尺度随 $d_k$ 增大而过大。
3. $A$：注意力权重。softmax 沿最后一维计算，因此每个 Query 对应的一行权重之和为 1。
4. $O$：注意力输出，每行都是所有 Value 的加权和。

以 Self-Attention 为例，各矩阵形状为：

```text
X: [B, N, d_model]
Q: [B, N, d_k]
K: [B, N, d_k]
V: [B, N, d_v]

Q @ K.transpose(-2, -1):
[B, N, d_k] @ [B, d_k, N] -> [B, N, N]

attention_weights @ V:
[B, N, N] @ [B, N, d_v] -> [B, N, d_v]
```

对应的核心 PyTorch 实现为：

```python
d_k = key.size(-1)
scores = query @ key.transpose(-2, -1)
scores = scores / (d_k ** 0.5)
weights = torch.softmax(scores, dim=-1)
output = weights @ value
```

一句话概括：**Q 和 K 决定“看谁”，softmax 决定“看多少”，V 决定“实际取出什么信息”。**

## Q2: 为什么需要 Scaling？

Scaling 的主要目的是：**防止点积分数的尺度随维度增大，使 softmax 进入饱和区，导致梯度过小。**

### 1. 点积的方差会随维度增大

设 Query 和 Key 分别为：

$$
q=(q_1,\ldots,q_{d_k}),\qquad k=(k_1,\ldots,k_{d_k})
$$

假设 Q、K 各维度相互独立，均值为 0、方差为 1：

$$
\mathbb{E}[q_i]=\mathbb{E}[k_i]=0
$$

$$
\operatorname{Var}(q_i)=\operatorname{Var}(k_i)=1
$$

它们的点积为：

$$
q\cdot k=\sum_{i=1}^{d_k}q_i k_i
$$

每个乘积项的均值为：

$$
\mathbb{E}[q_i k_i]
=\mathbb{E}[q_i]\mathbb{E}[k_i]
=0
$$

每个乘积项的方差为：

$$
\begin{aligned}
\operatorname{Var}(q_i k_i)
&=\mathbb{E}[q_i^2k_i^2]-(\mathbb{E}[q_i k_i])^2\\
&=\mathbb{E}[q_i^2]\mathbb{E}[k_i^2]-0\\
&=1
\end{aligned}
$$

由于各维度独立，独立随机变量之和的方差等于方差之和：

$$
\operatorname{Var}(q\cdot k)
=\sum_{i=1}^{d_k}\operatorname{Var}(q_i k_i)
=d_k
$$

因此，原始点积的标准差为：

$$
\operatorname{Std}(q\cdot k)=\sqrt{d_k}
$$

也就是说，维度越大，点积的典型绝对值通常越大。例如 $d_k=512$ 时，标准差约为 $\sqrt{512}\approx22.6$。

### 2. 分数过大会使 softmax 饱和

softmax 为：

$$
p_i=\frac{e^{s_i}}{\sum_j e^{s_j}}
$$

输入分数之间的差距越大，指数运算后的差距就越极端，输出会接近 one-hot：最大分数对应的位置概率接近 1，其余位置概率接近 0。

softmax 的导数为：

$$
\frac{\partial p_i}{\partial s_j}
=p_i(\delta_{ij}-p_j)
$$

当 $p$ 接近 one-hot 时，这些导数通常也接近 0，导致反向传播经过 softmax 时梯度过小，注意力权重难以继续学习。

Scaling 将 softmax 的输入控制在较温和的范围内，使注意力分布不过早变得极端，从而改善训练初期的梯度传播。

注意：这里的推导依赖独立性、零均值和单位方差假设。训练后的真实 Q、K 不一定严格满足这些条件，因此 Scaling 不保证实际方差永远恰好为 1，而是避免分数尺度随维度系统性膨胀。

## Q3: Scaling 前后的 Softmax 有什么对比？

沿用 Attention Bridge 实验中的分数：

```python
scores = torch.tensor([1., 1., 2.])
```

假设 $d_k=4$，则 $\sqrt{d_k}=2$，缩放后的分数为：

```text
原始分数: [1.0, 1.0, 2.0]
缩放分数: [0.5, 0.5, 1.0]
```

分别进行 softmax：

| 计算方式 | Softmax 输入 | 注意力权重 | 最大权重 |
|---|---|---|---:|
| Scaling 前 | `[1.0, 1.0, 2.0]` | `[0.2119, 0.2119, 0.5761]` | 0.5761 |
| Scaling 后 | `[0.5, 0.5, 1.0]` | `[0.2741, 0.2741, 0.4519]` | 0.4519 |

可以看到：

- 两种方式中，第三个位置的分数都最大，因此第三个位置都获得最大权重。
- Scaling 后，分数之间的差距被压缩，注意力权重更加平滑。
- Scaling 前，权重更集中；如果分数继续增大，权重就会更接近 one-hot。
- 两种权重各自之和仍然为 1，因为 Scaling 不改变 softmax 的归一化作用。

Day51 实验中也能看到相同现象：未缩放时，某些 Query 对某个位置的注意力权重接近 1，其余位置接近 0；缩放后，权重分布在多个位置之间。

因此，Scaling 的效果不是改变分数的大小排名，而是**改变 softmax 分布的尖锐程度**。由于除数 $\sqrt{d_k}$ 是正数，分数排序不变，但权重分配会改变。

还要区分两种看似相似的操作：

- **除以 $\sqrt{d_k}$**：控制分数尺度，会改变 softmax 的输出分布。
- **softmax 前减去每行最大值**：提高数值稳定性；由于 softmax 的平移不变性，数学上不会改变输出分布。

## Q4: 为什么 Transformer 的 Attention 需要除以 $\sqrt{d_k}$？

因为原始点积的**标准差**约为 $\sqrt{d_k}$，除以标准差可以将缩放后的方差恢复为约 1。

设原始分数为 $S=q\cdot k$，根据前面的推导：

$$
\operatorname{Var}(S)=d_k
$$

方差对常数缩放满足：

$$
\operatorname{Var}(cS)=c^2\operatorname{Var}(S)
$$

取 $c=1/\sqrt{d_k}$，得到：

$$
\begin{aligned}
\operatorname{Var}\left(\frac{S}{\sqrt{d_k}}\right)
&=\frac{1}{d_k}\operatorname{Var}(S)\\
&=\frac{d_k}{d_k}\\
&=1
\end{aligned}
$$

因此：

$$
\operatorname{Std}\left(\frac{S}{\sqrt{d_k}}\right)\approx1
$$

这就是选择 $\sqrt{d_k}$ 的直接原因：**它是当前假设下点积的标准差，用它做除数恰好完成尺度归一化。**

### 为什么不直接除以 $d_k$？

如果除以 $d_k$，则：

$$
\operatorname{Var}\left(\frac{S}{d_k}\right)
=\frac{d_k}{d_k^2}
=\frac{1}{d_k}
$$

此时标准差为 $1/\sqrt{d_k}$。维度越大，所有分数越接近 0，softmax 会趋向均匀分布，模型又难以区分哪些位置更相关。

所以两种极端都需要避免：

- **不缩放**：分数尺度随 $\sqrt{d_k}$ 增大，softmax 容易饱和并接近 one-hot。
- **除以 $d_k$**：分数被过度压缩，softmax 容易接近均匀分布。
- **除以 $\sqrt{d_k}$**：在上述假设下将方差恢复为约 1，保留适中的分数差异。

一句话总结：**点积把 $d_k$ 个单位方差的随机项累加，使方差变为 $d_k$、标准差变为 $\sqrt{d_k}$；除以 $\sqrt{d_k}$ 可以把分数尺度拉回稳定范围，避免 softmax 因输入过大而饱和。**
