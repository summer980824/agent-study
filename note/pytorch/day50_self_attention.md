# Self-Attention：Q、K、V

## Q1: Q、K、V 分别是什么？它们从哪里来？

Q、K、V 分别是 **Query（查询）**、**Key（键）** 和 **Value（值）**。在 Self-Attention 中，它们都来自同一个输入序列的表示 $X$，由 $X$ 经过三个不同的可学习线性投影得到：

$$
Q = XW_Q,\qquad K = XW_K,\qquad V = XW_V
$$

这里的 $X$ 可以是 Embedding 层的输出，也可以是前一个 Transformer Block 的输出。$X$ 的每一行对应一个 token 的向量表示，因此每个 token 都会生成自己的 Query、Key 和 Value。

| 向量 | 直观含义 | 在注意力计算中的作用 |
|---|---|---|
| Query | 我想寻找什么信息？ | 与各个 Key 计算匹配程度 |
| Key | 我具有哪些可被检索的特征？ | 与 Query 匹配，决定被关注的程度 |
| Value | 如果被关注，我实际提供什么信息？ | 按注意力权重进行加权求和 |

具体流程是：

1. 用当前 token 的 Query 与序列中各个 token 的 Key 计算点积，得到注意力分数。
2. 对分数进行缩放和 softmax，得到注意力权重。
3. 用这些权重对各个 token 的 Value 加权求和，得到当前 token 的新表示。

公式为：

$$
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

一句话概括：**Q 和 K 决定“看谁”，V 决定“拿到什么”。**
但是D50的简化版 Self-Attention，不做 Scaling。

## Q2: X、W_Q、W_K、W_V 的形状有什么关系？

设：

- batch size 为 $B$；
- 序列长度为 $N$；
- 输入特征维度为 $d_{\text{model}}$；
- Query 和 Key 的特征维度为 $d_k$；
- Value 的特征维度为 $d_v$。

各矩阵的形状如下：

```text
X:   [B, N, d_model]
W_Q: [d_model, d_k]
W_K: [d_model, d_k]
W_V: [d_model, d_v]
```

线性投影时，矩阵乘法要求 $X$ 的最后一维等于权重矩阵的第一维：

```text
Q = X @ W_Q: [B, N, d_model] @ [d_model, d_k] -> [B, N, d_k]
K = X @ W_K: [B, N, d_model] @ [d_model, d_k] -> [B, N, d_k]
V = X @ W_V: [B, N, d_model] @ [d_model, d_v] -> [B, N, d_v]
```

这里有三个关键点：

1. **序列长度不变。** 投影只改变每个 token 的特征维度，不改变 batch size 和 token 数量。
2. **Q 和 K 的特征维度必须相同。** 只有这样，Query 和 Key 才能计算点积，所以二者都使用 $d_k$。
3. **V 的特征维度可以不同。** $d_v$ 决定注意力输出的特征维度，不要求等于 $d_k$；不过许多具体实现会取相同维度。

随后计算注意力时：

```text
Q @ K.transpose(-2, -1):
[B, N, d_k] @ [B, d_k, N] -> [B, N, N]

attention_weights @ V:
[B, N, N] @ [B, N, d_v] -> [B, N, d_v]
```

在 PyTorch 中通常写成：

```python
q_proj = nn.Linear(d_model, d_k)
k_proj = nn.Linear(d_model, d_k)
v_proj = nn.Linear(d_model, d_v)

Q = q_proj(X)
K = k_proj(X)
V = v_proj(X)
```

注意：`nn.Linear(in_features, out_features)` 的 `weight` 存储形状是 `[out_features, in_features]`，内部计算会对其进行转置。因此，上面数学公式中的 $W_Q$ 对应 PyTorch 中 `q_proj.weight.T`，而不是直接对应 `q_proj.weight` 的存储形状。

## Q3: 为什么 Q、K、V 来自同一个 X，却不意味着它们相同？

因为**输入相同，不代表经过不同变换后的输出相同**。

Self-Attention 中的“Self”是指 Query、Key、Value 都来自**同一个输入序列**，而不是指它们使用相同的投影参数，也不是指 $Q=K=V$。

虽然 $Q$、$K$、$V$ 的输入都是 $X$，但它们分别经过三个独立的线性变换：

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

通常 $W_Q$、$W_K$、$W_V$ 是三组不同的可学习参数。它们分别从 $X$ 中提取适合不同用途的特征：

- $W_Q$ 学习如何表达“要寻找什么”；
- $W_K$ 学习如何表达“有哪些特征可供匹配”；
- $W_V$ 学习如何表达“需要传递什么内容”。

可以把 $X$ 比作同一份原始材料，把三个权重矩阵比作三种不同的加工方式。原材料相同，但加工目的和方式不同，得到的产品自然也不同。

对于序列中的第 $i$ 个 token，其输入向量都是 $x_i$，但：

$$
q_i=x_iW_Q,\qquad k_i=x_iW_K,\qquad v_i=x_iW_V
$$

所以 $q_i$、$k_i$、$v_i$ 通常也不相同。只有在投影维度相同、投影参数也完全相同等特殊条件下，它们才可能相等；标准 Self-Attention 并不会这样共享三组投影参数。

**核心区别：Q、K、V 共享的是输入来源，不是投影参数，也不是最终数值。**
