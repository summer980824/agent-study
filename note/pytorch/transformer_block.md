# Transformer Block

> 对应 notebook：`notebooks/day57_transformer_block.ipynb`
>
> 对应实现：`agent_study/pytorch/block.py`

## 1. Pre-LN 的结构

一个 Transformer Block 通常包含两个子层：多头自注意力（MHA）和前馈网络（FFN），每个子层都有残差连接。当前实现采用 **Pre-LN**，即先对子层输入做 LayerNorm，再把子层输出加回原始残差流。

设 Block 输入为 $x$，Attention 后的残差状态为 $h$，最终输出为 $y$：

$$
h = x + \operatorname{MHA}(\operatorname{LN}_1(x), \text{mask})
$$

$$
y = h + \operatorname{FFN}(\operatorname{LN}_2(h))
$$

对应代码：

```python
normalized = self.norm1(x)
attn_output, _ = self.mha(
    normalized, normalized, normalized, mask=mask
)
x = self.residual(x, attn_output)

normalized = self.norm2(x)
ffn_output = self.ffn(normalized)
x = self.residual(x, ffn_output)
```

需要特别注意：**LayerNorm 的输出只送入 Attention 或 FFN，残差相加使用的是归一化之前的表示**。因此，Pre-LN 的残差流本身始终保留恒等通路：

```text
x ────────────────────────► h ────────────────────────► y
│                            │                           ▲
└─► LN1 ─► MHA ─────────────►+                           │
                             └─► LN2 ─► FFN ─────────────►+
```

一句话：**Pre-LN 不是先归一化再做残差相加，而是归一化子层分支，原始表示沿残差主流直接传递。**

## 2. Pre-LN 与 Post-LN 的主要区别

### 2.1 Post-LN 的结构

原始 Transformer 论文采用 **Post-LN**：先做子层计算和残差相加，再对相加结果归一化。

$$
h = \operatorname{LN}_1(x + \operatorname{MHA}(x, \text{mask}))
$$

$$
y = \operatorname{LN}_2(h + \operatorname{FFN}(h))
$$

对应伪代码：

```python
x = norm1(x + mha(x, x, x, mask=mask))
x = norm2(x + ffn(x))
```

### 2.2 对比

| 对比项 | Pre-LN | Post-LN |
|---|---|---|
| 归一化位置 | 子层之前 | 残差相加之后 |
| Attention 分支输入 | $\operatorname{LN}_1(x)$ | $x$ |
| 残差主流是否经过 LN | 否，保留恒等通路 | 是，每个子层后都会经过 LN |
| 深层训练 | `通常更稳定、更容易优化` | 更依赖学习率 warmup 等训练策略 |
| 子层输入尺度 | 每次进入子层前都被归一化 | 子层输入是上一子层归一化后的残差状态 |
| 完整模型末尾 | 通常需要额外的 final LayerNorm | 每个 Block 已输出归一化结果，通常不需要仅为此再添加 final LN |

Pre-LN 残差流可以写成：

$$
x_{l+1}=x_l+F_l(\operatorname{LN}(x_l))
$$

即使子层变换 $F_l$ 很难学习，$x_l$ 仍可直接传到下一层。Post-LN 则把残差和也放进归一化：

$$
x_{l+1}=\operatorname{LN}(x_l+F_l(x_l))
$$

归一化改变了残差主流的变换形式，因此两者的训练动力学不同。

**Pre-LN 和 Post-LN 都是合法结构，不能仅凭归一化位置判断代码错误。** 如果目标是复现原始论文，应使用 Post-LN；如果目标是实现现代深层 Decoder-only 模型，Pre-LN 通常更自然。

## 3. `LayerNorm(d_model)` 实际归一化哪个维度

当前输入形状为：

```text
[B, L, D]
```

- $B$：batch size
- $L$：序列长度
- $D=d_{model}$：每个 Token 的特征维度

```python
nn.LayerNorm(d_model)
```

归一化的是**最后一维 $D$**。它对每个位置上的 Token 特征向量 `x[b, t, :]` 独立计算均值和方差：

$$
\mu_{b,t}=\frac{1}{D}\sum_{i=1}^{D}x_{b,t,i}
$$

$$
\sigma^2_{b,t}=\frac{1}{D}\sum_{i=1}^{D}(x_{b,t,i}-\mu_{b,t})^2
$$

$$
\hat{x}_{b,t,i}=\frac{x_{b,t,i}-\mu_{b,t}}{\sqrt{\sigma^2_{b,t}+\epsilon}}
$$

最后再应用可学习的缩放和平移：

$$
\operatorname{LN}(x)_{b,t,i}=\gamma_i\hat{x}_{b,t,i}+\beta_i
$$

其中 `weight`（$\gamma$）和 `bias`（$\beta$）的形状都是 `[D]`。

例如输入形状为 `[2, 5, 16]` 时：

- 有 $2\times5=10$ 个 Token 向量。
- 每个向量在自己的 16 个特征上独立归一化。
- 不跨 batch 归一化。
- 不跨序列位置归一化。
- 输出形状仍然是 `[2, 5, 16]`。

```python
norm = nn.LayerNorm(16)
x = torch.randn(2, 5, 16)
y = norm(x)

assert y.shape == x.shape
```

这也解释了为什么 LayerNorm 不会破坏因果约束：**不同 Token 之间不共享均值或方差，未来 Token 不会通过归一化统计量影响过去的 Token。**

## 4. 一个 Block 的完整数据流

设：

- 输入 `x` 的形状为 `[B, L, D]`。
- 注意力头数为 $H$。
- 每个头的维度为 $d_k=D/H$。
- FFN 中间维度为 $F=d_{ff}$。

### 4.1 Attention 子层

```text
输入 x: [B, L, D]
    │
    ├─ LN1：逐 Token 归一化最后一维
    │      [B, L, D]
    │
    ├─ Q/K/V 线性投影
    │      Q, K, V: [B, L, D]
    │
    ├─ 拆成多个注意力头
    │      Q, K, V: [B, H, L, d_k]
    │
    ├─ Q @ K.transpose(-2, -1)
    │      scores: [B, H, L, L]
    │
    ├─ 除以 sqrt(d_k)
    │
    ├─ 应用 mask
    │      被屏蔽位置的 score 设为 -inf
    │
    ├─ softmax(dim=-1)
    │      weights: [B, H, L, L]
    │
    ├─ weights @ V
    │      每个头的输出: [B, H, L, d_k]
    │
    ├─ 合并注意力头
    │      [B, L, D]
    │
    ├─ out_proj 输出投影
    │      attn_output: [B, L, D]
    │
    └─ 残差相加：h = x + attn_output
           h: [B, L, D]
```

Attention 是 Block 中负责**跨 Token 信息交换**的部分。使用 causal mask 时，位置 $t$ 只能读取 $0...t$ 的信息，不能读取未来位置。

### 4.2 FFN 子层

```text
Attention 后的残差状态 h: [B, L, D]
    │
    ├─ LN2：逐 Token 归一化最后一维
    │      [B, L, D]
    │
    ├─ linear1：D → F
    │      [B, L, F]
    │
    ├─ ReLU 激活
    │      [B, L, F]
    │
    ├─ linear2：F → D
    │      ffn_output: [B, L, D]
    │
    └─ 残差相加：y = h + ffn_output
           y: [B, L, D]
```

FFN 对所有 Token 使用同一组参数，但每个 Token 的计算相互独立，不负责跨 Token 通信。

整个 Block 的输入和输出形状相同：

```text
[B, L, D] → TransformerBlock → [B, L, D]
```

因此多个 Block 可以直接堆叠。

## 5. 为什么 Attention 和 FFN 需要独立的 LayerNorm

当前实现使用两个不同的 LayerNorm 实例：

```python
self.norm1 = nn.LayerNorm(d_model)
self.norm2 = nn.LayerNorm(d_model)
```

它们虽然输入维度相同，但作用位置和输入分布不同：

- `norm1` 接收 Block 的原始残差状态 $x$，为 Attention 准备输入。
- `norm2` 接收经过 Attention 更新后的残差状态 $h=x+\operatorname{MHA}(\cdots)$，为 FFN 准备输入。

经过 Attention 和残差相加后，Token 表示的均值、方差和特征分布都可能发生变化。因此，进入 FFN 前需要重新归一化。

更重要的是，两个 LayerNorm 都拥有独立的 $\gamma$ 和 $\beta$：

- `norm1` 可以学习适合 Q/K/V 投影的特征尺度。
- `norm2` 可以学习适合 FFN 非线性变换的特征尺度。
- 两者可以分别适应不同子层的训练需求，不必共享同一套缩放和平移参数。

如果共享同一个 LayerNorm：

1. 同一组参数会接收两个不同位置、不同分布的梯度。
2. 一个子层需要的缩放可能不适合另一个子层。
3. 两个子层的归一化行为被耦合，优化自由度更低。

共享在形状上并非不可行，但独立 LayerNorm 是更常见、更灵活的设计。

**独立 LayerNorm 不等于在每个子层内部反复归一化。** 当前 Pre-LN 结构只在 Attention 和 FFN 分支入口各归一化一次。

## 6. 为什么现代深层 Transformer 通常更倾向于 Pre-LN

### 6.1 保留直接的恒等残差通路

Pre-LN 中，信息可以沿着 $x \rightarrow h \rightarrow y$ 的加法路径传播，不必在每个子层后经过 LayerNorm。反向传播时也存在直接的梯度通路：

$$
\frac{\partial x_{l+1}}{\partial x_l}
=I+\frac{\partial F_l(\operatorname{LN}(x_l))}{\partial x_l}
$$

其中恒等项 $I$ 为梯度提供了一条不经过子层参数的路径，有助于缓解深层网络中的梯度衰减和优化困难。

### 6.2 子层输入尺度更稳定

Attention 和 FFN 每次都接收归一化后的输入。即使残差流的尺度随层数变化，子层也不会直接接收不断放大的原始残差表示，前向计算更容易控制。

### 6.3 深层堆叠更容易优化

Post-LN 把 LayerNorm 放在残差和之后，残差分支与归一化相互耦合。在层数较深、训练初期参数不合适时，更容易出现训练不稳定，对学习率 warmup 等策略更敏感。

Pre-LN 通常：

- 更容易训练很深的网络。
- 对学习率 warmup 的依赖相对较小。
- 在大型 Decoder-only 语言模型中得到广泛采用。

现代模型还经常把 LayerNorm 替换为 RMSNorm，形成 **Pre-RMSNorm**；归一化放置在子层之前的思想没有改变。

### 6.4 Pre-LN 不是无条件更好

使用 Pre-LN 时需要注意：

1. **完整模型末尾通常需要 final LayerNorm**：Block 返回的是最后一次残差相加的结果，并未经过 `norm2`；`norm2` 只归一化 FFN 的输入。
2. **残差流尺度可能随深度增长**：子层输出不断累加，虽然子层输入经过归一化，但残差流本身仍可能变大。
3. **Post-LN 并非不能使用**：经过良好调参的 Post-LN 仍然可以取得很好的效果，具体选择还取决于模型规模、任务和训练策略。

## 总结

当前 Block 的完整计算可以压缩为：

```python
attn_input = norm1(x)
x = x + mha(attn_input, attn_input, attn_input, mask=mask)[0]
x = x + ffn(norm2(x))
```

它同时满足：

- Pre-LN：归一化位于两个子层之前。
- 残差连接：子层只学习对原始表示的增量。
- 特征维归一化：每个 Token 独立在 `d_model` 维上计算统计量。
- 形状保持：输入和输出都是 `[B, L, D]`。
- 独立归一化参数：Attention 和 FFN 分别使用 `norm1`、`norm2`。
- 因果约束：mask 会传入 Attention，阻止位置读取未来 Token。
