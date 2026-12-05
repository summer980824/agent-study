# Transformer FFN 与 Residual Connection

## 1. Transformer FFN 是为了什么？

FFN（Feed-Forward Network，前馈网络）负责对**每个 Token 的表示做进一步的非线性变换**。原始 Transformer 中的公式是：

$$
\operatorname{FFN}(x)=\max(0,xW_1+b_1)W_2+b_2
$$

对应结构：

```text
d_model → d_ff → ReLU → d_model
```

Self-Attention 和 FFN 的职责不同：

- **Self-Attention**：让不同 Token 交换信息，回答“当前 Token 应该关注哪些上下文”。
- **FFN**：在已经获得上下文信息后，对当前 Token 的特征进行加工，回答“如何重新表示这个 Token”。

ReLU 提供了关键的**非线性**。如果没有它，两层 Linear 可以直接合并成一层 Linear：

$$
(xW_1+b_1)W_2+b_2=x(W_1W_2)+(b_1W_2+b_2)
$$

这样无论如何堆叠，本质上都仍然只是一次线性变换，无法表达更复杂的特征关系。

**一句话**：Attention 负责跨 Token 交换信息，FFN 负责对每个 Token 的信息做非线性加工，两者配合增强模型的表达能力。

## 2. 为什么 FFN 中间层通常比 d_model 大？

中间层先升维，可以提供给模型更多特征通道：

```text
d_model → d_ff → d_model
```

例如原始 Transformer 使用：

```text
512 → 2048 → 512
```

也就是 `d_ff = 4 × d_model`。

升维的主要意义是：

1. **增加特征组合的容量**：更多中间神经元可以学习不同的特征响应，再把这些响应组合回原来的表示空间。
2. **让非线性变换更充分**：升维本身只是线性操作，真正的收益来自“升维 → 非线性激活 → 降维”这一整体过程。更多中间维度为 ReLU 提供了更多可选的特征通道。
3. **保持外部接口不变**：第二层将 `d_ff` 投回 `d_model`，因此输出仍可与原始输入做残差相加，也能继续传给后面的 Transformer 层。

中间层并不是越大越好。更大的 `d_ff` 会增加参数量、计算量和显存占用，也可能导致过拟合；`4 × d_model` 是原始 Transformer 采用的经验配置，而不是必须遵守的规则。

**一句话**：先用更大的中间空间提取和组合特征，再压回 `d_model`，是在表达能力、接口一致性和计算成本之间做权衡。

## 3. 为什么 FFN 对每个 Token 独立执行？

FFN 的目的是变换 Token 自身的特征，而不是再次进行 Token 之间的信息交换；跨 Token 的信息交换已经由 Attention 完成。

对于输入：

```text
X: [Batch, Seq, d_model]
```

FFN 实际上对每个 `X[b, s, :]` 使用**同一组** `W_1`、`b_1`、`W_2`、`b_2`：

```python
for batch in range(batch_size):
    for position in range(seq_len):
        output[batch, position] = ffn(x[batch, position])
```

PyTorch 的 `nn.Linear` 直接作用于最后一维，因此不需要真的写双重循环：

```python
hidden = torch.relu(linear1(x))
output = linear2(hidden)
```

这种设计带来几个好处：

- **职责清晰**：Attention 管 Token 间通信，FFN 管 Token 内特征加工。
- **高度并行**：所有位置可以同时进行矩阵运算，不需要按序列位置逐个计算。
- **适配不同序列长度**：参数只依赖 `d_model` 和 `d_ff`，不依赖 `Seq`。
- **不会额外混合位置**：一个 Token 的 FFN 输出不会直接受到其他 Token 输入的影响。

需要注意：**共享参数不等于 Token 之间相互影响**。所有 Token 使用同一套 FFN 权重，但每个 Token 的计算仍然独立。

**一句话**：FFN 是逐 Token 的特征变换器；它共享同一套参数，但不负责跨 Token 通信，因此既简单又能充分并行。

## 4. Residual Connection 解决了什么问题？

Residual Connection（残差连接）的基本形式是：

$$
y=x+F(x)
$$

其中 `F(x)` 是 Attention、FFN 等子层的输出，`x` 是进入该子层之前的原始表示。

它主要解决深层网络中的**优化困难**：

1. **提供直接的信息通路**：子层不必重新生成完整的 Token 表示，只需学习对原始表示的修正量 `F(x)`。如果某个子层暂时没有学到有效变换，原始信息仍可通过 `x` 保留下来。
2. **提供直接的梯度通路**：反向传播时，梯度不仅经过子层，还可以沿着恒等连接直接传回较早的层，从而缓解深层网络中梯度消失和训练困难。
3. **缓解网络加深后的退化问题**：没有残差连接时，增加层数有时会让训练误差反而变大。残差结构让每一层更容易在“保留原表示”和“修改原表示”之间学习合适的平衡。

从梯度角度看：

$$
\frac{\partial L}{\partial x}
=\frac{\partial L}{\partial y}
\left(I+\frac{\partial F(x)}{\partial x}\right)
$$

其中 `I` 对应不经过子层的直接梯度通路。这并不意味着梯度永远不会消失，而是让梯度多了一条更容易传播的路径。

残差相加要求两侧 Shape 兼容；在 Transformer 中通常保持完全相同：

```text
x:               [Batch, Seq, d_model]
sublayer_output: [Batch, Seq, d_model]
输出:             [Batch, Seq, d_model]
```

当前项目中的实现就是：

```python
return x + sublayer_output
```

**一句话**：Residual Connection 通过保留原始信息和提供直接梯度通路，让深层 Transformer 更容易训练；它不是简单提高表达能力，而是改善深层网络的优化。
