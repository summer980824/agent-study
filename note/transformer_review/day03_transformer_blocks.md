## FFN, Residual和LayerNorm
FFN 负责逐位置非线性加工（D → Dff → D）
Residual 解决梯度直传与保留原信息（要求输入输出同维）
LayerNorm 稳定每个 Token 最后一维 D 的数值分布。

## Decoder 中的 Cross-Attention 与 Self-Attention 有什么区别？

- **输入来源**：Self-Attention 的 Q、K、V 都来自 Decoder 当前序列；Cross-Attention 的 Q 来自 Decoder，K、V 来自 Encoder 的输出。
- **关注对象**：Self-Attention 让每个目标位置关注目标序列中的其他位置；Cross-Attention 让每个目标位置关注源序列，从 Encoder 表示中提取相关信息。
- **掩码**：Decoder Self-Attention 通常使用因果掩码，禁止当前位置看到未来 Token；Cross-Attention 通常不使用因果掩码，但可以屏蔽源序列中的 padding 位置。
- **注意力矩阵形状**：若目标序列长度为 `L_dec`，源序列长度为 `L_enc`，则 Self-Attention 的注意力矩阵为 `L_dec × L_dec`，Cross-Attention 为 `L_dec × L_enc`。

## Self-Attention（Q/K/V 同源）与 Cross-Attention（Q 来自 Decoder，K/V 来自 Encoder）的输入来源和权重矩阵形状差异

设模型维度为 `D`，单个注意力头的 `d_k`、`d_v` 分别为键和值的维度：

- 两种注意力的投影权重都可以写成 `W_Q ∈ R^(D × d_k)`、`W_K ∈ R^(D × d_k)`、`W_V ∈ R^(D × d_v)`。只要输入特征维度相同，**权重矩阵的形状没有区别**，区别在于它们所作用的输入不同。
- Self-Attention 中，同一个输入 `X ∈ R^(L × D)` 分别与三个权重矩阵相乘，得到 `Q ∈ R^(L × d_k)`、`K ∈ R^(L × d_k)`、`V ∈ R^(L × d_v)`。
- Cross-Attention 中，`X_dec ∈ R^(L_dec × D)` 生成 Q，`X_enc ∈ R^(L_enc × D)` 生成 K 和 V，因此 Q 的长度是 `L_dec`，K、V 的长度是 `L_enc`。
- Cross-Attention 最终输出形状为 `L_dec × d_v`，序列长度由 Q 决定。多头注意力只是把多个头的结果拼接后再做一次输出投影，上述长度关系不变。

## 为什么 Cross-Attention 可以接受不同长度的输入？

注意力只要求 **Q 与 K 的特征维度相同**，以及 **K 与 V 的序列长度相同**，并不要求 Q 与 K/V 的序列长度相同。

计算 `QK^T` 时，`Q ∈ R^(L_dec × d_k)` 与 `K^T ∈ R^(d_k × L_enc)` 可以相乘，得到 `L_dec × L_enc` 的分数矩阵。每一行表示一个 Decoder 位置对所有 Encoder 位置的相关程度，随后沿 Encoder 位置这一维做 softmax，再与 `V ∈ R^(L_enc × d_v)` 相乘，得到 `L_dec × d_v` 的输出。因此，源序列和目标序列可以有不同的长度。