# Decoder-only Transformer

> 对应 notebook：`notebooks/day58_decoder_only.ipynb`
>
> 对应实现：`agent_study/pytorch/decoder.py`

本文使用以下符号：

- $B$：batch size，一次输入多少个序列。
- $L$：序列长度，每个序列包含多少个 Token。
- $D=d_{model}$：每个 Token 的隐藏向量维度。
- $V=vocab\_size$：词表中 Token 的总数。

完整数据流为：

```text
文本
  → Tokenizer
  → Token IDs [B, L]
  → Token Embedding + Positional Encoding [B, L, D]
  → Decoder Block × N [B, L, D]
  → Final LayerNorm [B, L, D]
  → LM Head [B, L, V]
  → 每个位置上的词表预测分数
```

## 1. Decoder Block 的作用是什么？

Decoder Block 的核心作用是：**在不能读取未来 Token 的约束下，结合已有上下文，更新每个位置的隐藏表示。**

当前实现采用 Pre-LN 结构，每个 Block 包含两个子层：

```text
输入 x [B, L, D]
  │
  ├─ LayerNorm → Masked Multi-Head Self-Attention ─┐
  │                                                ├─ 残差相加
  │◄───────────────────────────────────────────────┘
  │
  ├─ LayerNorm → Feed Forward Network ─────────────┐
  │                                                ├─ 残差相加
  │◄───────────────────────────────────────────────┘
  ▼
输出 [B, L, D]
```

用公式表示：

$$
h=x+\operatorname{MaskedMHA}(\operatorname{LN}_1(x))
$$

$$
y=h+\operatorname{FFN}(\operatorname{LN}_2(h))
$$

两个子层分工不同：

- **Masked Self-Attention**：负责跨 Token 的信息交换。位置 $t$ 可以关注 $0\ldots t$，但 causal mask 会屏蔽 $t+1$ 之后的未来 Token。
- **FFN**：负责对每个位置的表示独立进行非线性加工，不负责 Token 之间的信息交换。
- **残差连接**：保留原始信息，并提供更直接的梯度传播路径。
- **LayerNorm**：稳定每个 Token 进入子层前的特征分布。

因此，Block 的输出不是词表上的预测结果，而是更加适合预测下一个 Token 的 **Hidden States**。最后还需要 Final LayerNorm 和 LM Head 才能得到 logits。

## 2. 为什么 GPT 可以通过堆叠多个 Decoder Block 构成模型？

### 2.1 每个 Block 都保持输入输出 Shape 一致

一个 Block 的输入和输出都是：

```text
[B, L, D] → Decoder Block → [B, L, D]
```

所以上一个 Block 的输出可以直接作为下一个 Block 的输入，不需要改变序列长度或隐藏维度：

```python
for block in self.blocks:
    x = block(x, mask=mask)
```

`nn.ModuleList` 会注册每一层的参数，使这些参数能够被优化器找到：

```python
self.blocks = nn.ModuleList([
    TransformerBlock(d_model, num_heads, d_ff)
    for _ in range(num_layers)
])
```

### 2.2 不同层可以逐步加工表示

每个 Block 都有自己独立的 Attention、FFN 和 LayerNorm 参数，并不是重复执行同一个固定函数。

可以粗略地理解为：

- 较浅层先根据局部上下文更新 Token 表示。
- 后续层在前一层已经融合了上下文的基础上继续加工。
- 更深的层可以组合更加抽象、范围更长的依赖关系。

这是一种逐步构建表示的过程，不应机械地理解为“第几层固定负责哪一种语言规则”。

### 2.3 残差连接和归一化让深层堆叠可以训练

Pre-LN Block 可以写成：

$$
x_{l+1}=x_l+F_l(\operatorname{LN}(x_l))
$$

原始表示可以通过 $x_l$ 直接传递到下一层，梯度也存在直接的恒等通路。这使模型在增加层数时更容易优化。

### 2.4 堆叠不会破坏因果约束

每一层 Self-Attention 都使用同一个 causal mask。只要每一层都禁止位置读取未来，那么经过任意多层后，位置 $t$ 的表示仍然只依赖 $0\ldots t$。

因此可以增加模型的深度和表达能力，同时仍然满足自回归生成的要求。

## 3. Token IDs 如何转换成 Transformer 能处理的向量？

Tokenizer 先把文本转换成整数 ID：

```text
文本 → Token IDs
```

例如：

```python
input_ids = torch.tensor([
    [1, 2, 3, 4, 5],
    [5, 4, 3, 2, 1],
])
```

输入 Shape 是 `[B, L]`。这些整数只是词表索引，本身不是适合 Attention 和 FFN 计算的语义向量。

模型通过 `nn.Embedding` 完成转换：

```python
self.token_embedding = nn.Embedding(vocab_size, d_model)
```

Embedding 的权重是一张可训练的查找表：

```text
embedding.weight: [V, D]
```

输入 ID 为 $i$ 时，直接取出第 $i$ 行，得到一个 $D$ 维向量：

```python
embedding_output = self.token_embedding(input_ids)
```

Shape 变化为：

```text
Token IDs:         [B, L]
Embedding output:  [B, L, D]
```

例如 `B=2, L=5, D=8` 时，输出为 `[2, 5, 8]`。

但 Self-Attention 本身不包含顺序信息，因此还需要加入位置信息：

```python
x = self.token_embedding(input_ids)
x = self.position_encoding(x)
```

最终进入 Block 的表示同时包含：

- **Token Embedding**：这个 Token 是什么。
- **Positional Encoding**：这个 Token 位于什么位置。

相同 Token 在不同位置会共享同一个基础 Embedding，但加上不同位置的编码后，进入 Block 的向量会不同。

## 4. 为什么模型输出维度是 vocab_size，而不是 d_model？

因为 **Hidden States 的用途和最终输出的用途不同**。

### Hidden States：描述每个位置的上下文表示

Decoder Blocks 输出：

```text
[B, L, D]
```

其中 $D=d_{model}$ 是模型内部表示的宽度。它适合进行 Attention、FFN 和残差计算，是模型的超参数，与词表大小可以独立选择。

### Logits：描述词表中每个候选 Token 的得分

语言模型在每个位置都要回答：

> 词表中的每一个 Token，分别有多适合作为下一个 Token？

词表中有 $V$ 个候选，就必须产生 $V$ 个分数，所以最终输出为：

```text
[B, L, V]
```

例如当前实现中：

```text
D = 8
V = 11
Hidden States: [2, 5, 8]
Logits:        [2, 5, 11]
```

最后一维 `11` 不是隐藏特征，而是词表中 11 个候选 Token 各自的预测分数。

如果输出仍然只有 $D$ 维，而 $D\neq V$，它就没有为每个候选 Token 提供一个对应分数，不能直接计算词表上的分类概率。

训练时可以并行计算所有位置的 next-token loss；生成时通常只取最后一个位置：

```python
next_token_logits = logits[:, -1, :]  # [B, V]
```

## 5. LM Head 如何把 Hidden States 转换成词汇表上的预测分数？

LM Head 是一个线性层：

```python
self.lm_head = nn.Linear(d_model, vocab_size)
```

在送入 LM Head 前，当前实现先对 Block 的输出做最终归一化：

```python
x = self.final_norm(x)
logits = self.lm_head(x)
```

设某个位置的 Hidden State 为 $h\in\mathbb{R}^{D}$，LM Head 执行：

$$
z=hW^T+b
$$

其中：

- $W$ 的 Shape 为 `[V, D]`。
- $b$ 的 Shape 为 `[V]`。
- $z$ 的 Shape 为 `[V]`，即词表中每个 Token 一个 logit。

`nn.Linear` 会作用于输入的最后一维，并对所有 batch 和序列位置共享同一组权重：

```text
[B, L, D] → LM Head → [B, L, V]
```

可以把它理解为一个分类器：

- 输入：当前位置的上下文向量。
- 输出：每个候选 Token 的匹配分数。
- 分数越高，模型越倾向于选择对应 Token。

LM Head **不执行 Softmax**。训练时通常直接把 logits 传给 `nn.CrossEntropyLoss`，因为该损失函数内部已经包含相应的 `log_softmax` 计算：

```python
loss = nn.CrossEntropyLoss()(
    logits.reshape(-1, vocab_size),
    targets.reshape(-1),
)
```

生成时可以按需使用 Softmax 采样，或直接取最大 logit：

```python
next_token_id = next_token_logits.argmax(dim=-1)
```

Softmax 只把分数转换为概率，不会改变最大分数对应的 Token。

## 6. GPT 为什么是 Decoder-only，而不是 Encoder-Decoder？

因为 GPT 的主要任务是 **自回归语言建模**：根据同一个序列中已经出现的 Token，预测下一个 Token。

$$
P(x_{t+1}\mid x_0,\ldots,x_t)
$$

在这种任务中：

- 输入和输出属于同一个 Token 序列。
- 没有另一个需要单独编码的源序列。
- 当前位置需要读取左侧历史，同时不能读取未来。
- Masked Self-Attention 已经能够完成这种上下文建模。

因此 GPT 只需要堆叠带 causal mask 的 Decoder Block，不需要额外的 Encoder。

### Encoder-Decoder 适合什么任务？

原始 Transformer 的 Encoder-Decoder 更适合输入和输出是两个不同序列的任务，例如机器翻译：

```text
英文源序列 → Encoder → 源序列表示
                         │
目标序列前缀 → Decoder → Cross-Attention
                         │
                         ▼
                   预测下一个目标 Token
```

其中：

- **Encoder Self-Attention** 通常可以双向读取完整源序列。
- **Decoder Self-Attention** 使用 causal mask，只能读取已经生成的目标序列前缀。
- **Cross-Attention** 让 Decoder 读取 Encoder 的输出：Query 来自 Decoder，Key 和 Value 来自 Encoder。

GPT 没有独立的源序列需要编码，因此去掉 Encoder 和 Cross-Attention，结构更直接，也便于统一处理各种可以表示为“根据前文生成后文”的任务。

**Decoder-only 不表示模型只有原始 Transformer Decoder 的全部结构。** GPT 保留的是因果自回归部分，通常不包含原始 Encoder-Decoder 架构中的 Cross-Attention。

## 总结

```text
Token IDs [B, L]
  ↓ Embedding 查表并加入位置信息
Hidden States [B, L, D]
  ↓ N 个保持 Shape 的 Decoder Block，逐层融合和加工上下文
Hidden States [B, L, D]
  ↓ Final LayerNorm + LM Head
Logits [B, L, V]
  ↓ 取最后位置并选择或采样
Next Token ID
```

- Decoder Block 负责构建上下文表示，不直接输出 Token。
- Block 输入输出 Shape 相同，因此可以堆叠。
- Embedding 把离散 Token ID 转为连续向量，位置编码补充顺序信息。
- $d_{model}$ 是内部表示维度，$vocab\_size$ 是候选类别数量。
- LM Head 是每个位置共享的线性分类器，把 $D$ 维隐藏状态映射为 $V$ 个 logits。
- GPT 的任务只需要根据已有序列预测后续 Token，所以采用 Decoder-only，而不需要独立 Encoder。
