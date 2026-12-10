# Mini Transformer Training

> 对应 notebook：`notebooks/day60_mini_transformer_training.ipynb`
>
> 对应实现：`agent_study/pytorch/train_mini_transformer.py`

本文使用以下符号：

- $B$：batch size。
- $L$：输入序列长度，即 `seq_len`。
- $V$：词汇表大小，即 `vocab_size`。
- $\theta$：Transformer 中所有可训练参数。

## 1. 如何使用 CrossEntropyLoss 计算 Next-token Prediction Loss？

### 1.1 每个位置都是一个词表分类任务

Next-token Prediction 的目标是：根据位置 $t$ 及其左侧的上下文，预测位置 $t+1$ 的 Token。

```text
Input: [1, 2, 3]
Label: [2, 3, 4]
```

模型为每个输入位置输出 $V$ 个 logits：

```text
inputs: [B, L]
logits: [B, L, V]
labels: [B, L]
```

其中：

- `logits[b, t, :]` 是第 $b$ 条样本在位置 $t$ 对下一个 Token 的 $V$ 个预测分数。
- `labels[b, t]` 是同一位置正确的下一个 Token ID。
- 一个 batch 包含 $B\times L$ 个 next-token 分类目标，而不只是 $B$ 个序列末尾的分类目标。

### 1.2 从 logits 到交叉熵损失

设某个位置的 logits 为 $z=[z_0,\ldots,z_{V-1}]$，正确 Token ID 为 $y$。Softmax 给出的预测概率为：

$$
p_i=\frac{e^{z_i}}{\sum_{j=0}^{V-1}e^{z_j}}
$$

该位置的交叉熵损失是正确 Token 的负对数概率：

$$
\ell=-\log p_y=-z_y+\log\sum_{j=0}^{V-1}e^{z_j}
$$

正确 Token 的预测概率越高，损失越小；预测概率越低，损失越大。

`nn.CrossEntropyLoss` 内部已经合并了 `log_softmax` 和负对数似然损失，因此应直接传入 **未归一化的 logits**，不要提前手动执行 Softmax：

```python
criterion = nn.CrossEntropyLoss()
loss = criterion(
    logits.reshape(-1, vocab_size),
    labels.reshape(-1),
)
```

默认 `reduction="mean"`，所以返回的 `loss` 是一个标量，表示当前 batch 中所有 $B\times L$ 个预测位置的平均损失。训练时以这个平均损失作为优化目标。

## 2. 如何通过 Backpropagation 更新 Transformer 参数？

### 2.1 Forward Pass 建立计算图

```python
logits = model(inputs)
loss = criterion(
    logits.reshape(-1, vocab_size),
    labels.reshape(-1),
)
```

前向传播的数据流为：

```text
Token IDs
  → Token Embedding + Positional Encoding
  → Transformer Blocks
  → Final LayerNorm
  → LM Head
  → Logits
  → CrossEntropyLoss
  → 标量 Loss
```

只要模型参数设置了 `requires_grad=True`，PyTorch 就会记录产生 `loss` 所需的张量运算，形成计算图。

### 2.2 Backward Pass 计算梯度

对单个位置的 logits，交叉熵损失有一个重要的梯度形式：

$$
\frac{\partial \ell}{\partial z_i}=p_i-\mathbb{1}(i=y)
$$

也就是说：

- 正确类别的 logit 会获得提高其分数的梯度信号。
- 其他类别的 logit 会获得降低其分数的梯度信号。
- 预测概率与正确答案差距越大，需要调整的幅度通常也越大。

调用：

```python
loss.backward()
```

PyTorch 会从标量 `loss` 开始，按照链式法则反向遍历计算图：

```text
Loss
  → Logits
  → LM Head
  → Transformer Blocks
  → Token Embedding
```

各层参数的梯度最终保存到对应的 `param.grad` 中。例如：

```text
model.lm_head.weight.grad
model.token_embedding.weight.grad
model.blocks[0].mha.w_q.weight.grad
```

位置编码表是固定的 buffer，不参与优化；Dropout 也没有可训练参数。

### 2.3 Optimizer 根据梯度更新参数

```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```

`model.parameters()` 提供所有已注册模块中的可训练参数。`optimizer.step()` 使用 Adam 算法，根据梯度、学习率以及历史梯度状态更新这些参数。

当前训练循环的核心顺序是：

```python
model.train()

for inputs, labels in batches:
    logits = model(inputs)
    loss = criterion(
        logits.reshape(-1, vocab_size),
        labels.reshape(-1),
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

三个步骤各自负责：

1. `optimizer.zero_grad()`：清除上一个 batch 保存的梯度。PyTorch 默认会累加梯度，不清零就会把旧梯度混入当前 batch。
2. `loss.backward()`：计算当前 batch 的梯度，但不会直接修改参数。
3. `optimizer.step()`：根据当前梯度真正修改参数。

`model.train()` 用于启用训练模式，例如打开位置编码中的 Dropout。如果之前调用过 `model.eval()`，训练前必须重新切换回来。

## 3. 如何记录每轮 Loss 并验证模型是否学到训练数据中的规律？

### 3.1 记录每个 epoch 的平均损失

一个 epoch 会遍历所有 batch。当前实现按 Token 数累加损失，再计算整个 epoch 的平均值：

```python
loss_history = [0.0] * epochs

for epoch in range(epochs):
    epoch_loss = 0.0
    token_count = 0

    for inputs, labels in batches:
        logits = model(inputs)
        loss = criterion(
            logits.reshape(-1, vocab_size),
            labels.reshape(-1),
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_token_count = labels.numel()
        epoch_loss += loss.item() * batch_token_count
        token_count += batch_token_count

    if token_count == 0:
        raise ValueError("batches must contain at least one token")

    loss_history[epoch] = epoch_loss / token_count
```

这里不能只累加 `loss.item()` 后直接除以 batch 数，因为不同 batch 可能包含不同数量的 Token。当前 `loss` 已经是当前 batch 的平均值，所以要先乘回 `batch_token_count`：

$$
\mathcal{L}_{epoch}
=\frac{\sum_b N_b\mathcal{L}_b}{\sum_b N_b}
$$

其中 $N_b$ 是第 $b$ 个 batch 的 Label Token 数。

`loss.item()` 只把标量 Tensor 转成 Python `float` 用于记录，不参与参数更新。反向传播已经在它之前完成。

还应避免两个常见问题：

- 把损失计算和 `optimizer.step()` 缩进到 batch 循环之外，导致每个 epoch 只训练最后一个 batch。
- 只保存最后一个 batch 的 loss，并把它当作整个 epoch 的平均 loss。

### 3.2 确认参数确实发生变化

可以在训练前后保存同一份权重的快照：

```python
before = model.lm_head.weight.detach().clone()
loss_history = train(batches, model, vocab_size)
after = model.lm_head.weight.detach().clone()

print(torch.equal(before, after))  # False 表示权重发生了变化
```

`detach()` 排除梯度跟踪，`clone()` 复制当时的数值，避免 `before` 与后续参数共享同一份存储。

但**参数变化只能说明优化器执行了更新，不能单独说明模型学到了规律**。还必须结合损失和预测结果判断。

### 3.3 画出 Loss 曲线

```python
from matplotlib import pyplot as plt

plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Mini Transformer Training")
plt.grid(True)
plt.show()
```

本次示例训练中，第一个 epoch 的平均损失约为 `0.887`，最后一个 epoch 降至约 `0.005`。损失持续下降并接近零，说明模型越来越能预测训练序列中的下一个 Token。

如果 loss 长期不下降，应优先检查：

- Input 与 Label 是否正确错位一个 Token。
- logits 和 labels 的 reshape 是否保持一一对应。
- 是否每个 batch 都执行了 `backward()` 和 `optimizer.step()`。
- 是否在每次反向传播前清除了旧梯度。
- Causal Mask 是否正确，标签 ID 是否超出词表范围。

### 3.4 直接检查训练序列上的预测

除了观察 loss，还可以在训练结束后切换到评估模式，查看 greedy prediction：

```python
model.eval()
inputs = torch.tensor([[1, 2, 3, 4, 5, 1, 2, 3]])
labels = torch.tensor([[2, 3, 4, 5, 1, 2, 3, 4]])

with torch.no_grad():
    logits = model(inputs)
    predictions = logits.argmax(dim=-1)

print(predictions)
print((predictions == labels).float().mean())
```

如果预测结果接近 `[2, 3, 4, 5, 1, 2, 3, 4]`，并且训练准确率较高，就能更直观地确认模型学到了训练数据中的循环规律。

这里使用的是训练数据，因此验证的是**模型是否拟合了已知规律**，不是泛化能力。

## 4. 为什么需要对 logits 和 labels 做 reshape？

### 4.1 CrossEntropyLoss 期望的分类输入形状

对于普通的类别索引标签，`nn.CrossEntropyLoss` 最常见的输入约定是：

```text
logits: [N, C]
labels: [N]
```

- $N$：分类样本数量。
- $C$：类别数量。
- `labels[n]`：第 $n$ 个分类样本的正确类别索引。

而语言模型输出的是：

```text
logits: [B, L, V]
labels: [B, L]
```

所以需要把 batch 维度和序列位置维度合并：

```python
logits = logits.reshape(-1, vocab_size)  # [B * L, V]
labels = labels.reshape(-1)              # [B * L]
```

此时：

- $N=B\times L$，表示所有序列位置的总数。
- $C=V$，表示词表中的候选 Token 数。
- 每一行 logits 都对应一个 Label Token ID。

例如 `B=2, L=8, V=6` 时：

```text
reshape 前：
logits: [2, 8, 6]
labels: [2, 8]

reshape 后：
logits: [16, 6]
labels: [16]
```

这表示把两条长度为 8 的序列展开成 16 个词表分类任务。

### 4.2 为什么 reshape 后仍然能正确对齐？

两个 Tensor 按完全相同的顺序展开，因此对应关系不会改变：

```text
logits[b, t, :]  →  第 b 条样本、位置 t 的 V 个预测分数
                         ↕ 仍然对应
labels[b, t]     →  第 b 条样本、位置 t 的正确 Token ID
```

如果只对其中一个 Tensor reshape，或者改变其中一个 Tensor 的维度顺序，就可能让预测分数与错误标签配对。

还应注意：

- 第一维使用 `-1`，让 PyTorch 自动计算 $B\times L$。
- logits 的最后一维必须保留为 `vocab_size`，不能写成 `reshape(vocab_size, -1)`。
- labels 通常应为 `torch.long`，因为类别索引需要整数类型。
- 每个 Label Token ID 必须满足 `0 <= label < vocab_size`。
- `reshape` 只改变形状，不会修改 Token ID 或 logits 的数值，也不会改变两者的先后顺序。

一句话概括：**reshape 不是改变训练目标，而是把“每个序列位置的分类任务”转换成 `CrossEntropyLoss` 能直接处理的二维分类格式。**

## 5. 为什么小数据也能验证 Transformer 的训练原理？

小数据虽然不足以训练通用语言模型，但足以验证训练流程是否形成完整闭环：

```text
输入与标签错位
  → 前向传播产生 logits
  → 计算交叉熵
  → 反向传播产生梯度
  → Optimizer 更新参数
  → 相同数据上的预测误差下降
```

### 5.1 简单规律降低了学习难度

当前训练数据不断重复：

```text
1 → 2 → 3 → 4 → 5 → 1 → ...
```

模型只需要拟合非常有限的上下文与下一个 Token 的对应关系，不需要学习开放领域知识、复杂语法或罕见词汇。模型容量相对于这条简单规律已经足够，因此可以在较短时间内在训练集上达到很低的 loss。

### 5.2 每个序列位置都会提供监督信号

当前示例有 200 个 Token，`seq_len=8`，滑动窗口可以产生：

$$
200-8=192\text{ 条样本}
$$

每条样本包含 8 个 next-token 目标，所以一个 epoch 会计算：

$$
192\times8=1536\text{ 个位置损失}
$$

使用 `batch_size=2` 时，一个 epoch 有 96 个 batch，训练 10 个 epoch 会执行 960 次参数更新。

这些窗口大量重叠，监督信号也高度重复，不能把 1536 理解为 1536 条独立数据；但它足以说明：**即使原始 Token 很少，序列中的多个位置和滑窗也能反复提供训练信号。**

### 5.3 小实验更容易定位问题

小模型和小数据运行快、结果直观。例如看到输入 `[1, 2, 3]`，就可以立即判断正确标签是否为 `[2, 3, 4]`。如果 loss 不下降，可以逐项检查 shift、mask、shape、梯度和优化器，而不必先处理大规模数据与分布式训练等复杂因素。

因此，小数据适合作为训练原理的端到端实验，能够验证：

- 前向传播的 Shape 是否正确。
- Next-token 标签是否正确对齐。
- 梯度能否到达模型参数。
- 参数是否真正被 Optimizer 更新。
- 训练损失是否随着迭代下降。
- 模型是否能记忆训练集中的简单规律。

但它不能证明：

- 模型能泛化到未见过的数据。
- 模型学会了通用的语言规律。
- 当前超参数适合大规模训练。
- 模型在大模型、大数据场景下仍然稳定或高效。

**小数据实验验证的是“训练机制和拟合过程正确”，不是“模型已经具备通用能力”。** 若要验证泛化，还需要划分独立的训练集和验证集，并观察验证损失、验证准确率及具体预测结果。

## 总结

```text
Shifted Labels 明确每个位置的预测目标
  ↓
Logits [B, L, V] 与 Labels [B, L]
  ↓ reshape 为 [B * L, V] 和 [B * L]
CrossEntropyLoss 得到平均 next-token loss
  ↓
loss.backward() 通过链式法则计算梯度
  ↓
optimizer.step() 更新 Transformer 参数
  ↓
记录 epoch 平均 loss，并结合预测结果检查训练拟合效果
```

训练时要同时观察“参数是否更新”“loss 是否下降”和“预测是否符合训练规律”。小数据足以完成这三项机制验证，但泛化能力必须在未见过的数据上另行评估。
