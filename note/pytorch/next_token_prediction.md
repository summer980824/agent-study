# Next Token Prediction

> 对应 notebook：`notebooks/day59_next_token_prediction.ipynb`
>
> 对应实现：`agent_study/pytorch/language_modeling_data.py`

本文使用以下符号：

- $B$：batch size。
- $L$：Input 和 Label 的序列长度，即 `seq_len`。
- $V$：词汇表大小，即 `vocab_size`。
- $x_t$：原始 Token 序列中位置 $t$ 的 Token。

## 1. GPT 的训练目标是什么？为什么要对 Input 和 Label 做 Shift？

GPT 的基础训练目标是**自回归语言建模**：根据当前位置及其左侧已经出现的 Token，预测下一个 Token。

$$
P(x_{t+1}\mid x_0,x_1,\ldots,x_t)
$$

对一段完整序列，模型通过链式法则分解其联合概率：

$$
P(x_0,x_1,\ldots,x_{N-1})
=P(x_0)\prod_{t=0}^{N-2}P(x_{t+1}\mid x_{\le t})
$$

训练时最小化各位置 next-token 预测的交叉熵损失，也就是最大化正确 Token 的对数概率：

$$
\mathcal{L}=-\sum_t\log P(x_{t+1}\mid x_{\le t})
$$

实际通常对所有有效位置取平均，而不是只取最后一个位置。

为了让模型输出与正确答案对齐，Input 和 Label 来自同一条 Token 序列，但 Label 向后移动一个 Token：

```text
原始序列: [x0, x1, x2, x3]
Input:    [x0, x1, x2]
Label:    [x1, x2, x3]
```

因此，位置 $t$ 的对应关系始终是：

```text
Input 中位置 t 及左侧的上下文 → 预测 Label 中位置 t 的 Token
```

这就是 Shift 的作用：**构造“当前上下文 → 下一个 Token”的监督信号。**

注意，长度为 $L$ 的 Input 和 Label 一共需要原始序列中的 $L+1$ 个 Token。使用步长为 1 的滑动窗口时，长度为 $N$ 的 Token 序列可以产生 $N-L$ 条样本；当 $N\le L$ 时没有完整样本。

## 2. 输入序列与目标序列为什么要错开一个 Token？

因为模型在位置 $t$ 要学习的不是“复制当前 Token”，而是“根据当前上下文预测未来一步”。

以具体 Token ID 为例：

```text
Input: [10, 20, 30]
Label: [20, 30, 40]
```

| 输出位置 $t$ | 可使用的输入上下文 | 同一位置的 Label | 预测任务 |
|---|---|---|---|
| 0 | `[10]` | 20 | 看到 10，预测 20 |
| 1 | `[10, 20]` | 30 | 看到 10、20，预测 30 |
| 2 | `[10, 20, 30]` | 40 | 看到 10、20、30，预测 40 |

如果不错位，让 Label 也等于 `[10, 20, 30]`，训练任务就会变成根据 $x_{\le t}$ 预测已经位于输入中的 $x_t$，而不是预测 $x_{t+1}$。这不符合自回归生成的目标，还可能让模型学到复制当前 Token 的捷径。

需要同时明确：

- **Shift 负责答案对齐**：明确位置 $t$ 应该预测哪个 Token。
- **Causal Mask 负责阻止偷看答案**：确保位置 $t$ 的表示只能读取 $x_{\le t}$，不能读取输入位置 $t+1$ 中的目标 Token。

只有 Shift 而没有 Causal Mask，仍然会发生未来信息泄漏。

## 3. 为什么同一条训练样本可以同时产生多个预测目标？

因为序列中的每个位置都可以构成一个独立的 next-token 监督点，而不只是序列末尾才能预测。

对于：

```text
Input: [x0, x1, x2]
Label: [x1, x2, x3]
```

一条样本同时提供：

```text
x0           → x1
x0, x1       → x2
x0, x1, x2   → x3
```

模型会为每个位置输出一组词表分数：

```text
Logits: [B, L, V]
Labels: [B, L]
```

所以一个 batch 实际包含 $B\times L$ 个分类目标。这里的“独立监督点”是指每个位置都有自己的正确答案和损失，并不表示各位置的上下文互不相关。

这样做有两个好处：

- **充分利用数据**：一条长度为 $L$ 的样本提供 $L$ 个监督信号。
- **提高训练效率**：这些目标可以在一次前向传播和一次反向传播中共同计算，共享同一组模型参数。

## 4. 如何将模型输出的 `[batch, seq_len, vocab_size]` 与目标标签对接？

先明确每个维度和位置的语义：

```text
logits[b, t, :]  # 第 b 条样本在位置 t 对下一个 Token 的 V 个预测分数
labels[b, t]     # 同一位置正确的下一个 Token ID
```

因此：

- `logits.shape == [B, L, V]`。
- `labels.shape == [B, L]`。
- `labels.dtype == torch.long`，因为交叉熵的类别索引需要整数类型。
- 每个 Label Token ID 必须满足 `0 <= label < V`。
- `logits[b, t, labels[b, t]]` 是正确 Token 所对应的 logit。

最常见的对接方式是把 batch 和序列位置两个维度合并，得到 $B\times L$ 个词表分类任务：

```python
import torch.nn as nn

logits = model(inputs)  # [B, L, V]
B, L, V = logits.shape

loss_fn = nn.CrossEntropyLoss()
loss = loss_fn(
    logits.reshape(B * L, V),  # [B * L, V]
    labels.reshape(B * L),     # [B * L]
)
```

两个 Tensor 使用相同的展开顺序，所以原来的 `logits[b, t, :]` 仍然与 `labels[b, t]` 一一对应。默认情况下，损失会对所有 $B\times L$ 个位置求平均。

也可以利用 PyTorch 交叉熵对高维输入的支持，把类别维放到第二维：

```python
loss = loss_fn(
    logits.transpose(1, 2),  # [B, V, L]
    labels,                  # [B, L]
)
```

两种方式表达的对应关系相同。训练时应直接传入 logits，**不需要先手动执行 Softmax**，因为 `nn.CrossEntropyLoss` 内部已经包含相应的 `log_softmax` 计算。如果存在 padding 位置，通常还应将其 Label 设置为损失函数的 `ignore_index`，避免无效位置参与损失。

## 5. 为什么能并行训练？

关键是 **Teacher Forcing + Causal Mask + 张量并行计算**。

### Teacher Forcing 提供所有位置的真实历史

训练时，完整 Input 已经已知。预测位置 $t+1$ 的 Token 时，模型使用的是数据中真实的前缀 $x_{\le t}$，不需要等待模型先生成前面的 Token。

因此可以同时计算：

```text
位置 0：x0         → x1
位置 1：x0, x1     → x2
位置 2：x0, x1, x2 → x3
```

不必先完成位置 0 的预测，再把预测结果喂给位置 1。

### Causal Mask 保留自回归约束

虽然完整序列一次性进入模型，但 Causal Mask 会屏蔽每个位置右侧的未来 Token：

```text
位置 0 只能看 x0
位置 1 只能看 x0、x1
位置 2 只能看 x0、x1、x2
```

所以并行计算不代表可以读取未来，也不破坏 $P(x_{t+1}\mid x_{\le t})$ 的训练目标。

### 矩阵运算同时处理所有位置

Embedding、Attention、FFN 和 LM Head 都可以对 `[B, L, ...]` 中的 batch 与序列位置批量计算。随后把所有位置的损失合并，执行一次反向传播即可更新共享参数。

**训练并行不等于生成并行。** 自回归生成时，下一个 Token 依赖前面已经生成的 Token，而生成前无法获得这些真实结果，因此仍然必须逐 Token 进行：

```text
输入 x0       → 生成 x1
输入 x0, x1   → 生成 x2
输入 x0..x2   → 生成 x3
```

一句话总结：**训练时真实历史已经全部已知，所以能在 Causal Mask 的约束下并行计算所有位置；生成时未来 Token 尚未产生，所以只能自回归地逐个生成。**
