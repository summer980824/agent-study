# Autoregressive Generation

> 对应实现：`agent_study/pytorch/generation.py`
>
> 相关笔记：`note/pytorch/day59_next_token_prediction.md`、`note/pytorch/day52_causal_mask.md`

本文使用以下符号：

- $B$：batch size。
- $L$：输入序列长度。
- $V$：词汇表大小。
- $x_t$：位置 $t$ 的 Token。
- $z_t\in\mathbb{R}^{V}$：模型根据 $x_{\le t}$ 输出的下一个 Token 的 logits。

自回归生成的共同流程是：

```text
当前 Token 序列
  → 模型前向传播
  → Logits [B, L, V]
  → 取最后位置的 Logits [B, V]
  → 选择或采样下一个 Token
  → 拼接到序列末尾
  → 重复上述过程
```

Greedy Decoding 和 Sampling 的区别只在于：**得到最后位置的 logits 后，如何从中确定下一个 Token。**

## 1. 什么是 Greedy Decoding 和 Sampling？

### 1.1 Greedy Decoding：每步选择概率最大的 Token

Greedy Decoding（贪心解码）在当前位置上选择 logit 最大的 Token：

$$
x_{t+1}=\operatorname{argmax}_{i}\ z_{t,i}
$$

Softmax 是单调变换，不会改变 logits 的大小顺序，因此直接对 logits 使用 `argmax`，与先计算概率再取最大概率等价：

```python
next_token_logits = logits[:, -1, :]
next_token_id = torch.argmax(
    next_token_logits,
    dim=-1,
    keepdim=True,
)
```

假设模型给出三个候选 Token 的概率：

| 候选 Token | 概率 |
|---|---:|
| 我 | 0.7 |
| 你 | 0.2 |
| 他 | 0.1 |

Greedy Decoding 会选择“我”。只要模型参数、输入和计算环境相同，结果就是确定的。

它的特点是：

- 每一步都选择当前局部最优的 Token。
- 实现简单，不需要随机采样。
- 可能反复选择安全、常见的 Token，产生重复或单一的文本。
- 每步局部最优不保证整段文本的联合概率最高；寻找整段最优序列是另一个更复杂的问题。

### 1.2 Sampling：按照预测概率随机选择 Token

Sampling（采样解码）先用 Softmax 将 logits 转成词表上的概率分布：

$$
p_i=P(x_{t+1}=i\mid x_{\le t})
=\frac{e^{z_{t,i}}}{\sum_{j=1}^{V}e^{z_{t,j}}}
$$

然后按照该分布随机抽取一个 Token：

```python
probabilities = torch.softmax(next_token_logits, dim=-1)
next_token_id = torch.multinomial(
    probabilities,
    num_samples=1,
)
```

`torch.multinomial` 会根据每个类别的概率进行抽样，因此 Sampling **不是等概率随机选择**。对于上面的例子，多次独立采样时，“我”“你”“他”被选中的频率应分别接近 70%、20% 和 10%。

它的特点是：

- 同一个 Prompt 可以生成不同内容。
- 能保留低概率但合理的候选，输出更加多样。
- 也可能抽到不合适或低质量的 Token，使后续上下文偏离预期。
- 一旦某个 Token 被选中，它就会成为下一步的真实输入，影响之后的所有预测。

### 1.3 两种方式的共同点和区别

两种方式使用同一个模型和同一个条件概率分布，都不会改变模型本身；区别仅在于解码策略：

| | Greedy Decoding | Sampling |
|---|---|---|
| 选择规则 | 每步取最大 logit | 按 Softmax 概率抽样 |
| 随机性 | 无 | 有 |
| 相同输入的重复调用 | 通常得到相同结果 | 可以得到不同结果 |
| 输出倾向 | 稳定、集中 | 多样、波动较大 |

在当前实现中，两种函数都会把新 Token 追加到完整 `generated` 中：

```python
generated = torch.cat((generated, next_token_id), dim=-1)
```

因此返回值包含原始 Prompt 和全部新 Token。每次调用模型时则只传入最近的上下文窗口，避免超过位置编码的 `max_len`；截断只影响模型看到的上下文，不会删掉返回值中的历史 Token。

## 2. 为什么 GPT 生成文本时必须逐 Token 推理，而训练时可以并行计算？

核心原因是：**训练时，所有位置所需的真实历史已经存在；生成时，下一步所需的历史包含刚刚生成的 Token，事前并不存在。**

### 2.1 自回归模型学习的是条件概率分解

GPT 根据左侧上下文预测下一个 Token：

$$
P(x_{t+1}\mid x_{\le t})
$$

一段序列的概率可以按照链式法则分解为：

$$
P(x_0,x_1,\ldots,x_T)
=P(x_0)\prod_{t=0}^{T-1}P(x_{t+1}\mid x_{\le t})
$$

这里每个预测都有明确的信息约束：位置 $t$ 可以使用 $x_0\ldots x_t$，但不能使用未来 Token。

训练和生成都遵守这个约束，区别在于**各位置需要的上下文从哪里来**。

### 2.2 训练时：Teacher Forcing 提供完整真实历史

训练语料中的 Token 序列已经全部已知。通过移位标签，可以让同一条样本在所有位置上同时形成监督信号：

```text
Input: [x0, x1, x2]
Label: [x1, x2, x3]

位置 0：x0         → 预测 x1
位置 1：x0, x1     → 预测 x2
位置 2：x0, x1, x2 → 预测 x3
```

预测位置 2 时，输入中的 `x1` 和 `x2` 直接来自训练数据，不需要等待模型先生成它们。这就是 **Teacher Forcing**：训练时把真实历史作为输入，而不是把模型自己生成的前缀作为输入。

因此，完整 Input 可以一次性送入模型，通过一次前向传播得到所有位置的预测：

```text
Input [B, L]
  → Model
  → Logits [B, L, V]
```

`logits[:, t, :]` 对应位置 $t$ 的 next-token 预测，随后可以同时计算所有位置的交叉熵损失，再通过一次反向传播更新共享参数。

这里的“并行”主要是指：GPU 使用矩阵和张量运算，同时处理 batch 维与序列位置维，不需要在 Python 层面逐位置执行模型。

### 2.3 Causal Mask 保证并行训练不会偷看未来

完整序列一次进入模型，并不表示每个位置都能读取完整序列。

Causal Mask 会屏蔽当前位置右侧的 Token：

```text
位置 0 只能看 x0
位置 1 只能看 x0、x1
位置 2 只能看 x0、x1、x2
```

所以位置 $t$ 的输出仍然只依赖 $x_{\le t}$，其标签 $x_{t+1}$ 位于被屏蔽的未来位置。这样既保留了自回归约束，又能并行计算所有位置。

**Teacher Forcing 解决“历史从哪里来”，Causal Mask 解决“不能看未来”；两者共同使训练并行成立。**

### 2.4 生成时：下一个输入依赖上一步的输出

推理时只有 Prompt 和已经生成的 Token，未来 Token 尚未存在。假设 Prompt 为 `[x0]`，生成过程必须是：

```text
第 1 步：输入 [x0]
         → 预测并选择 x1

第 2 步：输入 [x0, x1]
         → 预测并选择 x2

第 3 步：输入 [x0, x1, x2]
         → 预测并选择 x3
```

第 2 步必须使用第 1 步实际选出的 `x1`。无论这个 Token 是通过 Greedy Decoding 还是 Sampling 得到，都必须先完成选择并追加到上下文中，才能计算下一步：

$$
x_{t+1}\sim P(x_{t+1}\mid x_{\le t})
$$

然后：

$$
x_{\le t+1}=x_{\le t}\oplus x_{t+1}
$$

其中 $\oplus$ 表示序列拼接。这形成了无法省略的时间依赖：

```text
选择 x1 → 构造包含 x1 的输入 → 才能预测 x2
选择 x2 → 构造包含 x2 的输入 → 才能预测 x3
```

不能在生成前一次性提供所有未来位置的真实历史，也不能用未知的未来 Token 并行计算各自的预测。因此，**序列时间维上的自回归推理必须逐 Token 进行**。

### 2.5 训练并行与生成串行对照

| | 训练 | 自回归生成 |
|---|---|---|
| 序列历史 | 训练数据已完整给出 | 只有 Prompt 和已生成部分 |
| 各位置的上下文 | 真实前缀，由 Teacher Forcing 提供 | 模型此前实际生成的前缀 |
| 一次前向传播 | 计算所有输入位置的 logits | 通常只使用最后位置的 logits 来选择新 Token |
| 未来 Token | 存在于数据中，但被 Causal Mask 屏蔽 | 尚未产生，无法提供 |
| 序列位置维 | 可以并行计算 | 存在逐步依赖，必须按顺序生成 |

Batch 中不同样本仍然可以并行计算；不能并行的是**同一条样本中相互依赖的生成步骤**。

KV Cache 可以缓存历史的 Key/Value，避免每一步重复计算全部历史，从而降低逐 Token 推理的开销，但它不会消除“先生成 $x_{t+1}$，才能以其为上下文生成 $x_{t+2}$”这一依赖关系。

一句话总结：**训练时真实前缀已经全部已知，所以能在 Causal Mask 的约束下并行计算所有位置；生成时每个新 Token 都依赖此前实际生成的 Token，所以必须逐 Token 推理。**
