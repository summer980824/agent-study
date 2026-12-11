# Mini Transformer

## 1. 项目介绍

这是一个用于学习 Transformer 内部机制的 Decoder-only 语言模型。项目使用 PyTorch 从零实现多头因果自注意力、位置编码、前馈网络和残差连接，并串联起以下实验流程：

1. 将 token 序列构造成 next-token prediction 数据集。
2. 训练一个小型 Transformer 语言模型。
3. 使用 Greedy 或 Sampling 方式自回归生成 token。
4. 提取训练后的 attention 权重并绘制热力图。

默认实验使用重复出现的 `1, 2, 3, 4, 5` 序列和较小的模型参数，便于观察训练loss、生成结果和注意力模式：

| 参数 | 默认值 |
| --- | ---: |
| `vocab_size` | 6 |
| `d_model` | 16 |
| `num_heads` | 4 |
| `d_ff` | 32 |
| `num_layers` | 2 |
| `max_len` | 16 |
| 训练窗口 `seq_len` | 8 |
| 训练轮数 | 10 |

## 2. Transformer 架构

模型只保留 Transformer Decoder 部分。每个 Block 使用 Pre-Norm，即先进行 LayerNorm，再进入注意力或前馈子层；两个子层都使用残差连接。

```mermaid
flowchart TD
    Tokens["Token IDs<br/>shape: (B, T)"] --> Embedding["Token Embedding<br/>shape: (B, T, D)"]
    Embedding --> Position["加正弦位置编码<br/>Dropout"]
    Position --> X["Block 输入 x"]

    subgraph Block["重复 N 次的 Transformer Block（Pre-Norm）"]
        X --> Norm1["LayerNorm"]
        Norm1 --> MHA["多头因果自注意力<br/>Q/K/V 投影与分头"]
        Mask["下三角 Causal Mask<br/>屏蔽未来位置"] -.-> MHA
        MHA --> Add1["Add：x + Attention(Norm1(x))"]
        X --> Add1
        Add1 --> Norm2["LayerNorm"]
        Norm2 --> FFN["FFN：Linear → ReLU → Linear"]
        Add1 --> Add2["Add：h + FFN(Norm2(h))"]
        FFN --> Add2
    end

    Add2 --> FinalNorm["Final LayerNorm"]
    FinalNorm --> LMHead["LM Head：Linear(D, V)"]
    LMHead --> Logits["Next-token logits<br/>shape: (B, T, V)"]
```

其中：

- `B`：batch size；`T`：序列长度；`D`：`d_model`；`V`：词表大小。
- 每个注意力头的维度为 `d_k = d_model / num_heads`。
- attention 权重形状为 `(B, num_heads, T, T)`，模型输出 logits 形状为 `(B, T, vocab_size)`。
- 缩放点积注意力计算为 `softmax(QK^T / sqrt(d_k) + M)V`。`M` 在可见位置为 0，在未来位置为 `-inf`，从而保证位置 `t` 只能关注不超过 `t` 的 token。

## 3. 核心模块说明

| 文件 | 职责 |
| --- | --- |
| `attention.py` | 实现基础注意力、缩放点积注意力、下三角 causal mask 和多头注意力。`MultiHeadAttention` 返回注意力输出及权重。 |
| `positional_encoding.py` | 生成固定的正弦位置编码，与 token embedding 相加后执行 Dropout。位置表注册为 buffer，不参与梯度更新。 |
| `feed_forward.py` | 对每个位置独立执行 `d_model → d_ff → d_model` 的两层 MLP，中间使用 ReLU。 |
| `residual.py` | 将子层输入和输出相加，并要求两者形状完全一致。 |
| `block.py` | 组合 LayerNorm、多头注意力、FFN 和两组残差连接，构成一个 Pre-Norm Transformer Block。 |
| `decoder.py` | 串联 embedding、位置编码、多个 Block、最终 LayerNorm 和 LM Head，并自动应用 causal mask。 |
| `language_modeling_data.py` | 使用滑动窗口构造 `(input_ids, labels)`，其中 labels 是 inputs 向后移动一位的 token。 |
| `train_mini_transformer.py` | 实现 next-token prediction 训练循环，并提供可直接运行的小型训练实验。 |
| `generation.py` | 实现 Greedy 和 Sampling 自回归解码；生成时将输入截断到模型支持的 `max_len`。 |

## 4. Next-token Prediction 训练过程

### 数据构造

对长度为 `N` 的 token 序列使用长度为 `seq_len` 的滑动窗口。以窗口长度 4 为例：

```text
原始序列：1, 2, 3, 4, 5
inputs：  1, 2, 3, 4
labels：  2, 3, 4, 5
```

模型在一个窗口内同时学习多个预测任务，例如根据 `1` 预测 `2`，根据 `1, 2` 预测 `3`。默认实验的 200 个 token 会生成 192 个长度为 8 的训练样本。

### 单次前向与反向传播

1. 从 `DataLoader` 读取形状为 `(B, T)` 的 inputs 和 labels。
2. 模型输出 `(B, T, V)` 的 logits，每个位置都给出下一 token 的词表分布。
3. 将 logits 展平为 `(B × T, V)`、labels 展平为 `(B × T,)`，计算交叉熵损失。
4. 依次执行 `optimizer.zero_grad()`、`loss.backward()` 和 `optimizer.step()`。
5. 每个 epoch 按 token 数累计损失，得到平均训练损失。

默认优化器为 Adam，学习率为 `0.001`。causal mask 在整个训练过程中生效，因此计算某个位置的损失时不会使用该位置之后的标签信息。

对应实验：`notebooks/day60_mini_transformer_training.ipynb`。

## 5. Greedy / Sampling 生成方式

两种生成方式都从 prompt 开始，每次只生成一个 token，将其拼接到序列末尾，再重新执行模型前向计算。返回结果包含原始 prompt 和新生成的 token。

```python
prompt = torch.tensor([[1, 2]])

greedy_output = generate_greedy(
    model,
    prompt,
    max_new_tokens=8,
)

sampling_output = generate_sampling(
    model,
    prompt,
    max_new_tokens=8,
)
```

- **Greedy**：对最后一个位置的 logits 执行 `argmax`，每步选择分数最高的 token。在模型、prompt 和运行环境相同的情况下，结果是确定的，但更容易重复。
- **Sampling**：对最后一个位置的 logits 执行 softmax，再用 `torch.multinomial` 按概率随机选择 token。低概率 token 也有机会被选中，因此结果更具多样性。

两者都使用 `model.eval()` 和 `torch.no_grad()`。当序列超过位置编码的 `max_len` 时，仅保留最近 `max_len` 个 token 作为下一步模型输入。

对应实验：`notebooks/day61_autoregressive_generation.ipynb`。

## 6. Attention 可视化结果

`notebooks/day62_attention_visualization.ipynb` 在训练完成后，对样本 `[1, 2, 3, 4, 5, 1, 2, 3]` 执行一次推理，并通过 forward hook 捕获：

```python
model.blocks[0].mha.register_forward_hook(capture_attention)
```

hook 从 `MultiHeadAttention` 的第二个返回值取得 `(1, 4, 8, 8)` 的权重，选择 `[0, 0]` 得到第一层、第一个注意力头的 `8 × 8` 矩阵：

- 横轴是 Key Token，纵轴是 Query Token。
- 颜色越亮，表示 Query 分配给对应 Key 的权重越高。
- 上三角权重为 0，体现 causal mask 对未来 token 的屏蔽。
- 每一行可见位置的权重之和为 1。

从仓库根目录运行时，图片保存为 `artifacts/day62_attention_heatmap.png`：

![第一层第一个注意力头的热力图](../../artifacts/day62_attention_heatmap.png)

## 7. 如何运行实验

项目要求 Python 3.11 及以上，并使用 `uv` 管理环境。以下命令均从仓库根目录执行。

### 安装依赖

```bash
uv sync
```

### 运行 Mini Transformer 训练

```bash
uv run python -m agent_study.pytorch.train_mini_transformer
```

该命令会训练默认模型，并打印首轮损失、最终损失以及训练前后 LM Head 参数是否相同。

### 运行 Notebook 实验

使用 VS Code 打开以下 notebook，选择项目 `.venv` 中的 Python 内核，然后执行 **Run All**：

```text
notebooks/day60_mini_transformer_training.ipynb   # 训练与 loss 曲线
notebooks/day61_autoregressive_generation.ipynb   # Greedy / Sampling 生成
notebooks/day62_attention_visualization.ipynb     # Attention 提取与热力图
```

每个 notebook 都包含自己的模型训练过程，可以独立运行。运行 attention 实验时，将仓库根目录作为工作目录即可得到上述图片路径。

### 运行测试

```bash
uv run pytest -q
```

## 8. 当前实现的局限性

- **数据与分词较简单**：实验只使用重复的数字 token，没有真实文本语料、tokenizer、特殊 token 或自然语言词表，主要适合验证模型机制。
- **评估体系有限**：当前只记录训练 loss，没有验证集、测试集、 perplexity 等语言模型评估，也没有保存和恢复 checkpoint。
- **注意力计算成本较高**：标准自注意力的计算和显存开销随序列长度呈平方增长，尚未实现稀疏注意力或 FlashAttention。
- **生成没有 KV Cache**：每生成一个 token 都会重新计算整个当前窗口，长序列生成效率较低。
- **上下文长度固定**：超过 `max_len` 后直接保留最近的 token，较早的上下文会丢失，截断窗口也会重新从位置 0 编码。
- **解码策略较基础**：Sampling 直接从完整 softmax 分布采样，尚未提供 temperature、top-k、top-p、重复惩罚和 EOS 停止条件。
- **训练功能较精简**：没有学习率调度、梯度裁剪、混合精度、分布式训练和定期验证等训练工程能力。
- **可视化范围有限**：当前只展示单个样本、单层和单个注意力头，尚不能并排比较所有层与所有头，也没有分析不同训练阶段的权重变化。
