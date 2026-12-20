## 经典 Encoder–Decoder vs GPT（Decoder-only）核心对照

| 对比项 | 经典 Encoder–Decoder | GPT（Decoder-only） |
| --- | --- | --- |
| 序列组织 | 源序列和目标序列分开处理 | 所有 Token 放在同一个序列中；条件生成时可拼接提示与回答 |
| 主要模块 | Encoder Self-Attention、Decoder Self-Attention、Cross-Attention | 只有带 Causal Mask 的 Self-Attention |
| 上下文可见范围 | Encoder 可双向查看完整源序列；Decoder 只能查看目标序列的当前及历史位置 | 每个位置只能查看当前及之前的位置 |
| 源信息注入 | Decoder 通过 Cross-Attention 读取 Encoder 输出的 `memory` | 源信息已经位于同一序列的历史 Token 中，可直接通过 Self-Attention 读取 |
| 常见训练目标 | 根据源序列和已右移的目标序列预测下一个目标 Token | 对序列反复执行下一 Token 预测；条件生成时可以只计算回答部分的损失 |
| 推理方式 | 源序列先编码一次，再自回归生成目标序列 | 从提示开始，在同一序列中自回归地逐个追加 Token |

## 为什么 GPT 不要 Encoder 和 Cross-Attention 也能生成？

生成所必需的是：**根据已有上下文估计下一个 Token 的概率**，并不要求模型必须包含 Encoder 或 Cross-Attention。

GPT 把提示和已生成内容统一表示为一个 Token 序列，再通过 Causal Self-Attention 建模：

$$P(x_1,\ldots,x_T)=\prod_{t=1}^{T}P(x_t\mid x_1,\ldots,x_{t-1})$$

- **历史信息已经包含上下文表示**：每层 Self-Attention 都会根据前面的 Token 更新当前位置的隐藏状态，因此最后一个位置的表示已经汇总了提示和已生成内容，可直接用于预测下一个 Token。
- **条件信息可以与回答放在同一序列中**：例如将 `问题 + 分隔符 + 回答` 拼接后，回答位置可以通过 Self-Attention 关注前面的问题，无需再用一个独立 Encoder 生成 `memory`。
- **Cross-Attention 只是读取另一路序列的一种方式**：经典架构用它连接分开的源序列和目标序列；GPT 只有一路统一序列，历史信息可直接由 Self-Attention 获取。
- **训练与推理遵循同一约束**：训练时用 Teacher Forcing 并行计算各位置的下一 Token 预测，并用 Causal Mask 屏蔽未来信息；推理时反复把预测出的 Token 追加到末尾，再以最新位置生成下一个 Token。

因此，GPT 并非没有“编码”输入，而是**在同一个 Decoder 堆栈中，通过 Causal Self-Attention 同时完成上下文表示和自回归生成**。

## 本次 Notebook 实现的是 Greedy Decode，还是 Sampling？

**本次只实现了 Greedy Decode，Sampling 尚未实现。** 两者使用相同的自回归流程：源序列只编码一次，Decoder 根据当前目标前缀计算最后一个位置的 logits，追加新 Token，直到生成 `<eos>` 或达到长度上限。区别只在如何从 logits 选择下一个 Token：

- **Greedy Decode（已实现）**：`next_token_logits.argmax(dim=-1)` 直接选择 logits 最大的 Token。给定模型和输入后，结果是确定的，但可能陷入局部高概率、整体较普通的序列。
- **Sampling（未实现）**：先对 logits 应用 `softmax` 得到概率分布，再用 `torch.multinomial` 随机采样，因此同一输入可能生成不同结果。本次也未实现 temperature、top-k、top-p 等采样控制方法。

所以，本次实验覆盖的是**完整的 Greedy 自回归推理流程**，不能据此认为已经实现或验证了 Sampling。