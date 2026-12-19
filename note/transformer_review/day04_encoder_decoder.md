## 为什么拆分 encode 和 decode 方法？

- **职责和输入不同**：`encode` 只处理源序列，生成供 Cross-Attention 使用的 `memory`；`decode` 同时接收目标序列和 `memory`，结合目标侧信息与源侧信息生成 Decoder 表示。
- **掩码不同**：Encoder Self-Attention 通常只使用源序列的 padding mask；Decoder 还要处理目标序列的 causal mask，并在 Cross-Attention 中使用源序列的 padding mask。拆开后，各方法的参数和调用关系更清楚。
- **调用次数不同**：训练时通常分别调用一次；自回归推理时，源序列只需编码一次，而 `decode` 要随着目标序列增长反复调用。复用 `memory` 可以避免每一步都重新计算 Encoder。
- **便于独立测试和复用**：可以分别验证 Encoder、Decoder 的形状与掩码行为，也可以单独替换其中一个模块。

典型流程是：

```python
memory = encode(src, src_mask)
output = decode(tgt, memory, src_mask, tgt_mask)
```

拆分的是计算阶段，并不表示它们一定是两个独立训练的模型；二者仍可以在一个 Transformer 中联合训练。

## 为什么 Decoder Self-Attention 需要 Causal Mask，而 Encoder Self-Attention 通常不需要？

Decoder 在自回归生成时，第 `i` 个位置只能利用已经生成的 Token，不能利用真实的未来 Token。训练虽然通过 Teacher Forcing 一次性输入完整目标序列并并行计算，但仍必须保持这一信息约束。因此，causal mask 会屏蔽位置 `i` 之后的位置，使每个位置只能关注自身及之前的位置。

如果没有 causal mask，Decoder 在预测下一个 Token 时就能直接从目标序列中读到答案，造成**未来信息泄漏**：训练损失可能很低，但推理时未来 Token 并不存在，模型无法复现这种行为。

Encoder 处理的是已经完整给定的源序列，不需要按时间顺序逐 Token 生成。让每个位置关注整个源序列，可以同时利用左右上下文，得到更完整的表示，所以通常不需要 causal mask。不过，Encoder 和 Decoder 都可能需要 **padding mask** 来忽略补齐位置；padding mask 与 causal mask 的作用不同。