# Phase 3 — Transformer 阶段复盘

## 1. 阶段目标
从零实现 Mini Transformer，并完成训练与生成。

## 2. 核心架构

```text
Token IDs [B, L]
  ↓
Token Embedding + Positional Encoding
  ↓
Hidden States [B, L, D]
  ↓
┌────────────── Pre-LN Transformer Block × N ──────────────┐
│ x ────────────────────────────────────────────────┐      │
│ └─→ LayerNorm → Masked Multi-Head Self-Attention → + → h │
│ h ────────────────────────────────────────────────┐      │
│ └─→ LayerNorm → Feed Forward Network ─────────────→ + → y │
└──────────────────────────────────────────────────────────┘
  ↓
Final LayerNorm
  ↓
LM Head
  ↓
Logits [B, L, V]
  ├─→ 训练：Shifted Labels → CrossEntropyLoss → Backpropagation → Optimizer
  └─→ 生成：取最后位置 Logits → Greedy / Sampling → 拼接新 Token → 重复
```

## 3. 核心知识点
- **Attention / Multi-Head Attention**：Attention 用 Query 与 Key 的缩放点积经 Softmax 得到权重，再对 Value 加权求和，多头机制则在不同子空间并行提取并混合上下文信息。
- **Causal Mask**：Causal Mask 将当前位置之后的注意力分数屏蔽，确保每个位置只能利用自身及历史 Token，从而维持自回归约束。
- **FFN / Residual / LayerNorm**：FFN 对每个 Token 独立进行非线性变换，残差连接保留信息并提供直接梯度通路，Pre-LN 则在进入各子层前稳定特征分布。
- **Next Token Prediction**：Input 与 Label 错位一个 Token，将每个位置构造成下一 Token 分类任务，并借助 Teacher Forcing 和 Causal Mask 并行计算全部位置的监督信号。
- **Training Loop**：将各位置 Logits 与 Labels 对齐后计算交叉熵，依次执行梯度清零、反向传播和参数更新，再结合 Loss 与预测结果验证模型是否拟合训练规律。
- **Autoregressive Generation**：生成时反复读取当前上下文的最后位置 Logits，通过 Greedy 或 Sampling 选出一个新 Token 并拼回序列，因此同一样本的生成步骤必须串行执行。
- **Attention Visualization**：热力图展示特定层、特定头中 Query 对各位置 Value 的加权系数，可用于观察注意力模式和检查 Causal Mask，但不能单独解释最终预测的完整因果过程。

## 4. 遇到的问题
- 获取loss history并且生成plot图
- attention热力图生成
- transformer训练方式的直观理解

## 5. 当前不足
phase3学到现在每个知识点只有模糊的印象，虽然可以按照要求模仿着写代码，但尚不能融会贯通地理解。建议暂停下一阶段学习，换一个方式学习transaformer。

## 6. 下一阶段学习重点
暂停下一阶段学习。先从这个repo来学习https://github.com/songyaolun/transformer-from-scratch