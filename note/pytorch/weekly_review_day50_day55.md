# Week Review — Transformer D50–D56

## 1. 本周完成
- D50 Self-Attention 理解 Q/K/V 和注意力计算 | 当前 Token 如何利用其他 Token 的信息？
- D51 Scaled Dot-Product Attention 实现缩放点积注意力 | 如何避免点积过大导致 Softmax 过度饱和？
- D52 Causal Mask 防止 Decoder 看到未来 Token | 如何保证当前位置不能偷看未来 Token？
- D53 Multi-Head Attention 实现多头注意力 | 如何从多个学习到的表示子空间捕捉不同关系？
- D54 Positional Encoding 注入序列位置信息  | 如何让模型获得序列位置信息？
- D55 FFN + Residual 实现前馈网络和残差连接 | 获得上下文后，如何进一步加工 Token 表示？如何保留原始信息并改善深层网络的梯度传播？

## 2. 本周核心收获
### Q/K/V 与 Attention 的计算过程
```python
Q = matmul(X, W_Q)
K = matmul(X, W_K)
V = matmul(X, W_V)
d_k = K.size(-1)
K_T = transpose(K)
scores = matmul(Q, K_T)
scores = scores / (d_k ** 0.5)
manual_weights = softmax_rows(scores)
manual_output = matmul(manual_weights, V)
```

### Multi-Head 的 Shape 变换（Self-Attention）：

输入 X: [B, L, d_model]

W_Q(X), W_K(X), W_V(X):
[B, L, d_model]

split heads:
[B, L, d_model]
→(B, L, H, d_k)
→ transpose(1, 2)
→ [B, H, L, d_k]

Q @ Kᵀ:
[B, H, L, L]

attention weights:
[B, H, L, L]

 output:
[B, H, L, d_k]

merge heads:
[B, H, L, d_k]
→ transpose(1, 2)
→ [B, L, H, d_k]
→ contiguous + view
→ [B, L, d_model]

out_proj:
[B, L, d_model] → [B, L, d_model]

### Causal Mask 的作用
训练方式与推理方式必须一致，为了防止训练时后续的token暴露答案，影响训练效果

### Positional Encoding 解决了什么问题？
Transformer 为了能并行训练把循环和卷积都去掉了，**顺序信息必须显式补回来**，positional encoding 为每个位置生成一个唯一且随位置平滑变化的向量（如不同频率的正弦/余弦值），直接加到词嵌入上，这样相同的词在不同位置得到的表示就不同了，模型由此"感知"到顺序信息。

### FFN的作用
FFN 负责对每个 Token 的信息做非线性加工，回答“如何重新表示这个 Token”。

## 3. 本周遇到的问题
- Tensor Shape 对齐
- 奇数 d_model
- dtype/device 兼容性
- 测试是否真正验证目标行为


## 4. 尚存疑问
- Positional Encoding 的原理部分信息量太多，没有完全理解
- 对transformer总体流程感到困惑，学了每一步的作用，但还没完整联系起来
- 似乎所有步骤都是为了两种情况，1）方便工具计算，比如把数据缩放到一定的scale，不会过大或过小。2）为了计算不偏离目标，比如加入causal mask强制训练逻辑，加入位置信息和非线性等。


## 5. 下周重点
- Transformer Block
- Decoder-only 架构
- LM Head
- Next Token Prediction