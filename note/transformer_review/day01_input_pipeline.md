# [B, L, D] 三个维度各代表什么，以及 TokenEmbedding 和 PositionalEncoding 各自改变了什么
B batch size，代表一次并行处理几句话
L sequence length, 代码每句话的长度
D Embedding Dimension 表示每个 Token 对应的向量维度，也就是 Transformer 的模型隐藏维度。
TokenEmbedding 把 ID 映射为语义向量
PositionalEncoding 不改变 Shape 的前提下注入位置信息
# 对照实验结论：
相同 Token 在不同位置时，查表得到的 Embedding 完全一致；加上位置编码后向量不再相同，模型才能区分“我爱你”和“你爱我”。
# 面试题自测：为什么 Transformer 不能只使用 Token Embedding，还需要位置信息？
Self-Attention 对输入序列是置换等变的，本身不编码词序；需要位置编码补充顺序信号，与词义向量共同构成输入表示。
# Padding Token 的作用，以及它为什么需要在后续 Attention 中被 Mask
实际句子有长有短，为了让两句话能拼成一个规整的矩阵，短句末尾必须用特殊符号 <pad>（通常 ID 为 0）补齐到同一长度 L。
padding_idx=0。是因为在构建词表（Vocabulary）时，人为约定把 <pad> 放在第 0 号位置（例如 {"<pad>": 0, "<sos>": 1, "<eos>": 2, ...}）。如果在词表里把 <pad> 编成 1，这里就必须写 padding_idx=1。
即使设置了 padding_idx=0 让 <pad> 的 Embedding 向量全为 0，一旦加上 Positional Encoding，<pad> 所在的位置就会变成 0 + PE[pos]（非零向量！）。如果不从后续 Attention 里把它 Mask 掉，真正的词就会把注意力分给这些毫无意义的 <pad> 位置，污染语义理解。