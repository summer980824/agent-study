## 计算 CrossEntropyLoss 前为什么要展平？
PyTorch 的 nn.CrossEntropyLoss() 期望的输入形状是：
- logits：[N, C]（这里 N = B × L_tgt，C = tgt_vocab_size）
- labels：[N]（一维整数类别 ID）
所以必须做一次展平：
- logits.reshape(-1, logits.size(-1)) $\rightarrow$ [B * L_tgt, V]
- tgt_label.reshape(-1) $\rightarrow$ [B * L_tgt]

## Teacher Forcing 训练时，为什么 Decoder 输入和标签要错开一个 Token？
目标是让模型根据已知前缀预测下一个 Token；输入取 tgt[:, :-1]，标签取 tgt[:, 1:]，才能让位置 $t$ 的输出监督第 $t+1$ 个真实 Token，而不是复读当前位置。