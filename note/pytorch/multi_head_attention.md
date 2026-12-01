# Multi-Head Attention

对应实验：`notebooks/day53_multi_head_attention.ipynb`

核心实现：`agent_study/pytorch/attention.py`

## 当前实现的数据流

以 `d_model=16, num_heads=4`、输入 `x: [2, 5, 16]` 为例：

```text
query/key/value:  [B, L, d_model]        -> [2,  5, 16]

投影 w_q / w_k / w_v（各自 d_model -> d_model）:
                  [B, L, d_model]        -> [2,  5, 16]

拆头 _split_heads: view(B, L, H, d_k).transpose(1, 2)
                  [B, L, d_model]        -> [2,  4,  5,  4]     d_k = d_model // H = 4

逐头缩放点积注意力（复用 scaled_dot_product_attention）:
  scores:         [B, H, L, d_k] @ [B, H, d_k, L] -> [2, 4, 5, 5]
  weights:        softmax(scores / sqrt(d_k))    -> [2, 4, 5, 5]
  head_output:    weights @ v                   -> [2, 4, 5, 4]

合并 _merge_heads: transpose(1, 2).contiguous().view(B, L, H * d_k)
                  [B, H, L, d_k]                -> [2,  5, 16]

输出投影 out_proj: Linear(d_model -> d_model)
                  [B, L, d_model]              -> [2,  5, 16]

返回: (output [2, 5, 16], weights [2, 4, 5, 5])
```

关键点：**投影到 `d_model` 之后再切成 `H` 份**，每个头拿到的仍然是对完整 `d_model` 输入的投影，而不是"只看输入的某个子集"。

## Q1: 为什么 Transformer 需要多个 Attention Heads，而不是只使用一个？

因为**单头只有一个 softmax 权重分布，表达能力被限制在"一种加权方式"上；多头让模型同时维护 H 种加权方式**，分别去捕捉不同类型的关系。

### 1. 单头的结构性限制

单头注意力的输出是：

$$
o_i=\sum_{j}a_{ij}v_j,\qquad a_{ij}=\operatorname{softmax}_j(q_i\cdot k_j)
$$

对每个位置 $i$，只有**一个**权重分布 $a_{i,:}$。这意味着：

- 每个 token 只能用同一套标准决定"看谁"。想同时表达"我既要看它的语法依存，也要看它的语义相关"，一个分布做不到——softmax 的权重之和恒为 1，分配给两种关系的比例一旦确定就不能再改。
- 把 $d_k$ 调大只能让这**一个**分布更精细，不会凭空多出第二种视角。
- 注意力矩阵的信息量上限是 $O(L^2)$，而多头得到的是 $H$ 个 $L\times L$ 的矩阵，等价于把"看谁"这个决定拆成了 $H$ 个独立的子问题。

类比：单头像一个人只能按一个标准给人分类；多头像 $H$ 个各有专长的评审，各自给出一份排序，最后汇总。

### 2. 论文中的原始表述

Vaswani et al. 2017（*Attention Is All You Need*）§3.2.2 原文：

> Instead of performing a single attention function with $d_{\text{model}}$-dimensional keys, values and queries, we found it beneficial to linearly project the queries, keys and values $h$ times with different, learned linear projections to $d_k$, $d_k$ and $d_v$ dimensions, respectively.
>
> On each of these projected versions of queries, keys and values we then perform the attention function in parallel, yielding $d_v$-dimensional output values. These are concatenated and once again projected, resulting in the final values, as depicted in Figure 2.
>
> Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. **With a single attention head, averaging inhibits this.**

论文第 2 节还指出，注意力机制用"对被加权位置取平均"换来了常数级的路径长度，代价是 **effective resolution 下降**，而这正是多头要抵消的效果：

> …at the cost of reduced effective resolution due to averaging attention-weighted positions, an effect we counteract with Multi-Head Attention as described in section 3.2.

论文附录的注意力可视化（Figure 3–5）也直接印证了"各头分工不同"：有的头负责跨长距离依赖，有的头负责指代消解，有的头呈现出与句法结构相关的模式——"The heads clearly learned to perform different tasks."

### 3. 论文给出的实验数据

论文 Table 3 的 (A) 组在**保持计算量不变**的前提下改变头数与 $d_k$：

| 设置 | $h$ | $d_k=d_v$ | BLEU (WMT14 En-De dev) |
|---|---:|---:|---:|
| base | 8 | 64 | **25.8** |
| 单头 | 1 | 512 | 24.9 |
| 4 头 | 4 | 128 | 25.5 |
| 16 头 | 16 | 32 | 25.8 |
| 32 头 | 32 | 16 | 25.4 |

论文原话："While single-head attention is 0.9 BLEU worse than the best setting, quality also drops off with too many heads."

这说明两头都成立：**头太少（1 个）损失 0.9 BLEU；头太多（32 个）同样会掉。** 多头存在一个最优区间，而不是越多越好。

### 4. 常见误解：多头是把 d_model 切开，各看各的

不是。**多头不是在输入维度上切块**。如果每个头只拿到输入的 $d_k=d_{\text{model}}/H$ 维，那它看到的信息量会随头数增加而下降，$H$ 越大越糟。

正确做法（也是 AITAN 和本仓库实现的做法）是：**先用完整的 $d_{\text{model}}$ 维输入做投影，再把投影结果按特征维切成 $H$ 份**。于是：

- 每个头的 **输入** 仍然覆盖全部 $d_{\text{model}}$ 维信息；
- 每个头的 **输出** 只有 $d_k$ 维，限制在各自的低维子空间里，避免各头都能表达任意复杂的模式。

论文公式写作每头一个投影矩阵 $W_i^Q\in\mathbb{R}^{d_{\text{model}}\times d_k}$，官方实现与本实现都是"一次投影到 $d_{\text{model}}$，再按特征维切成 $H$ 块"——第 $i$ 个头拿到的就是投影结果中第 $i\cdot d_k$ 到 $(i+1)\cdot d_k$ 段特征，与论文里每头一个 $d_{\text{model}}\times d_k$ 的矩阵等价。

即"输入全量、输出分舱"。这一点在 `_split_heads` 的形状变化里体现得最清楚：

```python
# [B, L, d_model] -> [B, L, H, d_k] -> [B, H, L, d_k]
x.view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)
```

`view` 里 $H$ 与 $d_k$ 的乘积必须等于 $d_{\text{model}}$，所以这里做的是**沿特征维的重新分组**，而不是把输入丢掉一半。

### 5. 代价几乎没有增加

这是多头最反直觉但最重要的工程事实：**多头几乎不增加参数量和计算量**。论文原话：

> Due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality.

投影参数（AITAN 与本实现相同）：

| 方案 | Q/K/V 投影参数量 |
|---|---|
| 单头，$d_k=d_{\text{model}}$ | $3d_{\text{model}}^2$ |
| 多头，$H$ 个头，每头 $d_k=d_{\text{model}}/H$ | $H\times 3d_{\text{model}}d_k=3d_{\text{model}}^2$ |

注意力计算量也持平：单头的点积是 $O(L^2d_{\text{model}})$；多头是 $H\times O(L^2d_k)=H\times O(L^2 d_{\text{model}}/H)=O(L^2d_{\text{model}})$。

真正增加的是**注意力权重矩阵的显存**：$[B,L,L]$ 变成 $[B,H,L,L]$，多出 $H$ 倍。这也是长序列时 FlashAttention 类算子要特殊处理多头的原因。

一句话概括：**多头不是为了"看更多"，而是为了"看的方式更多"——参数量和算力与单头基本持平，但换来了 H 组各自独立的注意力分布，能同时建模句法、语义、指代等不同类型的关系。**

## Q2: 为什么 d_model 必须能被 num_heads 整除？

因为**每个头必须分到一个整数维的特征子空间**，即 $d_k = d_{\text{model}}/H$ 必须是正整数。

### 1. 形状上的硬约束

拆头的实现是：

```python
x.view(batch, seq_len, self.num_heads, self.d_k)
```

`view` 要求元素总数严格相等：

$$
B\cdot L\cdot d_{\text{model}}=B\cdot L\cdot H\cdot d_k
$$

即：

$$
d_{\text{model}}=H\cdot d_k
$$

如果 $d_{\text{model}}=8$、$H=3$，那么 $d_k=8/3$ 不是整数，$80$ 个元素根本无法重排成 `[2, 5, 3, d_k]`——PyTorch 会直接报 `RuntimeError: shape '[2, 5, 3, 2]' is invalid for input of size 80`。

### 2. 为什么不"凑"一下（补齐或截断）

假设允许每个头维度不等（有的 3 维、有的 2 维），会带来三个问题：

1. **参数量与容量不平衡**：有的头拿到更多输入维度，天生表达力更强，训练时它们会主导输出，梯度也会更多流向它们。
2. **无法用统一的张量形状表达**：`view`/矩阵乘法都要求规整的形状，不同头维度不同就得写成循环，反而丢掉了"并行计算"这个多头最大的工程优势。
3. **与后续层不兼容**：拼接后要回到 $d_{\text{model}}$ 才能做残差相加，维度不齐就没法接残差。

所以"整除"不是实现上的将就，而是**多头这个结构本身要求的、对称的、切分干净的表示方式**。

### 3. 实践中的常见取值

$d_k$ 通常固定为 64：

| 模型 | $d_{\text{model}}$ | $H$ | $d_k=d_{\text{model}}/H$ |
|---|---:|---:|---:|
| Transformer Base | 512 | 8 | 64 |
| Transformer Big | 1024 | 16 | 64 |
| BERT Base | 768 | 12 | 64 |
| BERT Large | 1024 | 16 | 64 |
| GPT-2 Small | 768 | 12 | 64 |

$d_k$ 固定为 64 还有一层好处：缩放因子 $\sqrt{d_k}=8$ 与头数无关，多头时分数尺度依然可控（参见 `note/pytorch/scaled_dot_product_attention.md`）。

### 4. 提前失败比运行时报错好

本实现在构造时就检查：

```python
if d_model % num_heads != 0:
    raise ValueError("d_model must be divisible by num_heads")
```

否则这个错误要等到第一次 `forward` 里的 `view` 才暴露，而且报错信息是 PyTorch 的形状错误，很难一眼看出是哪个配置参数配错了。构造函数是"配置校验"的天然位置。

一句话概括：**$d_{\text{model}}=H\cdot d_k$ 是拆头时 `view` 的硬性形状约束；$d_k$ 必须是整数维度，才能保证各头容量对等、张量形状规整、拼接后能回到 $d_{\text{model}}$ 参与残差。**

## Q3: 为什么 Attention 之后还要做 Concatenation？

因为**各个头是并行独立计算的，输出落在互不相通的子空间里；必须把它们沿特征维拼回一个完整向量，才能作为下一层的输入。**

### 1. 不拼接的三个坏处

论文在解释多头动机时点明了这一点（§3.2.2）：

> Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. **With a single attention head, averaging inhibits this.**

假设 $H=4$，每头输出 $d_k=4$：

- **只取一个头**：丢掉另外 3 个头的信息，等价于白算了多头。
- **对各头求平均**：$H$ 个位于不同子空间的向量被强行压进 $d_k=4$ 维，信息损失严重；而且各头的重要性本来就不一样，平均是最差的信息合并方式——这正是论文说的 "averaging inhibits this"。
- **让各头直接相加**：和平均一样，等于假设"头 1 的第 1 维"和"头 2 的第 1 维"是同一个语义坐标，但它们来自完全不同的投影，数值尺度与含义都不可比。

拼接是唯一**无损**的合并方式：

$$
\operatorname{Concat}(\text{head}_1,\ldots,\text{head}_H)\in\mathbb{R}^{L\times H d_k}=\mathbb{R}^{L\times d_{\text{model}}}
$$

拼接之后"头 1 的第 1 维"仍然是"头 1 的第 1 维"，各子空间互不干扰，等到下一步的输出投影（见 Q4）再让它们发生交流。

### 2. 拼接是残差连接的前提

Transformer 的每一层都是：

$$
x'=\operatorname{LayerNorm}(x+\operatorname{Sublayer}(x))
$$

残差相加要求两侧形状完全一致，而 `Sublayer(x)` 的输出必须与输入 $x$ 同为 $d_{\text{model}}$ 维。拼接恰好保证了这一点：

$$
[B,H,L,d_k]\xrightarrow{\text{transpose+concat}}[B,L,Hd_k]=[B,L,d_{\text{model}}]
$$

所以拼接不只是"把信息收拢起来"，更是**多头注意力与残差流之间的接口约定**。

### 3. 实现细节：为什么 transpose 之后还要 contiguous

```python
def _merge_heads(self, x):
    batch, _, seq_len, d_k = x.shape
    return (
        x.transpose(1, 2)          # [B, H, L, d_k] -> [B, L, H, d_k]，只是换了个 stride 视图
        .contiguous()              # 复制成连续内存
        .view(batch, seq_len, self.num_heads * d_k)
    )
```

- `transpose(1, 2)` 不搬运数据，只是把"头"这一维和"序列"这一维的 stride 换掉，得到的张量在内存里仍是按 `[B, L, H, d_k]` 的顺序排布的。
- `view` 要求张量在内存里是连续的（`reshape` 会自动拷贝，但语义上更"隐蔽"）。所以必须先 `contiguous()` 复制一次，再 `view`。
- 这一步的拷贝量是 $O(B\cdot L\cdot d_{\text{model}})$，相比注意力矩阵的 $O(B\cdot H\cdot L^2)$ 很小，不是性能瓶颈。

### 4. 为什么 concat 之后还需要一次线性变换

因为拼接只是"按块堆放"，各头之间没有任何交流；后续的 FFN、残差流都需要一个统一的语义向量。各头的重新混合由输出投影 `out_proj`（$W_O$）完成——这正是 Q4 的主题。

一句话概括：**拼接是"无损收拢"，避免取单头/求平均造成的信息丢失或子空间混淆；同时它是多头输出回到 $d_{\text{model}}$、从而能参与残差连接的必要步骤。**

## Q4: 为什么 MHA 最后还需要 out_proj（输出投影 $W_O$）？

标准 Transformer 的多头注意力完整定义为：

$$
\operatorname{MultiHead}(Q,K,V)=\operatorname{Concat}(\text{head}_1,\ldots,\text{head}_H)\,W_O
$$

其中 $\text{head}_i=\operatorname{Attention}(QW_Q^i,KW_K^i,VW_V^i)$，$W_O\in\mathbb{R}^{h d_v\times d_{\text{model}}}$。

论文原文把这一步说得很直白：

> These are concatenated **and once again projected**, resulting in the final values, as depicted in Figure 2.

即"拼接之后还要再投影一次"，这不是可选项，而是 AITAN 定义的一部分。

一句话答案：**拼接只是把各头的输出并排放好，彼此之间还没有任何交流；`out_proj` 是整个多头注意力里唯一一处可以跨头取值、按头加权汇总的地方，它把子空间各异、尺度不一的 $H$ 份结果重新组织成统一的 $d_{\text{model}}$ 维表示，并让输出与残差流的形状对齐。**

### 1. 拼接只是"并排放"，$W_O$ 才让各头真正交流

拼接之后，$H$ 个头的输出占据互不相邻的特征块，彼此之间没有任何运算发生。$W_O$ 是一个可学习的线性层，它让每个输出维度都能从**所有头**那里取值：

$$
\text{out}=\sum_{h=1}^{H}\text{head}_h\,W_O^{(h)}
$$

其中 $W_O^{(h)}\in\mathbb{R}^{d_v\times d_{\text{model}}}$ 是 $W_O$ 按行切出的第 $h$ 块。即每个头的输出对最终结果的贡献，由 $W_O$ 中对应那一块（行块）权重决定。**这是模型唯一一处可以自由地"按头加权汇总"的地方**——没有它，各头对最终表示的贡献方式只能是 1:1，无法调节。

### 2. 关键细节：$W_O$ 作用在拼接之后，不是每头各配一个矩阵

把上式写开可以看到，$W_O$ 的第 $h$ 个行块 $\left(W_O\right)_{h\cdot d_v:(h+1)d_v,:}$ 可以把第 $h$ 个头的 $d_v$ 维输出**映射到最终的任意维度**上，包括别的头占据的那几段。也就是说：

- 论文的 $W_O$ 是一个**完整的** $h d_v\times d_{\text{model}}$ 矩阵 → 各头之间可以互相贡献（**跨头混合**）。
- 如果改成"每头各配一个 $d_v\times d_{\text{model}}$ 的矩阵再拼接"，那等价于一个**块对角**的 $W_O$ → 每个头只能写进自己那一段，永远无法跨头混合。

两种参数化的参数量完全一样，表达能力却不同。AITAN 选的是前者，本实现用单个 `nn.Linear(d_model, d_model)` 也是前者。

这个区别是可以用测试钉住的：把 `out_proj` 的权重设置成"只把第 1 个头的特征写到输出的第 2 段"，如果 `out_proj` 是块对角的就不可能做到。

```python
with torch.no_grad():
    attn.out_proj.weight.zero_()
    attn.out_proj.bias.zero_()
    attn.out_proj.weight[4:, 0:4] = torch.eye(4)   # 第 1 头 -> 输出的第 2 段
```

对应测试：`tests/test_attention.py::TestMultiHeadAttentionOutputProjection::test_out_proj_can_route_information_across_heads`。

### 3. 纠正"同一坐标轴"的错觉

拼接之后，"头 1 的第 1 维"和"头 2 的第 1 维"处于输出向量的同一个坐标轴上，但它们来自**不同的投影、不同的子空间**，数值分布也不一样（有的头训练得锐利、权重集中在少数位置；有的头训练得平缓）。如果没有 $W_O$：

- 下游的 FFN、LayerNorm 会把这种尺度差异原样带进残差流；
- 残差相加时，尺度大的头会天然压过尺度小的头；
- 更关键的是，后续层**没有任何机制**能区分"这一维来自哪个头"，因为信息已经按块混在同一个坐标系里了。

$W_O$ 给每一段特征块配上了独立的读出权重，等于告诉模型"头 1 的这一维该怎么用、头 2 的那一维该怎么用"，从而在统一的 $d_{\text{model}}$ 空间里重新组织各头的信息。类比：拼接像是把 $H$ 张照片并排贴在一张纸上，$W_O$ 才是把它们融合成一张图的曝光与色彩调整。

### 4. 与残差连接、LayerNorm 的配合

- **残差**：$W_O$ 输出 $d_{\text{model}}$ 维，与输入 $x$ 同形，才能做 $x+\text{Sublayer}(x)$。
- **LayerNorm**：LayerNorm 是沿特征维归一化的，它假定输入各维度的统计量是同分布的。$W_O$ 作为可学习的线性变换，可以把各头输出重新缩放到彼此可比的量级，避免某一个头因为输出方差过大而主导 LayerNorm 的归一化统计量。

### 5. 当前实现

day53 的实现已经包含 $W_O$，用单个 `nn.Linear(d_model, d_model)` 实现，作用在拼接之后：

```python
self.out_proj = nn.Linear(d_model, d_model)

...

output = self._merge_heads(output)   # [B, L, H * d_k] -> [B, L, d_model]
output = self.out_proj(output)       # 输出投影 W_O
```

组件清单：

| 组件 | 状态 | 说明 |
|---|---|---|
| 可学习 Q/K/V 投影 | 已实现（`w_q` / `w_k` / `w_v`） | 各自 `d_model -> d_model` |
| 拆头 / 逐头注意力 / 合并 | 已实现 | `_split_heads` / `scaled_dot_product_attention` / `_merge_heads` |
| 输出投影 $W_O$ | 已实现（`out_proj`） | `Linear(d_model -> d_model)`，作用在 concat 之后 |

对应 PyTorch 的官方实现，`torch.nn.MultiheadAttention` 里也是 `out_proj`（`NonDynamicallyQuantizableLinear`，默认 `bias=True`），语义与 AITAN 的 $W_O$ 一致。

需要注意 `out_proj` 带 bias 时，残差连接里 `x + out_proj(...)` 的两项不在同一个"零均值"基准上（bias 会整体平移子层输出），这是 AITAN 原始 post-LN 设计的已知小细节；现代实现多改为 pre-LN（先归一化再进子层）来缓解，等做 Transformer Block 时再展开。

一句话概括：**拼接让各头的信息无损地并排放置，`out_proj` 则提供唯一一次"跨头混合 + 按头加权"的机会，把子空间各异、尺度不一的各头输出重新组织成统一的 $d_{\text{model}}$ 表示，并让后续的残差与 LayerNorm 能正常处理。**

## 延伸

- 下一个自然步骤是 Transformer Block：残差连接 + LayerNorm + 前馈网络（FFN）。
- 完整结构参考 Vaswani et al. 2017 §3.2.2 与 §3.3。
- 注意力权重可视化可参考 AITAN 附录 Figure 3–5，以及可视化论文 *Visualizing and Understanding Attention Mechanisms*（Zheng et al. 2019）；这也是本实现返回 `weights` 的实际用途——`weights` 形状为 `[B, H, L, L]`，每个头一张注意力矩阵。
