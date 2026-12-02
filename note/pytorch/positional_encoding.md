## Q1: 为什么 Self-Attention 本身缺少位置信息

Self-Attention 的计算是 `softmax(QK^T / sqrt(d_k)) V`，其中 `Q = XW_Q`、`K = XW_K`、`V = XW_V`，`X` 是输入序列的矩阵。整条链路上：

- **Q/K/V 都由同一个线性变换从 X 算出**，没有任何一步依赖"这个 token 是第几个"。
- **注意力权重是对所有位置的加权和**，本质是一个集合上的操作（bag-of-words 的软版本）。

关键性质：**注意力对输入的排列是等变的（permutation-equivariant）**。把输入序列 `[x_1, x_2, ..., x_n]` 任意打乱成 `[x_π(1), ..., x_π(n)]`，注意力算出的输出只会跟着做同样的置换，**它无法区分"猫追狗"和"狗追猫"**——两种句子的注意力输出集合完全一样，只是顺序不同。

```text
"猫 追 狗"  → 注意力看到 {猫, 追, 狗}
"狗 追 猫"  → 注意力看到 {猫, 追, 狗}   # 集合完全相同
```

对比一下有顺序结构的模型：

- **RNN**：隐状态 `h_t` 由 `h_{t-1}` 递推而来，天然携带"前面出现过什么"。
- **CNN**：卷积核在序列上有固定窗口偏移，位置信息隐含在 kernel 的相对偏移里。

Transformer 为了能并行训练把循环和卷积都去掉了，**顺序信息必须显式补回来**，否则模型看到的只是"词袋"。所以输入端要做 `x = Embedding(ids) + PE(pos)`，把位置当成和词义同等重要的信息直接注入。

**一句话**：注意力只关心"谁和谁相关"，不关心"谁在前在后"，所以必须外挂位置编码。

## Q2: Sinusoidal PE 的两个公式

Vaswani et al. 2017 (*Attention Is All You Need*) 给出的定义，对位置 `pos`（从 0 开始）和维度下标 `i`（`0 ≤ i < d_model/2`）：

```
PE(pos, 2i)   = sin( pos / 10000^(2i/d_model) )
PE(pos, 2i+1) = cos( pos / 10000^(2i/d_model) )
```

- **奇偶成对**：第 `2i` 维放 sin，第 `2i+1` 维放 cos，两者共用同一个分母。`d_model` 为奇数时，最后一个 sin 维度没有配对的 cos 维度（见 Q7）。
- **分母是几何级数**：`10000^(2i/d_model)` 从 1 增长到 10000。

代码里的 `div_term` 就是这个分母的倒数：

```python
div_term = torch.exp(
    torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
)   # 长度 ceil(d_model/2)，等价于 10000^(-2i/d_model)
```

奇数 `d_model` 时，最后一个 sin 维度没有配对的 cos 维度，所以两块各取自己放得下的那部分频率：

```python
pe[:, 0::2] = torch.sin(position * div_term[: pe[:, 0::2].shape[1]])   # 偶数维度取 sin
pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])   # 奇数维度取 cos
```

`pe` 的形状是 `(1, max_len, d_model)`，第 0 维长度为 1，这样 `pe[:, :x.size(1)]` 可以直接广播到任意 batch。

**论文里的一个易漏细节**：词嵌入要先乘 `sqrt(d_model)` 再加 PE。

```python
x = self.token_emb(x) * math.sqrt(self.d_model)
x = self.pos_enc(x)
```

因为 Embedding 默认初始化为 `N(0,1)`，方差为 1；而 PE 每维取值在 `[-1, 1]`，方差约 0.5。乘上 `sqrt(d_model)`（d_model=512 时约 22.6）后，词嵌入的量级才与位置编码可比，不会被 PE 的低幅值淹没。

## Q3: 不同维度使用不同频率的原因

第 `i` 组（sin, cos 配对）的**相位角**是：

```
θ_i(pos) = pos / 10000^(2i/d_model)
```

也就是每前进一个位置，相位增加 `10000^(-2i/d_model)` 弧度。这个量随 `i` 指数递减，所以**越靠后的维度振荡越慢**。换成"周期"更好读：

| 量 | 表达式 | 含义 |
|---|---|---|
| 相位步长 | `10000^(-2i/d_model)` | 每移动一个位置，相位增加多少弧度 |
| 周期 `λ_i` | `2π · 10000^(2i/d_model)` | 走完一个完整周期需要多少个位置 |
| 频率 | `1 / λ_i` | 每前进一个位置走过多少个周期 |

`λ_i` 随 `i` 指数增长：

| 维度 | 周期 `λ_i`（个位置） | 行为 |
|---|---|---|
| 低维（i 小） | 短（最小 2π ≈ 6.3） | 每个位置都在剧烈振荡，刻画**精细的绝对位置** |
| 高维（i 大） | 长（最大 2π·10000 ≈ 6.3 万） | 上万个位置才变一次，刻画**粗粒度的位置/段落结构** |

一个 `d_model` 维的位置向量因此相当于一组"多尺度时钟"同时走：低维负责"现在是第几个字"，高维负责"大致在段落的前/中/后"。如果所有维度用同一个频率，编码就退化成一条正弦曲线，位置分辨率被压到极低。

**更重要的理由：相对位置可以从内积里线性恢复。** 对第 `i` 组（sin, cos 配对），利用 `sin a · sin b + cos a · cos b = cos(a - b)`：

```
⟨PE(pos) 的第 i 组,  PE(pos+m) 的第 i 组⟩
    = cos( θ_i(pos+m) - θ_i(pos) )
    = cos( m / 10000^(2i/d_model) )
    = cos( 2π·m / λ_i )
```

注意最后一步的 `2π`：`λ_i` 是**一个周期的位置数**，所以偏移 `m` 个位置对应的是 `2π·m/λ_i` 弧度，而不是 `m/λ_i`。

结果只依赖**相对偏移 `m`**，与绝对位置 `pos` 无关。这正是原论文的论断：把正弦加到嵌入上，注意力算出的 Q·K 里就同时含有语义相似度和相对位置信息。几何级数保证不同 `m` 能被不同频率的维度分辨（低频维度分辨大距离，高频维度分辨近距离）。

**另外一层：可外推。** 正弦是位置的确定性函数，不受训练时最大长度限制，理论上可以编码任意长度的位置；而可学习的绝对位置嵌入通常训到 512/1024 就封顶。

## Q4: 为什么是加到 Embedding 上，而不是 Concatenate

### 维度必须保持 `d_model`

Transformer 后面每一层都假设隐藏维度恒为 `d_model`：Q/K/V 投影矩阵是 `(d_model, d_k)`、FFN 是 `(d_model, d_ff)`→`(d_ff, d_model)`，残差连接要求 `x + Sublayer(x)` 两侧形状相同。

- **相加**：`[batch, seq_len, d_model] + [batch, seq_len, d_model]` → 维度不变，后面所有层一行都不用改。
- **拼接**：`[batch, seq_len, 2*d_model]`，要么把整条网络的下游维度全部翻倍（参数量与算力显著增加，且偏离原论文设计），要么额外加一层线性投影把 `2*d_model` 压回 `d_model`——多了一层参数和一次矩阵乘，收益并不明显。

### 语义上，相加 = 在同一空间里混合

位置向量和词向量被放在**同一个 `d_model` 维空间**里相加，之后 Q/K/V 投影是线性的：

```
Q = (Emb + PE) W_Q = Emb W_Q + PE W_Q
```

也就是说，"词的语义查询"和"位置的查询"在投影后直接叠加，注意力分数 `q_i · k_j` 里同时包含语义相似度与位置关系，这正是我们想要的。

如果拼接，语义和位置被分配到互不相干的两段维度，注意力必须同时看两段再做加权组合，表达能力反而受限。

### 数值上的坑

相加意味着位置编码和词嵌入共享同一批维度，存在**互相干扰/淹没**的风险：若 PE 的量级远大于词嵌入，模型看到的主要是位置而忽略了词义。论文用 `Embedding * sqrt(d_model)` 来平衡两者，正是为了解决这个问题。拼接在"信息无损"这点上确实更干净，代价是下游维度膨胀。

**一句话**：相加是"在固定维度里注入位置"，不改动网络其余部分；拼接要付出维度翻倍或额外投影的代价，换来的收益有限。

### 补充：RoPE / ALiBi 等替代方案

| 方案 | 位置信息作用点 | 特点 |
|---|---|---|
| Sinusoidal PE（本文） | 输入端相加 | 绝对位置，结构上可外推 |
| 可学习绝对位置嵌入（BERT/GPT-2） | 输入端相加 | 简单，但长度封顶、不可外推 |
| RoPE（LLaMA 等） | 旋转 Q/K | 内积天然只依赖相对位置，长上下文外推好 |
| ALiBi | 直接加在注意力分数上 | 无参数，长文本表现好 |

## Q5: register_buffer() 和 nn.Parameter 的区别

| | `nn.Parameter` | `register_buffer()` |
|---|---|---|
| 是否参与反向传播 | 是（`requires_grad=True`） | 否（`requires_grad=False`） |
| 是否出现在 `model.parameters()` | 是 | 否 |
| 是否被 optimizer 更新 | 是 | 否 |
| 是否出现在 `state_dict()` | 是 | 是 |
| 是否随 `.to(device)` / `.cuda()` 搬家 | 是 | 是 |

`register_buffer` 就是给"**不是参数，但需要跟着模型走**"的常量用的。位置编码表 `pe` 正好属于这一类：

- 它是 `sin/cos` 算出来的**确定性常量**，没有任何需要梯度下降学习的东西 → 不该是 Parameter，否则会被优化器无意义地改动，破坏编码的确定性。
- 但它必须随模型 `.to(device)` 一起搬到 GPU，并且能被 `state_dict()` 保存/加载 → 不能只是个普通实例属性。

```python
self.register_buffer("pe", pe.unsqueeze(0))    # (1, max_len, d_model)
```

如果写成普通属性 `self.pe = pe.unsqueeze(0)`，PyTorch 不会报错（它只是个普通对象属性），但会有两个后果：

1. `model.to("cuda")` **不会**搬它，前向时 `x` 在 GPU、`pe` 在 CPU，报 `Expected all tensors to be on the same device`；
2. 它**不会**出现在 `state_dict()` 里，保存/加载模型时位置编码会丢失。

实测当前实现的注册情况：

```python
pe = SinusoidalPositionalEncoding(d_model=8, max_len=16)
list(pe.named_parameters())   # []                       —— 没有可训练参数
list(pe.named_buffers())      # [('pe', (1, 16, 8))]    —— 位置表在 buffer 里
pe.state_dict().keys()        # ['pe']                   —— 会被保存
```

**一句话**：Parameter 是"要学的"，buffer 是"要带着走的"。位置编码属于后者。

## Q6: 实验 A / B / C 的观察

对应 notebook：`notebooks/day54_positional_encoding.ipynb`

### 实验 A：观察 `pe.pe[0, :4]`（d_model=8, max_len=16）

```text
tensor([[ 0.0000e+00,  1.0000e+00,  0.0000e+00,  1.0000e+00,  0.0000e+00,
          1.0000e+00,  0.0000e+00,  1.0000e+00],
        [ 8.4147e-01,  5.4030e-01,  9.9833e-02,  9.9500e-01,  9.9998e-03,
          9.9995e-01,  1.0000e-03,  1.0000e+00],
        [ 9.0930e-01, -4.1615e-01,  1.9867e-01,  9.8007e-01,  1.9999e-02,
          9.9980e-01,  2.0000e-03,  1.0000e+00],
        [ 1.4112e-01, -9.8999e-01,  2.9552e-01,  9.5534e-01,  2.9995e-02,
          9.9955e-01,  3.0000e-03,  1.0000e+00]])
```

**观察与结论：**

1. **pos=0 时全是基准值**：sin(0)=0、cos(0)=1，符合定义。
2. **奇偶维度成对**：第 0/1 维是 (sin, cos)，第 2/3 维是 (sin, cos)……和 `pe[:, 0::2] / pe[:, 1::2]` 的赋值一一对应。
3. **频率差异肉眼可见**：第 0 维从 0 → 0.84 → 0.91 → 0.14，每个位置都在变；而第 6 维从 0 → 0.001 → 0.002 → 0.003，四个位置几乎没动（`cos` 维第 7 列则恒为 1.0000，因为它对应的周期极长）。这正是 Q3 说的"多尺度时钟"：低维管精细位置、高维管粗粒度位置。
4. **`pe` 的第 0 维长度是 1**：打印出来是 `(1, 16, 8)`，取 `pe[0, :4]` 才看到 4 个位置 × 8 维。第 0 维为 1 是为了和 batch 维广播。

### 实验 B：验证 Batch 共享位置编码

**观察与结论**：位置编码表 `pe` 只有一份，被 broadcast 到 batch 的每个样本——这正是"位置编码只描述位置，与句子内容无关"的含义。

这个实验断言 `position_part[0] == position_part[1]`（其中 `position_part = output - x`），踩过**两个不同的坑**：

**坑一：dropout（当 `dropout > 0` 时）**

`forward` 末尾是 `self.dropout(x + pe)`，而 `nn.Module` 创建后默认处于 training 模式，`Dropout` 会给每个 batch 元素生成**各自独立**的随机掩码：

```text
output = dropout(x + pe)          # 每个样本被随机置 0，并按 1/(1-p) 放大
position_part = output - x       # = dropout(x+pe) - x ≠ pe
```

实测（`torch.manual_seed(0)`）：

```text
training mode: True
max diff between batch rows: 2.3607592582702637    # 训练模式：差异巨大
eval mode max diff: 1.7881393432617188e-07         # eval 模式：仅浮点误差
```

修法：`pe.eval()`、构造时 `dropout=0.0`，或直接比对位置表本身。

**坑二：浮点抵消 + 默认容差太严（`dropout = 0.0` 时仍然会踩）**

关掉 dropout 后，`output = x + pe` 在 float32 下已经舍入过一次，再 `output - x` 还原 `pe` 时只能还原到约 **1 个 ULP**（~1e-7，取决于 `|x|` 的大小）——这是典型的**灾难性抵消**。

而 `torch.allclose` 的默认容差是 `atol=1e-8, rtol=1e-5`，判据是 `|a-b| <= atol + rtol*|b|`。位置编码的高维取值**接近 0**（例如 0.001），`rtol*|b|` 只剩 ~1e-8，抵消误差却仍是 ~6e-8，于是判定失败：

```text
失败元素: 位置(1,6)  pe=0.001
  row0=0.001000047  row1=0.000999987
  diff=5.96e-08     默认容差=2.00e-08      → 不通过
```

**这个失败是随机的**：扫描 30 个随机初始化的 embedding，有 13 个会失败——取决于随机初始化的 `x` 恰好多大。所以"昨天能跑通今天报错"很正常。

修法：显式给 `atol`，并且**不靠相减还原**，直接和位置表比对：

```python
position_part = output - x

assert torch.allclose(
    position_part[0],
    position_part[1],
    atol=1e-6,
)

# 更直接的验证
assert torch.allclose(
    position_part,
    pe.pe[:, :4].expand_as(position_part),
    atol=1e-6,
)
```

**一句话**：`pe.eval()` 只能解决 dropout 的随机性；相减还原带来的浮点抵消必须靠显式的 `atol`（1e-6 足够覆盖 1 ULP 量级的误差）来容忍。

### 实验 C：同一个 Token 出现在不同位置

输入 `[[3, 3, 3, 3]]`，同一个 token 的词嵌入四行完全相同，位置编码不同：

```text
position 0: [ 0.0000,  1.0000,  0.0000,  1.0000, ...]
position 1: [ 0.8415,  0.5403,  0.0998,  0.9950, ...]
position 2: [ 0.9093, -0.4161,  0.1987,  0.9801, ...]
position 3: [ 0.1411, -0.9900,  0.2955,  0.9553, ...]
```

**观察与结论：**

1. **同一个 token 的输出向量四行各不相同**，差异全部来自位置编码——这正是"位置编码把顺序信息注入到语义里"的直观体现。
2. **逐维看变化速率递减**：第 0 维（`sin(pos)`）四步走完 `0 → 0.84 → 0.91 → 0.14`，绕了将近一圈；第 6 维只从 `0.001` 走到 `0.003`。低维高频负责区分近邻位置，高维低频负责刻画大尺度位置。

**一句话**：实验 A 看频率分布，实验 B 看 batch 共享（并暴露了 dropout 的干扰），实验 C 看"同词不同位"——三者合起来验证了 PE 是**确定性、与内容无关、可广播**的位置信号。

## Q7: 实现里的边界处理：d_model、max_len、dtype、device

`SinusoidalPositionalEncoding` 现在把四类容易静默出错的情况挡在显式异常上：

| 情况 | 处理 | 原因 |
|---|---|---|
| `d_model` 为奇数 | **支持**，sin 维度比 cos 维度多一个 | 频率表按 `div_term[:块的实际列数]` 切片填充，最后一个 sin 维度没有配对的 cos 维度 |
| `d_model <= 0` / `max_len <= 0` / `dropout` 越界 | `__init__` 抛 `ValueError` | 参数本身非法 |
| `seq_len > max_len` | `forward` 抛 `ValueError("sequence length ... exceeds max_len ...")` | 否则 `self.pe[:, :seq_len]` 会**静默截断**，切片变成 `max_len` 行，再与输入相加时维度对不上，报出与真实原因无关的广播错误 |
| 输入特征数与 `d_model` 不符 | `forward` 抛 `ValueError` | 位置编码维度与词嵌入维度必须一致 |
| 输入不是 3D | `forward` 抛 `ValueError("expected a 3D input ...")` | 位置编码的广播依赖 `(batch, seq_len, d_model)` |

**奇数 `d_model` 的处理**：`pe[:, 0::2]`（sin）的列数是 `ceil(d_model/2)`，`pe[:, 1::2]`（cos）的列数是 `floor(d_model/2)`，而 `div_term` 的长度是 `ceil(d_model/2)`。因此 cos 那一块必须比 `div_term` 短一截，直接整块相乘会因形状不匹配报错，切片即可：

```python
pe[:, 0::2] = torch.sin(position * div_term[: pe[:, 0::2].shape[1]])
pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
```

偶数 `d_model` 时两块等长，切片是空操作，行为与原论文写法完全一致；奇数时只是最后那个孤立的 sin 维度频率取 `10000^(-2i/d_model)` 的最后一个值。

**dtype 与 device 的对齐**：`pe` 是以 `float32` 注册的 buffer，但输入可能是 `float16`（混合精度训练）或 `float64`。如果不处理，`x + pe` 会发生类型提升，输出 dtype 与输入不一致（`float16` 输入会得到 `float32` 输出）。所以 forward 里先对齐再相加：

```python
pe = self.pe[:, :seq_len].to(dtype=x.dtype, device=x.device)
return self.dropout(x + pe)
```

`Tensor.to()` 在 dtype/device 已经一致时返回自身，不会产生拷贝；buffer 本身仍留在 `float32`，只有前向计算用的是对齐后的临时张量。

**一句话**：位置编码的数值本身不会出错，但"形状对不上"和"dtype 被提升"这两类问题会静默污染结果，所以要在入口处显式拦住。
