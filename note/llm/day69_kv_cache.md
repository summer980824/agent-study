# D69 — KV Cache（键值缓存）

实验 notebook：`notebooks/day69_kv_cache.ipynb`。相关笔记：`day68_context_window.md`、`day66_generation_sampling.md`、`../pytorch/day61_autoregressive_generation.md`。

实验环境与模型配置：
- 模型与 Tokenizer：`Qwen/Qwen2.5-0.5B-Instruct`。
- 设备与精度：代码在 CUDA 可用时用 `cuda` + `float16`，否则回退到 `cpu` + `float32`；`model.eval()`。本次保存的输出对应 **`cuda` + `float16`** 分支（可由 Cell 4 用真实缓存张量 `element_size()` 算出 48.00 反推每元素为 2 字节）。
- Transformers 版本：`5.27.1`。该版本推荐使用 `cache=` 参数和 `outputs.cache` 属性。notebook 的 Cell 2 已完整迁移到新接口：读取初始/新缓存用 `first_outputs.cache` 和 `next_outputs.cache`，向模型传缓存用 `cache=past_key_values`（局部变量名仍叫 `past_key_values` 只是命名问题，不影响接口）。目前只剩 Cell 1 的 `outputs.past_key_values` 仍是旧属性名，在 5.27.1 下可用但属于弃用写法。
- 与 KV Cache 直接相关的模型配置：

| 配置项 | 数值 | 含义 |
|---|---:|---|
| `num_hidden_layers` | 24 | Transformer 层数，每层都有自己独立的一份 K、V 缓存 |
| `hidden_size` | 896 | 隐藏层维度 $d_{\text{model}}$ |
| `num_attention_heads` | 14 | Query 头数 $H_q$ |
| `num_key_value_heads` | 2 | Key / Value 头数 $H_{kv}$，本模型采用 GQA（分组查询注意力） |
| `head_dim` | 64 | 每个头的维度 $d_h = 896 / 14 = 64$ |
| `max_position_embeddings` | 32768 | 原生位置编码上下文上限 |

## 1. KV Cache 的原理，Key shape 和 Value shape 是怎么出来的？

### 1.1 为什么可以缓存 K 和 V？

因果自注意力（Causal Self-Attention）的核心性质是：**位置 $t$ 的 token 只能看到位置 $0 \dots t$ 的 token，看不到未来。**

在第 $l$ 层，输入隐藏状态为 $X^{(l)}$，经过线性投影得到 Query、Key、Value：

$$
Q = X^{(l)} W_Q^\top,\qquad K = X^{(l)} W_K^\top,\qquad V = X^{(l)} W_V^\top
$$

对已经处理过的历史位置 $0 \dots t-1$ 来说：
1. 它们的输入 token 没有变；
2. 因为因果掩码（Causal Mask）挡住了未来位置，后面再生成多少新 token，都**不会改变历史位置在这一层的隐藏状态**；
3. 既然历史隐藏状态不变，由它线性投影出来的历史 $K$、$V$ 也不会变。

因此，每生成一个新 token 时：
- **Query 只需要当前这 1 个新 token 的**：因为只有最新位置需要输出“下一个 token 是什么”的预测分布，历史位置的 Query 及其输出已经没用了。
- **Key 和 Value 需要全部 $0 \dots t$ 位置的**：当前新 token 的 Query 要和所有历史 Key 做内积得到注意力分数，再对全部历史 Value 加权求和。历史 K、V 既然不变，就不必重算，直接缓存复用即可。

缓存里存的具体是：
- **Key**：线性投影并做了 RoPE 旋转位置编码之后的 K（所以新 token 的 Q 也要在对应的绝对位置上做 RoPE，才能和缓存 K 正确对齐）；
- **Value**：线性投影之后的 V（V 不做 RoPE）。

**没有 KV Cache 的一步解码**：把完整前缀 `[x_0, ..., x_t]` 再送进模型跑一遍，所有位置的投影、FFN 和注意力全部重算，最后只取最后一个位置的 logits。
**有 KV Cache 的一步解码**：只把最新的 1 个 token `x_t` 送进模型，算它这一层的 Q、K、V；把新的 K、V 拼到缓存末尾；用 `q_t` 去 attend 缓存里长度为 $t+1$ 的全部 K、V。

注意 KV Cache 只在**单次生成的解码阶段**复用前缀计算：第一次处理 prompt 的 **prefill 阶段**仍然要完整跑一遍全部 prompt token，同时生成初始 KV Cache。

### 1.2 Key / Value shape `[1, 2, 21, 64]` 的推导

实验中 prompt 编码后 `input_ids.shape = [1, 21]`，即 batch size $B=1$、序列长度 $S=21$。

Qwen2.5-0.5B 是 **GQA**：14 个 Query 头分成 2 组，每组 7 个 Query 头共享同一个 KV 头。因此 K、V 投影的输出维度不是 `hidden_size=896`，而是 `num_key_value_heads * head_dim = 2 * 64 = 128`。

以任意一层为例，隐藏状态 $X$ 的形状为 `[B, S, 896]`：

1. **线性投影**：
   - `k = k_proj(X)`：权重形状 `[128, 896]`，输出 `[B, S, 128]`，即 `[1, 21, 128]`。
   - `v = v_proj(X)`：同样输出 `[1, 21, 128]`。
   - 对比 `q_proj(X)`：输出维度是 `num_attention_heads * head_dim = 14 * 64 = 896`，即 `[1, 21, 896]`。
2. **拆成多头**：`view(B, S, num_key_value_heads, head_dim)`，形状变为 `[1, 21, 2, 64]`。
3. **交换序列维与头维**（`transpose(1, 2)`），方便按头做矩阵乘法，形状变为 `[B, num_kv_heads, S, head_dim]`，即 **`[1, 2, 21, 64]`**。

四个维度依次是：
- `1`：`batch_size`；
- `2`：`num_key_value_heads`（KV 头数，不是 Query 头数 14）；
- `21`：当前缓存的序列长度 `seq_len`（prompt 的 21 个 token）；
- `64`：`head_dim`。

**Key 和 Value 的 shape 为什么完全一样？** 因为 `k_proj` 和 `v_proj` 的输出维度都是 `num_key_value_heads * head_dim`，且经过相同的 reshape 和 transpose；但二者角色不同：K 用来和 Q 点积算注意力分数（`q @ K.transpose(-2, -1)`，配合 `repeat_kv` 或分组广播把 2 个 KV 头映射给 14 个 Q 头），V 用来按 Softmax 权重加权汇总内容。

**为什么 `len(cache.layers)` 是 24？** 模型有 24 层 Transformer，每一层的隐藏状态不同、投影权重也不同，所以每层都缓存自己的一对 K、V 张量，互不通用。每层 K 和 V 都是 `[B, 2, S, 64]`，也就是 24 层合计 24 份 Key + 24 份 Value。

## 2. KV Cache 为什么能加速 Autoregressive Inference？

自回归生成是一个 token 一个 token 串行产出的：要生成第 $N$ 个新 token，必须先知道前 $N-1$ 个新 token。没有 KV Cache 时，这种串行循环里还叠加了大量完全重复的并行计算。

### 2.1 省掉了什么计算？

设当前总序列长度为 $L$，模型隐藏维度为 $d$：

| 计算部分 | 不用 KV Cache（每次喂入全部 $L$ 个 token） | 使用 KV Cache（每次只喂入 1 个新 token） |
|---|---|---|
| Q / K / V 线性投影 | 对 $L$ 个位置全部重算：$O(L \cdot d^2)$ | 只算 1 个新位置：$O(d^2)$ |
| FFN、LayerNorm 等逐位置计算 | 对 $L$ 个位置全部重算：$O(L \cdot d^2)$ | 只算 1 个新位置：$O(d^2)$ |
| 注意力计算 | 算出整个 $L \times L$ 分数矩阵再取最后一行：$O(L^2 \cdot d)$ | 1 个 Query 对 $L$ 个 Key：$O(L \cdot d)$ |
| K / V 投影结果 | 每次用完即弃，下一步重算 | 历史部分存进缓存，只增量追加 1 个位置的 K、V |

如果 prompt 长度是 $P$，连续生成 $N$ 个 token：
- **无缓存**：累计处理的前缀长度约为 $P + (P+1) + \dots + (P+N-1) \approx NP + \frac{N^2}{2}$ 个 token 位置；
- **有缓存**：prefill 处理 $P$ 个 token 一次，之后每步只处理 **1 个新 token**，总计处理约 $P + N$ 个 token 位置（外加每步读取历史缓存的注意力开销）。

序列越长、连续生成越多，省下的重复投影和 FFN 计算越可观。`use_cache=True` 与 `False` 改变的是计算路径，**理论上模型数学语义和贪心输出结果不变**（实际可能因矩阵形状和底层 kernel 不同产生极小的浮点差异）。本实验 Cell 3 新增了完整 `output_ids` 对比，实测 `Outputs identical: True`：两组生成的完整 101 个 token id 完全一致，直接验证了缓存不改变贪心解码结果。

### 2.2 加速的边界：省的是“算力”，换来的是“显存读取”

KV Cache 并不是让注意力本身变成零成本：
- 有缓存时，每生成 1 个 token 仍然要把它和长度为 $S$ 的全部历史 K 做匹配，所以单步注意力计算量仍随上下文长度**线性增长**；
- 每一步都要从显存（或内存）把全部历史 K、V 读一遍，因此长上下文解码常常从“计算受限”变成**显存带宽受限（memory-bandwidth bound）**；
- 对小模型、短 prompt、短生成来说，单次前向本身很快，Python 调度和 kernel launch 等固定开销占比高，加速比可能不明显——这正是本实验 Cell 3 看到的现象（见 5.4 节）。

另外，`use_cache` 加速的是**同一次生成内部**的连续解码；多轮对话或不同请求之间复用相同前缀的缓存（Prefix Caching）是另一层工程优化，通常由推理框架（如 vLLM、SGLang）额外管理。

## 3. KV Cache 为什么占用内存？

因为缓存本质上就是**实实在在保存在显存/内存里的一堆张量**，而且每一层、每一个历史 token 都要存一份 K 和一份 V。模型权重没有变多，但每多一个上下文 token，都要在全部 24 层留下它的 K、V 数据。

单个请求、单层缓存大小为：
- Key：$B \times H_{kv} \times S \times d_h$ 个元素；
- Value：同样 $B \times H_{kv} \times S \times d_h$ 个元素。

因此所有层 KV Cache 总字节数为：

$$
\text{Bytes} = \underbrace{2}_{\text{K 和 V}} \times L_{\text{layers}} \times B \times H_{kv} \times S \times d_h \times \text{bytes\_per\_element}
$$

影响因素：
- **精度**：`float16` / `bfloat16` 每元素 2 字节（本实验估算取值），`float32` 为 4 字节；使用 INT8 / INT4 KV Cache 量化可进一步压缩。
- **K/V 头数 $H_{kv}$**：GQA 只存 2 个 KV 头而不是 14 个，所以本模型缓存只有标准 MHA（14 头全存 K/V）的 $2/14 = 1/7$。若用 MQA（Multi-Query Attention，$H_{kv}=1$）还能再减半。
- **Batch size $B$ 和并发请求数**：缓存不能跨不同序列共享（除非它们共享前缀且框架专门支持），并发请求数翻倍，KV Cache 总量也近似翻倍。
- **层数**：必须逐层存，不能只存第一层或最后一层。

工程上除了张量本身的容量，连续追加 token 时的显存分配、拼接复制或预分配块未用满（内部碎片）也会带来额外开销。vLLM 的 PagedAttention 等方案主要解决的正是 KV Cache 的分页管理与碎片/浪费问题。

## 4. 上下文增加对 KV Cache 有什么影响？

### 4.1 显存占用随上下文长度线性增长

由公式可知，KV Cache 显存与 `seq_len` 成严格正比（`O(S)`）。对本模型（24 层、2 个 KV 头、head_dim 64、fp16/bf16 每元素 2 字节）：

$$
\text{每个额外 token 的 KV Cache} = 2 \times 24 \times 2 \times 64 \times 2\text{ bytes} = 12{,}288\text{ bytes} = 12\text{ KiB}
$$

| 序列长度 $S$（batch=1） | 纯 KV Cache 大小（fp16/bf16） |
|---:|---:|
| 21（本实验 prompt） | 252 KiB |
| 4,096 | 48 MiB |
| 32,768（模型原生窗口上限） | 384 MiB（0.375 GiB） |
| 131,072（仅按公式外推，超出原生位置窗口） | 1.5 GiB |

批量推理时再乘以 batch size（或并发序列总数）。比如 32K 上下文、并发 16 条请求，光 KV Cache 就约需 $384\text{ MiB} \times 16 = 6\text{ GiB}$，很容易成为比模型权重更早触顶的显存瓶颈。

需要区分两个“增长平方/线性”的量：**KV Cache 本身只占 $O(S)$ 内存**，随长度线性增长；标准注意力里的**注意力分数矩阵**尺寸是 $L \times L$（$O(L^2)$，FlashAttention 等实现可避免把它完整物化到显存，但计算量仍是平方级），这不是缓存本身的尺寸。

### 4.2 解码速度和延迟也随上下文增加而变化

- **Prefill 阶段**：prompt 越长，初始一次前向的计算量越大，注意力计算量近似按 $O(S^2)$ 增长，首 token 延迟（TTFT）变长；同时一次性生成更多初始缓存。
- **Decode 阶段（有缓存）**：每步只算 1 个 Query，但要 attend 全部 $S$ 个历史位置，并从显存读出全部 KV Cache。上下文越长，单步注意力计算和 KV 读取字节数都线性增加，所以**单 token 延迟通常会上升、生成吞吐（tokens/s）下降**。当 KV Cache 大到接近显存容量上限时，可用于 batching 的显存变少，并发吞吐进一步受限。
- **上下文窗口硬限制**：显存装得下不代表模型能处理。本模型 `max_position_embeddings=32768`（见 `day68_context_window.md`），即使还能继续分配 KV Cache，超出训练位置范围后注意力质量和位置编码外推能力也会退化。

### 4.3 常见缓解方向

- 使用 GQA / MQA 模型，或对 KV Cache 做 INT8/INT4 量化（降低每 token 字节数）；
- 滑动窗口注意力（Sliding Window Attention，只保留最近 $W$ 个位置的缓存）或缓存裁剪/驱逐策略；
- 对历史对话做摘要、RAG 检索精选片段、主动截断（同时注意保护系统提示和最新指令，见 `day68_context_window.md`）；
- 使用分页缓存（PagedAttention）、跨请求前缀缓存复用（Prefix Caching）减少浪费。

## 5. 实验内容解析

notebook 共 5 个代码 cell（索引 0–4），没有 Markdown cell。当前保存的 `execution_count` 依次为 6、7、15、13、12，说明后面的几个 cell 曾按非顺序重跑过；当前各 cell 的源码与输出相互对应。下面按源码顺序说明每段做了什么、输出怎么来的，以及容易忽略的细节。

### 5.1 Cell 0：加载模型并编码 prompt

代码做三件事：
1. 根据 CUDA 是否可用选择 `device`，精度对应选 `float16`（CUDA）或 `float32`（CPU），加载 `Qwen/Qwen2.5-0.5B-Instruct` 并调用 `model.eval()`。
2. 定义中文 prompt：要求解释 Java Spring Boot 自动配置机制，并说明它与传统 Spring Framework 的区别。
3. 用 `tokenizer(prompt, return_tensors="pt")` 编码并移到目标设备，打印 `input_ids` 形状。

实际输出：

```text
Input shape: torch.Size([1, 21])
```

说明这段中文文本（含换行、标点、英文词）被 BPE 切成了 **21 个 token**，`batch_size=1`、`seq_len=21`。代码里 import 了 `set_seed` 但没有调用；Cell 3 用的是贪心解码 `do_sample=False`，本身不需要随机种子。

### 5.2 Cell 1：prefill 生成 KV Cache 并查看张量形状

在 `torch.inference_mode()`（关闭梯度记录，节省显存和计算开销）下执行 `model(**inputs, use_cache=True)`：
- 这是一次完整的 **prefill**，把 21 个 token 一次送入模型；
- `use_cache=True` 让每层保存 K、V，并组装成缓存对象返回。

实际输出：

```text
Cache type: <class 'transformers.cache_utils.DynamicCache'>
Number of layers: 24
Key shape: torch.Size([1, 2, 21, 64])
Value shape: torch.Size([1, 2, 21, 64])
```

解读：
- `DynamicCache` 是 Transformers 的动态 KV 缓存容器，内部按层保存 K、V 张量，可随生成步数动态追加；
- `cache.layers[0]` 取第 1 层缓存，`.keys` 和 `.values` 的形状正好是 `[batch=1, kv_heads=2, seq_len=21, head_dim=64]`（推导见 1.2 节）；
- 代码里取的仍是 `outputs.past_key_values`，当前保存的输出中没有出现 `[transformers] past_key_values/cache_params are deprecated...` 警告，但这不代表它不是弃用接口——这类提示通常在同一进程内只报一次或受警告过滤影响，重跑时不一定重复打印。新写法推荐用 **`outputs.cache`**（Cell 2 已经改用了这种写法）。另外这个变量名 `cache` 会在 Cell 4 继续被用来取真实缓存张量的元素字节数。

### 5.3 Cell 2：只传 1 个新 token，验证缓存增量追加

步骤拆解：
1. 再次对完整 `inputs` 跑一次前向，读取初始缓存的代码已改为 **`past_key_values = first_outputs.cache`**（新属性名），但变量名仍叫 `past_key_values`；打印 `get_seq_length()` 得到 `21`。
2. 构造下一个输入 token：

   ```python
   next_token = torch.tensor(
       [[tokenizer.encode("你好", add_special_tokens=False)[0]]],
       device=device
   )
   ```

   形状为 `[1, 1]`。注意两个细节：
   - 这里取的是 `"你好"` 编码后的**第 1 个 token**（`[0]`），不一定代表完整的“你好”两个字；
   - 它是**手动指定塞进模型的下一个输入 token**，不是从模型 logits 采样/argmax 出来的预测结果。这里目的是单纯测试缓存机制，所以手动喂一个 token 也完全成立。
3. 拼接 `attention_mask`：把原来的 `[1, 21]` 掩码与全 1 的 `[1, 1]` 掩码在 `dim=1` 拼接，得到 **`[1, 22]`**。
   - `attention_mask` 的长度必须覆盖**历史缓存长度 + 本次输入长度**（$21+1=22$），而不是只传当前新 token 的 `[1, 1]`；
   - 模型据此知道位置 21（从 0 计数）这个有效新位置放在哪里，自动推导正确的 position ids 和 RoPE 位置。
4. 第二次前向只传 `input_ids=next_token`（1 个 token）、`attention_mask`（22 长度）和缓存，设置 `use_cache=True`。缓存传参和读取也已改用新接口：**`cache=past_key_values`** 传缓存、**`next_outputs.cache`** 取回更新后的缓存（局部变量名 `past_key_values` 只是沿用了旧叫法，改不改都不影响行为）。因此这一步的源码和参数已完全符合 Transformers 5.27.1 的推荐写法，保存的输出里自然也没有 `FutureWarning`。

实际输出：

```text
Initial cache length: 21
Cache length after adding token: 22
```

结论：第二次前向没有重算前 21 个 token 的 K、V，而是只为这 1 个新 token 在各层计算 K、V 并追加到缓存末尾，所以缓存序列长度从 21 变成 22。`attention_mask` 的总长度必须与缓存加新 token 的总长度一致，若只传 `[1, 1]` 的掩码，就会导致注意力掩码或位置对齐错误。


### 5.4 Cell 3：对比 `use_cache=True` 和 `False` 的生成耗时与输出一致性

测试函数 `benchmark_generation(use_cache, repeats=3)` 的设计：
- **预热（Warm-up）**：先用同一个 `use_cache` 值跑一遍 `max_new_tokens=20` 的生成，不计时，避免首次运行的初始化、算子编译/加载开销污染结果；
- **正式计时**：跑 3 次 `max_new_tokens=80, do_sample=False`（贪心解码，输出确定），取平均秒数；
- **同步计时**：`synchronize()` 在 CUDA 下调用 `torch.cuda.synchronize()`，保证 GPU 真正执行完才停止计时（避免只测到 kernel 异步下发的时间）；CPU 下是空操作，因为 CPU 计算本身同步；
- **新增 `output_ids`**：返回字典里多了 `"output_ids": output[0].detach().cpu().tolist()`，保存**完整输出序列**（prompt 21 + 新生成 80 = 101 个 token id），最后逐元素比较两组列表是否相等。转换列表在计时循环之外只执行一次，不影响计时结果。

实际输出（`output_ids` 列表较长，下面用 `[...]` 省略，两组完整列表见 notebook）：

```text
With KV Cache: {'use_cache': True, 'average_seconds': 4.072332466642062, 'generated_tokens': 80, 'output_ids': [...]}
Without KV Cache: {'use_cache': False, 'average_seconds': 4.185640666711454, 'generated_tokens': 80, 'output_ids': [...]}
Outputs identical: True
```

`output_ids` 对应完整序列的前 21 个是 prompt，后面 80 个新生成 token 解码出来是（两组完全相同）：

```text
在Spring Boot中，如何使用 @EnableAutoConfiguration 注解来启用所有自动配置？
在Spring Boot中，如何使用 @ConditionalOnMissingBean 注解来指定一个bean在特定条件下需要被创建？

Java Spring Boot的自动配置机制：

1. 在Spring Boot项目中，所有的依赖项（如数据库连接、服务类等）都会被扫描到，并且会自动
```

内容停在第 80 个 token 的“会自动”，是因为达到了 `max_new_tokens=80` 上限，并未遇到 EOS 自然结束。模型面对这段没有套 chat template 的裸 prompt，先续写了两句技术问题再开始解释，更像在模仿常见问答/文档语料的格式。

如何解读这个实验结果：
1. **输出一致性得到直接验证**：两组不仅都生成了 80 个新 token（输出总长 $21+80=101$），而且 101 个 token id 逐一相等（`Outputs identical: True`）。这说明在这个负载下，KV Cache 只改变了计算方式、没有改变贪心解码结果；同时也排除了“某组因输出更短所以更快”的可能。
2. **加速幅度依然很小**：有缓存平均 **4.072 s**，无缓存 **4.186 s**，相差约 **0.113 s**（无缓存时间减少约 **2.7%**，加速比约 **1.028x**），远没有理论分析那么夸张。
3. **为什么 GPU fp16 下差距也这么小**：由 Cell 4 的 `element_size()` 结果可确认本次是在 CUDA `float16` 分支下跑的，因此差距小并不是因为退回 CPU：
   - 模型只有 0.5B，batch=1，prompt 只有 21 token，解码过程中序列长度最多约 101 token，**矩阵规模和序列长度都很小**；
   - 每步前向要串行跑 24 层、下发大量小算子，Python 调度与 CUDA kernel launch 等固定开销占总耗时的比例很高。无缓存虽然多算了很多历史位置的投影和 FFN，但这些小矩阵并行度很高，增加的纯计算时间只占总耗时的很小一部分；
   - 样本只有 3 次，两组又是先后串行测的（先测完 True 再测 False），没有交替测量，也没有打印每次耗时，因此这约 0.11 s 的差距还可能受机器负载波动影响，不宜过度解读小数点。
4. 如果想更清楚地看到 KV Cache 的收益，可以把 `max_new_tokens` 拉大（如 256/512）、加长 prompt，并增加 `repeats`、组间交替测量、打印每次耗时和标准差。上下文越长、生成步数越多，无缓存每步 $O(L^2)$ 注意力重算与 $O(L \cdot d^2)$ 重复前向的劣势才会明显放大。

### 5.5 Cell 4：用公式估算 KV Cache 内存成本

自定义函数 `estimate_kv_cache_memory` 按第 3 节的公式计算纯 KV 张量大小，返回 `total_bytes / (1024 ** 2)`。这次修正把原先写死的 `bytes_per_element=2` 改成了从真实缓存张量读取：

```python
bytes_per_element = cache.layers[0].keys.element_size()
```

这里的 `cache` 来自 Cell 1 的 prefill 输出。`tensor.element_size()` 返回该张量单个元素占用的字节数（PyTorch 原生接口，不依赖模型特定 API），好处是估算精度跟随模型实际加载精度自动变化：
- 在 CUDA `float16` 下返回 `2`，估算结果为 48.00；
- 如果在 CPU `float32` 下重跑，它会自动变成 `4`，同样参数估算结果就是 96.00（MiB），不会再出现精度变了但公式还按 2 字节硬算的问题。

其余传入参数仍取自真实 `model.config` 或指定常量：
- `num_layers = config.num_hidden_layers = 24`
- `batch_size = 1`
- `num_kv_heads = config.num_key_value_heads = 2`
- `seq_len = 4096`
- `head_dim = config.hidden_size // config.num_attention_heads = 896 // 14 = 64`

本次实测输出为 `Estimated KV Cache: 48.00 MB`，说明 `bytes_per_element` 实际取到 `2`，反推出 Cell 1 的缓存张量确实是 `float16`（本次运行走了 CUDA 分支）。代入公式：

$$
\frac{2 \times 24 \times 1 \times 2 \times 4096 \times 64 \times 2}{1024^2}
= \frac{50{,}331{,}648}{1{,}048{,}576}
= 48
$$

两点说明：
- 代码除以的是 `1024 ** 2`，所以打印出来的 `48.00 MB` 严格说是 **48 MiB**（二进制兆字节），十进制 MB 约为 50.33 MB。
- 这 **48 MiB 只是 KV Cache 张量本身的净容量**，不包含约 0.5B 参数的模型权重（fp16 约 1 GB 量级）、前向激活值、logits、CUDA context、显存分配器碎片等开销。真实推理显存占用要在这些基础上再叠加。
