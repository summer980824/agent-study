# D66 — Generation Sampling（生成采样）

实验 notebook：`notebooks/day66_generation_sampling.ipynb`。相关笔记：`day65_qwen_local_inference.md`、`../pytorch/day61_autoregressive_generation.md`。

目标：
1. 在 Qwen2.5-0.5B-Instruct 上用 `model.generate(..., do_sample=True)` 分别观察 Temperature、Top-k、Top-p 对生成结果的影响。
2. 不依赖 Transformers 内置采样器，手写 Temperature、Top-k、Top-p 过滤与最终的多项式采样（Multinomial Sampling），并用真实模型做端到端生成验证。

## 1. 实验设置

- 模型：`Qwen/Qwen2.5-0.5B-Instruct`（本地缓存加载，GPU 上 `float16`）
- Prompt：`请写一个关于人工智能的短故事，要求有创意。`
- 注意：notebook 里直接对裸 prompt 编码后调用 `model.generate(**inputs, ...)`，**没有套 chat template**，因此模型行为更接近“故事续写”而不是对话回答。
- 每组实验都调用 `set_seed(42)` 固定随机种子；`max_new_tokens=100`，`do_sample=True`，`pad_token_id=tokenizer.eos_token_id`。
- 生成结果只解码 `output[0][inputs["input_ids"].shape[1]:]`（去掉 prompt 部分），并跳过特殊 token。

## 2. `model.generate` 参数扫描实验

### 2.1 Temperature（固定其他参数默认，`temperature ∈ {0.3, 0.7, 1.0, 1.5}`）

| Temperature | 生成开头摘录 | 观察 |
|---|---|---|
| 0.3 | “在未来的世界里，人类发明了一种名为‘智能机器人’的设备……这个机器人被命名为‘阿尔法’……” | 措辞平稳、套路化，最接近高概率模板化故事。 |
| 0.7 | “《AI的智慧》 在不远的未来，人类社会已经发展到了一个新的高度……智能机器人‘智觉’……” | 结构完整，有一定的题目与设定变化。 |
| 1.0 | “一段AI和人类进行交流的故事。 在一个遥远的未来，地球被人工智能技术所征服……” | 开头形式更跳脱，从直接讲故事变成先写一句话题简介。 |
| 1.5 | “狗和机器人 故事发生在一个未来的城市里……小狗米奇……‘它能做什么？可以做饭吗？’ ‘不行啊。’……” | 题材和角色明显发散，句子更口语化，但逻辑连贯性下降。 |

结论：温度只缩放 logits，不改变排序；温度越低概率质量越集中在少数高概率 token 上，输出稳定保守；温度越高分布越平坦，低概率 token 也更容易被抽中，多样性和跑偏风险同时上升。

### 2.2 Top-k（固定 `temperature=1.0, top_p=1.0`，`k ∈ {1, 5, 20, 50}`）

| Top-k | 生成开头摘录 | 观察 |
|---|---|---|
| 1 | “在未来的世界里，人类发明了一种名为‘智能机器人’的设备……被命名为‘艾瑞克’……” | 每步只剩 1 个候选，等价于贪心解码（greedy / argmax），结果完全确定。 |
| 5 | “《AI的智慧》 在不远的地方，有一个小镇上有一所古老的图书馆……” | 候选少，开头四平八稳，但和 k=1 走出了不同方向（第 5 名之后被截断改变了采样池）。 |
| 20 | “在AI领域中，有一个名为‘晨曦’的程序……‘他只能提供基本的问候语和简单的对话功能’……” | 在“20 个候选”的约束内变化增多。 |
| 50 | “在AI领域中，有一个机器人的游戏是‘心灵捕手’……有一匹名叫Eva的小型兽性机……” | 候选池变大，出现了“小型兽性机”这类生硬搭配和轻微语病。 |

注意：Top-k 是**固定候选个数**。当模型对下一步很有把握（头名概率 0.99）时，`k=50` 依然保留 49 个低概率陪跑 token（除非同时配合 Top-p 截断）；反过来分布很平坦时，`k=5` 又会硬砍掉后面其实质量不错的候选。

### 2.3 Top-p（固定 `temperature=1.0, top_k=0`，`p ∈ {0.5, 0.8, 0.9, 0.95}`）

HF 的 `generate` 中 `top_k=0` 表示关闭 Top-k。本组实验里 Top-p 是唯一的截断器。

| Top-p | 生成开头摘录 | 观察 |
|---|---|---|
| 0.5 | “一段AI成为人类最好的朋友的故事。……名为‘AI100’……” | 只保留累计概率前 50% 的核心候选，候选池最小，最收敛。 |
| 0.8 | “真心希望这个故事能启迪人们对科技和未来的一种思考。【故事标题】：《AI之光》……” | 候选池适中。 |
| 0.9 | “在天际尽头的一片荒野上，有一个被遗忘的图书馆。这个图书馆中藏着无数的古籍和神秘的知识……” | 开头与 p=0.95 完全一样。 |
| 0.95 | “在天际尽头的一片荒野上，有一个被遗忘的图书馆……（后文转为‘一群充满好奇心的年轻人’）” | 候选池略放宽，分歧点出现在共同前缀之后。 |

观察：p=0.9 与 p=0.95 开头几句相同，是因为相同随机种子下前面若干步的头部 token 高概率相同、都落在两个阈值之内，直到某一步的低概率候选进入 0.95 的核（nucleus）才被采样分叉。Top-p 的候选个数是**动态**的：模型越确定，保留的 token 越少（甚至只有 1 个）；模型越犹豫，保留的 token 越多。

## 3. 手写 Sampling 实现（任务 A–D）

整体过滤顺序与 Hugging Face 采样器一致：**Temperature → Top-k → Top-p → Softmax → Multinomial**。

```python
def apply_temperature(logits, temperature):
    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    return logits / temperature


def apply_top_k(logits, k):
    top_k_values, top_k_indices = torch.topk(logits, k, dim=-1)

    filtered_logits = torch.full_like(logits, float("-inf"))
    filtered_logits.scatter_(-1, top_k_indices, top_k_values)
    return filtered_logits


def apply_top_p(logits, p):
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    sorted_remove_mask = cumulative_probs > p
    sorted_remove_mask[..., 1:] = sorted_remove_mask[..., :-1].clone()
    sorted_remove_mask[..., 0] = False

    filtered_sorted_logits = sorted_logits.masked_fill(sorted_remove_mask, float("-inf"))

    filtered_logits = torch.empty_like(logits)
    filtered_logits.scatter_(-1, sorted_indices, filtered_sorted_logits)
    return filtered_logits


def sample_next_token(
    logits,
    temperature=1.0,
    top_k=None,
    top_p=None,
):
    logits = apply_temperature(logits, temperature)

    if top_k is not None and top_k > 0:
        logits = apply_top_k(logits, top_k)

    if top_p is not None and top_p < 1.0:
        logits = apply_top_p(logits, top_p)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
```

实现要点：

- **为什么设为 `-inf` 而不是 `0`**：Softmax 是 `exp(z_i) / Σ exp(z_j)`，被过滤位置的 logits 设为 `-inf` 后 `exp(-inf)=0`，这些位置的概率严格为 0，不参与分母归一化（等价于在剩余候选上重新归一化），`torch.multinomial` 就永远不会采到它们。设为 `0` 反而会保留非零概率。
- **Top-k 用 `topk` + `scatter_` 而不是 `logits < 阈值`**：`torch.topk` 的索引写回能精确保证**恰好保留 k 个**位置；若改用“小于第 k 大值就置 -inf”，遇到并列值时保留个数可能多于 k。
- **Top-p 为什么掩码要右移一位**：`cumulative_probs > p` 会把“第一个使累计概率超过 p 的 token”本身也标成 True。右移一位（`mask[..., 1:] = mask[..., :-1].clone()`）后，这个边界 token 的标记被前一个位置（False）覆盖，因此边界 token 被保留。同时 `mask[..., 0] = False` 保证即使 `p` 极小或为 0 也至少保留概率最高的 1 个 token，不会出现全部 `-inf` 导致 Softmax 产生 `NaN`。
- **映射回原词表顺序**：Top-p 在降序序列上做过滤，最后通过 `filtered_logits.scatter_(-1, sorted_indices, filtered_sorted_logits)` 把值按原索引放回，保证返回张量的第 `i` 个位置仍然对应词表中的第 `i` 个 token。
- **参数开关**：`sample_next_token` 默认 `top_k=None, top_p=None` 关闭过滤；同时兼容 HF 习惯，`top_k=0` 视为不启用 Top-k，`top_p=1.0` 视为不启用 Top-p。

## 4. 手写算法验证结果

### 4.1 小规模自测（断言全部通过）

测试 logits：`[1.0, 3.0, 2.0, 0.5, 2.5, 0.1]`（共 6 个位置，索引 0–5）。

- **Temperature=0.5**：输出 `[2.0, 6.0, 4.0, 1.0, 5.0, 0.2]`，正好是原 logits × 2。
- **Top-k=3**：最大的是索引 1（3.0）、索引 4（2.5）、索引 2（2.0），输出中有限值位置恰为 `[1, 2, 4]`，其余为 `-inf`。
- **Top-p=0.7**：降序为 `3.0, 2.5, 2.0, ...`，对应 Softmax 概率为 `0.4451, 0.2699, 0.1637, ...`，累计概率为：

  ```text
  0.4451 → 0.7150 → 0.8787 → 0.9390 → 0.9755 → 1.0000
  ```

  第 2 个 token（原索引 4）使累计概率达到 `0.7150 > 0.7`，因为保留边界 token，它自己也被保留。最终有限值位置为 **`[1, 4]`**，而不是 `[1]`，验证了“右移一位”逻辑正确。
- **极小阈值兜底**：`apply_top_p(logits, p=0.01)` 只保留概率最高的 1 个 token（有限值个数为 1）。
- **组合采样不越界**：组合 `temperature=0.8, top_k=4, top_p=0.85` 后允许保留的原索引为 `[1, 2, 4]`；固定 `torch.manual_seed(42)` 连续调用 `sample_next_token` 采样 100 次，出现过的索引集合恰好为 `{1, 2, 4}`，没有任何被过滤的 token 被采出。

### 4.2 用自定义采样器驱动 Qwen 真实生成

循环逻辑：`outputs.logits[0, -1, :].float()` → `sample_next_token(temperature=0.8, top_k=50, top_p=0.9)` → `torch.cat` 拼回 `generated_ids`（遇到 EOS 提前停止，最多 80 个 token）。

`torch.manual_seed(42)` 下生成结果：

> 人工智能AI，它是人类智慧的延伸，是人类智慧的一种形式，它在人工智能中，它代表着人类智慧的一种表达，它能够处理和理解大量的数据，能够自主学习，自主改进，它让我们的生活变得更加便捷，更加智能。故事的主人公是一位程序员，他正在开发一款人工智能软件，这个软件可以帮助他更好地完成工作，提高工作效率，同时也能更好的

观察：手写采样器能正常驱动模型完成连续自回归生成，句子通顺；同时也暴露了 0.5B 小模型自身的短板（开头同义反复较多），这是模型能力问题而非采样实现问题——采样只负责按给定分布挑 token。

## 5. Temperature、Top-p、Top-k 有什么区别？

一句话概括：**Temperature 改变概率分布的“形状”（陡峭还是平坦），Top-k 按“固定个数”砍候选，Top-p 按“累计概率质量”砍候选。**

| 维度 | Temperature（温度） | Top-k | Top-p（Nucleus / 核采样） |
|---|---|---|---|
| 作用对象 | 所有 logits 的数值大小 | 候选 token 的**个数** | 候选 token 的**累计概率** |
| 核心操作 | `logits / T` | 只留最大的 k 个，其余置 `-inf` | 排序后累计概率超过 p 的部分剔除（保留边界 token） |
| 保留候选数 | 永远是全部 V 个（没有概率严格为 0 的位置） | 固定为 k 个（词表不足 k 时除外） | 动态变化：可能只有 1 个，也可能成千上万个 |
| 是否改变候选间的相对概率比例 | 改变（高温拉平差距，低温拉大差距） | 保留的候选之间比例不变，只重新归一化 | 保留的候选之间比例不变，只重新归一化 |
| 能否把极端高概率 token 的份额“摊平” | 能（T 越大，第一名优势越小） | 不能（只要第一名在 k 内，它的相对优势原样保留） | 不能（除非第一名本身概率已超过 p，否则头部相对比例不变） |
| 极端参数表现 | `T → 0` 趋近 argmax；`T` 很大趋近均匀随机 | `k = 1` 等价贪心解码；`k ≥ V` 不截断 | `p` 很小趋近只保留 top-1；`p = 1` 不截断 |
| 主要短板 | 单独用高温时，极低质量的垃圾 token 仍有非零概率被抽到 | 一刀切固定个数：分布尖锐时放进低概率“陪跑”，分布平坦时误伤好候选 | `p` 很小时候选池可能过窄（多样性下降），`p` 接近 1 时尾部低质 token 照样进池 |

它们不互斥，实践中经常**组合使用**，而且作用顺序重要（本实验统一采用 HF 的顺序）：

1. **先 Temperature**：调整整体分布的软硬程度；
2. **再 Top-k / Top-p**：在调整后的分布上圈定一个“质量可靠”的候选池（常写 `top_k=50, top_p=0.9`），把池外尾部彻底清零；
3. **最后 Softmax + `torch.multinomial`**：只在池内按归一化概率随机抽取。

### Top-p 的准确定义

**先把候选 Token 按概率（等价于按 logits）从高到低排序，再从头开始逐个累加概率；当累计概率第一次达到或超过阈值 `p` 时停止，保留到这个位置为止的全部 Token（包含这个刚好跨过阈值的 Token），其余 Token 全部剔除（logits 设为 `-inf`）。**

用数学式子写，设排序后的概率为 $q_1 \ge q_2 \ge \dots \ge q_V$，累计概率 $S_k = \sum_{i=1}^{k} q_i$，保留的下标集合就是：

$$
\text{保留集合} = \{1, 2, \dots, k^*\}, \quad \text{其中 } k^* = \min\{k \mid S_k \ge p\}
$$

拆成代码对应的 4 步理解：

1. **降序排序**：`sorted_probs = torch.softmax(torch.sort(logits, descending=True).values, dim=-1)`，保证从高概率的开始挑。
2. **逐个累加**：`cumulative_probs = torch.cumsum(sorted_probs, dim=-1)`，第 `k` 项表示“前 `k` 名加在一起的概率总和”。
3. **找停止位置**：标记 `sorted_remove_mask = cumulative_probs > p`（注意 `True` 表示**要删掉**，不是保留）。还没累加到 `p` 的前缀位置都是 `False`，表示要保留。
4. **右移一位再映射回去**：把掩码右移一格（首位补 `False`），让“刚好使总和达到/超过 `p` 的第 `k*` 名”也被保留，只删它后面的 token；最后 `scatter_` 按排序索引把结果放回原始词表顺序。最终保留的候选个数就是上面式子里的 `k*`（可能是 1 个，也可能是很多个）。

直观例子（假设 4 个 token 的概率为 `[0.85, 0.08, 0.05, 0.02]`）：

- Temperature=0.5：概率变得更集中，第一名份额更大，但第 2、3 名仍有概率被抽中。
- Top-k=2：候选固定为前 2 名（原概率 0.85 和 0.08），重新归一化为约 `[0.91, 0.09]`；哪怕第 3 名本来有 0.05 也不给机会。
- Top-p=0.9：累计概率 `0.85 → 0.93`，第 2 个 token 使累计概率超过 0.9，被保留；所以保留前 2 名。若第一名概率本身就是 0.95（比如概率分布为 `[0.95, 0.03, 0.01, 0.01]`），Top-p=0.9 只保留这 1 个 token，而 Top-k=2 会保留 2 个——这就是“固定个数”与“固定概率质量”最本质的差别。

  把 `[0.95, 0.03, 0.01, 0.01]` 拆开看“取几个”：
  - **只开 Top-p=0.9**：取 **1 个**。第 1 名的累计概率 `0.95 > 0.9`，第 2 名开始全部排除。
  - **只开 Top-k=2**：取 **2 个**。Top-k 完全不看概率数值，只按排名取前 2 名（0.95 和 0.03），与 0.9 无关。
  - **同时开 Top-k=2 和 Top-p=0.9**（先 Top-k 后 Top-p）：最终取 **1 个**。Top-k 先留下前 2 名，这两个候选重新归一化后的概率变为 `0.95/0.98 ≈ 0.969` 和 `0.03/0.98 ≈ 0.031`；接着 Top-p=0.9 看到第 1 个概率已是 `0.969 > 0.9`，就把第 2 个也排除了。两个过滤器是依次收窄候选池，后执行的不会把前面删掉的 token 加回来。
  - **没有任何单个 token 的概率超过 0.9 时**：照样正常截断，因为 Top-p 比的是**累计概率**而不是单个 token 的概率。例如分布为 `[0.4, 0.3, 0.25, 0.05]`，没有任何一个超过 0.9，但累计概率依次是 `0.4 → 0.7 → 0.95 → 1.0`，加到第 3 个时总和达到 `0.95 > 0.9`，因此保留前 3 个、只删最后 1 个。极端情况下哪怕要把所有 token 加起来才够 0.9，也会一直保留到最后一个；而右移掩码保证无论阈值多小，都至少留下排第 1 的那个 token。
