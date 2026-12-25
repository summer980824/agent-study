# D68 — Context Window（上下文窗口）

实验 notebook：`notebooks/day68_context_window.ipynb`。相关笔记：`day65_qwen_local_inference.md`、`day66_generation_sampling.md`、`day67_chat_template.md`、`../pytorch/day61_autoregressive_generation.md`。

实验环境：
- 模型与 Tokenizer：`Qwen/Qwen2.5-0.5B-Instruct`（24 层，`num_attention_heads=14`，`num_key_value_heads=2`，`head_dim=64`，KV 投影维度 128）。
- 设备与精度：`cuda` 上 `float16`，`model.eval()`。
- 版本说明：Transformers `5.27.1`。该版本 `tokenizer(...)` 的 `truncation` 参数默认值为 `None`，下文涉及的参数组合行为均在本环境实测验证过。

## 1. 上下文窗口变大，为什么不等于模型拥有无限记忆？

"上下文窗口"指的是**单次前向计算时，模型能够直接注意到的 token 序列长度上限**。窗口变大只是扩大了"工作台面"的面积，离"无限记忆"还差好几层：

### (1) 窗口本身有硬上限，且输入和输出共享预算
- **位置编码与训练长度限制**：模型通过 RoPE 等位置编码感知 token 之间的相对位置。`model.config.max_position_embeddings` 标定了模型的位置容量（本模型为 `32768`）。超出训练时的长度范围直接外推，位置区分能力和注意力分布都会退化，表现为长文后段遗忘、复读或指令遵循变差。
- **总预算 = 输入 token + 生成 token**：上下文窗口装的是 prompt 和模型已经生成出来的所有 token。例如窗口上限 32768，输入占了 32000，剩下能生成的空间就不到 768。即使 `generate` 设了 `max_new_tokens=1000`，也不能突破总上下文上限。
- **算力与显存开销**：标准全注意力（full attention）在 prefill 阶段的计算量随序列长度平方级增长（$O(n^2)$）；自回归解码每生成一个 token，都要读取过去所有 token 的 KV Cache，KV Cache 显存随长度线性增长。以本实验模型为例，每个 token 的 KV Cache 约为 $2 \times 24 \times 128 \times 2\text{ bytes} = 12\text{ KiB}$：32768 token 光 KV Cache 就约 384 MiB，扩到 131072 则约 1.5 GiB（这还没算激活值和模型权重）。窗口开大意味着推理更慢、显存更贵。

### (2) 上下文是"工作记忆"，不是持久记忆
- 推理时模型权重是冻结的，**输入上下文里的信息不会写回模型参数**。它只存在于当前这次请求的激活值 / KV Cache 里；会话结束、服务重启或 KV Cache 被清空，这些内容就消失了，模型不会因此"学会"或"记住"你昨天告诉它的事。
- 多轮对话之所以能"记住"前面的内容，是因为应用层把历史消息**重新拼进 prompt** 再发给模型（见 `day67_chat_template.md`）。一旦历史超出窗口被截断、裁剪或丢弃，模型对这部分内容就彻底看不到了。

### (3) 名义窗口大小 ≠ 有效利用能力
- **Lost in the Middle（中间遗忘）与位置偏好**：大量长上下文评测（如大海捞针 Needle-in-a-Haystack、多针检索）表明，模型对放在开头和结尾的信息往往更敏感，对埋在长文中段的关键事实检索准确率会下降。
- **注意力稀释与干扰项**：塞入的内容越多，无关文本、重复段落和噪声就越容易稀释关键信息的注意力权重，甚至误导模型把上下文里的干扰说法当成事实。
- **位置编码外推退化**：即使架构上允许通过 YaRN 等方式扩展窗口，超出预训练长度的部分注意力质量通常也会下降，需要专门的长上下文微调与位置插值/缩放配合。

因此工程上即使面对 32K、128K 甚至更大的窗口，依然需要 **RAG（检索增强生成）精选片段、定期摘要历史、按轮次裁剪对话、结构化记忆存储**，而不是把所有原始历史无脑塞进 prompt。本实验中 `use_sliding_window=false`、`sliding_window=null`，各层都是 `full_attention`（配置里的 `max_window_layers=21` 当前未生效），所以每个 token 都能直接注意窗口内任意位置，但依然受上面四点约束。

## 2. `max_length`、`truncation` 与截断策略的具体行为

### 2.1 三个参数分别管什么

- **`truncation`**：是否截断、采用哪种截断策略。取值可以是布尔值 `True` / `False`，或字符串 `"longest_first"`、`"only_first"`、`"only_second"`、`"do_not_truncate"`。默认值为 `None`。
- **`max_length`**：截断（以及 `padding='max_length'` 补齐）的目标长度上限，单位是 **token 数，不是字符数或词数**。它限制的是最终编码序列长度（若 tokenizer 自动补 BOS/EOS 等特殊 token，这些特殊 token 也占额度）。
- **`truncation_side`**：截断方向，是 **tokenizer 实例的属性**（默认 `"right"`），不是 `tokenizer(...)` 调用时的有效关键字参数（详见 2.3 节）。

### 2.2 组合行为（Transformers 5.27.1 实测与源码核对）

| 调用方式 | 实际行为 | 实测结果（长文本原始 10001 token） |
|---|---|---|
| `tokenizer(s, truncation=True, max_length=128)` | 截断到最多 128 个 token | 128 |
| `tokenizer(s, max_length=128)`（`truncation` 默认 `None`） | **会触发截断**！框架为兼容旧行为：只要传了 `max_length` 且 `truncation is None` 且 `padding=False`，就自动把 `truncation` 设为 `"longest_first"` | 128 |
| `tokenizer(s, truncation=False, max_length=128)` | 显式关闭截断后 `max_length` **被忽略**（原样返回全部 token，仅当你显式传了 `truncation=False`） | 全量保留 |
| `tokenizer(s, truncation=True)`（不传 `max_length`） | 用 `tokenizer.model_max_length` 作为上限；若该值小于 `LARGE_INTEGER` 才生效，若是无穷大占位值则自动关闭截断。Qwen 此处 `model_max_length=131072` | 不足 131072 时不截断（如 10001 全保留） |
| 不传 `truncation` 也不传 `max_length` | 完全不截断，文本多长编码就多长 | 全量保留 |

注意：**`max_length` 默认不会帮你对齐模型真实的上下文窗口**（Qwen 这里 `tokenizer.model_max_length=131072` 大于 `config.max_position_embeddings=32768`，见 2.4 节）。也不建议依赖"`max_length` 单独传会自动截断"的隐式规则，代码里显式同时写 `truncation=True, max_length=...` 最清晰。

### 2.3 截断策略与截断方向

**截断策略（`truncation`）**：
- `True` 或 `"longest_first"`：默认策略。单条输入直接截这条；成对输入 `(text, text_pair)` 时，每一轮比较两边长度，优先截较长的那一侧，直到总长度（含特殊 token）不超过 `max_length`。
- `"only_first"`：只截第一段 `text`，第二段 `text_pair` 原样保留。若第二段本身加上特殊 token 已超过 `max_length`，后端直接抛异常（本环境实测报 `Exception: Truncation error: Sequence to truncate too short to respect the provided max_length`）。
- `"only_second"`：只截第二段 `text_pair`，第一段 `text` 原样保留；同样存在第一段过长导致无法腾出空间而报错的情况。
- `False` 或 `"do_not_truncate"`：不截断。

**截断方向（`truncation_side`）——本实验踩过的坑**：
- `"right"`（默认）：从右侧截断，**保留开头（前缀），丢掉结尾**。
- `"left"`：从左侧截断，**保留结尾（后缀），丢掉开头**。

关键注意点：**把 `truncation_side="left"` 直接写进 `tokenizer(..., truncation_side="left")` 不会生效**。`__call__` 签名里没有这个形参，它会落进 `**kwargs` 被静默忽略，方向仍然是实例属性 `tokenizer.truncation_side` 的值。必须修改属性本身，用完最好恢复原值：

```python
old_side = tokenizer.truncation_side
tokenizer.truncation_side = "left"
last_encoding = tokenizer(
    long_text, max_length=256, truncation=True, return_tensors="pt"
)
tokenizer.truncation_side = old_side
```

底层 fast tokenizer 在每次调用时会读取 `self.truncation_side` 写入 backend 的 `direction`，所以修改属性后立即生效。

另外区分 `padding_side` 与 `truncation_side`：前者决定补齐 token 加在左边还是右边（影响带注意力掩码的批推理位置对齐），后者决定超长时砍哪一端。本实验中两者默认都是 `"right"`。

**长文本不想丢内容时的替代手段**：截断本质上是"直接丢弃"，被丢掉的内容模型完全看不到。如果要处理超长文档，可以：
- 用 `return_overflowing_tokens=True` 配合 `stride` 把长文切成有重叠的多个 chunk 分别编码/处理（注意每个 chunk 自己仍受窗口上限约束）；
- 用 RAG 检索相关片段、或先分段摘要再汇总（map-reduce / refine）；
- 对话场景按完整的 `(user, assistant)` 轮次成对裁剪（避免 `day67` 中提到的角色交替和指代丢失问题）。

### 2.4 Tokenizer 上限、模型上下文上限和生成上限的关系

本模型实测出现两个不同的"上限"数字：

| 指标 | 数值 | 含义与可靠性 |
|---|---|---|
| `model.config.max_position_embeddings` | `32768` | **模型位置编码的原生上下文容量**，判断模型能处理多长输入时以它为准 |
| `tokenizer.model_max_length` | `131072` | Tokenizer 配置文件里填的最大长度（通常用于默认截断和超长警告），**不代表模型真能在这个长度上正常工作** |

两者不一致时，不能以 tokenizer 的 `131072` 为准往模型里塞 10 万 token——那已经远超模型原生位置编码范围（除非额外开启并正确配置 RoPE 缩放/YaRN 等扩展方案）。估算真实预算时始终按 `len(input_ids) + max_new_tokens <= max_position_embeddings` 来留余量。

## 3. `day68_context_window.ipynb` 实验记录

notebook 共 7 个代码 cell（`execution_count` 依次为 1、2、3、4、5、9、11，中间序号跳变是因为 Cell 5 修改后重跑过，当前保存的输出均与最新源码对应）。

### 3.1 Cell 0–1：加载模型并检查上下文相关配置

- 加载 `Qwen/Qwen2.5-0.5B-Instruct`，`eval()` 模式。模型配置里 `eos_token_id=151645`，`pad_token_id=null`，`bos_token_id=151643`。
- `padding_side="right"`，`max_position_embeddings=32768`，`tokenizer.model_max_length=131072`。
- 因为 `pad_token_id` 为 `null`，后续调用 `model.generate` 时显式传 `pad_token_id=tokenizer.eos_token_id`（第 3.5 节）避免生成警告或报错。

### 3.2 Cell 2–3：构造长文本并统计 token 数

定义重复段落 `base_text`（三行关于 Transformer、下一个 token 预测和上下文窗口的中文说明）和 `build_long_text(repeat)`。直接调用 `tokenizer(text, return_tensors="pt")` 统计 `input_ids.shape[1]`：

| Repeat | Token 数 | 备注 |
|---:|---:|---|
| 1 | 38 | 字符数远多于 38，中文、英文单词和标点按 BPE 规则切成 token |
| 10 | 371 | 约 $37.1$/次，相邻重复段边界处偶有 token 合并 |
| 50 | 1851 | 近似线性增长 |
| 100 | 3701 | 后续截断实验的基础长度 |
| 200 | 7401 | 仍在 32768 以内 |
| 500 | 18501 | 超过 32K 的一半，但仍小于 tokenizer 的 131072 |

观察：token 增长与重复次数基本呈线性（约每次重复 37 token），但**字符长度和 token 长度不成正比**；限制上下文必须数 token，不能数字符。

### 3.3 Cell 4：`max_length` + `truncation=True` 的长度截断

取 `long_text = build_long_text(100)`，原始编码长度 `3701` token。分别设置 `limits = [128, 256, 512, 1024]`，显式传 `truncation=True`：

```text
Original length: 3701
Limit=128, Actual=128
Limit=256, Actual=256
Limit=512, Actual=512
Limit=1024, Actual=1024
```

结论：只要原文长度超过 `max_length` 且开启截断，编码结果就被精确限制到 `max_length` 个 token（这里不是只给到"不超过"的近似值，而是刚好截到指定长度）。

### 3.4 Cell 5：保留开头（实验 A）vs 保留结尾（实验 B）

构造带角色和任务指令的长 prompt：

```python
long_text = (
    "System: You are a helpful assistant.\n\nUser: "
    + build_long_text(100)
    + "\n\nPlease summarize the above text in a concise manner."
)
```

未截断时总长 **3722** token。两组都设 `max_length=256, truncation=True`（各丢弃 3466 个 token）：

- **实验 A（`truncation_side="right"`，默认）**：保留前 256 个 token。
  - 开头保留 `System: You are a helpful assistant.\n\nUser:` 和前约 7 段正文；
  - 结尾停在正文中间：`……模型根据上下文中的 Token 预测下一个`（句子未说完被硬切）；
  - **完全丢掉了末尾的总结指令** `Please summarize the above text in a concise manner.`。
- **实验 B（临时设 `tokenizer.truncation_side = "left"`，用完恢复 `"right"`）**：保留后 256 个 token。
  - **开头丢掉了 `System` 前缀和正文开头**，直接从正文中间的一句残片 `上下文中的 Token 预测下一个 Token。` 开始；
  - 完整保留了末尾的 `Please summarize the above text in a concise manner.` 指令。

| 组别 | `truncation_side` | 保留位置 | System 角色提示 | 末尾总结指令 | 断句位置 |
|---|---|---|---|---|---|
| A | `right`（默认） | 开头 256 token | 保留 | 丢失 | 末尾停在 `预测下一个` |
| B | `left` | 结尾 256 token | 丢失 | 保留 | 开头从半句正文切入 |

实验结论与踩坑修正：
1. 最初 notebook 把 `truncation_side` 作为关键字参数传给 `tokenizer(...)`，结果 A、B 输出一模一样（都从 `System` 开始、都在 `预测下一个` 截断），原因就是该参数被 `__call__` 忽略（见 2.3 节）。改成设置 `tokenizer.truncation_side` 属性后，两组行为立即符合预期。
2. 对生成式 LLM 来说，**默认的右侧截断（保头去尾）很容易把用户最新指令、chat template 末尾的生成提示砍掉**，导致模型失去任务目标。因此对话场景不能盲目用朴素右截断，通常要专门保护 system 消息和最新一轮用户输入，必要时对中间历史做左截断或摘要。

### 3.5 Cell 6：截断后的输入送给模型真实生成

代码与参数：
- `test_text = build_long_text(30)`：未截断编码长度为 **1111** token。
- 编码时 `max_length=1024, truncation=True`：实际输入 **1024** token（右截断，砍掉末尾 **87** token）。
- 调用 `model.generate(**inputs, max_new_tokens=100, do_sample=False, pad_token_id=tokenizer.eos_token_id)`，贪心解码，总序列长度最多 $1024 + 100 = 1124$ token，远在 32768 窗口以内。
- 只取 `outputs[0][inputs["input_ids"].shape[1]:]` 解码新生成部分。

实际输出：
- `Input tokens: 1024`，`Output tokens: 100`（生成满 100 token 上限，文本末尾停在 `模型`，未遇到 EOS 自然收束）。
- 输入被右截断后，prompt 末尾恰好停在 `……模型根据上下文中的 Token 预测下一个 Token`（后面的 `。` 和第三行"上下文窗口限制了……"被截掉了）。
- 模型生成的开头正是补上这个句号并顺着原文往下接：

```text
。
上下文窗口限制了模型一次能够处理的信息范围。

大型语言模型通过 Transformer 架构处理输入序列。
模型根据上下文中的 Token 预测下一个 Token。
……（继续循环重复 base_text，直到 100 token 耗尽）……
大型语言模型通过 Transformer 架构处理输入序列。
模型
```

观察与总结：
1. **模型对"被截掉的部分"毫无感知**：它只看到自己实际收到的 1024 个 token。因为输入末尾恰好缺了句号和下一行，它就顺着高频重复模式把句号和下一行补了出来。
2. **截断后模型做的是续写而非理解全局任务**：这段输入没有套 chat template，也没有指令文本，面对高度重复的语料，贪心解码自然陷入循环复读。这也呼应了 Cell 5 的结论——如果真实任务指令（如末尾的 summarize 要求）在截断时丢了，模型就不会知道该做摘要，只会把看到的文本当普通语料继续往下写。
