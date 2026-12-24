# D67 — Chat Template（对话模板）

实验 notebook：`notebooks/day67_chat_template.ipynb`。相关笔记：`day64_tokenizer_bpe.md`、`day65_qwen_local_inference.md`、`day66_generation_sampling.md`。

实验环境：
- Tokenizer：`Qwen/Qwen2.5-0.5B-Instruct`（词表 151643）与 `mistralai/Mistral-7B-Instruct-v0.3`（词表 32768），两者的 `chat_template` 均非空。
- 生成模型：`Qwen/Qwen2.5-0.5B-Instruct`（RTX 4060 Ti，`float16`），统一贪心解码（`do_sample=False`），`max_new_tokens=120`，`pad_token_id=qwen_tokenizer.eos_token_id`。结果可复现。
- 版本说明：本环境为 Transformers 5.27.1，`apply_chat_template` 默认参数为 `tokenize=True, return_dict=True, add_generation_prompt=False`。notebook 中显式写出参数以免依赖默认值；Cell 8 用 `assert` 验证了 `apply_chat_template(tokenize=True, add_generation_prompt=True)["input_ids"]` 与先 `tokenize=False` 渲染再用 `tokenizer(text, add_special_tokens=False)` 编码的 `input_ids` 完全一致。

## 1. 为什么聊天模型需要 Chat Template？

根本原因是：**无论是否经过对话微调，自回归 LLM 底层只做一件事——给定前面的 token，预测下一个 token。** 它本身不认识 Python 字典里的 `"role": "system" / "user" / "assistant"`。要让模型表现得像"助手"，必须用一套它训练时见过的文本格式告诉它：

1. **角色与边界在哪**：哪段是系统指令（system），哪段是用户提问（user），哪段是历史回答（assistant），每轮在哪里结束（如 Qwen 的 `<|im_start|>` / `<|im_end|>`）。Instruct 模型在 SFT（监督微调）阶段见到的正是这种带特殊标记的对话样本，看到对应标记才会激活"按角色说话"的行为模式。
2. **现在轮到谁说**：`add_generation_prompt=True` 在末尾补上助手的开场标记（Qwen 为 `<|im_start|>assistant\n`），模型只需从"回答的第一个 token"开始续写。如果末尾停在用户消息上，模型容易接着替用户往下说。
3. **把消息格式与代码解耦**：`messages` 只维护结构化 `role/content` 列表，具体拼成什么样交给模型自带的 Jinja 模板（`tokenizer.chat_template`）。不同模型模板规则不同，应用层不需要手写拼接字符串。

### 控制变量的实测证据（Cell 8）

为了排除"问题不同"的干扰，Cell 8 让所有组使用**一字不差的同一个自包含问题**（不含代词"它"）：

- `question = "请说明 Spring Boot 和传统 Spring Framework 的主要区别。"`
- `system_content = "你是一名资深 Java 技术专家，请使用中文回答技术问题。"`

只改变外层文本格式，在 Qwen 模型上贪心生成（结果全文见第 4.4 节）：

| 组别（同一 `question`） | 输入 token 数 | 生成表现 |
|---|---|---|
| 1. Qwen Chat Template（system + user） | 40 | 以助手口吻回答，结构清晰：先概括 Spring Boot，再列出"与传统 Spring Framework 相比"的特点（轻量级、自动配置……） |
| 2. 裸 Prompt：相同 `system_content` + 换行 + `question`（无模板标记） | 27 | 变成说明文/百科续写风格；把"开源"列为与 Spring 对比的优势（Spring Framework 本身也是开源的），论证角度偏散 |
| 3. 裸 Prompt：纯 `question` 原文（无 system、无模板标记） | 12 | 同样是百科式续写，且出现事实错误"Spring Boot……可以在任何编程语言上运行"（Spring Boot 是 JVM 生态框架） |

观察：即使 system 文本原封不动放进去（第 2 组），只因为没有 ChatML 标记告诉模型"这是 system 指令、你是 assistant"，输出就从"对话回答"退化成了"文章续写"，对比维度的严谨性和事实准确性都下降。套上 Qwen Chat Template（第 1 组）后，同样的文字内容被模型按对话角色理解，回答的组织方式明显更贴近指令要求。

## 2. 为什么不同模型不能复用同样的 Template？

因为模板由两层绑定在特定模型上：**字符串里的标记是不是它词表里的特殊 token**，以及 **Jinja 模板内部的拼接与校验规则**。两者都不通用。

### 2.1 特殊标记依赖各自词表（实验代码见 notebook Cell 5）

判断标准：用 `encode(token_str, add_special_tokens=False)` 编码（关掉编码器自动补 BOS，避免干扰），看编码结果是否**恰好是 1 个 token，且该 token 在 `added_tokens_decoder` 中 `special=True`**。

> 注意：不能用 `id in tokenizer.all_special_ids` 来判断。实测 Mistral 的 `all_special_ids` 只有 `[1, 2, 0]`（只汇总 `special_tokens_map` 注册的 bos/eos/unk 等角色），它的 `[INST]`(3)、`[/INST]`(4) 不在其中，但在 `added_tokens_decoder` 里 `special=True`，同样是真正的特殊 token。

notebook Cell 5 的实验代码：

```python
markers = ["<s>", "</s>", "[INST]", "[/INST]", "<|im_start|>", "<|im_end|>"]

def is_single_special_token(tok, token_ids):
    return (
        len(token_ids) == 1
        and token_ids[0] in tok.added_tokens_decoder
        and tok.added_tokens_decoder[token_ids[0]].special
    )

for m in markers:
    qwen_ids = qwen_tokenizer.encode(m, add_special_tokens=False)
    mistral_ids = mistral_tokenizer.encode(m, add_special_tokens=False)
    print(f"{m}")
    print(f"  Qwen:    ids={qwen_ids} tokens={qwen_tokenizer.convert_ids_to_tokens(qwen_ids)} 单个特殊token={is_single_special_token(qwen_tokenizer, qwen_ids)}")
    print(f"  Mistral: ids={mistral_ids} tokens={mistral_tokenizer.convert_ids_to_tokens(mistral_ids)} 单个特殊token={is_single_special_token(mistral_tokenizer, mistral_ids)}")
```

Cell 5 实际输出整理成表（与 notebook 输出逐项一致）：

| 字符串 | Qwen2.5 `input_ids` | Qwen2.5 切分 token | Qwen 是单个特殊 token | Mistral v0.3 `input_ids` | Mistral 切分 token | Mistral 是单个特殊 token |
|---|---|---|---|---|---|---|
| `<s>` | `[44047, 29]` | `['<s', '>']` | False | `[1]` | `['<s>']` | True |
| `</s>` | `[522, 82, 29]` | `['</', 's', '>']` | False | `[2]` | `['</s>']` | True |
| `[INST]` | `[58, 64462, 60]` | `['[', 'INST', ']']` | False | `[3]` | `['[INST]']` | True |
| `[/INST]` | `[24157, 64462, 60]` | `['[/', 'INST', ']']` | False | `[4]` | `['[/INST]']` | True |
| `<\|im_start\|>` | `[151644]` | `['<\|im_start\|>']` | True | `[1291, 29534, 1089, 29498, 3289, 29534, 29535]` | `['▁<', '\|', 'im', '_', 'start', '\|', '>']` | False |
| `<\|im_end\|>` | `[151645]` | `['<\|im_end\|>']` | True | `[1291, 29534, 1089, 29498, 1184, 29534, 29535]` | `['▁<', '\|', 'im', '_', 'end', '\|', '>']` | False |

结论：同一个标记字符串，在对方词表里**被拆成普通文本片段**，不会映射到训练时学到的那个特殊 token 嵌入向量（例如 `<|im_start|>` 在 Mistral 里甚至从 `<` 变成了带空格前缀的 `▁<`）。模型看到的只是长得像标记的普通文字，轮次边界信号就失效了。

### 2.2 Jinja 模板规则与角色处理逻辑不同

同样输入本实验的 4 条 `messages`，Cell 2 实际渲染结果：

Qwen（ChatML 格式，4 段独立消息 + 末尾生成提示）：

```text
<|im_start|>system
你是一名资深 Java 技术专家，请使用中文回答技术问题。<|im_end|>
<|im_start|>user
什么是 Spring Boot？<|im_end|>
<|im_start|>assistant
Spring Boot 是一个用于简化 Spring 应用开发的框架。<|im_end|>
<|im_start|>user
它和传统 Spring Framework 有什么区别？<|im_end|>
<|im_start|>assistant
```

Mistral：

```text
<s>[INST] 什么是 Spring Boot？[/INST] Spring Boot 是一个用于简化 Spring 应用开发的框架。</s>[INST] 你是一名资深 Java 技术专家，请使用中文回答技术问题。

它和传统 Spring Framework 有什么区别？[/INST]
```

差异点：
- **system 位置**：Qwen 把 system 放在开头独立的 `<|im_start|>system ... <|im_end|>` 段；Mistral 模板不支持独立开头的 system 段，而是把 system 文本**合并进最后一轮 user 的 `[INST] ...` 块里**（Cell 6 的两组 `[system, user]` 输入也都验证了这一点：Mistral 渲染成 `<s>[INST] {system}\n\n{user}[/INST]`）。
- **生成提示的实现**：Qwen 的 `add_generation_prompt=True` 会额外追加 `<|im_start|>assistant\n`；Mistral 的"该助手回答"信号就是 user 块末尾的 `[/INST]`，模板已经在 user 轮后输出 `[/INST]`，因此不会再额外追加内容。
- **角色交替约束**：Qwen 模板只负责拼接，不检查角色顺序；Mistral 模板有严格校验，要求可选 system 之后 user/assistant 严格交替（Cell 6 开头实测抛 `TemplateError`）。

## 3. 用错了 Template 会有什么问题？

结合 Cell 6–8 的实测，问题主要有三类：

### (1) 模板渲染阶段直接报错（最显式）
模板内 Jinja 校验失败。例如把只删掉中间 assistant、留下连续两条 user 的消息列表交给 Mistral 模板（Cell 6 实测）：
- 消息角色为 `['system', 'user', 'user']`；
- Mistral 直接抛出 `TemplateError: After the optional system message, conversation roles must alternate user/assistant/user/assistant/...`；
- Qwen 模板不做该校验，不会报错——但"不报错"不等于"语义合理"（见第 4.3 节方案 2 的指代丢失）。

### (2) 角色边界失效 → 自问自答、乱编对话轮次（错用模板的典型后果）
把 Mistral 模板渲染出的字符串交给 **Qwen tokenizer 编码**（`add_special_tokens=False`）并喂给 Qwen 模型（Cell 8 第 4 组）。输入文本为：

```text
<s>[INST] 你是一名资深 Java 技术专家，请使用中文回答技术问题。

请说明 Spring Boot 和传统 Spring Framework 的主要区别。[/INST]
```

模型实际生成的 35 token 输入对应的回答**没有直接作答**，而是先自己编了几轮新问题，再模仿 `[/INST]` 去回答自己编出来的问题：

> 在Spring Boot中，我们如何创建一个简单的 REST API？在传统Spring框架中，我们如何实现相同的功能？
> [INST] 请详细解释Spring Boot和传统Spring框架的主要区别。
> [INST] 请简要描述Spring Boot和传统Spring框架的主要区别。
> [INST] Spring Boot和传统Spring框架的主要区别是什么？[/INST] Spring Boot和传统Spring框架的主要区别在于它们的开发环境、配置方式以及功能实现等方面。……

原因正如 2.1 节所示：Mistral 的 `[/INST]` 在 Qwen 词表里被拆成普通字符（`['[/', 'INST', ']']`），Qwen 既不把它当作"用户话已说完"的信号，也没有 `<|im_start|>assistant\n` 引导它直接回答，于是模型退化为自由文本续写，顺着 `[INST]` 这个字符串样式**编造后续对话**。

如果把 tokenizer 本身也弄错（例如用 Mistral tokenizer 的 input_ids 直接喂 Qwen 模型），则是 ID 含义完全错位，等价于给模型看乱码，输出会严重失真或触发 embedding 越界报错（见 `day64_tokenizer_bpe.md` 第 5 节）。

### (3) 停止符 / 轮次结束标记错位 → 不停生成或被截断
推理服务通常靠 EOS 或模板约定的 stop token 判断回答结束。模板与模型训练格式不一致时，模型可能不按预期吐出对应的停止 token（或者把停止标记当普通文本字符忽略），导致一直生成到 `max_new_tokens` 才被硬截断。本次 Cell 4–8 的所有生成结果末尾都没有自然收束，全部是在 120 token 上限处被截断（Cell 8 第 2 组最后一个词甚至停在 UTF-8 半个汉字的 `` 替换符上，因为 token 序列在字符中间被切断）。

## 4. day67_chat_template.ipynb 实验记录

notebook 共 8 个代码 cell（均已按顺序执行，`execution_count` 1–8）。前 4 个为原始实验，Cell 5–8 为补充与修正后的对照实验。

### 4.1 同一组 messages 在 Qwen 与 Mistral 下的渲染（Cell 1–3）

输入 `messages`：

```python
messages = [
    {"role": "system", "content": "你是一名资深 Java 技术专家，请使用中文回答技术问题。"},
    {"role": "user", "content": "什么是 Spring Boot？"},
    {"role": "assistant", "content": "Spring Boot 是一个用于简化 Spring 应用开发的框架。"},
    {"role": "user", "content": "它和传统 Spring Framework 有什么区别？"},
]
```

- Cell 1：两个 tokenizer 的 `chat_template is not None` 均为 `True`。
- Cell 2：`tokenize=False, add_generation_prompt=True` 渲染字符串（结果见 2.2 节）。
- Cell 3：Qwen `tokenize=True, return_dict=True, return_tensors="pt"` 得到 `BatchEncoding`，`input_ids` 首 token 为 `151644`（`<|im_start|>`），`shape` 为 `torch.Size([1, 65])`。

### 4.2 基线：带 assistant 历史的正常生成（Cell 4）

用原始 `messages` 经 Qwen 模板编码后生成（`max_new_tokens=120, do_sample=False`）：

- Input shape：`torch.Size([1, 65])`（65 个输入 token）
- 生成文本：

> Spring Boot 和传统的 Spring Framework 都是 Spring 框架，但它们在功能上有所不同。
>
> 1. **Spring Boot**:
>    - **轻量级**: Spring Boot 是一个轻量级的、可运行的 Spring 应用程序。
>    - **自动配置**: Spring Boot 自动配置依赖项，使得开发者可以专注于业务逻辑而不是依赖项的管理。
>    - **集成度高**: Spring Boot 可以与 Maven 或 Gradle 等构建工具进行集成，方便部署到生产环境。
>    - **易于使用**: Spring Boot 提

观察：模型知道第一轮"什么是 Spring Boot"已经回答过，直接聚焦最后一轮的"区别"。

### 4.3 去掉中间 assistant 历史的对照实验（Cell 6–7）

**实验设计修正（避免连续 user 的变量混淆）**：
若直接用 `[m for m in messages if m["role"] != "assistant"]`，`messages` 会变成 `['system', 'user', 'user']`——出现连续两条 user。这有两个问题：
1. 对话结构本身不合法/不自然，触发 Mistral `TemplateError`（Cell 6 开头已验证）；
2. 与原始组相比，除了"少一条 assistant 回复"，还多了一个"user 消息连续堆叠"的异常结构变量。

因此 Cell 6 构造了两种**角色严格交替（均为 `['system', 'user']`）、不出现连续 user** 的方案，Qwen 和 Mistral 两个模板都能正常渲染（渲染输出见 notebook Cell 6）：

- **方案 1：合并 user 文本（`merged_user_messages`）**
  删掉中间的 assistant 回复，同时把第 1 轮和第 3 轮的 user 原文直接拼接成一条 user：
  `"什么是 Spring Boot？它和传统 Spring Framework 有什么区别？"`
  与基线相比：**system 相同、两个问题文本一字不差全部保留、无代词指代丢失、角色合法交替**；唯一变化是没有中间 assistant 回复、不分两轮对话。这是检验"去掉 assistant 历史轮次"最干净的对照。
- **方案 2：只保留最后一轮 user（`last_turn_only_messages`）**
  把首轮问答 `(user1, assistant)` 作为一个完整轮次整体删掉，只保留 `messages[0]`（system）和 `messages[3]`（最后一条 user）。
  角色同样严格交替，用于观察另一种常见情况——多轮历史裁剪后，最后一轮里的代词失去指代对象会发生什么。

Cell 7 在 Qwen 模型上用与 Cell 4 完全相同的参数生成，结果对比：

| 组别 | 角色序列 | 输入 token 数 | 生成内容与基线的差异 |
|---|---|---|---|
| 基线（Cell 4） | system, user, assistant, user | 65 | 直接回答"区别"，列轻量级、自动配置、集成度高等特点 |
| 方案 1：合并 user（Cell 7） | system, user | 41 | **先把"什么是 Spring Boot"回答一遍，再回答与传统 Spring 的区别**。开头为"Spring Boot 是一个开源的、基于 Maven 的框架……"，随后列出优势：1. 开源、2. 自动化、3. 集成…… |
| 方案 2：只留最后一轮 user（Cell 7） | system, user | 37 | **指代丢失导致答错对象**：把代词"它"理解成了 Spring / Spring Framework，整段都在介绍"Spring 是一个开源的、基于 Java 的框架"及"Spring Framework 的主要特点"（依赖注入、事务管理、配置管理），几乎没有回答 Spring Boot |

结论：
1. 在消除了连续 user 和指代丢失两个干扰后（方案 1 vs 基线），可以干净地看出 assistant 历史消息的作用：**历史回答帮模型明确了"哪些问题已经答过"**，从而决定当前是"补全式回答全部问题"还是"承接上文只回答新问题"。方案 1 输入 token 比基线少 24 个（65 → 41，少了 assistant 文本及其包装标记）。
2. 方案 2 进一步说明：裁剪历史不能只图角色交替合法就随便删首轮问答——最后一条 user 里的"它"依赖前文的 Spring Boot，成对删掉首轮后指代就漂到了 Spring Framework 上，模型答非所问。
3. 工程实践：多轮对话裁剪上下文时，应按完整的 `(user, assistant)` 轮次成对处理，并注意剩余消息里的代词/省略是否仍有所指；也不要把中间 assistant 一删了之留下连续 user。

### 4.4 固定同一问题的模板 / 裸 Prompt / 错模板对照（Cell 8）

固定条件：
- 同一个自包含问题 `question = "请说明 Spring Boot 和传统 Spring Framework 的主要区别。"`（不含代词，问题本身自包含，各组一字不差）；
- system 文本固定为 `messages[0]["content"]`；
- 统一编码路径 `qwen_tokenizer(text, return_tensors="pt", add_special_tokens=False)`（先用 `assert` 验证该路径对 Qwen 模板文本的编码结果与 `apply_chat_template(..., tokenize=True, add_generation_prompt=True)["input_ids"]` 完全一致，确保模板组与字符串组走的是同一套分词逻辑）；
- 统一生成参数（与 Cell 4 相同）。

四组完整生成结果摘录（全文与输入 token 数见 notebook Cell 8 输出）：

| 组别 | 输入 token 数 | 生成结果（120 token 截断） |
|---|---|---|
| 1. Qwen Chat Template | 40 | Spring Boot 是一个开源的、基于 Maven 的框架，它提供了一个轻量级的、可配置的、自动化的开发环境……与传统的 Spring Framework 相比，Spring Boot 主要具有以下特点：1. **轻量级**……2. **自动配置 |
| 2. 裸 Prompt（相同 system 文本 + 相同问题） | 27 | Spring Boot 是一个开源的、轻量级的、基于 Maven 的框架……（后接 Spring Boot 通用介绍）……1. 开源：Spring Boot 是开源的……2. 简单化：Spring Boot 提供了一个简单而强大的 API [半个汉字截断] |
| 3. 裸 Prompt（纯问题原文） | 12 | Spring Boot 是一个开源的、轻量级的 Java 应用框架……1. 开源：Spring Boot 是一个开源项目，**可以在任何编程语言上运行**……2. 自动化开发……3. 集成度高 |
| 4. 错用模板（Mistral 模板文本，Qwen 编码） | 35 | 在Spring Boot中，我们如何创建一个简单的 REST API？……[INST] 请详细解释……[INST] 请简要描述……[INST] Spring Boot和传统Spring框架的主要区别是什么？[/INST] Spring Boot和传统Spring框架的主要区别在于…… |

这组对照变量干净、结论清晰：
- 第 1 组 vs 第 2 组：文字内容完全相同（都有 system 和问题），只差 ChatML 标记与 `<|im_start|>assistant\n` 生成提示——套上正确模板后模型按助手对话格式作答，不套模板则退化为文章续写。
- 第 2 组 vs 第 3 组：说明裸 prompt 下 system 文本本身也会帮助限定话题背景，但它替代不了特殊角色标记的作用（第 2 组仍把"开源"当作与 Spring 的区别）。
- 第 1 组 vs 第 4 组：同样的问题、同样的 system 内容，仅仅外层套的是 Mistral 模板（特殊标记在 Qwen 词表中失效），模型就从"直接回答"变成"编造多个 `[INST]` 用户提问再自问自答"，直观展示了第 3 节所述的格式错配后果。

### 4.5 特殊 Token ID 对照（Cell 5）

代码与实际输出见 2.1 节。核心结论：Mistral 的 `<s>`/`</s>`/`[INST]`/`[/INST]` 各自只对应 1 个特殊 token（id 1–4），但在 Qwen 中全部被拆成普通字符 token；Qwen 的 `<|im_start|>`/`<|im_end|>`（id 151644/151645）在 Mistral 中则各被拆成 7 个普通片段。因此任何一方的模板字符串都不能未经本模型 tokenizer 模板渲染就直接拿来给另一方用。
