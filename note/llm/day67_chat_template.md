# D67 — Chat Template（对话模板）

实验 notebook：`notebooks/day67_chat_template.ipynb`。相关笔记：`day64_tokenizer_bpe.md`、`day65_qwen_local_inference.md`、`day66_generation_sampling.md`。

实验环境：
- Tokenizer：`Qwen/Qwen2.5-0.5B-Instruct`（词表 151643）与 `mistralai/Mistral-7B-Instruct-v0.3`（词表 32768），两者的 `chat_template` 均非空。
- 生成模型：`Qwen/Qwen2.5-0.5B-Instruct`（RTX 4060 Ti，`float16`），贪心解码（`do_sample=False`），`max_new_tokens=120`，`pad_token_id=qwen_tokenizer.eos_token_id`。贪心解码下结果可复现。

## 1. 为什么聊天模型需要 Chat Template？

根本原因是：**无论是否经过对话微调，自回归 LLM 底层只做一件事——给定前面的 token，预测下一个 token。** 它本身不认识 Python 字典里的 `"role": "system" / "user" / "assistant"`。要让模型表现得像"助手"，必须用一套它训练时见过的文本格式告诉它：

1. **角色与边界在哪**：哪段是系统指令（system），哪段是用户提问（user），哪段是历史回答（assistant），每轮在哪里结束（如 Qwen 的 `<|im_start|>` / `<|im_end|>`）。Instruct 模型在 SFT（监督微调）阶段见到的正是这种带特殊标记的对话样本，看到对应标记才会激活"按角色说话"的行为模式。
2. **现在轮到谁说**：`add_generation_prompt=True` 在末尾补上助手的开场标记（Qwen 为 `<|im_start|>assistant\n`），模型只需从"回答的第一个 token"开始续写。如果末尾停在用户消息上，模型很容易接着替用户往下说。
3. **把消息格式与代码解耦**：`messages` 只维护结构化 `role/content` 列表，具体拼成什么样交给模型自带的 Jinja 模板（`tokenizer.chat_template`）。不同模型模板规则不同，应用层不需要手写拼接字符串。

本实验的直观对照（Cell 7）：同一个问题"它和传统 Spring Framework 有什么区别？"，不套模板时只有 9 个输入 token，模型输出变成百科词条式的**文本续写**，先说"Spring Framework 由 Sun Microsystems 开发"（事实错误，Spring 最初由 Rod Johnson 发起），随后又自问自答"与传统的 Spring Framework 相比，Spring Framework 的主要区别在于……"——它在模仿训练语料里百科文章的行文，而不是扮演助手回答问题。

## 2. 为什么不同模型不能复用同样的 Template？

因为模板由两层绑定在特定模型上：**字符串里的标记是不是它词表里的特殊 token**，以及 **Jinja 模板内部的拼接与校验规则**。两者都不通用。

### 2.1 特殊标记依赖各自词表

用两个 tokenizer 分别编码同一串标记（`add_special_tokens=False`），实测结果：

| 字符串 | Mistral-7B-Instruct-v0.3 | Qwen2.5-0.5B-Instruct |
|---|---|---|
| `<s>` | `[1]`（单个 BOS 特殊 token） | `[44047, 29]`（普通文本 `'<s'`、`'>'`） |
| `</s>` | `[2]`（单个 EOS 特殊 token） | `[522, 82, 29]`（普通文本 `'</'`、`'s'`、`'>'`） |
| `[INST]` | `[3]`（单个特殊 token） | `[58, 64462, 60]`（普通文本 `'['`、`'INST'`、`']'`） |
| `[/INST]` | `[4]`（单个特殊 token） | `[24157, 64462, 60]`（普通文本 `'[/'`、`'INST'`、`']'`） |
| `<\|im_start\|>` | `[1291, 29534, 1089, 29498, 3289, 29534, 29535]`（拆成 7 个普通片段） | `[151644]`（单个特殊 token） |
| `<\|im_end\|>` | `[1291, 29534, 1089, 29498, 1184, 29534, 29535]`（拆成 7 个普通片段） | `[151645]`（单个特殊 token） |

同一个标记在对方词表里往往**被拆成普通字符**，根本不会映射到训练时学到的那个特殊 token 嵌入向量。模型看到的只是长得像标记的普通文字，轮次边界信号就失效了。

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
- **system 位置**：Qwen 把 system 放在开头独立的 `<|im_start|>system ... <|im_end|>` 段；Mistral 模板不支持独立开头的 system 段，而是把 system 文本**合并进最后一轮 user 的 `[INST] ...` 块里**。
- **生成提示的实现**：Qwen 的 `add_generation_prompt=True` 会额外追加 `<|im_start|>assistant\n`；Mistral 的"该助手回答"信号就是 user 块末尾的 `[/INST]`，模板已经在每个 user 轮后输出 `[/INST]`，因此不会再额外追加内容。
- **角色交替约束**：Qwen 模板只负责拼接，不检查角色顺序；Mistral 模板有严格校验（见第 4 节：连续两条 user 直接抛 `TemplateError`）。

## 3. 用错了 Template 会有什么问题？

结合本次实测，问题从轻到重主要有三类：

### (1) 渲染阶段直接报错（最显式，最容易发现）
模板内校验失败。例如本次去掉 assistant 消息后，`messages` 角色变为 `['system', 'user', 'user']`：
- Qwen 模板正常输出字符串；
- Mistral 模板直接抛出 `TemplateError: After the optional system message, conversation roles must alternate user/assistant/user/assistant/...`。

### (2) 特殊标记退化、指令层级混乱（不报错，但效果悄悄变差）
把 Mistral 模板渲染出的文本用 Qwen tokenizer 编码后喂给 Qwen 模型（Cell 7）：
- `[INST]`、`[/INST]` 在 Qwen 里只是普通字符（id 58、64462、60 等），模型并没有在训练中把它们当作"轮次控制符"学过；
- system 提示被挤在最后一个用户问题前面、处在同一个"块"内，system 的指令优先级和独立性被削弱；
- 本例输入为 58 个 token，模型虽然仍给出了通顺且相关的回答，但开头多了一个游离空格，回答风格（句式结构、开头表述）与正确模板下的结果明显不同。问题越复杂、对话轮次越多，这种"格式信号弱化"带来的角色混淆、忽略 system 约束就越容易暴露。

如果把 tokenizer 本身也弄错（例如用 Mistral tokenizer 编码后把 input_ids 直接喂给 Qwen 模型），问题就变成 ID 含义完全错位，等价于给模型看乱码（见 `day64_tokenizer_bpe.md` 第 5 节），输出会严重失真或崩溃（越界时报 embedding index error）。

### (3) 轮次边界 / 停止符错位 → 自问自答、续写跑偏、停不下来
- 若模板缺少模型习惯的结束标记（如 Qwen 的 `<|im_end|>`），模型不知道 assistant 回合何时结束，容易在回答完之后接着编造 `<|im_start|>user` 和下一轮问题（自问自答）。
- 推理服务通常靠 EOS 或模板约定的 stop token 停止生成。模板与训练格式不一致时，模型可能不按预期吐出停止 token，导致一直生成到 `max_new_tokens` 才被截断（本次几组实验的回答末尾都没有自然结束，都是在 120 token 处被截断）。
- 完全不套模板时，模型退化为普通语料续写（见第 1 节的 Sun Microsystems 例子），事实准确性和指令遵循都会明显下降。

## 4. day67_chat_template.ipynb 实验记录

### 4.1 对比同一组 messages 在 Qwen 与 Mistral 下的渲染（Cell 1–3）

输入 `messages`（1 条 system + 2 条 user + 中间夹 1 条 assistant）：

```python
messages = [
    {"role": "system", "content": "你是一名资深 Java 技术专家，请使用中文回答技术问题。"},
    {"role": "user", "content": "什么是 Spring Boot？"},
    {"role": "assistant", "content": "Spring Boot 是一个用于简化 Spring 应用开发的框架。"},
    {"role": "user", "content": "它和传统 Spring Framework 有什么区别？"},
]
```

- Cell 1：两个 tokenizer 加载后 `chat_template is not None` 均为 `True`。
- Cell 2：`tokenize=False, add_generation_prompt=True` 渲染字符串，结果见第 2.2 节。
- Cell 3：Qwen `tokenize=True, return_dict=True, return_tensors="pt"` 得到 `BatchEncoding`，首 token 为 `151644`（`<|im_start|>`），`input_ids.shape == torch.Size([1, 65])`（batch=1，共 65 个 token）。

### 4.2 带 assistant 历史的正常生成（Cell 4，原始实验）

使用 Qwen 模板 + `apply_chat_template(..., tokenize=True, return_dict=True, return_tensors="pt").to(device)` 编码，`model.generate(**inputs, max_new_tokens=120, do_sample=False, pad_token_id=qwen_tokenizer.eos_token_id)`：

> Spring Boot 和传统的 Spring Framework 都是 Spring 框架，但它们在功能上有所不同。
>
> 1. **Spring Boot**:
>    - **轻量级**: Spring Boot 是一个轻量级的、可运行的 Spring 应用程序。
>    - **自动配置**: Spring Boot 自动配置依赖项，使得开发者可以专注于业务逻辑而不是依赖项的管理。
>    - **集成度高**: Spring Boot 可以与 Maven 或 Gradle 等构建工具进行集成，方便部署到生产环境。
>    - **易于使用**: Spring Boot 提

观察：模型明确以助手口吻直接回答"区别"，没有重述第一个问题。120 token 上限处回答被截断。

### 4.3 去掉 assistant 消息后再测（Cell 5–6，本次新增实验）

做法：`no_assistant_messages = [m for m in messages if m["role"] != "assistant"]`，其余编码与生成参数完全不变。追加到 notebook 的代码：

```python
no_assistant_messages = [m for m in messages if m["role"] != "assistant"]

# Cell 5：查看 Qwen / Mistral 模板渲染结果
print(qwen_tokenizer.apply_chat_template(
    no_assistant_messages, tokenize=False, add_generation_prompt=True
))
try:
    print(mistral_tokenizer.apply_chat_template(
        no_assistant_messages, tokenize=False, add_generation_prompt=True
    ))
except Exception as e:
    print(f"{type(e).__name__}: {e}")

# Cell 6：Qwen 生成
no_assistant_inputs = qwen_tokenizer.apply_chat_template(
    no_assistant_messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
).to(device)
with torch.inference_mode():
    no_assistant_outputs = model.generate(
        **no_assistant_inputs,
        max_new_tokens=120,
        do_sample=False,
        pad_token_id=qwen_tokenizer.eos_token_id
    )
no_assistant_ids = no_assistant_outputs[0][no_assistant_inputs["input_ids"].shape[1]:]
print("Input shape:", no_assistant_inputs["input_ids"].shape)
print(qwen_tokenizer.decode(no_assistant_ids, skip_special_tokens=True))
```

实测结果：

1. **模板渲染（Cell 5）**：
   - 角色序列变成 `['system', 'user', 'user']`（连续两条 user）。
   - Qwen 正常渲染出两段并列的 `<|im_start|>user`：

     ```text
     <|im_start|>system
     你是一名资深 Java 技术专家，请使用中文回答技术问题。<|im_end|>
     <|im_start|>user
     什么是 Spring Boot？<|im_end|>
     <|im_start|>user
     它和传统 Spring Framework 有什么区别？<|im_end|>
     <|im_start|>assistant
     ```

   - Mistral 报错：`TemplateError: After the optional system message, conversation roles must alternate user/assistant/user/assistant/...`。

2. **Qwen 生成（Cell 6）**：
   - Input shape：`torch.Size([1, 46])`（比原来的 65 个 token 少了 19 个，正好是被删掉的那条 assistant 文本连同 `<|im_start|>assistant`、`<|im_end|>` 包装所占的 token）。
   - 生成文本：

     > Spring Boot 是一个基于 Maven 的开源框架，用于创建 Spring 应用程序的开发环境。它提供了一个简单的、可配置的入口点，使得开发者可以快速地构建和部署 Spring 应用程序。
     >
     > 与传统 Spring Framework 相比，Spring Boot 提供了以下主要优势：
     >
     > 1. 开发者友好：Spring Boot 使用 Maven 构建工具进行项目管理，使得开发者能够轻松地添加依赖项、修改配置文件等。
     >
     > 2. 自动化构建：Spring Boot 支持自动构建过程，包括构建、测试、部署等功能，

### 4.4 错用 / 不用模板的生成对照（Cell 7，本次新增实验）

| 输入方式 | 输入 token 数 | 生成开头与表现 |
|---|---|---|
| Qwen 正确模板（含 assistant 历史） | 65 | 直接聚焦"区别"，列轻量级、自动配置、集成度高等要点 |
| Qwen 正确模板（去掉 assistant 历史） | 46 | 先把"什么是 Spring Boot"重答一遍，再对比区别；首句把 Spring Boot 概括为"基于 Maven 的开源框架"，表述不够严谨 |
| Qwen 模型 + Mistral 模板文本（Qwen 编码） | 58 | 仍能回答区别（自动配置、Maven 插件、注解支持），但 `[INST]` 只是普通字符、system 被塞进最后一轮 user，指令边界变弱 |
| Qwen 模型 + 裸 prompt（不套模板） | 9 | 变成百科式续写："Spring Framework 是一个开源的 Java 应用程序框架，由 Sun Microsystems 开发……"，并自问自答"与传统的 Spring Framework 相比，Spring Framework……" |

### 4.5 结论与启示

- **多轮上下文改变回答焦点**：保留上一轮 assistant 时，模型知道"什么是 Spring Boot"已经回答过，最后一轮 user 只问"区别"；去掉 assistant 后，模型面对两个连续的用户提问，倾向于合并处理两个问题，因此先重新解释概念再谈区别。这说明对话历史里的 assistant 回复不仅是"记录"，也直接影响模型对当前任务的判断。
- **裁剪历史要按完整轮次成对删**：直接删掉中间的 assistant 消息会造成连续 user。对 Qwen 虽不报错，但会改变模型对任务的理解；对 Mistral 这类严格交替的模板更是直接抛错。实践中裁剪多轮上下文通常应按 `(user, assistant)` 成对保留或截断，并保证最后一条是 user（或需要续写的角色）。
- **Chat Template 是模型契约的一部分**：换模型时不能复用上一个模型的模板字符串或手写模板，必须调用该模型自己 tokenizer 的 `apply_chat_template`，并让它处理生成提示和停止标记。
