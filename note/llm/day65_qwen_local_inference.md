# D65 — Qwen Local Inference

实验 notebook：`notebooks/day65_qwen_local_inference.ipynb`。目标是在本地用 Hugging Face Transformers 加载 Qwen2.5-0.5B-Instruct，完成一次完整推理：检查环境 → 加载 Tokenizer → 加载模型并查看结构参数 → 编码 prompt → 生成回答。

## 1. Environment

- Python: 3.12.13
- PyTorch: 2.15.0+cu132
- Transformers: 5.27.1
- CUDA available: True
- GPU: NVIDIA GeForce RTX 4060 Ti

## 2. Model

- Model name: `Qwen/Qwen2.5-0.5B-Instruct`
- Model class: `Qwen2ForCausalLM`（`AutoModelForCausalLM` 根据 config 自动映射到的具体类）
- Vocabulary size: 151936（config）/ 151643（tokenizer，见 Problems）
- Hidden size: 896
- Number of layers: 24（`num_hidden_layers`）
- Number of attention heads: 14（`num_attention_heads`）

加载方式：

```python
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16 if device == "cuda" else torch.float32,
)
model = model.to(device)
model.eval()
```

结构参数从 `model.config` 读取：

```python
cfg = model.config
print("vocab_size:", cfg.vocab_size)
print("hidden_size:", cfg.hidden_size)
print("num_hidden_layers:", cfg.num_hidden_layers)
print("num_attention_heads:", cfg.num_attention_heads)
```

这几个字段的含义：hidden_size（896）是每个 token 在模型内部的向量宽度；num_hidden_layers（24）是堆叠的 Transformer block 数；num_attention_heads（14）是把 hidden_size 拆成 14 个头并行做注意力，每头维度 896/14=64；vocab_size 是词表大小，决定嵌入层和输出层的宽度。对 0.5B 的小模型来说这个配置刚好能在消费级显卡上轻松跑起来。

## 3. Tokenizer Output

- Original prompt: `请用中文解释什么是 Transformer，并给出一个简单例子。`
- Input IDs: `[14880, 11622, 104811, 104136, 106582, 62379, 90395, 107485, 46944, 100405, 103358, 1773]`
- Input shape: `(1, 12)`（batch=1，序列长 12）
- Input token count: 12
- Attention mask: `[[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]`（全 1，表示没有 padding）

代码：

```python
inputs = tokenizer(prompt, return_tensors="pt")
inputs = {k: v.to(device) for k, v in inputs.items()}
```

观察：一个 32 个字符的句子（含英文单词和标点）被切成 12 个 token，可见 Qwen 的 BPE 词表里包含了大量常见中文片段，并不是一字一个 token。

## 4. Generation

notebook 只做到编码这一步，生成部分是补充的实验（chat template + `model.generate`）：

```python
messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
gen_inputs = tokenizer(text, return_tensors="pt").to(device)

with torch.no_grad():
    out = model.generate(
        **gen_inputs,
        max_new_tokens=200,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
```

- Prompt token count: 41（加了 chat template 后比裸文本的 12 个 token 多，模板本身占约 29 个 token）
- Generated token count: 200（达到 max_new_tokens 上限，回答被截断）
- Generated text:

> Transformer 是一种深度学习模型，它由多个自注意力模块（Self-Attention Modules）组成，每个模块都具有独特的结构和功能。这些模块通过共享权重矩阵来减少计算量并提高效率。
>
> 在Transformer中，输入数据被分解成一系列的特征向量，然后每个特征向量都被传递给自注意力模块进行处理。每个模块都会对输入特征向量进行线性变换，然后根据其与当前特征向量之间的相似度来选择输出结果。这种机制使得Transformer能够捕捉到文本中的上下文信息，从而提高了自然语言处理任务的性能。
>
> 例如，在自然语言处理领域，Transformer可以用于文本分类、情感分析、机器翻译等任务。比如，对于“如何烹饪意大利面”这个问题，我们可以将这个问题分解为几个简单的特征向量：食材、调料、烹饪方法、口感等。然后，我们使用Transformer的自注意力模块来处理这些特征向量，使其能够提取出关于烹饪技巧

两点观察：

- 加了 `apply_chat_template` 之后模型才知道这是对话格式（`<|im_start|>user ...`），会按要求以助手身份回答；不加模板时模型行为不稳定，可能变成纯续写而不是对话回答。
- `do_sample=False` 是贪心解码，每次选概率最大的 token；回答在 200 token 处被截断，说明对这个 0.5B 小模型来说这个 prompt 需要的回答比较长，调大 `max_new_tokens` 才能生成完整内容。

## 5. Understanding

### AutoTokenizer 做什么？

根据模型名从 Hugging Face 下载/加载该模型对应的 tokenizer 配置和词表文件，返回一个可用的 tokenizer 对象。它负责文本 ↔ token id 的双向转换（见 Day 64），并且保证加载的是**与这个模型匹配**的词表。

### AutoModelForCausalLM 做什么？

`AutoModelForCausalLM` 是一个"自动路由"类：读取模型仓库里的 `config.json`，根据 `architectures` 字段决定实例化哪个具体类（这里是 `Qwen2ForCausalLM`），下载权重并加载。"ForCausalLM"表示它除了 Transformer 主干外，还包括因果语言建模的输出头（lm_head），可以直接对下一个 token 打分。

### model.generate() 做什么？

自回归生成循环：把输入序列前向传播一次，拿到词表上的概率分布，按解码策略（这里是贪心）选出下一个 token，把它拼到序列末尾，再整体前向传播……如此反复直到生成 EOS token 或达到 `max_new_tokens`。`max_new_tokens` 控制新生成的上限，`do_sample` 控制是贪心还是采样，`pad_token_id` 用于补齐 batch 内的序列。实际推理时用 KV cache 避免每次重复计算已有 token 的 K/V，所以逐 token 生成并不会真的每步都从头算一遍。

### 为什么 Tokenizer 必须与 Model 匹配？

模型的嵌入层和 lm_head 是按训练时的词表和 ID 顺序学习的。id 为 N 的 token 对应的向量是在"它表示词表中的第 N 个 token"这个前提下训练出来的。换一个不匹配的 tokenizer，同一个 id 会映射到不同的文本，模型取到的就是错误的向量，输出端同理，最终得到乱码或无意义内容。词表大小不一致还会直接导致矩阵形状对不上。所以必须用模型发布方指定的 tokenizer（`AutoTokenizer.from_pretrained` 传同一个模型名即可）。

## 6. Problems

记录实际运行过程中遇到的问题及解决方法。

1. **`tokenizer.vocab_size`（151643）与 `config.vocab_size`（151936）不一致。**
   这不是 bug，三个数字各有不同含义：`tokenizer.vocab_size`（151643）只统计常规 token；`len(tokenizer)`（151665）在此基础上加上 22 个特殊 token（`<|im_start|>`、`<|im_end|>` 等）；`config.vocab_size`（151936）是模型嵌入矩阵的实际大小，在特殊 token 之外还做了对齐填充（151936 是 128 的倍数，便于矩阵运算对齐），多余的位置是未使用的预留槽位。涉及矩阵形状（如嵌入层维度）时用 config 的值。

2. **首次运行时出现 `TqdmWarning: IProgress not found` 警告。**
   是 jupyter 环境缺 ipywidgets，不影响功能，仅是进度条显示降级。安装 `pip install ipywidgets` 可消除。

3. **Windows 终端直接 print 中文输出可能乱码。**
   Windows 控制台默认 GBK 编码，Python 打印中文到重定向/管道时可能出现 mojibake。解决方法：设置环境变量 `PYTHONIOENCODING=utf-8`（或 `PYTHONUTF8=1`），或把输出写入文件后用 UTF-8 读取。jupyter notebook 本身无此问题。
