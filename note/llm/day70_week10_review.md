# Week Review — D64 to D69

## 1. What I Learned

- Tokenization and BPE
大模型通过BPE等子词方法在词汇规模与序列长度之间取得平衡
- Local LLM inference
在本地用 Hugging Face Transformers 加载 Qwen2.5-0.5B-Instruct，完成一次完整推理
- Generation parameters and sampling
实验Temperature、Top-k、Top-p 对生成结果的影响
- Chat templates and message roles
使用Chat Template规定对话文本格式、角色边界和末尾的 assistant 生成提示，让模型按训练时的格式接话
- Context window and truncation
理解上下文的工作范围和使用方式
- KV Cache and autoregressive inference
实验KV Cache加速生成token和其内存成本

## 2. Inference Pipeline

请从用户输入一段文字开始，完整解释一个自回归 LLM 是如何生成回答的，并说明 KV Cache 在其中的作用。

以本周实验的 Qwen2.5-0.5B-Instruct 为例，完整推理流程如下：

```text
用户文字（+ system / 历史消息）
   │ 1. Chat Template 渲染：拼上角色标记与 assistant 生成提示
   ▼
对话格式文本
   │ 2. Tokenizer 编码：BPE 切分 → input_ids，检查上下文窗口与截断
   ▼
input_ids [1, P] + attention_mask
   │ 3. Prefill：整段输入一次前向传播，算出初始 KV Cache 与最后位置 logits
   ▼
词表上的 logits
   │ 4. 解码策略选下一个 token：贪心 或 Temperature → Top-k → Top-p → 采样
   ▼
新 token ID ──► 追加到序列末尾，若未结束则进入 Decode 循环
                    │ 5. 只喂这 1 个新 token，复用并增量追加 KV Cache
                    └──────────────────► 回到步骤 4
   │ 6. 遇到 EOS 或达到 max_new_tokens 后，截取新生成部分用同一 Tokenizer 解码
   ▼
最终回答文本
```

1. **Chat Template 格式化**：模型底层只做“给定前缀预测下一个 token”。Instruct 模型需要先用模型自带的 `apply_chat_template(..., add_generation_prompt=True)` 把 `role/content` 消息渲染成训练时见过的对话格式（Qwen 的 `<|im_start|>user ... <|im_end|>`，末尾补 `<|im_start|>assistant\n`），让模型明确角色边界、以助手身份接着写，而不是自由续写。模板不能跨模型混用，否则特殊标记会在对方词表里被拆成普通字符。
2. **Tokenization 与上下文检查**：用与该模型词表匹配的 Tokenizer 把文本做 BPE 切分并映射为 `input_ids`（同时生成 `attention_mask`）。限制长度要按 token 数算而非字符数；输入和新生成的 token 共享上下文窗口预算（本模型原生上限 `max_position_embeddings=32768`，需满足 `输入长度 + max_new_tokens <= 窗口上限`）。超长截断时要小心方向：默认右截断（`truncation_side="right"`）保头去尾，容易砍掉末尾的用户指令或模板生成提示，对话场景通常要专门保护 system 消息和最新一轮输入。
3. **Prefill（预填充阶段）**：把全部 `P` 个 prompt token 一次性送入模型。每个 token ID 先查 Embedding 矩阵得到向量，经过 24 层 Transformer block（带 RoPE 的因果自注意力 + FFN + 残差/LayerNorm）得到各位置隐藏状态，最后经 `lm_head` 投影为词表大小的 logits（本模型 `config.vocab_size=151936`）。只有**最后一个位置**的 logits 用于预测第 1 个新 token。直接调用 `model.generate` 时，它会自动完成 prefill 并默认开启 `use_cache=True`。
4. **解码策略选出下一个 token**：取最后位置的 logits 决定下一个 token ID。贪心解码（`do_sample=False`）直接取 argmax；采样解码（`do_sample=True`）按 **Temperature 缩放 logits → Top-k 截断 → Top-p 截断 → Softmax → Multinomial 采样** 的顺序处理。如果选出停止 token（如 Qwen 对话结束标记 `<|im_end|>`，ID 151645）则生成结束；否则把这个新 token ID 拼到序列末尾。
5. **Decode（逐 token 解码循环）**：此后每一步**只把刚生成的这 1 个新 token** 送入模型（同时传入长度覆盖“历史缓存 + 1”的 `attention_mask`，模型据此推导正确的 position ids 和 RoPE 位置），前向得到下一个位置的 logits，回到步骤 4 继续选词。如此串行循环，直到遇到 EOS 或达到 `max_new_tokens`（或上下文上限被截断）。每步生成依赖之前所有已生成的 token，因此叫“自回归”。
6. **Detokenization 输出文本**：从输出序列中切掉前面的 prompt 部分（`output_ids[input_len:]`），用**同一个 Tokenizer** `decode(..., skip_special_tokens=True)` 把 token IDs 还原成字符串。如果生成被 token 数上限硬截断，可能正好切在某个汉字的字节序列中间，解码时末尾会出现 `` 替换符。

### KV Cache 在其中的作用

- **为什么可以缓存**：因果掩码挡住了未来位置，历史 token 的输入和它们能看到的上下文都不会因为后面生成新 token 而改变，因此历史位置在每一层算出的 K（线性投影 + RoPE 之后）和 V（线性投影）也是固定不变的，没必要每步重算。而 Query 只需要当前最新这 1 个位置的，因为只有最新位置负责预测下一个 token。
- **Prefill 建缓存，Decode 增量复用**：Prefill 一次算完全部 prompt 在各层的 K、V 并存入缓存（本模型 GQA，每层 K/V 形状为 `[B, num_key_value_heads=2, S, head_dim=64]`，共 24 层各存一对）。Decode 每步只算 1 个新 token 的 Q、K、V，把新 K、V 追加到缓存末尾，再用这 1 个 Query 去 attend 缓存里全部 `S` 个历史 K、V。每步前向的投影与 FFN 计算量从 $O(L \cdot d^2)$ 降到 $O(d^2)$，注意力矩阵计算从 $O(L^2 d)$ 降到 $O(Ld)$（$L$ 为当前总序列长度）。
- **结果不变，用显存和带宽换算力**：理论上 `use_cache=True/False` 的贪心输出完全一致（D69 实测 101 个 token IDs 逐一相同）。代价是显存占用随上下文长度线性增长：本模型 fp16（每元素 2 字节）下每个 token 的 KV Cache 为 $2 \times 24 \times 2 \times 64 \times 2 = 12{,}288$ bytes = **12 KiB/token**（4096 token 约 48 MiB，32K 上下文约 384 MiB）。同时每步仍要从显存读出全部历史 K、V 做匹配，单步注意力开销随长度线性增长，长上下文解码容易变成**显存带宽受限**；在小模型、短 prompt 场景下 kernel launch 等固定开销占比高，实测加速比可能很小（D69 仅约 1.028x）。
- **生命周期与复用边界**：`model.generate` 默认在单次生成内部自动管理 KV Cache，生成结束即释放；模型权重在推理时是冻结的，缓存里的上下文信息不会写回模型参数。多轮对话“记住”历史靠的是应用层把历史重新拼进 prompt（或推理框架跨轮复用前缀缓存）。跨请求复用相同前缀（如公共 system prompt）的缓存叫 **Prefix Caching**，通常由 vLLM、SGLang 等推理框架额外管理。


## 3. Engineering Lessons

- Control experimental variables.
对照实验时，控制实验变量，保证输入一致
- Verify API arguments are actually effective.
确认参数是 API 真正接收的形参/属性，并用实际输出验证生效
- Check actual tensor dtype.
Cache 内存估算不准确，应该使用实际 Tensor dtype
- Compare generated token IDs.
不只比较长度，还要比较完整 Token IDs
- Track library API changes.
Cache API 弃用问题，跟踪依赖版本及 API 变化

## 4. Difficulties

- What took the most time?
理解并实验kv cache
- Which APIs were confusing?
model.generate中的筛选参数
- Which concepts still need explanation?
kv cache的实际应用，切换模型或者更改模型参数是否意味着丢失cache？
1. 切换模型：一定丢失/无法复用。 KV Cache 是各层用该模型的 W_K、W_V 算出来的，不同模型的层数、KV 头数、head_dim、权重都不同，形状和数值语义都对不上。即使同架构只是微调权重不同，投影矩阵变了，旧缓存同样不能直接用。
2. 更改模型参数：看改的是哪类参数。
- 影响 K/V 计算的：模型权重（微调、换 checkpoint）、层数、num_key_value_heads、head_dim、RoPE 的 theta/缩放方式——旧 cache 失效或位置对不齐。
- 只影响最后选词的：Temperature、Top-k、Top-p、max_new_tokens——它们只作用在 logits 和后处理上，不改变已生成 token 的隐藏状态和 K/V，已有 cache 可以继续用。
3. 更改思考强度：相同模型、不同思考强度，通常可以复用 KV Cache，但能复用多少，取决于思考强度是否改变了模型的输入 Token 或计算路径。
### Prefix Caching（前缀缓存）
例如，一个金融 AI Agent：
- 所有请求共用一份很长的 System Prompt。
- 每个请求有不同的用户问题。
- 有的请求要求快速回答，有的请求要求深入分析。
那么可以先计算公共 System Prompt 的 KV Cache，再让不同请求复用公共前缀，减少重复 Prefill 计算。

## 5. Next Week Priorities

- Understand quantization.
- Run a local quantized model.
- Measure inference latency and throughput.

