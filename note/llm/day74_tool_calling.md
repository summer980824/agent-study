# D74 — Tool Calling：完整生命周期、执行边界与工具契约

实验 notebook：`notebooks/day74_tool_schema.ipynb`（已实际执行并保留模型真实输出）。相关笔记：`day73_prompt_versioning.md`、`day67_chat_template.md`、`../structured_output.md`。

实验条件与组件：
- 模型与推理后端：Ollama 本地 `qwen2.5:0.5b-instruct-q8_0`（能力声明含 `tools`），接口 `http://127.0.0.1:11434/api/chat`（`stream=False`，`options={"temperature": 0, "seed": 42}`，客户端用 `ProxyHandler({})` 绕过系统代理直连本地端口，同 D72/D73 做法）。
- 工具 Schema：`agent_study/tools/schemas/get_transaction_summary.json`，描述只读的交易摘要查询工具。
- 工具实现与执行入口：`agent_study/tools/transaction_summary.py` 的 `get_transaction_summary(transaction_id, include_recent_events)`（查询本地 JSON 数据表 `agent_study/tools/data/transactions.json`，只读）和 `execute_tool_call(tool_call)`（先用 `jsonschema.validate` 按 schema 校验参数、检查工具白名单，再分发到具体函数；依赖 `jsonschema>=4.26.0` 已加入 `pyproject.toml`）。
- 实验真实结果：模型对「查询交易 TX202612310001，需要最近的事件记录」准确返回 `tool_calls`，参数为 `{"transaction_id": "TX202612310001", "include_recent_events": true}`；本地函数执行后把结果以 `role="tool"` 回填，第二轮推理给出了基于真实金额（98000 CNY）、状态（`PENDING_REVIEW`）和 3 条风险事件的分析结论。

## 1. Tool Calling 的完整生命周期

一句话先记住核心事实：**模型从来不执行工具，它只生成“调用工具的申请”；真正执行工具的是宿主程序（你的 Python 后端 / Agent Runtime）。**

完整生命周期是一条「模型 ↔ 宿主 ↔ 外部系统」的闭环，以本实验的两轮 `/api/chat` 为例分为 5 步：

### 第 1 步：注册与传递工具定义（Tool Specs）

调用模型时，除了 `messages`，额外传入 `tools` 列表，告诉模型“你这次有哪些工具可用、各自需要什么参数”。

这里有个容易踩的格式坑：不同接口对工具 schema 的外层包装不一样。
- 本项目 `get_transaction_summary.json` 是**扁平格式**：`{"type": "function", "name": ..., "description": ..., "parameters": ...}`（OpenAI Responses API 采用这种风格）。
- Ollama `/api/chat`（以及 OpenAI Chat Completions API）要求把 `name/description/parameters` **嵌套在 `function` 字段里**：
  `{"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}}`

notebook 最后一个 cell 做的就是这次转换，原样传扁平格式给 Ollama 会导致工具不被识别。

### 第 2 步：模型决策并生成 Tool Call Request

模型把 `system` 指令、`user` 问题和 `tools` 描述一起放进上下文推理（底层会通过 chat template 渲染成特定格式），决定是直接文本回答，还是发起工具调用。

决定调用时，返回的 `message` 里 `content` 通常为空字符串，而出现 `tool_calls` 数组。本实验实际返回（节选）：

```json
{
  "role": "assistant",
  "content": "",
  "tool_calls": [
    {
      "id": "call_4tbyq4mb",
      "function": {
        "index": 0,
        "name": "get_transaction_summary",
        "arguments": {
          "transaction_id": "TX202612310001",
          "include_recent_events": true
        }
      }
    }
  ]
}
```

注意两个细节：
- `arguments` 的类型因平台而异：Ollama 直接返回解析好的 `dict`；OpenAI 等平台返回 **JSON 字符串**，宿主需要先 `json.loads`（notebook 里用 `if isinstance(args, str): args = json.loads(args)` 兼容两种）。
- `tool_calls` 是数组，模型可能一次发起**多个并行工具调用**，宿主应遍历处理，而不是假设只有一个。

### 第 3 步：宿主校验并执行工具（Tool Execution）

宿主拿到 `tool_calls` 后，**不能直接盲信就执行**，标准的顺序是：
1. **白名单路由检查**：`func["name"]` 必须在本地工具注册表（本实验 `tool_dispatch = {"get_transaction_summary": get_transaction_summary}`）里，模型幻觉出的工具名一律拒绝。
2. **参数契约校验（真正用 `jsonschema` 做 Schema 验证）**：不能只靠 `assert set(args) <= ...` 或肉眼检查，而是用 `jsonschema.validate(instance=args, schema=tool["parameters"])` 做完整 JSON Schema 验证——一次性检查必填项（`required`）、字段类型（`string`/`boolean` 等，`"yes"` 字符串会被判为非 `boolean` 拒绝）、多余字段（`additionalProperties: false` 拦截如 `approve: true` 这类越权参数注入）。参数不合法时抛出 `jsonschema.ValidationError`，此时**函数绝不能执行**。本实验把这套逻辑封装在 `execute_tool_call(tool_call)` 中。
3. **调用本地函数**：校验通过后才执行 `TOOL_DISPATCH[name](**args)`，如 `get_transaction_summary(**args)`。这是普通的 Python 函数调用，模型完全不参与这一过程，也不会触发什么远端魔法。
4. **序列化结果并处理校验/执行失败**：把返回的 dict 用 `json.dumps(..., ensure_ascii=False)` 转成字符串，作为工具结果文本。若 Schema 校验失败或工具名不在白名单，notebook 里会捕获 `(jsonschema.ValidationError, ValueError)`，构造 `{"found": false, "error": "..."}` 作为 `role="tool"` 结果回传给模型，让模型看到失败原因并自行修正参数或如实告知用户，而不是让整个 Agent 崩溃（也未产生任何副作用）。

### 第 4 步：把工具结果回填进对话上下文（Append Messages）

模型没有跨请求的长期记忆，必须把**完整对话历史**拼好发回去。`messages` 的变化顺序是：

1. 原始 `[system, user]`；
2. 追加模型刚返回的 assistant 消息（**必须包含 `tool_calls` 原样字段**，这是后续 `role="tool"` 消息的归属依据）；
3. 为每个执行完的工具追加一条工具结果消息：
   `{"role": "tool", "content": "{\"found\": true, ...}"}`（OpenAI 协议还要求带 `tool_call_id` 与第 2 步的 `id` 对应，多工具并发时靠它配对；Ollama 接受 `content` 按序匹配，需要精确配对时也可带上 `tool_call_id`）。

### 第 5 步：二次推理生成最终回答，并支持多轮循环

把扩充后的 `messages` 再次发给模型（这次可传也可不传 `tools`，继续传则允许模型接着查别的工具）。模型读到真实的 `role="tool"` 数据后，生成面向用户的自然语言总结。

如果模型判断信息还不够（例如先查交易摘要、再查用户历史黑名单），会再次返回 `tool_calls`，于是重复第 3～5 步，形成循环：

```
用户提问
   │
   ▼
┌───────────────► 发送 messages + tools 给模型
│                        │
│                 模型输出 text 或 tool_calls
│                        │
│            含 tool_calls？──否──► 输出最终文本回答，结束
│                        │是
│                  宿主校验参数并执行函数
│                        │
└──────────── 将 tool_calls + tool 结果追加到 messages
```

工程上这个循环**必须设置最大轮数上限（如 `max_iterations=5`）和单次工具超时**，否则小模型一旦陷入“反复调同一个工具”的循环，会无限烧 token / 拖垮服务。此外，写操作类工具（扣款、审批、发邮件）应插入「人工确认（Human-in-the-loop）」断点，而不是在循环里自动执行。

---

## 2. Tool Call Request 和 Tool Execution 的区别

一句话概括：**Tool Call Request 是模型提出的“意图/提案”，Tool Execution 是宿主系统做出的“实际动作”。** 前者只是一段数据，后者才会读取数据或改变世界。

| 对比维度 | Tool Call Request（工具调用请求） | Tool Execution（工具执行） |
|---|---|---|
| 产生者 | 大模型（LLM 推理的输出） | 宿主程序 / Python 函数 / 数据库或外部 API |
| 载体与产物 | `message.tool_calls` 中的一条结构化记录：`id` + `name` + `arguments` | 函数返回值（如本实验的交易 dict）、异常，或对 DB/文件的读写 |
| 是否产生副作用 | **完全不产生**。生成这条 JSON 和生成一句“我要查一下”在物理层面没有区别 | **可能产生**。读操作影响负载与时延，写操作直接改变外部状态 |
| 可信度 | **不可信输入**。模型可能幻觉出不存在的工具名、拼错参数名、传错类型、漏掉必填项，或受用户提示词注入诱导发起越权调用 | 由确定性代码逻辑决定；结果真实反映目标系统状态（前提是你的函数实现正确） |
| 失败方式 | JSON 格式错误、参数不符合 schema、工具名不在注册表 | 业务失败（交易不存在、余额不足）、系统异常（超时、连接拒绝、权限拒绝） |
| 对应本实验 | `{"name": "get_transaction_summary", "arguments": {"transaction_id": "TX202612310001", ...}}` | `get_transaction_summary()` 打开 `transactions.json` 查表并返回真实记录 |

理解这两者区别有三个直接推论：

1. **“模型说要查”不等于“查过了”**
   普通文本模式下问模型交易金额，它可能直接编造（幻觉）或者口头声称“已为您查询”。只有看到宿主真正执行了 Tool Execution、并把返回结果以 `role="tool"` 写回消息历史，后续模型回答里引用的数据才算有外部事实来源。

2. **两者之间的接缝就是安全边界（Validation Gate）**
   Request 和 Execution 绝不能简单地 `eval(model_output)` 或直接无校验转发。必须在接缝处做：工具名白名单、参数 JSON Schema 校验、调用方权限校验（当前用户是否有权查这笔交易，防越权/IDOR）、限流与超时。

3. **权限控制靠“给不给工具”，而不是靠“口头叮嘱”**
   本实验 `get_transaction_summary.json` 的 `description` 里写了 `Do not use it to modify or approve a transaction`。这句话只是**软约束**（模型大概率遵守，但小模型或被注入时仍可能违反）。真正的硬约束是：注册表 `tool_dispatch` 里**只注册了只读查询函数，根本没提供修改或审批接口**。模型就算想发起 `approve_transaction`，也会在第 3 步的白名单检查中被拦截。

---

## 3. Schema 文件的具体作用

对照 `agent_study/tools/schemas/get_transaction_summary.json` 逐块看它的作用：

```json
{
  "type": "function",
  "name": "get_transaction_summary",
  "description": "Retrieve a read-only summary of a transaction for risk analysis. Use this tool when transaction details are needed. Do not use it to modify or approve a transaction.",
  "parameters": {
    "type": "object",
    "properties": {
      "transaction_id": { "type": "string", "description": "Unique transaction identifier." },
      "include_recent_events": { "type": "boolean", "description": "Whether to include recent transaction events." }
    },
    "required": ["transaction_id", "include_recent_events"],
    "additionalProperties": false
  },
  "strict": true
}
```

### 3.1 各字段分别约束谁

- **`type` / `name`**：工具的协议类型与唯一标识。
  - 对模型：告诉它发起调用时 `function.name` 应该填什么字符串（名字要有业务含义，`get_transaction_summary` 比 `query_1` 更容易被小模型选对）。
  - 对宿主：是路由表的 key，`tool_dispatch["get_transaction_summary"]` 把字符串映射到具体 Python callable。
- **`description`**：写给模型看的**使用说明书**（不是写给人看的代码注释）。
  - 说明“这是什么”（read-only summary of a transaction）、**什么时候该用**（when transaction details are needed）、**什么时候不该用**（Do not use it to modify...）。
  - 在工具变多时，模型主要靠 `name + description` 来选工具，措辞质量直接决定工具选择准确率；它会占用上下文 token，改动它需要像改 Prompt 一样做评测与版本管理（同 D73）。
- **`parameters`（JSON Schema）**：参数的数据契约。
  - `properties`：定义允许出现的参数名、类型和每个参数的语义说明。注意 `include_recent_events` 明确声明为 `boolean`，模型生成的是 JSON 布尔值 `true`，而不是需要手动转换的字符串 `"true"`。
  - `required`：声明哪几个参数必须提供。它与 `get_transaction_summary(transaction_id, include_recent_events)` 函数签名中无默认值的必填参数**一一对应**，宿主可在调用前据此拦截缺参请求。
  - `additionalProperties: false`：禁止模型传入任何未在 `properties` 中声明的多余字段，防止幻觉参数污染后端调用。
- **`strict: true`**：向支持严格模式的模型 API（如 OpenAI Structured Outputs）声明**严格按 schema 约束解码参数**，尽量保证输出在语法和结构上 100% 合法。

  但要注意：**本地 Ollama 等开源推理端对 `strict` 字段的处理有限**，不能保证所有情况都不传错参数。所以 `strict: true` 不能替代宿主侧的运行时参数校验——本实验在执行入口 `execute_tool_call` 里用 `jsonschema.validate` 做服务端硬校验兜底，notebook 第 4 个 cell 实测了三种非法参数均被 `ValidationError` 拦截（缺 `include_recent_events`、`include_recent_events="yes"` 字符串、多传 `approve=True` 多余字段），越权工具名 `approve_transaction` 则被白名单检查拦截。

### 3.2 四个核心作用总结

1. **生成侧的契约（告诉模型怎么“下单”）**
   Schema 随 `tools` 传入模型上下文，是模型生成 `tool_calls` 的格式模板与约束依据。它相当于模型与后端之间的 **API 接口定义文档（类似 Java 的接口签名 + Swagger/OpenAPI 定义）**。没有它，模型只能靠 prompt 文字描述去猜参数格式，极易输出不可解析的散文。
2. **校验侧的契约（宿主拒绝坏请求的标尺）**
   Request 到 Execution 之间用 `jsonschema` 库做自动化验证（`jsonschema.validate(instance=args, schema=schema["parameters"])`），把 schema 文件直接变成运行时的强制约束，而不只是静态说明文档。但要注意：**Schema 校验通过 ≠ 业务合法**。Schema 只能保证 `transaction_id` 是 string 且必填，不能保证这笔交易真的存在、当前操作人有权限查看——业务校验仍要在函数内部完成。
3. **解耦文档、模型与实现**
   Schema 独立成文件后，可以在不启动模型的单元测试里检查契约完整性（如 `tests/test_transaction_summary.py` 和 notebook 第 1 个 cell 断言必填字段、`additionalProperties`），也便于前端、后端、算法三方对齐。生产环境中也可以反过来由代码生成 Schema（Pydantic model、装饰器反射函数签名），避免手写 JSON 与 Python 函数签名漂移——一旦 `additionalProperties: false` 或 `properties` 里多了函数不接受的参数，`func(**args)` 就会抛 `TypeError: unexpected keyword argument`。
4. **划定模型的能力边界（能力面最小化）**
   模型能请求什么动作，上限就是这一次请求 `tools` 里给它的 schema 列表。Schema 同时定义了模型“能看到什么操作、能操作哪些字段”，是最小权限原则在 Tool Calling 里的具体落点。

**常见误区提醒**：Schema 文件本身不会执行任何逻辑，也不会自动把本地 Python 函数“发布”给模型。模型与函数之间永远隔着宿主手写的分发执行代码。

---

## 4. Tool Calling 和普通文本生成有什么本质区别？

先给一个反直觉的底层事实：**对模型权重和神经网络本身而言，两者没有任何区别——都是在做自回归的下一个 token 预测。** Tool Calling 并没有给模型新增一个“执行程序”的神经元模块；模型吐出的 `{"name": ..., "arguments": ...}` 本质上也只是符合特定格式的 token 序列（借助 chat template 中的特殊标记或 JSON 约束引导出来）。

真正的本质区别在**输出契约、控制流和数据来源**上：

| 维度 | 普通文本生成（Text Generation） | Tool Calling |
|---|---|---|
| 输出形态 | 自然语言文字（给用户读的） | 结构化调用指令（给程序读的 `name + arguments`） |
| 输出的角色 | **最终交付物**（答案本身就是终点） | **中间控制信号**（是一次动作的申请，不是最终答案） |
| 单次响应结束原因 | `stop`（说完就结束） | `tool_calls` / 工具调用结束（话没说完，**推理暂停**，等外部结果回来再继续） |
| 推理流程 | 单次请求 → 单次响应（开环直通） | 生成 → **暂停并交权给宿主执行** → 回填 `role="tool"` 消息 → 恢复生成的闭环状态机 |
| 信息来源 | 模型训练期参数记忆 + 当前 prompt 上下文（闭卷），无法获知本地私有/实时数据 | 通过外部工具把**真实系统数据**注入上下文（开卷），再基于事实表达 |
| 格式约束强度 | 主要靠 Prompt 软约束（D73 已验证小模型连“四选一”都经常不遵守） | JSON Schema 契约 + 部分平台严格解码 + **宿主执行前可程序化硬校验、拒绝非法请求** |
| 错误的影响 | 最多是“说错话”（误导用户，但系统状态没变） | 可能变成“做错事”（触发外部调用与副作用），需要权限、审计、幂等与确认机制 |
| 消息结构变化 | `user` ↔ `assistant` 两种角色交替 | 引入 `tool_calls` 字段和专门的 `role="tool"` 角色消息，构成严格配对关系 |

### 4.1 本质区别一：输出是给“程序消费”还是给“人消费”

普通文本生成的读者是人，允许含糊、修辞和多种表达方式。Tool Call Request 的读者是宿主代码里的 `if call["function"]["name"] == ...` 和 `func(**args)`，它必须可解析、可路由、类型匹配。因此它更像**远程过程调用（RPC）里的请求报文**，而不是一篇文章。这也是为什么 OpenAI 把 Tool Calling 和 Structured Outputs 放在一起演进：它们都是让“模型的文字生成能力”产出“程序可消费的契约数据”。

### 4.2 本质区别二：从“单次生成”变成“暂停—外部执行—恢复生成”的状态机

普通文本生成一次 API 调用就拿到了最终答案。Tool Calling 第一次 API 调用返回的是**中间态**：控制权被交还给宿主，宿主去执行与模型无关的确定性逻辑（查 JSON 表、查 MySQL、调支付网关），然后把外部世界的观测结果作为新的上下文喂回去，模型才继续完成表达。换句话说，**模型的“能力扩展”不是来自模型自己多做了什么，而是宿主把外部世界拉进了它的上下文窗口。**

### 4.3 本质区别三：从“凭记忆闭卷回答”变成“基于外部证据开卷回答”

本实验中的 `TX202612310001` 和 `98000.0` 是我们刚写进 `transactions.json` 的私有数据，绝不可能存在于 Qwen2.5 的训练语料里：
- 不用工具直接问，模型只能编一个看起来合理的金额和状态；
- 用工具后，真实记录通过 `role="tool"` 进入上下文，模型第二轮的回答变成了**对已知事实的阅读理解与总结**。这正是 Tool Calling 相比单纯 Prompt 工程（D73 改模板措辞）的质变：Prompt 只能调整模型“怎么组织和表达已有信息”，Tool Calling 能给模型补充“它原本根本不知道的新事实”。

### 4.4 一个不要走偏的认识

Tool Calling 解决的是**获取外部事实与触发外部动作**的问题，并不意味着整个链路从此完全可靠：参数仍可能传错（所以第 3 步要校验），最后那轮自然语言总结也依然是普通文本生成，仍可能误读工具返回的数据（比如把“交易失败”总结成“交易成功”）。对金额、状态等关键结论，严肃系统会在最终回复前加一道代码级事实核对，或者直接把关键结构化字段拼接展示，而不完全依赖小模型的总结。
