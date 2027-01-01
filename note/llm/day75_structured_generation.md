# D75 — Structured Generation（结构化生成）与 JSON Schema 契约

实验 notebook：`notebooks/day75_structured_generation.ipynb`（4 个 cell，均已在本机实际执行并保留真实输出；下文 1.6 节另附笔记补充的对照实验）。相关笔记：`day74_tool_calling.md`、`day73_prompt_versioning.md`、`day67_chat_template.md`、`../structured_output.md`。

实验条件与组件：
- 模型与推理后端：Ollama 本地 `qwen2.5:0.5b-instruct-q8_0`，接口 `http://127.0.0.1:11434/api/chat`（`stream=False`，`options={"temperature": 0, "seed": 42}`，客户端用 `urllib.request` + `ProxyHandler({})` 绕过系统代理直连本地端口，同 D72/D73/D74）。
- Schema 定义：`agent_study/tools/risk_assessment.py` 的 Pydantic 模型 `RiskAssessment` 与枚举 `RiskLevel`（`LOW` / `MEDIUM` / `HIGH`）。`RiskAssessment` 配了 `model_config = ConfigDict(extra="forbid")`，拒绝多余字段并导出 `additionalProperties: false`。Pydantic 负责定义模型、生成 JSON Schema 和执行 Python 侧校验；JSON Schema 负责跨语言/跨进程传递这份契约（也作为推理后端的约束解码输入）。
- 离线契约测试：`tests/test_risk_assessment.py`（50 个用例覆盖字段必填、`min_length=1`、枚举取值、列表元素类型、多余字段拒绝和 JSON Schema 导出，毫秒级跑完，不依赖模型在线）。

## 1. Notebook 实验记录

### 1.1 实验目标与模型定义

D73 用纯 Prompt 约束风控输出格式，实测小模型连「处置建议四选一」都做不到；D74 把 JSON Schema 用在**工具入参**上。本实验把 JSON Schema 用在**模型最终业务输出**上：让模型对一笔交易做风险评估，直接产出程序可消费的 `RiskAssessment` 对象，而不是一篇给人读的风控报告。

`RiskAssessment` 四个字段（均无默认值、全部必填）：

| 字段 | Python 类型与约束 | 业务含义 |
|---|---|---|
| `risk_level` | `RiskLevel`（str 枚举：`LOW` / `MEDIUM` / `HIGH`） | 整体风险等级 |
| `summary` | `str`，`min_length=1` | 风险判断简述 |
| `risk_indicators` | `list[str]`（允许空列表） | 支持判断的风险证据 |
| `requires_manual_review` | `bool` | 是否需要人工审核 |

### 1.2 Cell 0：从 Pydantic 导出 JSON Schema

执行 `RiskAssessment.model_json_schema()` 并打印，得到的关键结构：

```json
{
  "$defs": {
    "RiskLevel": {
      "enum": ["LOW", "MEDIUM", "HIGH"],
      "title": "RiskLevel",
      "type": "string"
    }
  },
  "additionalProperties": false,
  "properties": {
    "risk_level": {
      "$ref": "#/$defs/RiskLevel",
      "description": "Overall transaction risk level."
    },
    "summary": {
      "description": "Brief explanation of the risk assessment.",
      "minLength": 1,
      "title": "Summary",
      "type": "string"
    },
    "risk_indicators": {
      "description": "Evidence supporting the risk assessment.",
      "items": { "type": "string" },
      "title": "Risk Indicators",
      "type": "array"
    },
    "requires_manual_review": {
      "description": "Whether human review is required.",
      "title": "Requires Manual Review",
      "type": "boolean"
    }
  },
  "required": [
    "risk_level",
    "summary",
    "risk_indicators",
    "requires_manual_review"
  ],
  "title": "RiskAssessment",
  "type": "object"
}
```

观察点：
- 枚举被抽成 `$defs` + `$ref`（部分只支持 schema 子集的约束解码器对嵌套 `$ref` 支持有限，遇到兼容性问题可改用 `Literal["LOW", "MEDIUM", "HIGH"]` 内联生成 `enum`）。
- 每个字段的 `Field(description=...)` 被保留下来——`description` 同时是给模型看的字段语义说明。
- **`min_length=1` 原样导出为 `minLength: 1`**，但纯空白 `" "` 长度也是 1，依然合法（见 2.2）。
- **`RiskAssessment` 配了 `ConfigDict(extra="forbid")`**：导出的 schema 顶层带 `"additionalProperties": false`（会作为约束解码的一部分收紧字段集合），同时 Python 侧校验遇到多余字段直接抛 `extra_forbidden`，不会像 Pydantic 默认 `extra="ignore"` 那样静默丢字段。这一点是在初版实验后专门加固的（初版未配 `extra="forbid"`，多余字段会被静默忽略）。

### 1.3 Cell 1：带 `format=schema` 的生成函数

核心代码（省略重复的 HTTP 头拼装）：

```python
def generate_assessment(transaction: dict, num_predict: int = 1024) -> RiskAssessment:
    schema = RiskAssessment.model_json_schema()
    payload = {
        "model": MODEL,
        "stream": False,
        "format": schema,                # 关键：把 JSON Schema 对象传给 Ollama
        "messages": [
            {"role": "system", "content": (
                "You are a transaction risk analyst. "
                "Return a structured risk assessment based only "
                "on the supplied transaction data. "
                "Do not invent missing evidence."
            )},
            {"role": "user", "content": "Assess this transaction:\n" + json.dumps(transaction, ensure_ascii=False)},
        ],
        "options": {"temperature": 0, "seed": 42, "num_predict": num_predict},
    }
    # POST /api/chat（timeout=120）后：
    raw_json = result["message"]["content"]
    done_reason = result.get("done_reason")
    if done_reason != "stop":
        raise RuntimeError(
            f"Incomplete generation (done_reason={done_reason!r}), "
            f"refusing to pass output downstream: {raw_json!r}"
        )
    return RiskAssessment.model_validate_json(raw_json)
```

三个关键设计：
1. **`format` 传 JSON Schema 对象，而不只是 `"json"`**：Ollama 收到 schema 后会把它编译成解码文法（constrained decoding），在 token 采样阶段就限制模型只能往符合 schema 的方向生成；同时 `RiskAssessment.model_validate_json(raw_json)` 在应用层再做一次完整硬校验兜底。
2. **显式 `num_predict` 上限 + `done_reason` 检查**：初版没设 `num_predict` 时曾触到 120s 客户端超时。现在默认 `num_predict=1024` 给输出长度封顶（本任务正常输出只有几十到一百多 token，1024 非常宽裕）；更重要的是在解析 JSON **之前**先检查 `done_reason`——只要不是正常结束的 `"stop"`（典型是撞上 `num_predict` 的 `"length"` 截断，或超时/中断等其他非 stop 原因），直接抛 `RuntimeError`，绝不把输出交给下游。若真被 `timeout=120` 等网络层超时打断，`urllib` 抛出的 `TimeoutError` 同样直接向上抛，不会走到 `return`。
3. **`description` 与 system prompt 各司其职**：`description` 说明单个字段填什么，system prompt 说明任务规则和边界（只基于给定交易数据、不要编造缺失证据）。但注意后者只是自然语言软约束。

### 1.4 Cell 2：实验输入与实际输出（已复现）

输入交易：

```python
{
    "transaction_id": "TX202701010001",
    "amount": 98000,
    "currency": "CNY",
    "status": "PENDING_REVIEW",
    "description": "Large unusual transfer",
}
```

notebook 保存的输出与本次重跑（`temperature=0, seed=42`）完全一致：

```text
risk_level=<RiskLevel.HIGH: 'HIGH'> summary='Large unusual transfer' risk_indicators=['Unusual transaction amount', 'Unusual transaction currency', 'Unusual transaction status', 'Unusual transaction description'] requires_manual_review=True
```

JSON 形式：

```json
{
  "risk_level": "HIGH",
  "summary": "Large unusual transfer",
  "risk_indicators": [
    "Unusual transaction amount",
    "Unusual transaction currency",
    "Unusual transaction status",
    "Unusual transaction description"
  ],
  "requires_manual_review": true
}
```

结果分析（既要看结构也要看内容）：
- **结构层面满分**：没有 Markdown 代码块围栏、没有开场白/结束语，四个必填字段齐全，`risk_level` 精确命中枚举 `"HIGH"`（不是 `"High"`、`"高风险"` 或 `"HIGH RISK"`），`risk_indicators` 是 `list[str]`，`requires_manual_review` 是布尔 `true`。`model_validate_json` 一次通过。
- **内容层面只能算及格**：`summary` 几乎原样照抄了输入的 `description`；`risk_indicators` 把金额、币种、状态、描述四个字段机械地各列一条（币种是 CNY 本身并不算风险证据）；`98000` 为什么算「大额」也没有输入内的历史基线支撑。这恰好直观展示了：**Schema 保证输出“长得像合格的风险评估”，不保证它“判断得准、证据扎实”**。

### 1.5 加固验证（Cell 3）

Cell 3 用两个轻量断言验证上面提到的两处加固，notebook 实际输出：

```text
Length guard triggered: Incomplete generation (done_reason='length'), refusing to pass output downstream: '{\n  "risk_level": "HIGH",\n  "summary":'
additionalProperties: False
Extra field rejected: ('approve',) extra_forbidden
```

- **截断拦截实测**：把 `num_predict` 故意压到 `16` 调 `generate_assessment`，模型刚生成到 `"summary":` 就被迫停下，Ollama 返回 `done_reason='length'`。`generate_assessment` 在 `model_validate_json` 之前抛出 `RuntimeError`，半截 JSON 不会流向下游。正常调用不传小 `num_predict` 时 `done_reason='stop'`，Cell 2 结果与加固前完全一致（`risk_level=HIGH` 等）。
- **多余字段拦截实测**：`additionalProperties` 为 `False`；传入带 `"approve": True` 的 dict 立即抛 `ValidationError`，错误类型为 `extra_forbidden`、定位在 `('approve',)`——这类越权参数（同 D74 的 `approve` 注入例子）既不能混过 Schema 校验，也不能触发任何审批动作。

### 1.6 补充对照实验（笔记补充，非 notebook 原 cell）

为了看清 `format=schema` 到底起了什么作用，用**同一模型、同一交易输入、同一 `temperature=0, seed=42`** 在本机跑了对照组（请求级另加 `num_predict=512` 防失控）：

| 组别 | `format` 参数 | 约束方式 | 实测原始输出（节选） | `json.loads` / Pydantic 结果 |
|---|---|---|---|---|
| A（notebook 方案） | `schema` 对象 | 约束解码 + Pydantic 校验 | 见 1.4 的干净 JSON | 两者均通过 |
| B | 不传 | 仅原 system prompt（要求 structured output，未提 JSON） | `**Risk Assessment:**` 开头的 Markdown 报告，里面写 `$98,000`（币种是 CNY 却用了美元符号）、`**Risk Category:** Suspicious Transaction` | `json.loads` 第 1 个字符就失败 |
| C | `"json"` | 仅约束必须是 JSON，不约束 schema | `{"risk_assessment": {"risk_category": "High", "potential_risks": [{"risk_type": "Fraud", ...}], "mitigation_strategy": ...}}` | `json.loads` **成功**，但 Pydantic 报 **4 个校验错误**（4 个契约字段一个都没有，还多套了一层 `risk_assessment`） |
| D | 不传 | system prompt 口头指定 4 个字段名并写明 "Return JSON with keys ..." | 外层包了 ```` ```json ... ``` ```` Markdown 围栏；`risk_level` 是 `"HIGH"`，但 `risk_indicators` 元素是 `{"indicator": "Transfer amount", "value": 98000}` 这样的对象 | 直接 `json.loads` 因围栏失败；剥掉围栏后数组元素类型也不符合 `list[str]` |

补充一组不经过模型、直接测契约边界的验证（用 `RiskAssessment` 直接校验）：

- **语义矛盾 + 纯空白摘要照常通过**：
  `{"risk_level": "LOW", "summary": " ", "risk_indicators": [], "requires_manual_review": true}` → `model_validate` 通过。风险等级 LOW 却要求人工审核、`summary` 只有一个空格，Schema 和当前 Pydantic 规则都管不着。

补充观察（也是加固 `generate_assessment` 的直接动因）：初版 notebook 没设 `num_predict`，在补充实验的一次不传 `format` 调用中，请求触到了 120s 客户端超时；加上 `num_predict` 后同组输入正常在 295 个 token 结束。无论超时原因是冷加载还是无约束长输出，工程上都说明**最大输出 token 数和超时必须显式设置，且非 `stop` 结束必须显式拦截**，不能依赖模型自己及时收尾，也不能把截断产物当成完整结果。

（另注：初版 `RiskAssessment` 未配 `extra="forbid"` 时，实测多余字段 `"extra_field"` 会随 `model_validate_json` 静默丢弃——这正是后来加上 `ConfigDict(extra="forbid")` 的原因。）

## 2. JSON Schema 能约束什么，不能约束什么

把模型的输出失败分成三层，最容易看清 JSON Schema 的位置：

| 层次 | 检查什么 | 失败例子 | 谁负责管 |
|---|---|---|---|
| L1 语法层 | 能不能被当成合法 JSON 解析 | Markdown 围栏、散文、未闭合括号、被截断的半截 JSON | 约束解码（`format=schema` / strict）为主，事后 `json.loads` 兜底 |
| L2 结构契约层 | 字段名、类型、必填项、枚举、长度/范围等形状 | 字段名不对、`risk_level` 传 `"High"`、`risk_indicators` 传字符串或对象数组、漏传 `requires_manual_review` | **JSON Schema 的核心地盘** + Pydantic / `jsonschema` 校验 |
| L3 语义业务层 | 内容真不真、判断准不准、逻辑自不自洽 | 把明显高危交易判成 LOW、`summary` 照抄输入、指标是编造的、LOW 却标不需要/需要人工审核自相矛盾 | 业务规则代码、工具查证、交叉校验、评测集、人工审核 |

### 2.1 能约束什么（L1/L2 的机器可判定形状）

1. **数据类型**：`type` 区分 `string` / `integer` / `number` / `boolean` / `array` / `object` / `null`。例如 `requires_manual_review` 必须是 JSON 布尔 `true/false`，而不是字符串 `"yes"`（D74 实测字符串 `"yes"` 能被 Schema 校验拦下）。
2. **必填字段与可选字段**：`required` 列出必须出现的 key，杜绝下游读到 `None`/`KeyError`。
3. **取值集合（枚举）与常量**：`enum` 把 `risk_level` 锁死在 `LOW/MEDIUM/HIGH` 三个字符串上，`const` 锁定固定值。配合约束解码，连大小写错误的 token 序列都在采样时被屏蔽。
4. **数值与字符串的边界、数组形态**：`minimum` / `maximum` / `exclusiveMinimum`、`minLength` / `maxLength`、`pattern`（正则）、`minItems` / `maxItems`、`uniqueItems`，以及数组元素类型 `items`（本例保证 `risk_indicators` 是字符串数组，不会退化成逗号拼接字符串或对象数组）。
5. **对象字段集合（声明了才生效）**：`properties` 声明字段，`additionalProperties: false` 才能禁止多余字段（如 D74 拦截模型幻觉出的 `approve: true`）。**不写 `additionalProperties: false`，Schema 默认允许额外字段**。
6. **嵌套结构与可复用定义**：`$defs` + `$ref` 引用子模型、嵌套对象结构。标准规范还有 `allOf` / `anyOf` / `oneOf` 等组合逻辑，但**推理后端和 API 服务商对 JSON Schema 的支持几乎都是子集**，高级组合关键字、`if/then` 等很多在约束解码器里不生效或不被接受，使用前必须实测。

另外明确一点：**`description` 不是硬约束**。`description` 只是写给模型看的提示文本，不改变“哪些 JSON 值算合法”的集合——在 `description` 里写 “Do not invent missing evidence”，编造的字符串依然 100% 符合 schema。

### 2.2 不能约束什么（L3 语义层，以及 Schema 自身的盲区）

1. **内容的事实性与判断准确性（最核心局限）**：
   - 模型把这笔 98000 元交易判成 `LOW`、`HIGH` 或 `MEDIUM`，三个值都合法，Schema 完全等价对待。
   - `risk_indicators` 里的字符串是不是模型编造的（比如写“账户命中制裁名单”，但输入里根本没有），只要元素是 `str` 就能通过。
   - 结论：Schema 保证 `risk_indicators` 是“字符串列表”，不保证列表里是“真实证据”。
2. **字符串是否有实际语义（空白、占位符、照抄）**：
   - `minLength: 1` 只数原始字符数，`" "` 能过。要拦纯空白，得在 Pydantic 加 `field_validator`（`strip()` 后判空，参考 `TaskSchema` 的 `not_blank`），或靠正则 `pattern`（前提后端支持正则约束）。
   - `summary` 照抄输入、`risk_indicators` 只写 `["ok"]` 这类敷衍但合法的值，Schema 无法识别。
3. **跨字段业务不变量与复杂条件逻辑**：
   - 例如「当 `risk_level == "HIGH"` 时 `requires_manual_review` 必须为 `true`」「`risk_level == "LOW"` 时 `risk_indicators` 可以为空，HIGH 时至少给 1 条」。实测 `LOW` + `requires_manual_review: true` 直接通过校验。
   - 标准 JSON Schema 虽有 `if/then` / `dependentSchemas` 能表达一部分跨字段条件，但很多约束解码后端不支持这类关键字，复杂业务规则放到 Python 校验器或业务代码里做更可靠。
4. **业务术语的阈值与口径定义**：
   - Schema 知道有 `LOW/MEDIUM/HIGH` 三个标签，却不知道“金额 > 50000 且无历史记录算 HIGH”。它只定义标签的拼写，不定义标签背后的业务规则——阈值口径必须靠规则代码或外部工具查询（D74）注入上下文。
5. **未开启严格模式时的多余字段（及不同校验器的行为差异）**：
   - 不写 `additionalProperties: false` 时，JSON Schema 标准允许额外字段；同时 Pydantic 默认 `extra="ignore"` 会把多余字段**静默丢弃**（本模型初版实测 `extra_field` 校验后直接消失），而标准 `jsonschema` 库校验 dict 时则会保留。本模型现已加 `extra="forbid"` 同时收紧解码 schema 和 Pydantic 校验（与 `TaskSchema` 一致），让“提示给模型的契约”和“事后校验的尺子”保持同一把 Fail Fast 的尺。若只改 Pydantic 不配 `extra="forbid"`，就会出现解码器放行额外字段、事后校验又默许的缝隙。
6. **解码器不支持关键字 / 运行期截断 / 假支持**：
   - 推理端对 `format`（如 `date-time`、邮箱格式）、复杂正则、`if/then` 的支持不一；某些平台传了 `response_format` 也根本不做约束解码（`note/structured_output.md` 实测本项目配置的 MiniMax 端点 `response_format` 形同虚设，HTTP 200 但输出散文）。所以**“HTTP 200”或“传了 schema 参数”都不能当作格式有保障的证据**，事后校验永远不可省。
   - 即使解码文法完全正确，若生成到一半撞上 `num_predict` / `max_tokens` 上限（`done_reason="length"`）或超时断流，拿到的仍是不完整结果——不能把“HTTP 请求成功返回了 200 + content 非空”当成完整结果。本实验 `generate_assessment` 已显式检查 `done_reason == "stop"` 并在非 `stop` 时抛 `RuntimeError`；换成其他平台时对应检查 `finish_reason`（注意有些平台正常结束是 `"stop"`、截断是 `"length"`，取值口径要看文档）。

## 3. 为什么 JSON Schema 可以提高 Agent 稳定性？

先纠正一个直觉误区：**JSON Schema 提高的是“结构与流程的稳定性”，不是“模型判断正确率”的充分保证。** 它让 Agent 的每一步输出变成一个边界清晰、可预期、可拒收的契约对象，从而把整个 Agent 状态机的可靠性抬上一个台阶。具体体现在以下 6 个方面：

### 3.1 消除解析歧义：让 Agent 的状态转移基于确定字段，而不是自然语言理解

Agent 本质是一个循环状态机：`观察 → 推理/生成 → 解析决策 → 路由到工具/子节点/终止 → 再观察`。

- **没有 Schema 时**，解析决策这一步靠的是正则、字符串包含匹配或再调一次模型。本实验对照组里，同一个模型同一笔交易，不给 `format=schema` 就能产出 Markdown 报告（B）、自定义嵌套 JSON（C）、带围栏且结构错位的 JSON（D）。下游写 `if "高风险" in text` 或 `data["risk_level"]` 都在裸奔——模型今天写「高风险」，明天写 `High`，后天写 `Suspicious Transaction`（B 组真实出现了这个词），分支判断就失效了。
- **有了 Schema 并配合约束解码**，下游拿到的是类型确定的 Python 对象：`assessment.risk_level` 只可能是 `RiskLevel.LOW/MEDIUM/HIGH` 三种之一，`assessment.requires_manual_review` 一定是 `bool`。路由代码就是干净的枚举匹配或布尔分支，**控制流从“猜模型说了什么”变成“读契约字段”**。D73 里 Prompt 反复强调「四选一」模型都照列四个选项；D75 里 `enum` + `format=schema` 直接让非三选一的输出在解码时无法产生。

### 3.2 生成前收敛 + 生成后拦截，双层降低错误率与重试代价

单靠「Prompt 里写 schema」（如 `note/structured_output.md` 里的软约束方案）只是**求模型别写错**，错了之后只能抛异常重来。JSON Schema 作为 `format` 传给支持它的推理后端时，有两道防线：

1. **生成前（约束解码）**：把 schema 编译成文法，在每个 token 位置只放行能组成合法结构的候选 token——模型想输出 ```` ```json ```` 围栏或漏掉必填括号都难（概率被文法直接置零），把 L1/L2 格式错误率压到极低，减少重试带来的延迟和 token 成本。
2. **生成后（硬校验）**：`RiskAssessment.model_validate_json(raw_json)` 用同一份 Pydantic 模型做最终裁决，兜住后端文法不支持的高级约束、截断、网络脏数据等残余风险。`note/structured_output.md` 说的“一份 schema，两个角色”在这里升级为：**一份 Pydantic 模型同时驱动解码文法、提示说明和运行时校验，三者不会漂移**。

### 3.3 把“静默错误传播”变成“当场显式失败”，保护下游与外部世界

Agent 最危险的不是报错退出，而是**带着错数据继续跑**：
- 自由文本场景下，模型没按格式返回等级，解析兜底给个默认 `None` 或 `"LOW"`，Agent 可能直接把一笔高危交易自动放行；或者字段类型错了（金额传成 `"98k"` 字符串），到计算节点才炸，甚至根本没炸而是算出一个错值继续调下一个工具。
- 有 JSON Schema 契约后，不合规的输出在**进入业务逻辑或触发工具之前**就被 `ValidationError` 拦下，异常类型明确、出错字段定位精确（`errors()[0]["loc"]` 直接指出是哪个字段错了）。
- Agent Runtime 拿到这个明确的失败信号后，可以执行确定的容错策略：把 `ValidationError` 的具体信息拼进上下文**带错重试（如最多 2 次）**、切换更强的模型、或直接路由到人工兜底队列（fail-safe）。对比 D74 的工具调用校验：在宿主执行函数前用 Schema 拦截 `approve: true` 这类越权注入参数，避免非法请求变成真实副作用——**Schema 是 Agent 从“想”到“做”之间的安全闸门**。

### 3.4 固定模块间接口契约，降低多步链路与模型/Prompt 迭代的耦合

多步 Agent 里，节点 A 的输出往往是节点 B 的输入（比如本实验的 `RiskAssessment` 交给后面的「人工审核工单生成器」或「处置策略分支」）。
- 字段类型被 `items: {"type": "string"}` 等约束固定后，`risk_indicators` 不会今天给 `["金额异常"]`、明天给 `{"amount": "异常"}`、后天给 `"金额异常; 状态异常"`。下游节点的解析代码只需写一次，可以用类型检查器（mypy）和单测静态兜底。
- 想换 Prompt（如 D73 的 v1 → v2 调整风控话术）、换模型版本或调温度时，只要 Schema 不变，上下游模块的接口就不变。契约演进的边界清晰：改字段是 breaking change（改 Schema 版本），改 Prompt 是内部实现优化。

### 3.5 稳定承载 Human-in-the-loop 与最小权限控制

本实验风控场景里，`requires_manual_review` 和 `risk_level` 是给程序做处置路由用的安全字段。
- 如果用自然语言输出，让模型写一段“建议人工进一步关注”的模糊措辞，程序很难稳定识别这次到底要不要拦下来给人看。
- Schema 强制 `requires_manual_review` 必须是一个显式布尔值且不允许缺省，Agent 就能稳定执行铁律：`requires_manual_review is True`（或 `risk_level == HIGH`）→ 强制暂停自动执行、转人工确认；模型漏写这个字段会被校验直接拒掉，而不是默认当成 `False` 放行。这与 D74「高危写操作必须插人工确认断点」的原则直接衔接。

### 3.6 可离线测试、可归因调试，让稳定性可以被度量和持续提升

- **离线可测**：契约本身和 Python 模型的匹配不需要模型在线就能测。`tests/test_risk_assessment.py` 用 50 个确定性用例验证字段必填、枚举边界、空串拒绝、多余字段拒绝与 `additionalProperties: false` 导出，改动 Schema 后几毫秒就能发现回归。
- **失败可归因**：有了 Schema 这道明确分界线，badcase 可以被干净地拆成两类——
  - **契约类失败**（抛 `ValidationError` / 解析失败）：说明解码约束没开、后端不支持某关键字、或发生截断，改工程参数即可，不用去玄学调 Prompt。
  - **契约内的语义失败**（Schema 校验全过，但如 1.4 那样 `summary` 照抄输入、或风险判级不合理）：明确知道问题出在模型能力、Prompt 指令或缺少外部业务数据（该调工具查历史基线了），进而用评测集（如不同金额/状态的交易样本）量化判断准确率，而不是靠肉眼看两条输出感觉“好像变好了”。

一句话总结本实验：**JSON Schema 负责把“模型偶尔说人话、偶尔说胡话”的输出收敛成“程序永远能解析、解析不了必报警”的接口报文；至于报文里的风险结论对不对，仍要靠工具查证、业务规则校验和人工审核来兜底。**
