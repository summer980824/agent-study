# D77 - LLM 阶段周复盘

## 1. 本周完成情况
- D71:FP16 与量化模型推理对比
实验量化模型用来节省显存但可能降低回答质量
- D72:LLM 推理延迟与吞吐量测试
实验了不同量化模型的表现，和分析了优化方案的权衡
- D73:Prompt 模板化与版本管理
学习prompt版本管理
- D74:Tool Calling 实践、参数 JSON Schema 校验
学习tool calling的生命周期，实现加入schema校验的多轮循环
- D75:Pydantic Structured Generation、异常处理
用Pydantic model规定llm返回的schema,并处理异常
- D76:LLM 失败案例集、Loader 与实验记录
实验hallucination，format error和instruction_failure三种失败案例

## 2. 本周最重要的三个收获
1.学到了量化模型优化的方案
2.Tool calling的生命周期与其管理
3.学习工程上如何处理业务中llm调用的异常

## 3. 目前有疑问的内容
1.幻觉的解决方案似乎还不是很明确，需要根据不同模型来调试，那就意味着生产环境的模型是无法切换的，或者每升级一次模型，就要整个方案重做一遍？
2.目前测试用的qwen2.5:0.5b-instruct-q8_0回答不是很理想，后续是否升级成更大的模型？

## 4. 本周遇到的主要问题
- 问题：能识别失败案例，但还没有形成自动化评估流程。
- 后续改进：在实践中学习实际案例的解决方案。

## 5. 下周学习重点
1.开源模型对比
2.LLM微调
