# Knowledge Agent

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen.svg)](#三运行方式)
[![MCP](https://img.shields.io/badge/MCP-stdio%20%2B%20JSON--RPC-8b5cf6.svg)](mcp_server.py)

面向企业内部知识库的问答 Agent：混合检索保证召回质量，工具调用保证可扩展，答案附引用以便溯源。
核心链路零外部依赖，标准库即可跑通；Embedding、向量库与模型均按接口组织，可平滑替换。

## 一、它解决什么问题

大模型的知识来自训练数据，不知道企业内部的最新资料。RAG（检索增强生成）的思路是：
**先从知识库检索相关资料，再把资料连同问题一起交给模型回答**，从而做到有据可依、可溯源、减少幻觉。

Agent 则在 RAG 之上加一层"自主决策"：理解问题 → 决定调用什么工具 → 执行检索 → 观察结果 → 生成并校验答案。

## 二、目录与流程对应

![链路架构：切分 → 双路召回 → 融合门槛 → 生成校验](docs/knowledge-agent-flow.svg)

```
knowledge-agent/
├── data/knowledge.md      # 示例知识库（企业 FAQ 语料）
├── ingest.py             # ① 文档加载 + 切分（Chunking）
├── vectorstore.py        # ② 向量化 + 混合检索（语义 + 关键词 + RRF 融合）
├── generator.py          # ③ 上下文增强生成 + 引用溯源 + 拒答策略
├── agent.py              # ④ Agent 编排：Reason → Act → Observe → Reflect 循环
├── main.py               # 入口：建库 + 问答演示
├── mcp_server.py         # ⑤ MCP Server：把检索/问答注册成工具（stdio + JSON-RPC）
├── mcp_client_demo.py    # ⑥ MCP Client：握手 → 列工具 → 调用验证
├── function_call_demo.py # ⑦ Function Calling：tools 定义 → tool_calls → 执行 → 回填
└── requirements.txt      # 升级到生产组件的可选依赖
```

数据流：

```
文档 → 切分成 chunk → 向量化入库 → 用户提问 → 混合检索召回片段
     → 拼进 Prompt → 模型生成答案 → 校验依据/引用 → 输出
```

## 三、运行方式

环境无第三方依赖，直接运行：

```bash
cd knowledge-agent
python3 main.py              # 跑内置 4 个演示问题
python3 main.py --interactive   # 交互问答，输入 q 退出
python3 mcp_client_demo.py   # MCP 接入验证：握手、列工具、调工具、参数校验
python3 function_call_demo.py   # Function Calling：工具声明 → 调用意图 → 执行 → 回填
```

内置演示覆盖三种情况：
- 精确命中（年假申请）
- 近义用词命中（差旅报销）
- 知识库无依据 → 拒答（办公地址）
- 英文产品名检索（CloudCare）

### 实际运行效果

`python3 main.py`：Agent 轨迹、命中与无依据拒答

![main.py 运行输出](docs/screenshots/demo-qa.png)

`python3 mcp_client_demo.py`：握手 → 列工具 → 调工具 → 参数校验

![MCP 接入验证](docs/screenshots/demo-mcp.png)

`python3 function_call_demo.py`：模型只给调用意图，应用执行并回填，含参数错误自愈

![Function Calling 闭环](docs/screenshots/demo-function-call.png)

编排流程的可视化版本见 [agent-flow.html](agent-flow.html)，浏览器直接打开。

## 四、逐个模块读什么

### 1. `ingest.py`：文档怎么切块
- `Chunk` 数据结构：内容 + 来源 + 小节，为回答时溯源做准备。
- `split_by_section`：按标题切分。
- `chunk_text`：按句子组装成固定长度块，块间保留 overlap（重叠）。
- **思考点**：chunk 太大噪声多、太小语义断；overlap 防止一句话被切断。生产环境按 token 数切分。

### 2. `vectorstore.py`：检索怎么做到又准又全
- `HashEmbedder`：演示用的词频哈希向量器，**不是真实语义向量**；注释里给了换成 bge-m3 的接口。
- 哈希用 `zlib.crc32` 而非内置 `hash()`：后者每进程加盐，会导致同一文档在不同进程里向量不同、检索结果不可复现。
- `BM25Index`：关键词精确匹配。
- `rrf_fuse`：两路结果按排名融合（RRF），避免量纲不一致。
- `hybrid_search`：相关性门槛，召回不足时返回空，交给上层拒答。
- **思考点**：向量检索懂近义但容易漏专有名词；关键词反之；混合检索互补。

### 3. `generator.py`：怎么生成不瞎编的答案
- `PROMPT_TEMPLATE`：约束模型"只依据参考资料回答，无依据就拒答，末尾标引用"。
- `LLMAdapter`：模型适配层，默认本地回退；`call_real` 里留了接 Ollama 的注释示例。
- `Answer`：答案文本 + 引用来源 + 完整 Prompt，便于复盘。

### 4. `agent.py`：Agent 的决策循环
- `KnowledgeTool`：把检索封装成可被 Agent 调用的工具。
- `RAGAgent.run`：Reason（判断是否检索）→ Act（调用工具）→ Observe（拿结果）→ Generate → Reflect（校验依据）。
- `AgentTrace`：记录每一步，方便看清 Agent 内部在做什么。
- **注意**：`_needs_retrieval` 恒为 True，Reflect 只写日志不重检，所以这是一条线性链路，不是完整的 ReAct 循环。
- **对应生产**：用 LangGraph 把这些节点串成状态图；工具可扩展为联网搜索、数据库查询、计算器等。

### 5. `mcp_server.py`：怎么把能力变成"工具"
- `TOOLS` 注册表：`name` + `description` + `inputSchema`，其中 description 决定模型会不会选中它。
- `validate_arguments`：必填、类型、数值上下界、未知字段、默认值填充。
- 错误分层：参数错误返回 `isError: true`（让模型改参数后重试），未知工具返回 JSON-RPC `-32602`。
- 三个易踩的坑：stdout 只能输出协议消息（日志走 stderr）、每条消息必须按行 flush、notification 不能回包。

### 6. `mcp_client_demo.py`：怎么验证接入是通的
- 走完整链路：握手 → 发 `notifications/initialized` → 列工具 → 调工具 → 非法参数与未知工具。
- **为什么用标准库手写**：本机 Python 3.9，官方 MCP SDK 要求 3.10+；换 SDK 时工具实现与 schema 都不用改。

### 7. `function_call_demo.py`：模型怎么"决定调用工具"
- 工具定义直接复用 MCP 的 `inputSchema`，转换成 OpenAI 兼容的 `tools` 格式。
- 两轮结构：第一轮模型只返回 `tool_calls`（工具名 + JSON 参数），应用校验并执行；结果作为 `role=tool` 消息回填，第二轮模型才给最终答案。
- 错误回填：参数越界时把错误文本回填给"模型"，它读到后修正参数重试——这就是 Function Calling 的自愈能力。
- `MAX_STEPS` 防死循环；本地无模型时用规则化 Planner 代替，接 Ollama 只替换 `plan()`。


## 五、后续演进路线

1. **换真实 Embedding**：把 `HashEmbedder` 换成 `bge-m3`，向量库存 FAISS / Chroma。
2. **接本地大模型**：安装 Ollama，拉 Qwen2.5 / Llama，实现 `call_real`。
3. **加 rerank**：召回后用 reranker 模型重排序，提升 Top-K 准确率。
4. **加 Agent 工具**：除知识库外，再接一个计算器或联网搜索工具，体现 Function Call。
5. **工程化**：FastAPI 包问答接口 + Docker 打包；建一套评测问题集，统计召回命中率、回答正确率、引用溯源率。
6. **沉淀决策记录**：记录每一步选型理由与优化前后的指标对比，便于复盘与回滚。

## 六、可以继续扩展的方向

- 往 `data/knowledge.md` 里加一段你自己熟悉的业务文档，观察检索是否命中。
- 调 `chunk_text` 的 `max_chars` / `overlap`，对比召回和回答的变化。
- 把哈希向量器替换成真实 Embedding，感受语义检索和词频向量的差别。
- 给 Agent 再加一个"计算工具"（比如算报销总额），跑通一次多工具调用。
