# AI大模型RAG与智能体开发_Agent项目：学习梳理与面试讲法

> **项目一句话**：一个面向“扫地/扫拖机器人智能客服”的 **Streamlit 聊天应用**，后端用 **LangChain/LangGraph 风格的 ReAct Agent（工具调用）+ Chroma 向量库 RAG（知识检索总结）+ 运行时中间件动态切换提示词（报告模式）**，同时演示“外部业务数据（CSV）注入生成个性化报告”的典型 Agent 玩法。

---

## 1. 先记住的整体框架

### 1.1 分层结构（从 UI 到能力层）

- **UI 层**
  - `app.py`：Streamlit 聊天页面（接收用户输入 → 流式输出模型回复）
- **Agent 编排层（ReAct + 工具 + 中间件）**
  - `agent/react_agent.py`：创建 Agent、注册工具、注册 middleware、提供 `execute_stream()`
  - `agent/tools/agent_tools.py`：工具集合（RAG 检索、天气/用户信息、外部数据查询、报告上下文触发）
  - `agent/tools/middleware.py`：工具监控 + 模型调用前日志 + **动态提示词切换**
- **RAG 服务层**
  - `rag/rag_service.py`：检索 docs → 拼 context → 用提示词 + 模型总结输出
  - `rag/vector_store.py`：Chroma 向量库、文本切分、加载知识库文件、去重（MD5）
- **模型工厂层**
  - `model/factory.py`：`ChatTongyi`（通义/Qwen）+ `DashScopeEmbeddings`（embedding）
- **配置/提示词/工具函数层**
  - `config/*.yml`：模型名、向量库参数、prompt 路径、外部数据路径
  - `prompts/*.txt`：系统主提示词 / RAG 总结提示词 / 报告写作提示词
  - `utils/*.py`：路径、日志、prompt 加载、文件加载与 MD5

### 1.2 关键运行时链路（最核心要会讲）

用户在网页输入一句话后：

1. `app.py` 调用 `ReactAgent.execute_stream(prompt)`
2. `ReactAgent` 内部 `create_agent(...)` 得到一个支持 **stream + tool calling** 的智能体
3. Agent 根据系统提示词（ReAct 规则）决定：
   - 直接回答，或
   - 调用某个工具（比如 `rag_summarize` / `fetch_external_data`）
4. 工具执行会被 `middleware.monitor_tool` 包起来：
   - 记录调用日志
   - 如果调用的是 `fill_context_for_report`，写入 `runtime.context["report"]=True`
5. 下一次生成系统提示词前，`middleware.report_prompt_switch` 读取 `runtime.context["report"]`：
   - `False` → 使用 `prompts/main_prompt.txt`
   - `True` → 切换为 `prompts/report_prompt.txt`（进入“报告写作模式”）
6. 若走 RAG：`rag_summarize` → `RagSummarizeService.rag_summarize()` → retriever 从 Chroma 拿 topK 文档 → 用 `prompts/rag_summarize.txt` 做严格基于资料的总结

---

## 2. 目录与关键文件速查（背下来就能讲清楚）

### 2.1 入口与主流程

- `app.py`
  - Streamlit chat UI
  - 关键点：`ReactAgent().execute_stream()` 流式输出（逐字符 sleep 用于展示“打字机效果”）
- `agent/react_agent.py`
  - **Agent 初始化**：`create_agent(model=chat_model, system_prompt=..., tools=[...], middleware=[...])`
  - **运行时上下文**：`context={"report": False}`（用于提示词切换）

### 2.2 工具（Tools）

`agent/tools/agent_tools.py`：

- `rag_summarize(query)`：走 RAG 检索总结（核心“知识库问答”能力）
- `get_weather(city)`：示例工具（返回固定文本，便于演示工具调用）
- `get_user_location()` / `get_user_id()` / `get_current_month()`：示例工具（随机返回）
- `fetch_external_data(user_id, month)`：读 `data/external/records.csv`，返回该用户当月记录
- `fill_context_for_report()`：**不做业务，只作为“触发报告模式”的开关工具**（真正开关逻辑在 middleware）

> 面试讲法：这些工具把“LLM 不擅长/不可信”的部分外包出去（检索、外部数据、确定性能力），模型只负责决策与生成。

### 2.3 中间件（Middleware）

`agent/tools/middleware.py`：

- `monitor_tool`：工具调用监控；并在 `fill_context_for_report` 时写入 `runtime.context["report"]=True`
- `log_before_model`：每次调用模型前打印消息条数和最后一条消息内容
- `report_prompt_switch`：**动态提示词切换**（核心亮点）

> 面试讲法：这是“运行时控制面板”，把 *可观测性*（日志/监控）和 *策略切换*（prompt routing）从业务逻辑中解耦。

### 2.4 RAG

- `rag/vector_store.py`
  - `Chroma(collection_name, embedding_function, persist_directory)`
  - `RecursiveCharacterTextSplitter(chunk_size, chunk_overlap, separators)`
  - `load_document()`：从 `data/` 里读取 `txt/pdf` → 切分 → 写入 Chroma
  - **MD5 去重**：把已入库文件 md5 记在 `md5.text`，避免重复导入
- `rag/rag_service.py`
  - `retriever.invoke(query)` 拿 docs
  - 拼成 `context`（带 metadata）
  - 用 `prompts/rag_summarize.txt` + `chat_model` + `StrOutputParser()` 输出最终总结

### 2.5 配置与提示词

- `config/rag.yml`
  - `chat_model_name: qwen3-max`
  - `embedding_model_name: text-embedding-v4`
- `config/chroma.yml`
  - `persist_directory: chroma_db`
  - `k: 3`
  - `data_path: data`
  - `chunk_size/chunk_overlap/separators`
  - `allow_knowledge_file_type: ["txt", "pdf"]`
- `config/prompts.yml`
  - 三份 prompt 路径：主 prompt、RAG prompt、报告 prompt
- `prompts/main_prompt.txt`
  - 强约束：ReAct 流程、工具选择规则、报告场景必须按固定步骤调用工具
- `prompts/rag_summarize.txt`
  - 强约束：必须完全基于参考资料回答（不编造）
- `prompts/report_prompt.txt`
  - 强约束：输出 Markdown 报告（标题固定）

---

## 3. 两条最重要能力链路（你要能口述）

### 3.1 日常客服问答（知识库 RAG）

- 用户问：比如“扫地机器人迷路怎么办？”
- Agent 判断：需要专业资料 → 调 `rag_summarize(query="迷路")`
- `VectorStoreService.get_retriever()` 从 `chroma_db` 检索 topK
- `RagSummarizeService` 把 docs 拼进 `context`，用 `rag_summarize.txt` 让模型“只基于资料总结”
- 输出：一段简洁、客观的中文答案

### 3.2 个性化使用报告（外部数据 + 动态 Prompt Routing）

- 用户问：“给我生成我的使用报告”
- 主 prompt 强制要求固定步骤（可视为“流程编排规范”）：
  1) `get_user_id()`
  2) `get_current_month()`
  3) `fill_context_for_report()`（关键：触发 `runtime.context["report"]=True`）
  4) `fetch_external_data(user_id, month)`（从 CSV 取该用户当月记录）
- 一旦 `report=True`：`report_prompt_switch` 会把系统提示词切换为 `report_prompt.txt`，模型进入“报告写作模式”，输出 Markdown 报告与建议

> 面试讲法：这是一个“轻量级 Prompt Router / 状态机”。用 runtime context 让 Agent 在一个会话里切换“客服模式”和“报告写作模式”。

---

## 4. 数据与知识库是什么

### 4.1 知识库文件

- 目录：`data/`
- 示例：`选购指南.txt`、`维护保养.txt`、`故障排除.txt`、`扫拖一体机器人100问.txt` 等
- 这些会被 `vector_store.load_document()` 切分入库到 `chroma_db`

### 4.2 外部业务数据（个性化报告）

- `data/external/records.csv`
- 字段：用户ID、特征、清洁效率、耗材、对比、时间（YYYY-MM）
- `fetch_external_data()` 解析成内存 dict：`external_data[user_id][month] -> {...}`

---

## 5. 如何跑起来（学习建议）

> 仓库未包含 `requirements.txt/pyproject.toml`，依赖需要你自行补齐。

### 5.1 关键三方库（按功能记忆）

- **UI**：`streamlit`
- **Agent/链路编排**：`langchain`, `langgraph`（以及 agent/middleware 相关包）
- **向量库**：`langchain-chroma`, `chromadb`
- **文档加载/切分**：`langchain-text-splitters`, `pypdf`（若加载 PDF）
- **通义模型**：`langchain-community`（含 `ChatTongyi`, `DashScopeEmbeddings`）

### 5.2 API Key（通义/百炼 DashScope）

`model/factory.py` 使用 `ChatTongyi` + `DashScopeEmbeddings`，通常需要环境变量 `DASHSCOPE_API_KEY`（按你本机方式配置即可）。

### 5.3 建议运行顺序（学习版）

1. **首次构建知识库（向量入库）**：运行 `rag/vector_store.py` 的 `vs.load_document()`（把 `data/` 下 txt/pdf 写入 `chroma_db`）
2. **启动 Web**：`streamlit run app.py`
3. 在页面测试两类问题：
   - 知识库问答：触发 `rag_summarize`
   - 报告生成：触发 “固定工具链 + prompt 切换”

---

## 6. 面试讲法模板（可直接背）

### 6.1 30 秒电梯陈述

- 我做了一个扫地机器人智能客服 Agent：前端 Streamlit，后端基于 LangChain 的 ReAct Agent，实现工具调用与流式对话。
- 核心是两条能力：RAG 知识库问答（Chroma + embedding 检索 + 严格基于资料总结）与个性化使用报告（外部 CSV 数据查询 + 运行时动态切换提示词进入报告模式）。
- 工程上做了可观测与可扩展：工具调用监控、中间件日志、配置与提示词解耦、知识库加载去重（MD5）。

### 6.2 建议重点强调的亮点

- **动态 Prompt Routing**：用 runtime context + middleware 做状态切换，让同一个 agent 在不同意图下切换系统提示词
- **工具编排强约束**：主 prompt 中强制报告场景的工具调用顺序，降低模型乱调用工具风险
- **RAG 合规与可靠性**：RAG prompt 明确“只能基于资料总结，不编造”
- **入库工程细节**：切分参数可配置、支持 txt/pdf、MD5 去重避免重复入库

---

## 7. 学习顺序（最快掌握）

- **第一遍（2 小时，跑通 + 画图）**
  - 读 `app.py` → `agent/react_agent.py` → `agent/tools/middleware.py`
  - 目标：能口述“为什么会切换到报告提示词”
- **第二遍（半天，理解 RAG）**
  - 读 `rag/vector_store.py` → `rag/rag_service.py` → `prompts/rag_summarize.txt`
  - 目标：能口述“检索—拼 context—总结”的链路，以及如何避免幻觉
- **第三遍（半天，做面试升级点）**
  - 选 1 个可落地的改进（下节清单），做成你的“扩展版本”

---

## 8. 可扩展/可改进点清单（用于“我后续优化了…”）

- **依赖与工程化**：补 `requirements.txt` / `pyproject.toml`，写 README（运行方式、API Key、向量库初始化）
- **工具更真实**：`get_weather/get_user_id/get_current_month` 当前是随机/固定返回，可替换为真实 API/数据库
- **RAG 质量**：加入 rerank、多 query 扩展、引用来源（返回文档片段与文件名/页码）
- **安全与稳定**：工具入参校验、异常兜底策略、日志脱敏
- **评测**：准备 FAQ 与报告样例，做离线评测（命中率、事实一致性、报告结构质量）

---

## 9. 关键代码定位（复习用）

- **UI 入口**：`app.py`
- **Agent 创建与流式输出**：`agent/react_agent.py`
- **工具定义**：`agent/tools/agent_tools.py`
- **中间件（监控/日志/动态提示词）**：`agent/tools/middleware.py`
- **RAG 服务**：`rag/rag_service.py`
- **向量库与入库**：`rag/vector_store.py`
- **模型工厂（通义/Qwen + embedding）**：`model/factory.py`
- **配置读取**：`utils/config_handler.py`
- **prompt 读取**：`utils/prompt_loader.py`
- **知识文件加载/MD5**：`utils/file_handler.py`
- **外部数据样例**：`data/external/records.csv`

