# 🧳 智游浙江 · AI 旅游行程规划助手

基于 **LangChain + Streamlit + DeepSeek（对话） + 通义千问（向量）** 构建的浙江旅游智能助手，支持**攻略问答**与**多日行程规划**两大能力。项目复用了原「扫地机器人智能客服」的整套 RAG + ReAct Agent 架构，替换为旅游业务场景。

## 功能特性

- 📖 **攻略问答**：基于 FAISS 向量知识库（8 个浙江城市攻略），回答景点、美食、交通、季节、注意事项等专业问题
- 🗺️ **行程规划**：用户提出"帮我规划杭州3日游"，Agent 自动编排工具调用（查景点/酒店/月份），动态切换提示词，生成结构化 Markdown 行程单（含行程总览、每日安排、交通、住宿、美食、预算、注意事项）
- 🛠️ **工具调用中间件**：`wrap_tool_call` 监控日志、`before_model` 模型调用日志、`dynamic_prompt` 按场景动态切换提示词
- 🧹 **知识库增量管理**：文件 MD5 去重，新增/修改文档后自动增量入库
- 🛟 **检索自动兜底**：向量检索不可用时自动切换本地关键词检索，避免百炼欠费或网络异常中断整个助手
- 💬 **Streamlit 界面**：简洁对话式界面，直接在输入框描述城市/天数/人数等需求即可，中间思考过程折叠展示
- 📊 **RAG 检索评测**：20 道人工标注回归题，直接评估 FAISS top-k 证据命中率、MRR 与失败案例

## 技术架构

```
用户输入
   │
   ▼
Streamlit 界面 (app.py)
   │
   ▼
ReactAgent (agent/react_agent.py) —— ReAct 思考循环
   │
   ├── 工具 (agent/tools/agent_tools.py)
   │     ├── search_attraction     → RAG 知识库检索（rag/）
   │     ├── fetch_attractions     → 景点数据（data/external/attractions.csv）
   │     ├── fetch_hotels          → 酒店数据（data/external/hotels.csv）
         │     ├── get_current_month     → 当前月份（真实系统日期）
   │     └── fill_context_for_itinerary → 注入行程场景上下文
   │
   ├── 中间件 (agent/tools/middleware.py)
   │     ├── monitor_tool          → 工具调用监控日志
   │     ├── log_before_model      → 调模型前日志
   │     └── itinerary_prompt_switch → 行程场景动态切换提示词
   │
   └── 模型 (model/factory.py)
         ├── ChatDeepSeek（deepseek-chat）对话模型
         └── DashScopeEmbeddings（text-embedding-v4）向量模型

RAG 链路 (rag/)
   ├── vector_store.py —— FAISS 向量库构建/加载/增量更新
   └── rag_service.py  —— 检索 + 提示词 + 模型 总结链路
```

## 目录结构

```
AI旅游助手/
├── app.py                  # Streamlit 主界面
├── agent/
│   ├── react_agent.py      # ReAct Agent 封装
│   └── tools/
│       ├── agent_tools.py  # 7 个业务工具
│       └── middleware.py   # 中间件（监控/日志/提示词切换）
├── rag/
│   ├── vector_store.py     # FAISS 向量库
│   └── rag_service.py      # RAG 检索总结服务
├── model/factory.py        # 模型工厂（DeepSeek 对话 + 通义向量）
├── config/                 # YAML 配置（模型/索引/提示词/数据路径）
├── prompts/                # 提示词（主提示词/RAG/行程单）
├── data/
│   ├── *旅游攻略.txt        # 8 个浙江城市攻略知识库
│   └── external/           # 景点/酒店外部数据（CSV）
├── faiss_index/            # FAISS 索引（已构建）
├── utils/                  # 配置/文件/日志/路径/提示词加载工具
├── logs/                   # 按天运行日志
├── eval/                   # RAG 检索评测集、脚本与结果
└── samples/                # 示例输出
```

## 快速开始（给新用户）

1. 克隆仓库并进入目录：

   ```bash
   git clone https://github.com/maoyifan-123/travle-assistant.git
   cd travle-assistant
   ```

2. 安装依赖（需要 Python 3.12 和 [uv](https://docs.astral.sh/uv/)）：

   ```bash
   uv sync
   ```

3. 配置密钥：复制 `.env.example` 为 `.env`，填入 DeepSeek 的 `DEEPSEEK_API_KEY`；如需语义向量检索，再填入阿里云百炼（DashScope）的 `DASHSCOPE_API_KEY`。即使向量检索不可用，系统也会自动使用本地关键词检索。

4. 首次运行前重建 FAISS 向量索引（索引文件不提交到仓库）：

   ```bash
   uv run python -c "import sys; sys.path.insert(0,'.'); from rag.vector_store import VectorStoreService; VectorStoreService().load_document()"
   ```

5. 启动应用：

   ```bash
   uv run streamlit run app.py
   ```

6. 浏览器打开 Streamlit 页面，在输入框描述需求（如"帮我规划杭州3日游"）即可体验。

## 支持的城市

杭州、宁波、温州、绍兴、嘉兴、湖州、金华、舟山（可在 `agent_tools.py` 的 `cities` 中扩展）。

## 自定义知识库

1. 将攻略文档（txt/pdf）放入 `data/`，格式参考现有 `*旅游攻略.txt`（建议用【章节】标题分节，便于分片检索）；
2. 重建/增量更新索引（自动 MD5 去重，只处理新增文档）：

   ```powershell
   & D:\my_project\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'.'); from rag.vector_store import VectorStoreService; VectorStoreService().load_document()"
   ```

3. 更新 `data/external/attractions.csv`、`hotels.csv` 可扩展景点/酒店数据。

## RAG 检索评测

项目在 `eval/` 下提供了一套 20 题的检索回归评测集，直接绕过生成模型检查 FAISS top-k 是否命中目标文档和关键证据。

```powershell
D:\my_project\.venv\Scripts\python.exe eval\evaluate.py --k 3
```

当前基线为 **Evidence Hit@3 95%（19/20）、MRR@3 0.90**。评测口径、失败案例和结果文件说明见 `eval/README.md`。

## 注意事项

- **外部服务**：当前月份取自系统真实日期；未接入实时天气 API（如需可接入高德/和风天气等 API）；出发城市以用户输入为准；
- **模型费用**：每次问答都会调用 DeepSeek 对话模型，向量检索使用通义 embedding，注意 API 调用成本；
- **知识库内容**：当前攻略为示例生成内容，建议替换为更权威、更详实的公开资料（注意版权）；
- 本项目的 Agent 编排、中间件、RAG 架构思路可横向复用到其他垂直领域（客服、工单、报告生成等）。
