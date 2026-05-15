# CodeAtlas 项目快速学习与维护计划

## 目标

用 5 到 7 天把项目理解到可以独立做中小型修改的程度。学习完成后应能做到：

- 能在本地跑通后端、前端、文档生成和 RAG 问答主流程。
- 能解释一次文档生成请求从前端到后端再到 `.wikis` 输出的完整链路。
- 能定位 API、Agent、Prompt、RAG、前端页面和配置相关问题。
- 能完成小功能修改，例如新增接口字段、调整生成进度、修改 Prompt、扩展前端展示、修复 RAG 返回源文件等。

## 项目一句话理解

`CodeAtlas` 是一个面向代码仓库的文档生成与问答系统。它把 GitHub/Gitee 仓库克隆到本地，使用 LangGraph/LangChain、LLM、Tree-sitter 和向量检索生成 Wiki 文档，并通过 FastAPI 和 Vue 前端提供生成、浏览和 RAG 问答能力。

## 技术栈速览

后端：

- Python 3.11+
- FastAPI + Pydantic
- LangGraph + LangChain
- Tree-sitter 多语言代码结构分析
- Chroma + HuggingFace Embeddings + CrossEncoder
- GitHub/Gitee API

前端：

- Vue 3 + Vite + TypeScript
- Vue Router
- Axios + Fetch SSE
- markdown-it、highlight.js、mermaid

运行与依赖：

- 后端依赖由 `uv` 管理。
- 前端推荐 `pnpm`。
- LLM、GitHub/Gitee Token 从 `.env` 读取。

## 关键目录地图

| 路径 | 作用 | 学习优先级 |
| --- | --- | --- |
| `README_CN.md` | 项目概览、快速开始、架构说明 | 最高 |
| `pyproject.toml` | Python 依赖、格式化配置、包构建入口 | 最高 |
| `Makefile` | 常用后端命令入口 | 最高 |
| `.env.example` | LLM、GitHub/Gitee、LangSmith 配置样例 | 最高 |
| `main.py` | 命令行交互入口，支持生成 Wiki 和 RAG 问答 | 高 |
| `server.py` | FastAPI 应用入口，挂载静态 Wiki 和 API 路由 | 高 |
| `app/api/` | HTTP 路由层 | 高 |
| `app/models/` | API 请求与响应模型 | 高 |
| `app/services/` | API 到 Agent 的业务编排层 | 高 |
| `agents/sub_graph/` | LangGraph 子图版文档生成主链路 | 最高 |
| `agents/moe_agent/` | MoeAgent 模块化文档生成链路 | 高 |
| `agents/rag_agent.py` | RAG 问答核心图、检索、重排和生成逻辑 | 最高 |
| `utils/repo.py` | 克隆仓库、拉取更新、读取 GitHub/Gitee 信息 | 高 |
| `utils/code_analyzer.py` | Tree-sitter 代码结构分析 | 中 |
| `utils/file.py` | 文件读写、仓库结构扫描、忽略规则 | 中 |
| `web/src/utils/request.ts` | 前端 API 和 SSE 请求封装 | 最高 |
| `web/src/pages/` | 前端页面入口 | 高 |
| `web/src/components/` | 前端 UI 组件 | 中 |
| `docs/API.md` | 现有 API 文档 | 高 |
| `docs/Frontend.md` | 现有前端开发文档 | 高 |
| `tests/` | 测试和实验代码 | 中 |

## 本地跑通顺序

先只跑最小闭环，确认环境和密钥可用。

1. 安装后端依赖：

```bash
uv sync
```

2. 配置环境变量：

```bash
cp .env.example .env
```

必须关注这些字段：

- `LLM_PLATFORM`
- 对应平台的模型名和 API Key，例如 `DEEPSEEK_MODEL`、`DEEPSEEK_API_KEY`
- `GITHUB_TOKEN` 或 `GITEE_TOKEN`

3. 启动后端 API：

```bash
make server
```

4. 启动前端：

```bash
cd web
pnpm install
pnpm dev
```

5. 用前端提交一个小仓库，观察这些目录：

- `.repos/{owner}_{repo}`：克隆下来的目标仓库。
- `.wikis/sub/{owner}_{repo}`：Sub Graph 模式生成的文档。
- `.wikis/moe/{owner}_{repo}`：MoeAgent 模式生成的文档。
- `.cache/{owner}_{repo}`：MoeAgent 缓存。
- `.chroma_dbs/{owner}_{repo}`：RAG 向量库。
- `.logs/`：部分运行日志。

6. 直接用 API 验证：

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/agents/list
```

## 主链路理解

### 1. 文档生成 API 链路

重点文件：

- `web/src/pages/Home.vue`
- `web/src/pages/RepoDetail.vue`
- `web/src/utils/request.ts`
- `server.py`
- `app/api/router.py`
- `app/api/agents.py`
- `app/services/agent_service.py`
- `app/models/agents.py`
- `agents/sub_graph/parent.py`
- `agents/moe_agent/moe_agent.py`

调用链：

```text
Home.vue
  -> RepoDetail.vue
  -> generateDocStream()
  -> POST /api/v1/agents/generate-stream
  -> app/api/agents.py
  -> AgentService.preprocess_repo()
  -> AgentService.generate_documentation()
  -> ParentGraphBuilder 或 MoeAgent
  -> 写入 .wikis/sub 或 .wikis/moe
  -> server.py 静态挂载 /wikis/sub 和 /wikis/moe
  -> 前端 fetch markdown 并渲染
```

### 2. Sub Graph 文档生成链路

重点文件：

- `agents/sub_graph/parent.py`
- `agents/sub_graph/repo.py`
- `agents/sub_graph/code.py`
- `agents/sub_graph/prompt.py`
- `agents/sub_graph/utils.py`

核心过程：

```text
ParentGraphBuilder
  -> basic_info_node
     收集仓库信息、仓库结构、路径、输出文件位置
  -> check_update_node
     检查 commit、PR、release、代码文件是否有更新
  -> RepoInfoSubGraphBuilder
     生成 overview、commit、PR、release 文档和更新日志
  -> CodeAnalysisSubGraphBuilder
     选择关键代码文件、Tree-sitter 分析、LLM 生成文件级文档
```

需要重点理解的参数：

- `branch_mode`: `all`、`code`、`repo`、`check`
- `mode`: `fast`、`smart`
- `max_workers`: 并发 worker 数
- `wiki_root_path`: 输出根目录

### 3. MoeAgent 文档生成链路

重点文件：

- `agents/moe_agent/moe_agent.py`
- `agents/moe_agent/repo_info_agent.py`
- `agents/moe_agent/module_clusterer.py`
- `agents/moe_agent/module_doc_agent.py`
- `agents/moe_agent/macro_doc_agent.py`
- `agents/moe_agent/incremental_update_agent.py`

核心过程：

```text
MoeAgent.generate() 或 stream()
  -> 增量更新判断
  -> _repo_info()
  -> _file_selection()
  -> _module_clustering()
  -> _module_documentation()
  -> _macro_documentation()
  -> 写入 .wikis/moe/{owner}_{repo}
  -> 写入 .cache/{owner}_{repo}
```

先掌握 `MoeAgent._full_generate()`，再看各个子 Agent。这个路径适合做模块级文档、宏观文档和增量更新相关修改。

### 4. RAG 问答链路

重点文件：

- `web/src/components/AskBox.vue`
- `web/src/components/LargeChat.vue`
- `web/src/utils/request.ts`
- `app/api/rag.py`
- `app/services/rag_service.py`
- `app/models/rag.py`
- `agents/rag_agent.py`

调用链：

```text
AskBox.vue / LargeChat.vue
  -> askRagStream()
  -> POST /api/v1/rag/ask-stream
  -> RAGService.stream()
  -> RAGAgent.init_repo()
  -> 从 .wikis 加载文档并建立 Chroma 向量库
  -> check_intent
  -> rewrite
  -> retrieve
  -> judge
  -> generate_rag 或 generate_direct
  -> SSE 返回 node、answer、delta、sources
```

重点理解：

- `fast` 和 `smart` 模式会改变检索次数、`k`、历史窗口和重排候选数。
- `RAGAgent._load_vectorstores()` 支持 `.wikis/{repo}`、`.wikis/sub/{repo}`、`.wikis/moe/{repo}`。
- 最终答案来自 `_generate_rag_node()` 或 `_stream_generation()`。
- sources 来自文档 metadata 中的 `source`、`file_path`、`path` 或 `absolute_source`。

## 5 到 7 天学习安排

### 第 0.5 天：环境与项目轮廓

目标：

- 能说清项目是做什么的。
- 能启动后端和前端。
- 能知道生成物写到哪里。

任务：

- 阅读 `README_CN.md`、`docs/API.md`、`docs/Frontend.md`。
- 阅读 `pyproject.toml`、`.env.example`、`Makefile`。
- 跑通 `make server` 和 `pnpm dev`。
- 用 `/health` 和 `/api/v1/agents/list` 验证后端。

产出：

- 记录自己的 `.env` 配置项。
- 记录前后端启动命令和端口。

### 第 1 天：后端 API 与服务层

目标：

- 能定位一个 API 请求最终调用哪个 Agent。
- 能新增或修改一个请求字段。

阅读顺序：

1. `server.py`
2. `app/api/router.py`
3. `app/api/agents.py`
4. `app/api/rag.py`
5. `app/models/agents.py`
6. `app/models/rag.py`
7. `app/services/agent_service.py`
8. `app/services/rag_service.py`

重点问题：

- `GenerateRequestWrapper` 为什么有外层 `mode` 和内层 `request`？
- `AgentMode.SUB` 与 `AgentMode.MOE` 如何分派？
- `need_update` 如何影响已有文档检查？
- SSE 流式接口和普通接口的差异在哪里？

练习：

- 给 `/api/v1/agents/generate-stream` 增加一条更明确的 progress message。
- 或在响应中补充一个只读字段，例如 `mode` 或 `generated_at`，并同步更新前端类型。

### 第 2 天：Sub Graph 文档生成

目标：

- 能解释 Sub Graph 每个节点的职责。
- 能控制只跑 repo、code 或 check 分支。

阅读顺序：

1. `agents/sub_graph/parent.py`
2. `agents/sub_graph/repo.py`
3. `agents/sub_graph/code.py`
4. `agents/sub_graph/prompt.py`
5. `agents/sub_graph/utils.py`

重点问题：

- `basic_info_node` 构造了哪些路径和状态？
- `check_update_node` 如何判断 commit、PR、release、代码文件更新？
- `RepoInfoSubGraphBuilder` 写出哪些文档？
- `CodeAnalysisSubGraphBuilder` 如何选择代码文件？
- Tree-sitter 结果如何进入 Prompt？

练习：

- 将一次测试请求的 `branch_mode` 设置为 `check`，只验证更新检查。
- 将 `branch_mode` 设置为 `repo`，只生成仓库信息文档。
- 调小 `max_workers`，观察并发行为和输出差异。

### 第 3 天：MoeAgent 模块化生成

目标：

- 能理解 MoeAgent 的 5 阶段流水线。
- 能判断一个需求应该改 Sub Graph 还是 MoeAgent。

阅读顺序：

1. `agents/moe_agent/moe_agent.py`
2. `agents/moe_agent/repo_info_agent.py`
3. `agents/moe_agent/module_clusterer.py`
4. `agents/moe_agent/module_doc_agent.py`
5. `agents/moe_agent/macro_doc_agent.py`
6. `agents/moe_agent/incremental_update_agent.py`

重点问题：

- `fast`、`smart`、`full` 的文件选择比例在哪里控制？
- `_file_selection()` 如何过滤测试、mock、构建目录？
- `module_structure.json`、`selected_files.json`、`generation_summary.json` 分别解决什么问题？
- 增量更新什么时候生效？

练习：

- 调整 `DEFAULT_RATIOS` 中 `fast` 的比例，在小仓库上观察选中文件数。
- 修改某个阶段的 progress 文案，并确认前端能收到。

### 第 4 天：RAG 问答

目标：

- 能独立调试一次“回答不准”或“查不到 sources”的问题。
- 能修改 Prompt、检索参数和流式返回字段。

阅读顺序：

1. `agents/rag_agent.py`
2. `app/services/rag_service.py`
3. `app/api/rag.py`
4. `app/models/rag.py`
5. `web/src/components/LargeChat.vue`
6. `web/src/components/AskBox.vue`
7. `web/src/utils/request.ts`

重点问题：

- `check_intent`、`rewrite`、`retrieve`、`judge`、`generate` 的状态如何流转？
- `retrieval_count` 与 `max_retrieval_attempts` 如何控制重试？
- Chroma 文档什么时候建立，什么时候复用？
- RRF 和 CrossEncoder 重排发生在哪一步？
- SSE 中 `delta` 和 `answer` 的关系是什么？

练习：

- 关闭或调低 CrossEncoder 重排，比较速度和 sources。
- 修改 `_create_rewrite_prompt()`，让它保留用户原问题中的文件名。
- 在前端显示当前 RAG node。

### 第 5 天：前端生成、浏览与问答界面

目标：

- 能从页面操作定位到 API 调用。
- 能修改文档列表、进度条、聊天框、历史页中的一个功能。

阅读顺序：

1. `web/src/main.ts`
2. `web/src/router/index.ts`
3. `web/src/pages/Home.vue`
4. `web/src/pages/RepoDetail.vue`
5. `web/src/pages/History.vue`
6. `web/src/utils/request.ts`
7. `web/src/components/DocContent.vue`
8. `web/src/components/TocSidebar.vue`
9. `web/src/components/LargeChat.vue`
10. `web/src/components/ProgressBar.vue`

重点问题：

- Home 如何解析 GitHub/Gitee URL？
- RepoDetail 如何先查已有文档，再决定是否生成？
- 生成过程中为什么要轮询 `/agents/wikis/{owner}/{repo}`？
- markdown、代码高亮、mermaid 是如何渲染的？
- AskBox 和 LargeChat 如何配合发送问题？

练习：

- 给历史页增加一个字段展示。
- 给文档加载失败状态加更明确的错误展示。
- 调整 `generationMode` 或 `chatMode` 的默认策略。

### 第 6 到 7 天：做一次真实小改动

目标：

- 完成一个从模型、后端、前端到验证的完整改动。

推荐改动题目：

- 在生成请求里增加 `full` 模式，并让前端可以选择。
- 给文档生成结果增加 `generated_at` 字段。
- 优化 RAG sources 展示，让前端能点击打开源文档。
- 给 `/agents/list` 增加按 `mode` 过滤。
- 让前端在文档生成完成后自动选择 `overview_documentation.md`。

修改流程：

1. 先写清楚改动影响哪些层。
2. 修改 `app/models` 中的请求或响应模型。
3. 修改 `app/services` 中的业务逻辑。
4. 如有 API 路由变化，修改 `app/api`。
5. 修改 `web/src/utils/request.ts` 的类型和请求函数。
6. 修改对应页面或组件。
7. 更新 `docs/API.md` 或本项目相关说明。
8. 跑后端 API、前端页面和至少一个最小真实请求。

## 常见修改入口速查

| 需求 | 优先看这些文件 |
| --- | --- |
| 新增 API 参数 | `app/models/agents.py`、`app/services/agent_service.py`、`web/src/utils/request.ts` |
| 新增 API 路由 | `app/api/router.py`、`app/api/*.py`、`app/models/*.py`、`app/services/*.py` |
| 调整 Sub Graph 流程 | `agents/sub_graph/parent.py` |
| 调整仓库信息文档生成 | `agents/sub_graph/repo.py`、`agents/sub_graph/prompt.py` |
| 调整代码文件选择或文件级文档 | `agents/sub_graph/code.py`、`utils/code_analyzer.py` |
| 调整 MoeAgent 文件选择比例 | `agents/moe_agent/moe_agent.py` |
| 调整模块聚类 | `agents/moe_agent/module_clusterer.py` |
| 调整宏观文档 | `agents/moe_agent/macro_doc_agent.py` |
| 调整 RAG Prompt | `agents/rag_agent.py` |
| 调整 RAG 检索与重排 | `agents/rag_agent.py` |
| 调整 LLM 平台支持 | `config.py`、`.env.example` |
| 调整 GitHub/Gitee 获取逻辑 | `utils/repo.py` |
| 调整前端 API 请求 | `web/src/utils/request.ts` |
| 调整生成页 | `web/src/pages/RepoDetail.vue` |
| 调整聊天框 | `web/src/components/AskBox.vue`、`web/src/components/LargeChat.vue` |
| 调整文档渲染 | `web/src/components/DocContent.vue`、`web/src/pages/RepoDetail.vue` |
| 调整历史页 | `web/src/pages/History.vue` |

## 调试方法

后端问题：

- 先确认 `.env` 是否有正确的 `LLM_PLATFORM` 和 API Key。
- 先用小仓库验证，避免大仓库导致 LLM 调用过慢。
- 用 `branch_mode=check` 或 `branch_mode=repo` 缩小问题范围。
- 观察 `.repos` 是否成功克隆。
- 观察 `.wikis/sub` 或 `.wikis/moe` 是否有文件生成。
- 如果 RAG 没有命中文档，删除对应 `.chroma_dbs/{owner}_{repo}` 后重建索引再试。

前端问题：

- 先看浏览器 Network，确认请求 URL、请求体、SSE 是否返回。
- 再看 `web/src/utils/request.ts` 中的响应解析。
- 最后看 `RepoDetail.vue` 的状态更新，例如 `isStreaming`、`progressLogs`、`tocSections`、`selectedUrl`。

LLM 与检索问题：

- 先确认是 Prompt 问题、文档源问题，还是向量检索问题。
- 如果 sources 为空，先检查 `.wikis` 下是否已有 markdown 文件。
- 如果答案不准，先看 `_create_rewrite_prompt()`、`_retrieve_node()`、`_judge_node()`、`_select_final_documents()`。
- 如果响应慢，先降低 `smart` 模式参数或关闭 CrossEncoder 做对比。

## 验证清单

后端：

```bash
uv run pytest
uv run black .
```

前端：

```bash
cd web
pnpm lint
pnpm build
```

接口：

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/agents/list
curl "http://localhost:8000/api/v1/agents/wikis/octocat/Hello-World?mode=sub"
```

功能：

- 前端能提交 GitHub/Gitee 仓库。
- 生成进度能持续更新。
- 生成完成后能看到文档列表。
- 点击文档能渲染 markdown、代码块和 mermaid。
- RAG 能返回 answer、node、sources。
- 普通接口和流式接口都能处理错误。

## 学完后的最低维护标准

达到下面标准后，就可以开始接小需求：

- 能不用全局搜索就说出 API、Agent、RAG、前端请求分别在哪些目录。
- 能画出文档生成和 RAG 的调用链。
- 能判断一个 bug 属于前端状态、API 模型、服务编排、Agent 流程、Prompt、外部 LLM、向量库还是 Git 平台问题。
- 能做一次完整改动，并同步更新类型、接口文档和验证命令。
- 能在修改前估算外部依赖风险，例如 LLM 调用成本、GitHub API 限流、向量库缓存、并发 worker 数和大仓库耗时。

## 建议的第一批实战任务

1. 给 `/api/v1/agents/list` 增加 `mode` 查询参数，只返回 `sub` 或 `moe` 文档。
2. 在 `GenerateResponseData` 中增加 `generated_at` 字段，并在前端历史页展示。
3. 给 RAG 流式返回增加一个 `sources_count` 字段，前端显示 sources 数量。
4. 给 RepoDetail 的生成完成逻辑增加优先打开 `overview_documentation.md` 的规则。
5. 给 `.env.example` 和 `config.py` 增加一个新的 LLM 提供商配置。

建议按这个顺序做。前两个任务主要练 API 与前端类型；第三个任务练 RAG；第四个任务练前端状态；第五个任务练全局配置和 LLM 抽象。
