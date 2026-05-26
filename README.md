# CodeAtlas

CodeAtlas 是一个面向代码仓库理解和文档生成的 Agent 项目。它可以拉取 GitHub / Gitee 仓库，分析仓库结构和代码关系，生成 Markdown wiki，并通过 Web 界面或 API 提供文档浏览、生成进度流式更新和基于 RAG 的仓库问答。

![CodeAtlas workflow](assets/overall-workflow.png)

## 功能特性

- 仓库文档生成：支持 `sub` 和 `moe` 两种生成模式。
- 流式进度：通过 Server-Sent Events 返回文档生成和 RAG 问答进度。
- 文档管理：列出已生成 wiki，按仓库和生成模式查看文件。
- 仓库问答：基于已生成文档和检索增强生成能力回答仓库相关问题。
- Web 界面：Vue 3 + Vite 前端，支持历史记录、Markdown 渲染、目录导航和问答面板。
- 多语言代码分析：集成 tree-sitter 相关解析器，覆盖 Python、JavaScript、Java、Go、Rust、C/C++ 等语言。

## 技术栈

- 后端：Python 3.11+、FastAPI、LangChain、LangGraph、Pydantic、Chroma / sentence-transformers。
- 前端：Vue 3、Vite、TypeScript、Vue Router、Axios、markdown-it、Mermaid。
- 依赖管理：后端使用 `uv`，前端推荐使用 `pnpm`。

## 目录结构

```text
.
├── agents/              # 文档生成、RAG、supervisor、sub graph、moe agent 等核心 Agent
├── app/                 # FastAPI 应用、API 路由、服务层和请求/响应模型
├── assets/              # README 和文档使用的图片资源
├── docs/                # API、前端和项目学习计划等说明文档
├── tests/               # Agent、RAG、sub graph、多语言调用图等实验和测试代码
├── utils/               # 仓库拉取、文件处理、代码分析等工具函数
├── web/                 # Vue 3 + Vite 前端应用
├── main.py              # 交互式 CLI 入口
├── server.py            # FastAPI 服务入口
├── config.py            # Agent / LLM / Git 平台全局配置
├── Makefile             # 常用后端命令
└── pyproject.toml       # Python 项目配置
```

运行过程中会生成 `.repos/`、`.wikis/`、`.graphs/`、`.chroma_dbs/`、`.logs/` 等本地目录，这些目录默认不会提交到版本库。

## 快速开始

### 1. 准备环境

需要先安装：

- Python 3.11+
- uv
- Git
- Node.js 18+ 和 pnpm
- 至少一个可用的 LLM Provider，或本地 Ollama 模型

### 2. 安装后端依赖

```bash
uv sync
```

如果需要运行测试，可以安装开发依赖：

```bash
uv sync --extra dev
```

### 3. 配置环境变量

复制示例配置：

```bash
cp .env.example .env
```

Windows PowerShell 可以使用：

```powershell
Copy-Item .env.example .env
```

按需修改 `.env`：

```env
GIT_PLATFORM=github
GITHUB_TOKEN=your_github_token_here
GITEE_TOKEN=your_gitee_token_here

LLM_PLATFORM=deepseek
DEEPSEEK_MODEL=deepseek-reasoner
DEEPSEEK_API_KEY=your_deepseek_api_key_here
```

`LLM_PLATFORM` 支持 `ollama`、`google`、`deepseek`、`openai`、`glm`、`minimax`。使用 GitHub / Gitee 私有仓库或避免频率限制时，请配置对应 token。
使用 OpenAI 兼容接口或中转服务时，将 `LLM_PLATFORM=openai`，并设置 `OPENAI_BASE_URL`，例如 `https://api.openai.com/v1` 或你的自定义接口地址。

### 4. 启动后端 API

```bash
make server
```

等价命令：

```bash
uv run uvicorn server:app --port=8000 --reload --reload-exclude=".repos/*" --reload-exclude=".wikis/*"
```

服务启动后：

- API 根地址：`http://localhost:8000`
- 健康检查：`http://localhost:8000/health`
- API 前缀：`http://localhost:8000/api/v1`
- 生成的 wiki 静态文件：`http://localhost:8000/wikis/...`

### 5. 启动前端

```bash
cd web
pnpm install
pnpm dev
```

默认前端会请求 `http://localhost:8000/api/v1`。如果后端地址不同，可以在 `web/.env` 中设置：

```env
VITE_API_BASE_URL=http://localhost:8000/api/v1
```

## 使用方式

### Web 界面

1. 启动后端 API。
2. 启动 `web/` 前端。
3. 在首页输入仓库信息并选择生成模式。
4. 等待流式生成进度完成后，在详情页浏览 wiki 文档。
5. 使用问答面板对当前仓库提问。

### CLI 模式

项目也提供交互式命令行入口：

```bash
make repo
```

或：

```bash
uv run python main.py
```

CLI 会提示选择：

- `1`：生成仓库 wiki 文档。
- `2`：对已生成 wiki 执行仓库问答。

仓库名格式示例：

```text
github:facebook/zstd
```

## API 概览

默认 API Base URL 为：

```text
http://localhost:8000/api/v1
```

常用接口：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/agents/generate` | 生成仓库文档 |
| `POST` | `/agents/generate-stream` | 流式生成仓库文档 |
| `GET` | `/agents/list` | 获取已生成 wiki 列表 |
| `GET` | `/agents/wikis/{owner}/{repo}?mode=sub` | 查询仓库 wiki 文件 |
| `POST` | `/rag/ask` | 仓库问答 |
| `POST` | `/rag/ask-stream` | 流式仓库问答 |

生成文档示例：

```bash
curl -X POST http://localhost:8000/api/v1/agents/generate \
  -H "Content-Type: application/json" \
  -d '{
    "mode": "sub",
    "request": {
      "owner": "facebook",
      "repo": "zstd",
      "platform": "github",
      "need_update": false,
      "branch_mode": "all",
      "mode": "fast",
      "max_workers": 50,
      "log": false
    }
  }'
```

更多接口字段和 SSE 响应格式见 [docs/API.md](docs/API.md)。

## 常用命令

| 命令 | 说明 |
| --- | --- |
| `make server` | 启动 FastAPI 后端 |
| `make repo` | 启动交互式 CLI |
| `make rag` | 运行 RAG Agent |
| `make judge` | 运行 Judge Agent |
| `make format` | 使用 Black 格式化 Python 代码 |
| `uv run pytest` | 运行 Python 测试 |
| `cd web && pnpm dev` | 启动前端开发服务 |
| `cd web && pnpm build` | 类型检查并构建前端 |
| `cd web && pnpm lint` | 运行前端 ESLint |
| `cd web && pnpm format` | 格式化前端代码 |

## 生成模式

- `sub`：使用 `ParentGraphBuilder`，按子图流程生成仓库信息和代码分析文档。
- `moe`：使用 `MoeAgent`，包含仓库信息收集、重要文件选择、模块聚类、模块文档和宏观文档生成流程。

请求中的 `request.mode` 可设置为：

- `fast`：更快的生成模式。
- `smart`：更偏向分析质量的模式，耗时通常更长。

`branch_mode` 可设置为：

- `all`：同时处理仓库信息和代码分析。
- `repo`：偏仓库信息。
- `code`：偏代码分析。
- `check`：检查更新相关流程。

## 开发说明

- 后端 API 入口在 `server.py`，主路由在 `app/api/router.py`。
- 文档生成服务封装在 `app/services/agent_service.py`。
- RAG 服务封装在 `app/services/rag_service.py`。
- 前端 API 请求工具在 `web/src/utils/request.ts`。
- 前端路由在 `web/src/router/index.ts`。

前端专项说明见 [docs/Frontend.md](docs/Frontend.md)。

## 常见问题

### 生成失败或拉取仓库失败

检查 `.env` 中的 `GITHUB_TOKEN` / `GITEE_TOKEN` 是否配置正确，仓库名是否使用 `owner/repo`，以及当前网络是否可以访问目标 Git 平台。

### LLM 调用失败

确认 `LLM_PLATFORM`、模型名和对应 API Key 是否匹配。如果使用 `ollama`，需要先在本地启动 Ollama 并拉取对应模型。

### 前端无法访问后端

确认后端运行在 `http://localhost:8000`，并检查 `web/.env` 中的 `VITE_API_BASE_URL`。默认 CORS 允许 `http://localhost:3000` 和 `http://localhost:5173`。

### 已生成文档没有刷新

生成接口默认会复用已有 wiki。需要强制更新时，在请求体中设置：

```json
{
  "request": {
    "need_update": true
  }
}
```
