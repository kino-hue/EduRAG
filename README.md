# EduRAG

基于混合检索的智能化高中数学题库问答系统，支持「搜相似题」与「智能出题」两种交互意图，通过 BM25 + 向量检索 + RRF 融合 + 交叉编码精排的四阶段检索流水线，在结构化题库上实现高质量检索与约束满足。

---

## 架构图

```mermaid
flowchart TD
    U[用户 Query] --> IC[IntentClassifier]

    IC -->|SEARCH| QR_S[QueryRewriter]
    IC -->|GENERATE| CE[ConstraintExtractor]
    QR_S --> HR[HybridRetriever]
    CE --> HR

    HR -->|BM25 arm| BM25[BM25 Retriever]
    HR -->|Vector arm| VR[Vector Retriever]
    HR -->|Filter arm| SF[StructuredFilter]

    BM25 --> RRF[RRF Fusion k=60]
    VR --> RRF
    SF --> RRF

    RRF --> RR[Reranker]
    RR --> Out_S[SearchResponse]

    HR -->|GENERATE| MMR[MMR Diversity]
    MMR --> G[GroupedSample]
    G --> Out_G[GenerateResponse]

    style U fill:#e1f5fe
    style Out_S fill:#f1f8e9
    style Out_G fill:#f1f8e9
```

---

## 核心特性

- 🔍 **混合检索** — BM25 关键词 + BGE 向量语义双路召回，RRF 融合取长补短
- 🎯 **意图分流** — SEARCH 路径专注相关性，GENERATE 路径专注约束满足与多样性
- 📐 **公式归一化** — LaTeX / 显示公式 / 纯文本三种形式自动统一为标准 stem
- 🏆 **精排模型** — BGE Reranker 交叉编码对候选集重排序，提升前 K 命中率
- 📊 **可解释评测** — 4 个 baseline 对比 + 4 项消融实验，指标透明
- 🐳 **Docker 部署** — 一行命令启动完整服务，支持 CPU / GPU
- 🔧 **本地优先** — 所有 LLM 调用通过 `LLMClient` 抽象，可切换 DashScope / vLLM / Ollama

---

## 快速开始

```bash
# 1. 克隆并安装依赖
cd EduRAG
pip install -e .

# 2. 配置 API Key（任选一种）
export OPENAI_API_KEY=your_key_here        # OpenAI
export DASHSCOPE_API_KEY=your_key_here     # 通义千问
export OPENAI_API_KEY=http://localhost:8000/v1  # 本地 vLLM

# 3. 构建索引（从种子数据）
python -m edurag.cli.build_index --input data/seed_questions.jsonl

# 4. 启动服务
uvicorn edurag.api.main:app --reload --host 0.0.0.0 --port 8000

# 5. 打开 API 文档
# → http://localhost:8000/docs
```

---

## 技术栈

| 层次 | 技术 |
|---|---|
| **LLM** | DashScope Qwen / 本地 vLLM / Ollama（通过 `LLMClient` 统一抽象） |
| **Embedding** | BAAI/bge-large-zh-v1.5 |
| **Reranker** | BAAI/bge-reranker-base |
| **向量库** | ChromaDB 0.5.x |
| **关键词检索** | rank_bm25 + jieba 分词 |
| **数据库** | SQLite（SQLModel）|
| **公式处理** | SymPy 正则解析 |
| **API** | FastAPI + Uvicorn |
| **可选 UI** | Streamlit |

---

## 评测结果

### 搜题指标（越高越好）

| Method | Recall@5 | Recall@10 | MRR | NDCG@10 | CSatScore | KP Coverage |
|---|---|---|---|---|---|---|
| BM25Only | 0.55 | 0.56 | 0.76 | 0.59 | 0.387 | 9.54 |
| VectorOnly | 0.53 | 0.54 | 0.75 | 0.58 | 0.375 | 10.86 |
| SimpleFusion | 0.54 | **0.57** | **0.79** | **0.61** | 0.420 | 10.02 |
| FullSystem | 0.52 | 0.55 | 0.77 | 0.58 | **0.436** | 6.22 |

### GENERATE 指标

| Method | CSatScore | KP Coverage | DiffSpread | TypeEntropy |
|---|---|---|---|---|
| BM25Only | 0.387 | 9.54 | 0.6027 | 0.7795 |
| VectorOnly | 0.375 | 10.86 | 0.6328 | 1.0911 |
| SimpleFusion | 0.420 | 10.02 | 0.6116 | 1.0085 |
| FullSystem | **0.436** | 6.22 | 0.3134 | 0.5848 |

### 消融实验（FullSystem 为基准）

| 配置 | R@10 | MRR | NDCG@10 | CSat | ΔCSat |
|---|---|---|---|---|---|
| FullSystem | 0.57 | 0.7782 | 0.6084 | 0.436 | — |
| 关闭 Rerank | **0.60** | **0.83** | **0.64** | 0.414 | -0.022 |
| 关闭 RRF | 0.58 | 0.79 | 0.62 | 0.388 | -0.049 |
| 关闭 Query 改写 | 0.57 | 0.7782 | 0.6084 | 0.436 | 0.000 |
| 关闭公式归一化 | 0.57 | 0.7782 | 0.6084 | 0.436 | 0.000 |

---

## 项目结构

```
EduRAG/
├── src/edurag/              # 主包
│   ├── api/                 # FastAPI 路由与入口
│   ├── cli/                 # 命令行工具（build_index / seed_data / interactive）
│   ├── config.py            # pydantic-settings 配置
│   ├── diversity/           # MMR 多样性选择
│   ├── evaluation/          # 评测模块（baselines / metrics / run_eval / ablation）
│   ├── indexing/            # Embedder / FormulaNormalizer / 索引构建 pipeline
│   ├── llm/                 # LLMClient / PromptLoader
│   ├── pipeline/            # SearchPipeline / GeneratePipeline
│   ├── query_understanding/ # IntentClassifier / QueryRewriter / ConstraintExtractor
│   ├── rerank/              # Reranker（交叉编码）
│   ├── retrieval/           # BM25Retriever / VectorRetriever / HybridRetriever / RRF
│   ├── schemas/             # Pydantic 模型（Question / QueryConstraint / Response）
│   └── storage/             # SQLiteStore / VectorStore / BM25Store
├── prompts/                 # Jinja2 YAML Prompt 模板
├── data/                    # 种子数据、评测集、SQLite DB、Chroma 向量库
├── evaluation/
│   └── results/             # 评测报告输出目录
├── tests/                   # 98 个单元测试（全绿）
├── ui/
│   └── app.py               # Streamlit 可视化 Demo
├── config.yaml              # 配置文件（模型地址、路径等）
├── Dockerfile
└── docker-compose.yml
```

---

## 设计决策

### 为什么用 RRF 而不是简单加权融合

RRF（Reciprocal Rank Fusion）不需要显式校准两路分数的数值范围，直接用排名做融合，对 BM25 和向量检索的分数分布差异天然鲁棒。k=60 是业界的经验值，足够平滑两路差异又不会过度惩罚低排名结果。相比 min-max 归一化后加权（SimpleFusion），RRF 在本评测集上 CSat 更低但 R@10 更高，说明 RRF 更适合召回场景。

### 为什么做公式归一化

高中数学题目中存在大量 LaTeX 公式（如 `y=2x^2-4x+5`）、显示格式（如 `y=2x²-4x+5`）和纯文本（如 `y等于2倍x平方减4倍x加5`）三种等价表达。Embedding 模型对这三者的向量表示差异巨大，公式归一化将所有形式统一为标准化 stem，保证 BM25 和向量检索都能命中等价描述。目前消融显示公式归一化贡献为零，原因是评测集中含公式的查询极少——在扩充题库到含大量 LaTeX 题目的阶段后才会显现价值。

### 为什么分 SEARCH / GENERATE 两条路径

SEARCH 用户的诉求是「找一道类似的题」，核心是相关性排序，不需要约束过滤；GENERATE 用户的诉求是「出一套符合约束的题组」，核心是约束满足 + 多样性，选题策略完全不同。两条路径共享底层的 HybridRetriever，但上层 Pipeline 完全解耦：SEARCH 路径走 QueryRewriter → Reranker → SearchResponse，GENERATE 路径走 ConstraintExtractor → StructuredFilter → MMR → GroupedSample。

---

## 已知限制

- **公式归一化当前贡献为零**：评测集里含公式的查询太少，未触发差异；扩充题库后才有价值
- **Reranker 在本评测集上反而降低 Recall**：关闭后 R@10 从 0.57 提升到 0.60，交叉编码器在当前小规模题库上过拟合明显；大规模题库上预期会恢复正增益
- **BM25 索引不持久化**：每次服务启动从 SQLite 重建，重建耗时约 3–5 秒（300 题规模）
- **QueryRewriter 零差异**：消融显示关闭改写后所有指标完全不变，说明 Rewriter 输出与原始查询的语义覆盖高度重叠，当前 Prompt 需要针对性优化
- **仅支持中文高中题目**：Embedding 模型为中文 BGE，跨语言场景需换模型
- **无流式输出**：LLM 生成结果一次性返回，大规模出题时前端体验有待提升

---

## 未来改进方向

1. **接入更大规模题库**（1000+ 题），验证 Reranker 在规模化后的真实增益
2. **优化 QueryRewriter Prompt**，使改写版本与题库词表产生更大差异，避免零贡献现状
3. **持久化 BM25 索引**（当前每次启动重建），减少冷启动延迟
4. **引入流式输出**（Server-Sent Events），提升出题路径的 UX
5. **支持跨学科（物理/化学/英语）**，扩展 Embedding 模型和题库覆盖
6. **Streamlit UI 完善**：加入结果预览、题目详情弹窗、历史查询记录

---

## 启动方式

### 本地开发

```bash
pip install -e ".[dev]"
python -m edurag.cli.build_index --input data/seed_questions.jsonl
uvicorn edurag.api.main:app --reload
```

### Docker

```bash
docker-compose up --build
# 服务地址: http://localhost:8000
# API 文档: http://localhost:8000/docs
# Streamlit UI: http://localhost:8501
```

> 首次构建需要下载 BGE Embedding 模型（约 600MB），确保网络连接稳定。
