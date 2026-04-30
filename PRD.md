# EduRAG 产品开发文档

> **项目代号**：EduRAG
> **项目全称**：基于结构化题库的混合检索问答系统
> **文档版本**：v1.0
> **目标读者**：AI Coding Assistant（Claude Code / Cursor / Cline）+ 项目开发者本人

---

## 0. 给 AI Coding 工具的前置说明

你正在帮助用户从零构建一个 RAG 项目。请遵守以下原则:

1. **严格按照本文档的模块划分和接口定义实现**。如果某个设计点存在疑问,先提问再实现,不要擅自发挥。
2. **每完成一个模块,先跑一次最小 smoke test 确认能用**,再进入下一个模块。
3. **所有代码必须有类型注解**(使用 Python 3.11+ 的 type hints)。
4. **所有对外接口必须用 Pydantic 模型定义输入输出**。
5. **关键决策点写注释解释 "为什么这么做"**,不要只写 "做了什么"。
6. **不要引入文档之外的第三方库**,除非先和用户确认。
7. **不要使用任何付费 API**。全链路本地可跑。
8. **所有文本 prompt 放在 `prompts/` 目录的 YAML 文件里**,不要硬编码在 Python 代码中。
9. **配置项统一放在 `config.yaml` 中**,通过 Pydantic Settings 加载。
10. **遇到 "这里可以有多种实现" 的情况,选择最简单的那种**,不要过度设计。

---

## 1. 项目目标

### 1.1 一句话描述

一个基于结构化题库的 RAG 系统,支持用户通过自然语言进行「搜题」和「出题」两类操作。

### 1.2 两个核心使用场景

**场景 A:搜题**
- 用户输入:"帮我找一道关于二次函数顶点坐标的题"
- 用户输入:"这道题是什么:已知 f(x)=x²-2x+3,求其最小值"
- 系统返回:题库中最相似的 TopK 道题,附相似度分数和 "为什么相似" 的解释

**场景 B:出题**
- 用户输入:"来 10 道高二数学导数的选择题,难度中等"
- 用户输入:"帮我出一套包含函数单调性和极值的练习题,要 5 道"
- 系统返回:符合约束的题目组卷,每道题带溯源 ID

### 1.3 非目标(明确不做的事)

- ❌ 不做用户系统、登录、权限管理
- ❌ 不做题目编辑/增删改的后台管理界面
- ❌ 不做在线判题/自动批改
- ❌ 不做大规模生产级部署(K8s、分布式等)
- ❌ 不做多租户
- ❌ 不支持非中文题目
- ❌ 不做图像题的视觉理解(题库中有图的题只存图片路径,不做 OCR)

---

## 2. 技术栈(强制)

| 层级 | 选型 | 版本 | 用途 |
|------|------|------|------|
| 语言 | Python | 3.11+ | 主语言 |
| 包管理 | uv | 最新 | 依赖管理 |
| Web 框架 | FastAPI | ^0.110 | HTTP 服务 |
| 数据校验 | Pydantic | ^2.6 | schema 定义 |
| 配置 | pydantic-settings | ^2.2 | 配置加载 |
| LLM SDK | openai (兼容模式) | ^1.30 | 调用本地 / Qwen API |
| Embedding | sentence-transformers | ^2.7 | 加载 BGE 模型 |
| Embedding 模型 | BAAI/bge-large-zh-v1.5 | - | 中文 embedding |
| Reranker 模型 | BAAI/bge-reranker-base | - | 精排 |
| 向量库 | chromadb | ^0.5 | 本地向量存储 |
| 关键词检索 | rank_bm25 | ^0.2 | BM25 |
| 结构化存储 | SQLite (内置) | - | 题目元数据 |
| ORM | SQLModel | ^0.0.16 | SQLite ORM |
| 公式处理 | sympy | ^1.12 | LaTeX 归一化 |
| 日志 | loguru | ^0.7 | 日志 |
| 测试 | pytest | ^8.0 | 单测 |
| 前端 demo | Streamlit | ^1.32 | UI(可选) |
| 容器化 | Docker + docker-compose | - | 部署 |

**LLM 选型说明**:
- 默认通过 OpenAI 兼容接口调用 Qwen(`https://dashscope.aliyuncs.com/compatible-mode/v1`),需要用户配置自己的 API Key
- 支持切换到本地 vLLM / Ollama(通过修改 config.yaml 中的 `base_url`)
- 所有 LLM 调用必须通过统一的 `LLMClient` 抽象,不能在业务代码中直接调 API

---

## 3. 项目目录结构

```
edurag/
├── README.md
├── PRD.md                          # 本文档
├── pyproject.toml                  # 依赖定义
├── config.yaml                     # 配置文件(gitignore 真实密钥)
├── config.example.yaml             # 配置模板(提交到 git)
├── .env.example                    # 环境变量模板
├── .gitignore
├── docker-compose.yml
├── Dockerfile
│
├── prompts/                        # 所有 LLM prompt
│   ├── intent_classification.yaml
│   ├── query_rewrite_search.yaml
│   ├── query_rewrite_generate.yaml
│   ├── constraint_extraction.yaml
│   └── similarity_explanation.yaml
│
├── data/                           # 数据(gitignore 原始数据)
│   ├── seed_questions.jsonl        # 种子题库(可提交小样本)
│   ├── eval_queries.jsonl          # 评测集
│   └── chroma_db/                  # 向量库持久化(gitignore)
│
├── src/edurag/
│   ├── __init__.py
│   ├── config.py                   # 配置加载
│   ├── logger.py                   # 日志初始化
│   │
│   ├── schemas/                    # Pydantic 模型
│   │   ├── __init__.py
│   │   ├── question.py             # Question schema
│   │   ├── query.py                # Query / Constraint schema
│   │   └── response.py             # 返回结构 schema
│   │
│   ├── llm/                        # LLM 抽象层
│   │   ├── __init__.py
│   │   ├── client.py               # LLMClient (统一入口)
│   │   └── prompt_loader.py        # YAML prompt 加载
│   │
│   ├── storage/                    # 存储层
│   │   ├── __init__.py
│   │   ├── sqlite_store.py         # SQLite 元数据存储
│   │   ├── vector_store.py         # Chroma 向量存储
│   │   └── bm25_store.py           # BM25 内存索引
│   │
│   ├── indexing/                   # 离线索引构建
│   │   ├── __init__.py
│   │   ├── formula_normalizer.py   # 公式归一化
│   │   ├── embedder.py             # embedding 封装
│   │   └── pipeline.py             # 索引构建 pipeline
│   │
│   ├── query_understanding/        # Query 理解层
│   │   ├── __init__.py
│   │   ├── intent_classifier.py    # 意图分类
│   │   ├── query_rewriter.py       # query 改写
│   │   └── constraint_extractor.py # 结构化约束抽取
│   │
│   ├── retrieval/                  # 检索层
│   │   ├── __init__.py
│   │   ├── bm25_retriever.py
│   │   ├── vector_retriever.py
│   │   ├── structured_filter.py
│   │   ├── rrf_fusion.py           # RRF 融合
│   │   └── hybrid_retriever.py     # 三路召回协调器
│   │
│   ├── rerank/                     # 精排层
│   │   ├── __init__.py
│   │   └── reranker.py             # cross-encoder rerank
│   │
│   ├── diversity/                  # 多样性控制(出题场景)
│   │   ├── __init__.py
│   │   ├── mmr.py                  # MMR 算法
│   │   └── grouped_sampling.py     # 分组采样
│   │
│   ├── generation/                 # 答案生成层
│   │   ├── __init__.py
│   │   └── answer_builder.py       # 构造最终返回
│   │
│   ├── pipeline/                   # 主流程编排
│   │   ├── __init__.py
│   │   ├── search_pipeline.py      # 搜题 pipeline
│   │   └── generate_pipeline.py    # 出题 pipeline
│   │
│   ├── api/                        # HTTP 接口
│   │   ├── __init__.py
│   │   ├── main.py                 # FastAPI app
│   │   └── routes.py               # 路由
│   │
│   └── cli/                        # 命令行工具
│       ├── __init__.py
│       ├── build_index.py          # 构建索引
│       ├── seed_data.py            # 生成种子数据
│       └── interactive.py          # 交互式问答
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_formula_normalizer.py
│   ├── test_rrf_fusion.py
│   ├── test_mmr.py
│   ├── test_query_understanding.py
│   ├── test_retrieval.py
│   └── test_pipeline_e2e.py
│
├── evaluation/                     # 评测体系
│   ├── __init__.py
│   ├── metrics.py                  # Recall/MRR/NDCG 实现
│   ├── baselines.py                # 4 个 baseline 实现
│   ├── run_eval.py                 # 主评测脚本
│   ├── ablation.py                 # 消融实验
│   └── results/                    # 评测结果输出
│
└── ui/                             # Streamlit demo(可选)
    └── app.py
```

---

## 4. 数据模型定义

### 4.1 Question Schema

```python
# src/edurag/schemas/question.py

from pydantic import BaseModel, Field
from typing import Literal

Subject = Literal["数学", "物理", "化学", "生物", "语文", "英语"]
Grade = Literal["高一", "高二", "高三"]
QuestionType = Literal["选择题", "填空题", "解答题", "判断题"]

class Question(BaseModel):
    id: str = Field(description="唯一 ID,如 Q000001")
    subject: Subject
    grade: Grade
    difficulty: int = Field(ge=1, le=5, description="难度 1-5")
    question_type: QuestionType
    knowledge_points: list[str] = Field(description="知识点标签")
    stem: str = Field(description="题干")
    options: list[str] | None = Field(default=None, description="选项,选择题必填")
    answer: str = Field(description="答案")
    explanation: str = Field(description="解析")
    has_formula: bool = False
    has_image: bool = False
    image_paths: list[str] = Field(default_factory=list)
    source: str = Field(default="self_generated", description="来源")

    # 索引辅助字段(离线构建时填充,不参与输入)
    normalized_stem: str | None = None
    normalized_explanation: str | None = None
```

### 4.2 Query 与 Constraint Schema

```python
# src/edurag/schemas/query.py

from pydantic import BaseModel, Field
from typing import Literal

Intent = Literal["SEARCH", "GENERATE", "CLARIFY"]

class UserQuery(BaseModel):
    raw_text: str
    top_k: int = 10

class QueryConstraint(BaseModel):
    """出题路径下从自然语言抽取的结构化约束"""
    subject: str | None = None
    grade: str | None = None
    difficulty_min: int | None = Field(default=None, ge=1, le=5)
    difficulty_max: int | None = Field(default=None, ge=1, le=5)
    question_types: list[str] | None = None
    knowledge_points: list[str] | None = None
    count: int = Field(default=5, ge=1, le=50)
    extra_requirements: str | None = None

class ParsedQuery(BaseModel):
    intent: Intent
    rewritten_text: str
    constraint: QueryConstraint | None = None
    clarification_question: str | None = None
```

### 4.3 Response Schema

```python
# src/edurag/schemas/response.py

from pydantic import BaseModel

class RetrievedQuestion(BaseModel):
    question: Question
    score: float
    rank: int
    source_stage: str  # "bm25" / "vector" / "rerank" / "mmr"

class SearchResponse(BaseModel):
    intent: Literal["SEARCH"]
    query: str
    results: list[RetrievedQuestion]
    explanation: str  # LLM 生成的 "为什么这些题相关" 的说明

class GenerateResponse(BaseModel):
    intent: Literal["GENERATE"]
    query: str
    constraint: QueryConstraint
    questions: list[RetrievedQuestion]
    coverage_report: dict  # 知识点覆盖、难度分布等统计
```

---

## 5. 模块详细设计

### 5.1 LLMClient(统一 LLM 抽象)

**位置**:`src/edurag/llm/client.py`

**职责**:
- 所有 LLM 调用的唯一入口
- 无状态,线程安全
- 支持 `call_text`(返回字符串)和 `call_structured`(返回 Pydantic 模型)
- 内置重试(最多 3 次)和超时(30 秒)

**接口**:
```python
class LLMClient:
    def __init__(self, config: LLMConfig): ...

    def call_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str: ...

    def call_structured[T: BaseModel](
        self,
        system_prompt: str,
        user_prompt: str,
        output_model: type[T],
        temperature: float = 0.0,
    ) -> T:
        """
        用 response_format={"type": "json_object"} 强约束 JSON 输出,
        然后用 Pydantic 解析。解析失败最多重试 2 次。
        """
```

**实现要点**:
- 用 `openai` SDK 的 async 模式(`AsyncOpenAI`),为未来扩展到异步做准备
- 本期所有调用可以先用同步阻塞接口,但 client 本身支持 async
- 失败重试用 `tenacity`(要在依赖里加)

### 5.2 Prompt 加载器

**位置**:`src/edurag/llm/prompt_loader.py`

**职责**:从 `prompts/*.yaml` 加载 prompt 模板,支持 Jinja2 变量替换。

**YAML 格式**:
```yaml
# prompts/intent_classification.yaml
version: "1.0"
last_updated: "2026-04-10"
description: "判断用户查询意图:搜题 / 出题 / 需澄清"

system: |
  你是一个教育领域的查询理解助手。
  用户会输入一段自然语言,你需要判断这是以下哪种意图:

  - SEARCH: 用户想找某一道具体的题,或找一道类似的题
  - GENERATE: 用户想让系统基于若干条件出一批题目(如学科、难度、数量)
  - CLARIFY: 用户输入过于模糊,无法判断意图

  必须以 JSON 格式输出,字段为 intent(取值 SEARCH/GENERATE/CLARIFY)
  和 reason(简短理由,不超过 30 字)。

user: |
  用户输入:{{ raw_text }}
```

**接口**:
```python
class PromptLoader:
    def __init__(self, prompts_dir: Path): ...
    def load(self, name: str, **variables) -> tuple[str, str]:
        """返回 (system_prompt, user_prompt)"""
```

### 5.3 公式归一化

**位置**:`src/edurag/indexing/formula_normalizer.py`

**目标**:把题干中各种形式的数学公式统一成 LaTeX 标准形式,减小 embedding 漂移。

**处理规则**:
1. 识别富文本上标下标:`x²` → `x^2`,`H₂O` → `H_2O`
2. 识别常见符号:`≤` → `\leq`,`≥` → `\geq`,`×` → `\times`,`÷` → `\div`
3. 识别希腊字母全名:`alpha` → `\alpha`(仅在数学上下文)
4. 尝试用 sympy 解析已有的 LaTeX,解析成功则 reformat 为标准形式
5. 解析失败的保留原样,不报错

**接口**:
```python
class FormulaNormalizer:
    def normalize(self, text: str) -> str:
        """对输入文本做公式归一化,返回归一化后的文本"""

    def extract_formulas(self, text: str) -> list[str]:
        """提取文本中所有公式片段(辅助调试)"""
```

**测试要求**(写在 `tests/test_formula_normalizer.py`):
- 至少 20 个测试用例,覆盖上下标、希腊字母、比较符号、LaTeX 原文
- 必须有一个 "混合场景" 测试:一段题干里同时有上标、LaTeX、比较符

### 5.4 Embedder

**位置**:`src/edurag/indexing/embedder.py`

**职责**:封装 BGE 模型,提供批量 embedding。

**接口**:
```python
class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-large-zh-v1.5"): ...

    def embed_query(self, text: str) -> list[float]:
        """查询 embedding,自动加 BGE 要求的查询前缀"""

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """文档 embedding,带进度条"""
```

**注意**:BGE 中文模型对 query 需要加前缀 `"为这个句子生成表示以用于检索相关文章:"`。

### 5.5 Chroma 向量存储

**位置**:`src/edurag/storage/vector_store.py`

**职责**:封装 Chroma 的增删查。

**Collection 设计**:
- Collection 名:`questions`
- 每个向量的 metadata 存:`{question_id, subject, grade, difficulty, question_type}`
- 便于后续做 metadata 过滤

**接口**:
```python
class VectorStore:
    def __init__(self, persist_dir: Path, collection_name: str = "questions"): ...

    def add_questions(self, questions: list[Question], embeddings: list[list[float]]): ...

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 30,
        filter_dict: dict | None = None,
    ) -> list[tuple[str, float]]:
        """返回 [(question_id, distance), ...]"""

    def get_by_ids(self, ids: list[str]) -> list[Question]: ...
```

### 5.6 BM25 检索

**位置**:`src/edurag/storage/bm25_store.py`

**职责**:用 `rank_bm25` 建内存索引,每次服务启动时从 SQLite 加载所有题目重建。

**接口**:
```python
class BM25Store:
    def __init__(self): ...

    def build_from_questions(self, questions: list[Question]):
        """用 title + stem + explanation 拼接后分词建索引。中文用 jieba 分词。"""

    def search(self, query: str, top_k: int = 30) -> list[tuple[str, float]]:
        """返回 [(question_id, score), ...]"""
```

**依赖补充**:需要加 `jieba` 做中文分词。

### 5.7 SQLite 元数据存储

**位置**:`src/edurag/storage/sqlite_store.py`

**职责**:存完整题目数据,支持按结构化字段过滤。

**表结构**(用 SQLModel 定义):
```python
class QuestionTable(SQLModel, table=True):
    id: str = Field(primary_key=True)
    subject: str = Field(index=True)
    grade: str = Field(index=True)
    difficulty: int = Field(index=True)
    question_type: str = Field(index=True)
    knowledge_points_json: str  # JSON 序列化的 list
    stem: str
    options_json: str | None
    answer: str
    explanation: str
    has_formula: bool
    has_image: bool
    image_paths_json: str
    source: str
    normalized_stem: str | None
    normalized_explanation: str | None
```

**接口**:
```python
class SQLiteStore:
    def __init__(self, db_path: Path): ...
    def create_tables(self): ...
    def add_questions(self, questions: list[Question]): ...
    def get_by_id(self, question_id: str) -> Question | None: ...
    def get_by_ids(self, question_ids: list[str]) -> list[Question]: ...
    def filter(
        self,
        subject: str | None = None,
        grade: str | None = None,
        difficulty_min: int | None = None,
        difficulty_max: int | None = None,
        question_types: list[str] | None = None,
        knowledge_points: list[str] | None = None,
    ) -> list[str]:
        """返回满足条件的 question_id 列表(仅 ID,用于后续和向量结果取交集)"""
    def count(self) -> int: ...
```

### 5.8 Query 理解层

#### 5.8.1 意图分类

**位置**:`src/edurag/query_understanding/intent_classifier.py`

**接口**:
```python
class IntentClassifier:
    def __init__(self, llm: LLMClient, prompt_loader: PromptLoader): ...
    def classify(self, raw_text: str) -> Intent: ...
```

调用 `prompts/intent_classification.yaml`,用 `call_structured` 返回 `{intent, reason}`,只取 intent。

#### 5.8.2 Query 改写

**位置**:`src/edurag/query_understanding/query_rewriter.py`

对搜题和出题两种意图使用不同的 prompt:
- `prompts/query_rewrite_search.yaml`:把口语化输入改写成更规范的题目描述
- `prompts/query_rewrite_generate.yaml`:把模糊需求改写成明确要求

**接口**:
```python
class QueryRewriter:
    def rewrite(self, raw_text: str, intent: Intent) -> str: ...
```

#### 5.8.3 约束抽取

**位置**:`src/edurag/query_understanding/constraint_extractor.py`

仅在 GENERATE 意图下调用。用 `call_structured` 解析为 `QueryConstraint`。

**接口**:
```python
class ConstraintExtractor:
    def extract(self, rewritten_text: str) -> QueryConstraint: ...
```

### 5.9 三路召回 + RRF 融合

#### 5.9.1 RRF 融合算法

**位置**:`src/edurag/retrieval/rrf_fusion.py`

**算法**:
```
RRF_score(d) = Σ_i (1 / (k + rank_i(d)))
```
其中 `k = 60`(经验值),`rank_i(d)` 是文档 d 在第 i 个检索器中的排名(从 1 开始)。

**接口**:
```python
def rrf_fuse(
    ranked_lists: list[list[tuple[str, float]]],
    k: int = 60,
    top_k: int = 30,
) -> list[tuple[str, float]]:
    """
    输入:多个 [(doc_id, score), ...] 列表(已按各自分数降序)
    输出:融合后的 [(doc_id, rrf_score), ...],按 RRF 分数降序
    """
```

**测试要求**:
- 测两个列表完全一致时,结果顺序不变
- 测两个列表完全相反时,融合后顺序合理
- 测一个 doc 只在一个列表出现的情况

#### 5.9.2 混合检索协调器

**位置**:`src/edurag/retrieval/hybrid_retriever.py`

**职责**:协调 BM25、向量检索、结构化过滤三路召回,然后用 RRF 融合。

**流程**:
1. 如果传入了 `QueryConstraint`(出题路径),先用 SQLiteStore.filter 得到候选 ID 集合
2. BM25 检索 top 30
3. 向量检索 top 30
4. 如果有候选 ID 集合,BM25 和向量结果都先用候选集合过滤
5. RRF 融合 → 返回 top 30

**接口**:
```python
class HybridRetriever:
    def __init__(
        self,
        bm25_store: BM25Store,
        vector_store: VectorStore,
        sqlite_store: SQLiteStore,
        embedder: Embedder,
    ): ...

    def retrieve(
        self,
        query: str,
        constraint: QueryConstraint | None = None,
        top_k: int = 30,
    ) -> list[RetrievedQuestion]: ...
```

### 5.10 Rerank 精排

**位置**:`src/edurag/rerank/reranker.py`

**职责**:加载 `bge-reranker-base`,对召回结果精排。

**接口**:
```python
class Reranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base"): ...

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedQuestion],
        top_k: int = 10,
    ) -> list[RetrievedQuestion]:
        """
        对 candidates 中的每个 question 计算 (query, question.stem) 的 relevance 分数,
        按分数降序返回 top_k。同时更新每个 RetrievedQuestion 的 score 和 source_stage。
        """
```

### 5.11 多样性控制(出题专用)

#### 5.11.1 MMR

**位置**:`src/edurag/diversity/mmr.py`

**算法**:
```
MMR(q, D_selected, D_candidates) =
    argmax_{d ∈ D_candidates}
        [λ * Sim(q, d) - (1-λ) * max_{d' ∈ D_selected} Sim(d, d')]
```

**接口**:
```python
def mmr_select(
    query_embedding: list[float],
    candidates: list[RetrievedQuestion],
    candidate_embeddings: list[list[float]],
    k: int,
    lambda_param: float = 0.5,
) -> list[RetrievedQuestion]:
    """从 candidates 中按 MMR 策略选出 k 个"""
```

#### 5.11.2 分组采样

**位置**:`src/edurag/diversity/grouped_sampling.py`

**职责**:按知识点分组,每组至少选一道,保证覆盖度。

**接口**:
```python
def grouped_sample(
    candidates: list[RetrievedQuestion],
    target_count: int,
    group_by: Literal["knowledge_points", "question_type", "difficulty"] = "knowledge_points",
) -> list[RetrievedQuestion]: ...
```

### 5.12 主 Pipeline

#### 5.12.1 搜题 Pipeline

**位置**:`src/edurag/pipeline/search_pipeline.py`

```python
class SearchPipeline:
    def __init__(
        self,
        query_rewriter: QueryRewriter,
        hybrid_retriever: HybridRetriever,
        reranker: Reranker,
        llm: LLMClient,
        prompt_loader: PromptLoader,
    ): ...

    def run(self, raw_text: str, top_k: int = 10) -> SearchResponse:
        """
        流程:
        1. query_rewriter.rewrite(raw_text, "SEARCH")
        2. hybrid_retriever.retrieve(rewritten, constraint=None, top_k=30)
        3. reranker.rerank(rewritten, candidates, top_k=top_k)
        4. 调用 similarity_explanation prompt 生成解释
        5. 组装 SearchResponse 返回
        """
```

#### 5.12.2 出题 Pipeline

**位置**:`src/edurag/pipeline/generate_pipeline.py`

```python
class GeneratePipeline:
    def __init__(
        self,
        query_rewriter: QueryRewriter,
        constraint_extractor: ConstraintExtractor,
        hybrid_retriever: HybridRetriever,
        reranker: Reranker,
        embedder: Embedder,
    ): ...

    def run(self, raw_text: str) -> GenerateResponse:
        """
        流程:
        1. query_rewriter.rewrite(raw_text, "GENERATE")
        2. constraint = constraint_extractor.extract(rewritten)
        3. candidates = hybrid_retriever.retrieve(rewritten, constraint, top_k=30)
        4. reranked = reranker.rerank(rewritten, candidates, top_k=min(constraint.count * 3, 30))
        5. 如果 reranked 数量少于 constraint.count,直接返回(不足)
        6. 对 reranked 做 embedding,跑 mmr_select(k=constraint.count)
        7. 再跑 grouped_sample 做知识点覆盖兜底
        8. 组装 coverage_report(按知识点统计、按难度统计)
        9. 返回 GenerateResponse
        """
```

### 5.13 FastAPI 接口

**位置**:`src/edurag/api/routes.py`

**端点**:
```
POST /api/v1/search
    Request: {"text": str, "top_k": int}
    Response: SearchResponse

POST /api/v1/generate
    Request: {"text": str}
    Response: GenerateResponse

POST /api/v1/chat
    Request: {"text": str, "top_k": int}
    Response: SearchResponse | GenerateResponse
    # 先做意图分类,再路由到对应 pipeline

GET /api/v1/stats
    Response: {"total_questions": int, "by_subject": dict, "by_grade": dict}

GET /health
    Response: {"status": "ok"}
```

### 5.14 CLI 工具

#### 5.14.1 索引构建

**位置**:`src/edurag/cli/build_index.py`

**命令**:`python -m edurag.cli.build_index --input data/seed_questions.jsonl`

**流程**:
1. 加载 JSONL 题库
2. 对每道题做公式归一化,填充 `normalized_stem` 和 `normalized_explanation`
3. 批量计算 embedding
4. 写入 SQLite、Chroma
5. BM25 索引不需要持久化(启动时重建),跳过
6. 打印统计信息

#### 5.14.2 种子数据生成

**位置**:`src/edurag/cli/seed_data.py`

**命令**:`python -m edurag.cli.seed_data --count 300 --output data/seed_questions.jsonl`

**策略**:
- 提供一个小的 "手写题目库"(约 30 道,覆盖各学科各难度),作为 few-shot 示例
- 剩余的题通过 LLM 生成:每次 prompt 传入 5 个 few-shot,让 LLM 生成 5 道新题
- LLM 生成后必须通过 Pydantic 校验,校验失败的丢弃
- 支持断点续传:如果输出文件已存在,读取已有数量,只生成差额

**注意**:这部分代码要写得健壮,因为要跑很多次 LLM 调用。必须:
- 每生成一批就 flush 到文件
- 打印进度
- 失败重试

#### 5.14.3 交互式 CLI

**位置**:`src/edurag/cli/interactive.py`

**命令**:`python -m edurag.cli.interactive`

一个简单的 REPL:用户输入查询,系统打印结果。用于开发期快速验证。

---

## 6. 评测体系

### 6.1 评测集格式

**位置**:`data/eval_queries.jsonl`

每行一个 JSON 对象:
```json
{
  "query_id": "E001",
  "raw_text": "帮我找一道关于二次函数顶点的题",
  "intent": "SEARCH",
  "ground_truth_ids": ["Q000042", "Q000138"],
  "notes": "评测者备注"
}
```

或(出题):
```json
{
  "query_id": "E051",
  "raw_text": "给我出 5 道高二数学导数选择题,难度 3 分",
  "intent": "GENERATE",
  "expected_constraint": {
    "subject": "数学",
    "grade": "高二",
    "difficulty_min": 3,
    "difficulty_max": 3,
    "question_types": ["选择题"],
    "knowledge_points": ["导数"],
    "count": 5
  },
  "notes": ""
}
```

**规模要求**:至少 50 条 SEARCH + 50 条 GENERATE,共 100 条。由开发者手工构造(文档只约定格式,不要求 AI 自动生成评测集)。

### 6.2 评测指标

**位置**:`evaluation/metrics.py`

**搜题指标**:
```python
def recall_at_k(predicted_ids: list[str], ground_truth: list[str], k: int) -> float: ...
def mrr(predicted_ids: list[str], ground_truth: list[str]) -> float: ...
def ndcg_at_k(predicted_ids: list[str], ground_truth: list[str], k: int) -> float: ...
```

**出题指标**:
```python
def constraint_satisfaction_rate(
    retrieved: list[Question],
    constraint: QueryConstraint,
) -> dict:
    """
    返回:
    {
        "count_match": bool,
        "difficulty_match_rate": float,
        "subject_match_rate": float,
        "knowledge_coverage": float,  # 要求知识点的覆盖率
        "overall_score": float,  # 加权综合
    }
    """

def diversity_score(retrieved: list[Question]) -> dict:
    """
    返回:
    {
        "knowledge_point_coverage": int,  # 不同知识点数
        "difficulty_spread": float,  # 难度的标准差
        "type_entropy": float,  # 题型熵
    }
    """
```

### 6.3 Baseline 实现

**位置**:`evaluation/baselines.py`

必须实现以下 4 个 baseline:

1. **BaselineBM25Only**:只用 BM25 检索,无 rerank
2. **BaselineVectorOnly**:只用向量检索,无 rerank
3. **BaselineSimpleFusion**:BM25 + 向量,用简单加权融合(0.5/0.5),无 rerank
4. **BaselineFullSystem**:完整系统(RRF + Rerank + 公式归一化)

每个 baseline 都实现同一个接口:
```python
class BaseRetrieverBaseline(ABC):
    @abstractmethod
    def retrieve(self, query: str, constraint: QueryConstraint | None, top_k: int) -> list[str]: ...
```

### 6.4 评测主脚本

**位置**:`evaluation/run_eval.py`

**命令**:`python -m evaluation.run_eval --eval-file data/eval_queries.jsonl --output evaluation/results/`

**流程**:
1. 加载评测集
2. 对每个 baseline,跑所有 query
3. 计算指标,输出表格(markdown 格式)
4. 保存结果到 `results/{timestamp}_summary.md`

**输出示例**:
```markdown
| Method          | Recall@5 | Recall@10 | MRR    | NDCG@10 |
|-----------------|----------|-----------|--------|---------|
| BM25 Only       | 0.52     | 0.68      | 0.41   | 0.58    |
| Vector Only     | 0.61     | 0.76      | 0.49   | 0.66    |
| Simple Fusion   | 0.64     | 0.79      | 0.52   | 0.69    |
| Full System     | 0.73     | 0.86      | 0.61   | 0.78    |
```

### 6.5 消融实验

**位置**:`evaluation/ablation.py`

依次关闭以下模块,观察指标变化:
- 关闭公式归一化
- 关闭 Rerank
- 关闭 Query 改写
- 关闭 RRF 融合(退化为 Vector Only)

输出 ablation 表格。

---

## 7. 配置

### 7.1 config.example.yaml

```yaml
llm:
  provider: "qwen"  # qwen / local_vllm / ollama
  base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
  api_key_env: "DASHSCOPE_API_KEY"  # 从环境变量读
  model: "qwen2.5-7b-instruct"
  timeout: 30
  max_retries: 3
  temperature: 0.0

embedding:
  model: "BAAI/bge-large-zh-v1.5"
  device: "cpu"  # cpu / cuda / mps
  batch_size: 32
  query_prefix: "为这个句子生成表示以用于检索相关文章:"

reranker:
  model: "BAAI/bge-reranker-base"
  device: "cpu"
  batch_size: 16

storage:
  sqlite_path: "data/edurag.db"
  chroma_persist_dir: "data/chroma_db"

retrieval:
  bm25_top_k: 30
  vector_top_k: 30
  rrf_k: 60
  final_top_k: 10

diversity:
  mmr_lambda: 0.5

api:
  host: "0.0.0.0"
  port: 8000

logging:
  level: "INFO"
  file: "logs/edurag.log"
```

### 7.2 配置加载

用 `pydantic-settings` 定义 `Settings` 类,从 `config.yaml` + 环境变量加载。

---

## 8. 开发阶段划分(给 AI 工具的执行顺序)

**严格按照以下顺序实现,每个阶段完成后跑对应的测试再进入下一阶段。**

### Stage 1:基建(第 1 天)
- [ ] 创建项目结构、`pyproject.toml`、`.gitignore`
- [ ] 实现 `schemas/`(Question / Query / Response)
- [ ] 实现 `config.py` 和 `config.example.yaml`
- [ ] 实现 `logger.py`
- [ ] 实现 `LLMClient` 和 `PromptLoader`
- [ ] 写一个 smoke test:用 LLMClient 调一个 "你好" 的 prompt,返回结果
- ✅ **验收**:能跑通 `python -c "from edurag.llm import LLMClient; ..."` 拿到 LLM 回复

### Stage 2:存储层(第 2 天)
- [ ] 实现 `FormulaNormalizer` + 单测
- [ ] 实现 `Embedder`
- [ ] 实现 `SQLiteStore`
- [ ] 实现 `VectorStore`(Chroma)
- [ ] 实现 `BM25Store`
- ✅ **验收**:写一个脚本,手动塞 3 道题进去,三种检索各跑一次都能返回结果

### Stage 3:种子数据(第 3 天)
- [ ] 手写 30 道题作为种子(覆盖数学/物理/化学,各年级)
- [ ] 实现 `seed_data.py`
- [ ] 跑一次生成 300 道题
- [ ] 人工快速检查前 20 道的质量
- ✅ **验收**:`data/seed_questions.jsonl` 至少有 300 条符合 schema 的题

### Stage 4:索引构建(第 4 天)
- [ ] 实现 `build_index.py`
- [ ] 跑一次构建全量索引
- ✅ **验收**:SQLite 有 300+ 条记录,Chroma collection 有 300+ 向量

### Stage 5:Query 理解(第 5 天)
- [ ] 写 3 个 prompt YAML 文件
- [ ] 实现 `IntentClassifier`、`QueryRewriter`、`ConstraintExtractor`
- [ ] 写单测(mock LLM 返回)
- ✅ **验收**:对 5 个真实 query 手动跑一次,输出合理

### Stage 6:检索层(第 6-7 天)
- [ ] 实现 `rrf_fusion` + 单测
- [ ] 实现 `HybridRetriever`
- [ ] 实现 `Reranker`
- [ ] 实现 `MMR` + `grouped_sample` + 单测
- ✅ **验收**:对 "二次函数顶点" 查询能返回合理结果

### Stage 7:主 Pipeline(第 8 天)
- [ ] 实现 `SearchPipeline` 和 `GeneratePipeline`
- [ ] 实现 `interactive.py` CLI
- ✅ **验收**:在 CLI 里跑 10 个查询,结果看起来合理

### Stage 8:API 层(第 9 天)
- [ ] 实现 `FastAPI` routes
- [ ] 写简单的 curl 测试脚本
- ✅ **验收**:`curl -X POST /api/v1/chat -d '...'` 能拿到响应

### Stage 9:评测集与指标(第 10-11 天)
- [ ] 人工构造 100 条评测 query
- [ ] 实现 `metrics.py`
- [ ] 实现 4 个 baseline
- [ ] 实现 `run_eval.py`
- [ ] 跑第一轮完整评测
- ✅ **验收**:`evaluation/results/` 下有 markdown 格式的评测报告

### Stage 10:消融实验(第 12 天)
- [ ] 实现 `ablation.py`
- [ ] 跑消融实验
- ✅ **验收**:ablation 表格显示每个模块都有正向贡献

### Stage 11:收尾(第 13-14 天)
- [ ] 写完整 README(含架构图、评测结果、复现步骤)
- [ ] Dockerfile + docker-compose.yml
- [ ] 可选:Streamlit demo UI
- [ ] 可选:录 3 分钟 demo 视频
- ✅ **验收**:`docker-compose up` 能启动服务

---

## 9. 测试要求

### 9.1 单元测试覆盖要求
- `formula_normalizer.py`:≥ 20 个用例
- `rrf_fusion.py`:≥ 5 个用例
- `mmr.py`:≥ 5 个用例
- `metrics.py`:≥ 10 个用例(含边界情况)

### 9.2 集成测试
- 至少 1 个 e2e 测试:塞 10 道题进去,跑完整搜题 pipeline,断言返回的 TopK 中包含预期的 ID

### 9.3 不要求覆盖率
但跑 `pytest` 必须全绿。

---

## 10. 文档要求

### 10.1 README.md 必须包含

1. **项目简介**(3 句话)
2. **架构图**(用 Mermaid)
3. **核心特性**(带 emoji 的 bullet list)
4. **快速开始**(5 条命令之内能跑起来)
5. **技术栈**
6. **评测结果**(直接贴 markdown 表格)
7. **项目结构**
8. **设计决策**(简单讲为什么选 RRF、为什么做公式归一化、为什么分搜题/出题两条路径)
9. **已知限制**(诚实列出做不到的事)
10. **未来改进方向**

### 10.2 代码注释要求

- 每个模块顶部有一个 docstring 说明模块职责
- 每个公开类和函数都有 docstring(Google 风格)
- 复杂算法处(RRF、MMR、公式归一化)要有 "为什么这么做" 的行内注释

---

## 11. 不要做的事(重要)

1. ❌ **不要用 LangChain / LlamaIndex**。本项目所有检索逻辑自己实现,目的是展示底层理解能力。
2. ❌ **不要引入 Redis、Celery、Kafka 等重型依赖**。本期所有东西内存 + SQLite + Chroma 就够。
3. ❌ **不要做前端(除了可选的 Streamlit demo)**。
4. ❌ **不要做用户系统、鉴权、RBAC**。
5. ❌ **不要追求极致性能**。能跑就行,本期不做 profiling 和优化。
6. ❌ **不要抽象过度**。没有第二个实现的地方不要写抽象基类,直接具体类即可。
7. ❌ **不要把 prompt 写在 Python 代码里**。全部放 YAML。
8. ❌ **不要在业务代码里直接调 OpenAI SDK**。必须通过 LLMClient。
9. ❌ **不要跳过评测集环节**。评测是这个项目的核心卖点之一,没有评测就等于没做。

---

## 12. 交付清单

完成后应该有:

1. ✅ 完整可跑的代码仓库
2. ✅ 300+ 道题的种子题库
3. ✅ 100 条评测集
4. ✅ 完整评测报告(4 baseline 对比 + 消融实验)
5. ✅ 详细 README
6. ✅ 可以 `docker-compose up` 启动的服务
7. ✅ 至少 40+ 个单元测试全绿
8. ✅ 一个 5 分钟能讲清楚的项目故事

---

## 13. 给 AI Coding 工具的最后叮嘱

1. **每个 Stage 开始前先列出这个 Stage 要改动的文件清单,让用户确认**
2. **每个 Stage 完成后运行测试,把结果贴给用户**
3. **如果用户提出某个设计不合理,优先改文档再改代码**,保持文档和代码同步
4. **遇到依赖冲突或模型下载失败,立即停下来和用户沟通**,不要自己乱改依赖版本
5. **永远不要在代码里硬编码 API key**,只从环境变量读

---

**文档结束。开始 Stage 1。**
