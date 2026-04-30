# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

## Project Overview

**EduRAG** is a hybrid-retrieval Q&A system over a structured Chinese high-school question bank. Users interact via natural language for two intents: **SEARCH** (find similar questions) and **GENERATE** (compose a question set).

**PRD.md 是本项目唯一的真相来源。** 任何与 PRD 冲突的决策都必须先和用户确认，不允许擅自偏离文档设计。实现前请完整阅读 PRD.md。

---

## Key Commands

All commands assume the project is set up with `uv` and the package is installed in editable mode (`uv pip install -e .`).

```bash
# Run all tests (must be fully green)
pytest

# Run a single test file
pytest tests/test_formula_normalizer.py -v

# Run a single test by name
pytest tests/test_rrf_fusion.py::test_identical_lists -v

# Build the index from seed data
python -m edurag.cli.build_index --input data/seed_questions.jsonl

# Generate seed questions (supports resume if file already exists)
python -m edurag.cli.seed_data --count 300 --output data/seed_questions.jsonl

# Start interactive CLI (for development-time validation)
python -m edurag.cli.interactive

# Start the FastAPI server
uvicorn edurag.api.main:app --reload --host 0.0.0.0 --port 8000

# Run evaluation against all baselines
python -m evaluation.run_eval --eval-file data/eval_queries.jsonl --output evaluation/results/

# Run ablation experiment
python -m evaluation.ablation
```

---

## Architecture

The request flow splits on intent after query understanding:

```
User Query
  └─► IntentClassifier (LLM)
        ├─► SEARCH path:
        │     QueryRewriter → HybridRetriever → Reranker → SimilarityExplanation (LLM) → SearchResponse
        └─► GENERATE path:
              QueryRewriter → ConstraintExtractor (LLM) → HybridRetriever (with SQLite filter) → Reranker → MMR + GroupedSample → GenerateResponse
```

**HybridRetriever** coordinates three retrieval arms:
1. BM25 (`rank_bm25` + jieba tokenisation) — keyword match
2. Vector (`chromadb` + `BAAI/bge-large-zh-v1.5`) — semantic match
3. Structured filter (`SQLiteStore.filter`) — hard constraints for GENERATE path

Results are merged with **RRF** (`k=60`), then precision-ranked by `BAAI/bge-reranker-base`.

**Source layout** (`src/edurag/`):

| Package | Responsibility |
|---|---|
| `schemas/` | Pydantic models: `Question`, `UserQuery`, `QueryConstraint`, `ParsedQuery`, `SearchResponse`, `GenerateResponse` |
| `config.py` | `Settings` loaded from `config.yaml` via pydantic-settings |
| `llm/` | `LLMClient` (sole entry point for all LLM calls); `PromptLoader` (Jinja2 YAML templates) |
| `storage/` | `SQLiteStore` (metadata + structured filter), `VectorStore` (Chroma), `BM25Store` (in-memory, rebuilt on startup) |
| `indexing/` | `FormulaNormalizer` (SymPy + regex), `Embedder` (BGE), `pipeline.py` (offline index build) |
| `query_understanding/` | `IntentClassifier`, `QueryRewriter`, `ConstraintExtractor` |
| `retrieval/` | `rrf_fuse()`, `HybridRetriever` |
| `rerank/` | `Reranker` (cross-encoder) |
| `diversity/` | `mmr_select()`, `grouped_sample()` — GENERATE path only |
| `pipeline/` | `SearchPipeline`, `GeneratePipeline` — top-level orchestration |
| `api/` | FastAPI app + routes |
| `cli/` | `build_index`, `seed_data`, `interactive` |

**Non-source directories:**

- `prompts/` — all LLM prompt templates as Jinja2 YAML (`system:` + `user:` keys)
- `data/` — `seed_questions.jsonl`, `eval_queries.jsonl`, `chroma_db/` (gitignored)
- `evaluation/` — baselines, metrics, `run_eval.py`, `ablation.py`, `results/`

---

## 给 AI Coding 工具的前置说明（PRD 第 0 节，10 条原则）

1. **严格按照 PRD 的模块划分和接口定义实现**。如果某个设计点存在疑问，先提问再实现，不要擅自发挥。
2. **每完成一个模块，先跑一次最小 smoke test 确认能用**，再进入下一个模块。
3. **所有代码必须有类型注解**（Python 3.11+ type hints）。
4. **所有对外接口必须用 Pydantic 模型定义输入输出**。
5. **关键决策点写注释解释「为什么这么做」**，不要只写「做了什么」。
6. **不要引入文档之外的第三方库**，除非先和用户确认。
7. **不要使用任何付费 API**。全链路本地可跑（LLM 默认用 Qwen/DashScope，可切换本地 vLLM/Ollama）。
8. **所有文本 prompt 放在 `prompts/` 目录的 YAML 文件里**，不要硬编码在 Python 代码中。
9. **配置项统一放在 `config.yaml` 中**，通过 pydantic-settings 加载。
10. **遇到「这里可以有多种实现」的情况，选择最简单的那种**，不要过度设计。

---

## 明确不做的事（PRD 第 11 节，完整列表）

1. ❌ **不要用 LangChain / LlamaIndex** — 所有检索逻辑自己实现，目的是展示底层理解能力。
2. ❌ **不要引入 Redis、Celery、Kafka 等重型依赖** — 本期所有东西内存 + SQLite + Chroma 就够。
3. ❌ **不要做前端**（除了可选的 Streamlit demo）。
4. ❌ **不要做用户系统、鉴权、RBAC**。
5. ❌ **不要追求极致性能** — 能跑就行，本期不做 profiling 和优化。
6. ❌ **不要抽象过度** — 没有第二个实现的地方不要写抽象基类，直接具体类即可。
7. ❌ **不要把 prompt 写在 Python 代码里** — 全部放 YAML。
8. ❌ **不要在业务代码里直接调 OpenAI SDK** — 必须通过 `LLMClient`。
9. ❌ **不要跳过评测集环节** — 评测是这个项目的核心卖点之一，没有评测就等于没做。

---

## Additional Hard Rules

- **All config comes from `config.yaml`** loaded via `pydantic-settings` — never hardcode paths or model names.
- **API keys only from environment variables** — `config.yaml` stores the env-var *name*, not the value.
- **Every public class and function needs a Google-style docstring**; complex algorithms (RRF, MMR, formula normalisation) need inline "why" comments.

---

## Development Workflow

**Each Stage must be completed and tested before the next begins.**

| Stage | Focus |
|---|---|
| 1 | Scaffolding: `pyproject.toml`, schemas, config, logger, LLMClient, PromptLoader |
| 2 | Storage: FormulaNormalizer, Embedder, SQLiteStore, VectorStore, BM25Store |
| 3 | Seed data: 30 hand-written questions + `seed_data.py` to LLM-generate 300 total |
| 4 | Index build: `build_index.py`, populate SQLite + Chroma |
| 5 | Query understanding: intent classification, query rewriting, constraint extraction |
| 6 | Retrieval: RRF fusion, HybridRetriever, Reranker, MMR, grouped sampling |
| 7 | Pipelines: SearchPipeline, GeneratePipeline, interactive CLI |
| 8 | API: FastAPI routes for `/api/v1/search`, `/generate`, `/chat`, `/stats`, `/health` |
| 9 | Evaluation: 100-query eval set, metrics, 4 baselines, run_eval |
| 10 | Ablation experiments |
| 11 | README, Dockerfile, docker-compose, optional Streamlit UI |

**Before starting a Stage:** list all files to be created/modified and get user confirmation.  
**After finishing a Stage:** run the relevant tests and show results to the user.

---

## Configuration

Copy `config.example.yaml` → `config.yaml` and set the appropriate `api_key_env` variable in the environment. The LLM defaults to Qwen via DashScope; switch to local vLLM/Ollama by changing `llm.base_url` and `llm.provider` in `config.yaml`.

BGE query embedding requires the prefix `"为这个句子生成表示以用于检索相关文章:"` — this is handled inside `Embedder.embed_query()`, not at the call site.

BM25 index is not persisted to disk; it is rebuilt from SQLite every time the service starts.

---

## Testing Requirements

Modules with minimum test counts (all must pass `pytest`):
- `formula_normalizer.py` — ≥ 20 cases, must include a mixed-formula scenario
- `rrf_fusion.py` — ≥ 5 cases (identical lists, reversed lists, partial overlap)
- `mmr.py` — ≥ 5 cases
- `metrics.py` — ≥ 10 cases including edge cases

At least one e2e integration test: insert 10 questions, run the full search pipeline, assert expected IDs appear in TopK results.
