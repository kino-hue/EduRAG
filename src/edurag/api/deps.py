"""FastAPI 依赖注入：应用级共享状态。

所有重型组件（模型、存储、pipeline）在启动时初始化一次，
通过 FastAPI 的 app.state 在请求间共享，避免每次请求重复加载模型。

使用方式：
    from edurag.api.deps import get_search_pipeline, get_generate_pipeline, ...
    在路由函数参数中通过 Depends() 注入。
"""

from dataclasses import dataclass
from pathlib import Path

from fastapi import Request

from edurag.config import Settings, get_settings
from edurag.indexing.embedder import Embedder
from edurag.llm.client import LLMClient
from edurag.llm.prompt_loader import PromptLoader
from edurag.pipeline.generate_pipeline import GeneratePipeline
from edurag.pipeline.search_pipeline import SearchPipeline
from edurag.query_understanding.constraint_extractor import ConstraintExtractor
from edurag.query_understanding.intent_classifier import IntentClassifier
from edurag.query_understanding.query_rewriter import QueryRewriter
from edurag.rerank.reranker import Reranker
from edurag.retrieval.bm25_retriever import BM25Retriever
from edurag.retrieval.hybrid_retriever import HybridRetriever
from edurag.retrieval.structured_filter import StructuredFilter
from edurag.retrieval.vector_retriever import VectorRetriever
from edurag.storage.bm25_store import BM25Store
from edurag.storage.sqlite_store import SQLiteStore
from edurag.storage.vector_store import VectorStore


@dataclass
class AppState:
    """应用启动时创建的共享状态，挂载在 app.state 上。"""

    settings: Settings
    sqlite: SQLiteStore
    intent_classifier: IntentClassifier
    search_pipeline: SearchPipeline
    generate_pipeline: GeneratePipeline


def build_app_state() -> AppState:
    """初始化所有组件并返回 AppState。

    在 FastAPI lifespan 启动事件中调用一次，
    所有重型模型（BGE embedding、reranker）在此完成懒加载触发。
    """
    settings = get_settings()

    project_root = Path(__file__).parent.parent.parent.parent
    prompts_dir = project_root / "prompts"

    # ---------- 基础 ----------
    llm = LLMClient(settings.llm)
    loader = PromptLoader(prompts_dir)

    # ---------- 存储 ----------
    sqlite = SQLiteStore(Path(settings.storage.sqlite_path))
    sqlite.create_tables()

    vector_store = VectorStore(
        persist_dir=Path(settings.storage.chroma_persist_dir),
        collection_name="questions",
    )

    all_questions = sqlite.get_all()
    bm25_store = BM25Store()
    if all_questions:
        bm25_store.build_from_questions(all_questions)

    # ---------- 模型 ----------
    embedder = Embedder(
        model_name=settings.embedding.model,
        device=settings.embedding.device,
        query_prefix=settings.embedding.query_prefix,
    )
    reranker = Reranker(
        model_name=settings.reranker.model,
        device=settings.reranker.device,
        batch_size=settings.reranker.batch_size,
    )

    # ---------- 检索层 ----------
    bm25_retriever = BM25Retriever(bm25_store, sqlite)
    vector_retriever = VectorRetriever(vector_store, sqlite, embedder)
    structured_filter = StructuredFilter(sqlite)
    hybrid_retriever = HybridRetriever(
        bm25_retriever, vector_retriever, structured_filter, sqlite
    )

    # ---------- Query 理解 ----------
    intent_classifier = IntentClassifier(llm, loader)
    query_rewriter = QueryRewriter(llm, loader)
    constraint_extractor = ConstraintExtractor(llm, loader)

    # ---------- Pipeline ----------
    search_pipeline = SearchPipeline(query_rewriter, hybrid_retriever, reranker, llm, loader)
    generate_pipeline = GeneratePipeline(
        query_rewriter, constraint_extractor, hybrid_retriever, reranker, embedder
    )

    return AppState(
        settings=settings,
        sqlite=sqlite,
        intent_classifier=intent_classifier,
        search_pipeline=search_pipeline,
        generate_pipeline=generate_pipeline,
    )


# ------------------------------------------------------------------ #
# FastAPI Depends 辅助函数                                             #
# ------------------------------------------------------------------ #

def get_app_state(request: Request) -> AppState:
    """从 request.app.state 取出 AppState。"""
    return request.app.state.app_state  # type: ignore[attr-defined]


def get_search_pipeline(request: Request) -> SearchPipeline:
    return get_app_state(request).search_pipeline


def get_generate_pipeline(request: Request) -> GeneratePipeline:
    return get_app_state(request).generate_pipeline


def get_intent_classifier(request: Request) -> IntentClassifier:
    return get_app_state(request).intent_classifier


def get_sqlite(request: Request) -> SQLiteStore:
    return get_app_state(request).sqlite
