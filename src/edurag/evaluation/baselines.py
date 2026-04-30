"""4 个 Baseline 检索器。

每个 Baseline 实现统一的 `BaseRetrieverBaseline` 接口，
供 run_eval.py 对所有 baseline 使用同一套评测逻辑。

Baseline 列表：
  1. BaselineBM25Only      — 只用 BM25，无 rerank
  2. BaselineVectorOnly    — 只用向量检索，无 rerank
  3. BaselineSimpleFusion  — BM25 + 向量，min-max 归一化后 0.5/0.5 加权，无 rerank
  4. BaselineFullSystem    — 完整系统（HybridRetriever RRF + Reranker）

其中 BaselineBM25Only 和 BaselineVectorOnly 不使用 constraint 过滤，
因为这两路本身就没有 structured filter 支持。
"""

from abc import ABC, abstractmethod
from pathlib import Path

from edurag.config import get_settings
from edurag.indexing.embedder import Embedder
from edurag.query_understanding.query_rewriter import QueryRewriter
from edurag.rerank.reranker import Reranker
from edurag.retrieval.bm25_retriever import BM25Retriever
from edurag.retrieval.hybrid_retriever import HybridRetriever
from edurag.retrieval.structured_filter import StructuredFilter
from edurag.retrieval.vector_retriever import VectorRetriever
from edurag.schemas.query import QueryConstraint
from edurag.storage.bm25_store import BM25Store
from edurag.storage.sqlite_store import SQLiteStore
from edurag.storage.vector_store import VectorStore


class BaseRetrieverBaseline(ABC):
    """所有 Baseline 的统一抽象基类。"""

    @abstractmethod
    def retrieve(
        self,
        query: str,
        constraint: QueryConstraint | None,
        top_k: int,
    ) -> list[str]:
        """执行检索，返回题目 ID 列表（按相关性降序）。

        Args:
            query: 检索查询文本（已经是改写后的）。
            constraint: 结构化约束（GENERATE 路径传入，SEARCH 为 None）。
            top_k: 返回数量上限。

        Returns:
            按相关性降序排列的 question_id 列表。
        """
        ...


class BaselineBM25Only(BaseRetrieverBaseline):
    """只用 BM25 关键词检索，无向量、无 rerank。"""

    name = "BM25Only"

    def __init__(self) -> None:
        settings = get_settings()
        sqlite = SQLiteStore(Path(settings.storage.sqlite_path))
        sqlite.create_tables()

        bm25_store = BM25Store()
        all_qs = sqlite.get_all()
        bm25_store.build_from_questions(all_qs)

        self._bm25 = BM25Retriever(bm25_store, sqlite)

    def retrieve(
        self,
        query: str,
        constraint: QueryConstraint | None,
        top_k: int,
    ) -> list[str]:
        results = self._bm25.retrieve(query, top_k=top_k, candidate_ids=None)
        return [r.question.id for r in results]


class BaselineVectorOnly(BaseRetrieverBaseline):
    """只用向量语义检索，无 BM25、无 rerank。"""

    name = "VectorOnly"

    def __init__(self) -> None:
        settings = get_settings()
        sqlite = SQLiteStore(Path(settings.storage.sqlite_path))
        sqlite.create_tables()

        embedder = Embedder(
            model_name=settings.embedding.model,
            device=settings.embedding.device,
            query_prefix=settings.embedding.query_prefix,
        )
        vector_store = VectorStore(
            persist_dir=Path(settings.storage.chroma_persist_dir),
            collection_name="questions",
        )

        self._vec = VectorRetriever(vector_store, sqlite, embedder)

    def retrieve(
        self,
        query: str,
        constraint: QueryConstraint | None,
        top_k: int,
    ) -> list[str]:
        results = self._vec.retrieve(query, top_k=top_k, candidate_ids=None)
        return [r.question.id for r in results]


class BaselineSimpleFusion(BaseRetrieverBaseline):
    """BM25 + 向量 简单加权融合（各 0.5），无 rerank。

    两路分数分别做 min-max 归一化到 [0,1]，
    再按 0.5/0.5 权重相加，按融合分降序取 top_k。
    """

    name = "SimpleFusion"

    def __init__(self) -> None:
        settings = get_settings()
        sqlite = SQLiteStore(Path(settings.storage.sqlite_path))
        sqlite.create_tables()

        # BM25
        bm25_store = BM25Store()
        all_qs = sqlite.get_all()
        bm25_store.build_from_questions(all_qs)
        self._bm25 = BM25Retriever(bm25_store, sqlite)

        # Vector
        embedder = Embedder(
            model_name=settings.embedding.model,
            device=settings.embedding.device,
            query_prefix=settings.embedding.query_prefix,
        )
        vector_store = VectorStore(
            persist_dir=Path(settings.storage.chroma_persist_dir),
            collection_name="questions",
        )
        self._vec = VectorRetriever(vector_store, sqlite, embedder)

    def retrieve(
        self,
        query: str,
        constraint: QueryConstraint | None,
        top_k: int,
    ) -> list[str]:
        # 各自召回 top_k*2，避免交集丢失
        bm25_raw = self._bm25.retrieve(query, top_k=top_k * 2, candidate_ids=None)
        vec_raw = self._vec.retrieve(query, top_k=top_k * 2, candidate_ids=None)

        if not bm25_raw and not vec_raw:
            return []

        # 构建 (id, bm25_score, vec_score)
        all_ids: set[str] = set()
        id_to_bm25: dict[str, float] = {}
        id_to_vec: dict[str, float] = {}

        for r in bm25_raw:
            all_ids.add(r.question.id)
            id_to_bm25[r.question.id] = r.score
        for r in vec_raw:
            all_ids.add(r.question.id)
            id_to_vec[r.question.id] = r.score

        # min-max 归一化
        def _minmax(scores: dict[str, float]) -> dict[str, float]:
            vals = list(scores.values())
            if not vals:
                return {}
            lo, hi = min(vals), max(vals)
            if hi == lo:
                return {k: 1.0 for k in scores}
            return {k: (v - lo) / (hi - lo) for k, v in scores.items()}

        norm_bm25 = _minmax(id_to_bm25)
        norm_vec = _minmax(id_to_vec)

        # 融合分数
        fused: dict[str, float] = {}
        for qid in all_ids:
            fused[qid] = 0.5 * norm_bm25.get(qid, 0.0) + 0.5 * norm_vec.get(qid, 0.0)

        return sorted(fused, key=fused.__getitem__, reverse=True)[:top_k]


class BaselineFullSystem(BaseRetrieverBaseline):
    """完整系统：HybridRetriever（RRF 融合）+ Reranker 精排。"""

    name = "FullSystem"

    def __init__(self) -> None:
        settings = get_settings()
        sqlite = SQLiteStore(Path(settings.storage.sqlite_path))
        sqlite.create_tables()

        bm25_store = BM25Store()
        all_qs = sqlite.get_all()
        bm25_store.build_from_questions(all_qs)

        embedder = Embedder(
            model_name=settings.embedding.model,
            device=settings.embedding.device,
            query_prefix=settings.embedding.query_prefix,
        )
        vector_store = VectorStore(
            persist_dir=Path(settings.storage.chroma_persist_dir),
            collection_name="questions",
        )
        reranker = Reranker(
            model_name=settings.reranker.model,
            device=settings.reranker.device,
            batch_size=settings.reranker.batch_size,
        )

        bm25_retriever = BM25Retriever(bm25_store, sqlite)
        vector_retriever = VectorRetriever(vector_store, sqlite, embedder)
        structured_filter = StructuredFilter(sqlite)
        hybrid = HybridRetriever(bm25_retriever, vector_retriever, structured_filter, sqlite)

        self._hybrid = hybrid
        self._reranker = reranker

    def retrieve(
        self,
        query: str,
        constraint: QueryConstraint | None,
        top_k: int,
    ) -> list[str]:
        candidates = self._hybrid.retrieve(query, constraint=constraint, top_k=30)
        if not candidates:
            return []
        reranked = self._reranker.rerank(query, candidates, top_k=top_k)
        return [r.question.id for r in reranked]
