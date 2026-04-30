"""混合检索协调器。

协调三路召回（BM25 + 向量 + 结构化过滤）并用 RRF 融合，
是整个检索层的统一入口。

流程（PRD 5.9.2）：
  1. GENERATE 路径：先用 StructuredFilter 获取候选 ID 集合（硬约束过滤）
  2. BM25 检索 top_k 条（若有候选集，在候选集内检索）
  3. 向量检索 top_k 条（若有候选集，在候选集内检索）
  4. RRF 融合两路结果 → 返回最终 top_k 条
"""

from edurag.logger import logger
from edurag.retrieval.bm25_retriever import BM25Retriever
from edurag.retrieval.rrf_fusion import rrf_fuse
from edurag.retrieval.structured_filter import StructuredFilter
from edurag.retrieval.vector_retriever import VectorRetriever
from edurag.schemas.query import QueryConstraint
from edurag.schemas.response import RetrievedQuestion
from edurag.storage.sqlite_store import SQLiteStore


class HybridRetriever:
    """三路召回 + RRF 融合混合检索器。

    Args:
        bm25_retriever: BM25Retriever 实例。
        vector_retriever: VectorRetriever 实例。
        structured_filter: StructuredFilter 实例。
        sqlite_store: 用于最终按 ID 拉取完整题目数据。
    """

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        vector_retriever: VectorRetriever,
        structured_filter: StructuredFilter,
        sqlite_store: SQLiteStore,
    ) -> None:
        self._bm25 = bm25_retriever
        self._vector = vector_retriever
        self._filter = structured_filter
        self._sqlite = sqlite_store

    def retrieve(
        self,
        query: str,
        constraint: QueryConstraint | None = None,
        top_k: int = 30,
    ) -> list[RetrievedQuestion]:
        """执行混合检索。

        Args:
            query: 改写后的查询文本。
            constraint: 结构化约束（GENERATE 路径传入，SEARCH 路径为 None）。
            top_k: 最终返回数量。

        Returns:
            RRF 融合后按分数降序排列的 RetrievedQuestion 列表。
        """
        # Step 1：结构化过滤（GENERATE 路径）
        candidate_ids: set[str] | None = None
        if constraint is not None:
            candidate_ids = self._filter.get_candidate_ids(constraint)
            if candidate_ids is not None:
                logger.debug("结构化过滤：候选 {} 道", len(candidate_ids))
                if not candidate_ids:
                    logger.warning("结构化过滤结果为空，约束可能过严")
                    return []

        # Step 2：BM25 检索
        bm25_results = self._bm25.retrieve(query, top_k=top_k, candidate_ids=candidate_ids)
        logger.debug("BM25 召回 {} 条", len(bm25_results))

        # Step 3：向量检索
        vector_results = self._vector.retrieve(query, top_k=top_k, candidate_ids=candidate_ids)
        logger.debug("向量召回 {} 条", len(vector_results))

        # Step 4：RRF 融合
        bm25_ranked = [(r.question.id, r.score) for r in bm25_results]
        vector_ranked = [(r.question.id, r.score) for r in vector_results]
        fused = rrf_fuse([bm25_ranked, vector_ranked], top_k=top_k)

        if not fused:
            return []

        # 拉取完整题目数据（RRF 只返回 ID 和融合分数）
        fused_ids = [qid for qid, _ in fused]
        id_to_rrf = {qid: score for qid, score in fused}
        questions = self._sqlite.get_by_ids(fused_ids)

        results = [
            RetrievedQuestion(
                question=q,
                score=id_to_rrf[q.id],
                rank=rank,
                source_stage="rrf",
            )
            for rank, q in enumerate(questions, start=1)
        ]

        logger.debug("RRF 融合后返回 {} 条", len(results))
        return results
