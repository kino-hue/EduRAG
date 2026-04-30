"""BM25 检索封装。

轻量包装 BM25Store，统一返回 RetrievedQuestion 格式，
方便 HybridRetriever 统一处理各路结果。
"""

from edurag.schemas.query import QueryConstraint
from edurag.schemas.response import RetrievedQuestion
from edurag.storage.bm25_store import BM25Store
from edurag.storage.sqlite_store import SQLiteStore


class BM25Retriever:
    """BM25 关键词检索器。

    Args:
        bm25_store: 已建立索引的 BM25Store。
        sqlite_store: 用于根据 ID 拉取完整题目数据。
    """

    def __init__(self, bm25_store: BM25Store, sqlite_store: SQLiteStore) -> None:
        self._bm25 = bm25_store
        self._sqlite = sqlite_store

    def retrieve(
        self,
        query: str,
        top_k: int = 30,
        candidate_ids: set[str] | None = None,
    ) -> list[RetrievedQuestion]:
        """BM25 检索，返回 RetrievedQuestion 列表。

        Args:
            query: 查询文本。
            top_k: 返回数量上限。
            candidate_ids: 若非 None，仅在此 ID 集合内检索（结构化过滤）。

        Returns:
            按 BM25 分数降序排列的 RetrievedQuestion 列表。
        """
        raw = self._bm25.search(query, top_k=top_k * 2 if candidate_ids else top_k)

        if candidate_ids:
            raw = [(qid, score) for qid, score in raw if qid in candidate_ids]

        raw = raw[:top_k]
        if not raw:
            return []

        id_to_score = {qid: score for qid, score in raw}
        questions = self._sqlite.get_by_ids(list(id_to_score.keys()))

        return [
            RetrievedQuestion(
                question=q,
                score=id_to_score[q.id],
                rank=rank,
                source_stage="bm25",
            )
            for rank, q in enumerate(questions, start=1)
        ]
