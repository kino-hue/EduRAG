"""向量检索封装。

轻量包装 VectorStore + Embedder，统一返回 RetrievedQuestion 格式。
"""

from edurag.indexing.embedder import Embedder
from edurag.schemas.response import RetrievedQuestion
from edurag.storage.sqlite_store import SQLiteStore
from edurag.storage.vector_store import VectorStore


class VectorRetriever:
    """语义向量检索器。

    Args:
        vector_store: Chroma 向量库。
        sqlite_store: 用于根据 ID 拉取完整题目数据。
        embedder: 查询 Embedding 生成器。
    """

    def __init__(
        self,
        vector_store: VectorStore,
        sqlite_store: SQLiteStore,
        embedder: Embedder,
    ) -> None:
        self._vector = vector_store
        self._sqlite = sqlite_store
        self._embedder = embedder

    def retrieve(
        self,
        query: str,
        top_k: int = 30,
        candidate_ids: set[str] | None = None,
    ) -> list[RetrievedQuestion]:
        """向量语义检索，返回 RetrievedQuestion 列表。

        Args:
            query: 查询文本（自动加 BGE 查询前缀）。
            top_k: 返回数量上限。
            candidate_ids: 若非 None，仅在此 ID 集合内检索。

        Returns:
            按余弦距离升序（相似度降序）排列的 RetrievedQuestion 列表。
        """
        query_emb = self._embedder.embed_query(query)

        # Chroma 按距离升序返回（距离越小越相似），转为相似度分数 = 1 - distance
        fetch_k = top_k * 3 if candidate_ids else top_k
        raw = self._vector.search(query_emb, top_k=fetch_k)

        if candidate_ids:
            raw = [(qid, dist) for qid, dist in raw if qid in candidate_ids]

        raw = raw[:top_k]
        if not raw:
            return []

        id_to_sim = {qid: 1.0 - dist for qid, dist in raw}
        questions = self._sqlite.get_by_ids(list(id_to_sim.keys()))

        return [
            RetrievedQuestion(
                question=q,
                score=id_to_sim[q.id],
                rank=rank,
                source_stage="vector",
            )
            for rank, q in enumerate(questions, start=1)
        ]
