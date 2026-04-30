"""Chroma 向量存储模块。

职责：
  - 存储题目 embedding 向量及元数据
  - 支持语义相似度查询（top-k）
  - 支持按元数据字段过滤（学科、年级、难度等）

为什么选 Chroma：
  - 本地持久化，无需独立服务进程
  - 支持 metadata 过滤，可在向量检索时同步过滤结构化条件
  - API 简洁，适合快速原型

Collection 设计：
  - 一个 Collection 存所有题目（名称固定为 "questions"）
  - 每条向量的 metadata 存 {question_id, subject, grade, difficulty, question_type}
  - document 字段存 normalized_stem（供 Chroma 内部可选 BM25 使用）
"""

from pathlib import Path

from edurag.logger import logger
from edurag.schemas.question import Question


class VectorStore:
    """Chroma 向量存储封装。

    Args:
        persist_dir: Chroma 持久化目录，从 config.storage.chroma_persist_dir 传入。
        collection_name: Collection 名称，默认 "questions"。

    Example:
        store = VectorStore(Path("data/chroma_db"))
        store.add_questions(questions, embeddings)
        results = store.search(query_embedding, top_k=10)
    """

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "questions",
    ) -> None:
        import chromadb

        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            # 使用余弦距离：BGE 输出已归一化，余弦相似度 = 点积，距离 = 1 - 相似度
            metadata={"hnsw:space": "cosine"},
        )
        logger.debug(
            "VectorStore 初始化，persist_dir={}，collection={}，当前向量数={}",
            persist_dir,
            collection_name,
            self._collection.count(),
        )

    def add_questions(
        self,
        questions: list[Question],
        embeddings: list[list[float]],
    ) -> None:
        """批量写入题目向量（已存在的 ID 会被覆盖）。

        Args:
            questions: 题目列表，与 embeddings 一一对应。
            embeddings: 对应题目的 embedding 向量列表。
        """
        if not questions:
            return

        ids = [q.id for q in questions]
        metadatas = [
            {
                "question_id": q.id,
                "subject": q.subject,
                "grade": q.grade,
                "difficulty": q.difficulty,
                "question_type": q.question_type,
            }
            for q in questions
        ]
        # document 存 normalized_stem（有则用，无则退回 stem）
        documents = [q.normalized_stem or q.stem for q in questions]

        # 分批 upsert：Chroma 要求同一批次内 ID 唯一，分批可避免跨批重复问题；
        # 同时控制单批大小，防止内存峰值过高。
        batch_size = 100
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self._collection.upsert(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end],
                documents=documents[start:end],
            )
        logger.info("VectorStore 写入 {} 条向量，当前总量={}", len(questions), self._collection.count())

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 30,
        filter_dict: dict | None = None,
    ) -> list[tuple[str, float]]:
        """按向量相似度检索，返回 (question_id, distance) 列表。

        Args:
            query_embedding: 查询向量（已归一化）。
            top_k: 返回数量。
            filter_dict: Chroma where 子句，如 {"subject": "数学"}。

        Returns:
            [(question_id, distance), ...]，按 distance 升序（越小越相似）。
        """
        kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, self._collection.count() or 1),
        }
        if filter_dict:
            kwargs["where"] = filter_dict

        results = self._collection.query(**kwargs)

        ids = results["ids"][0]
        distances = results["distances"][0]
        return list(zip(ids, distances))

    def get_by_ids(self, ids: list[str]) -> list[Question]:
        """按 ID 从 Chroma 拉取题目（仅含 metadata，不含完整字段）。

        注意：Chroma 只存了部分 metadata，完整题目应从 SQLiteStore 获取。
        此方法主要用于调试。

        Args:
            ids: question_id 列表。

        Returns:
            包含部分字段的 Question 列表（stem/answer/explanation 为空字符串）。
        """
        if not ids:
            return []
        results = self._collection.get(ids=ids, include=["metadatas", "documents"])
        questions = []
        for meta, doc in zip(results["metadatas"], results["documents"]):
            q = Question(
                id=meta["question_id"],
                subject=meta["subject"],  # type: ignore[arg-type]
                grade=meta["grade"],  # type: ignore[arg-type]
                difficulty=meta["difficulty"],
                question_type=meta["question_type"],  # type: ignore[arg-type]
                knowledge_points=[],
                stem=doc or "",
                answer="",
                explanation="",
            )
            questions.append(q)
        return questions

    def count(self) -> int:
        """返回 Collection 中的向量数量。"""
        return self._collection.count()
