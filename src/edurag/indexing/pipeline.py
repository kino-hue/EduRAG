"""索引构建 Pipeline。

离线流程：题目 → 公式归一化 → Embedding → 写入 SQLite + Chroma。
BM25 索引不在此处构建（服务启动时从 SQLite 实时重建，无需持久化）。
"""

import time
from typing import Any

from edurag.indexing.embedder import Embedder
from edurag.indexing.formula_normalizer import FormulaNormalizer
from edurag.logger import logger
from edurag.schemas.question import Question
from edurag.storage.sqlite_store import SQLiteStore
from edurag.storage.vector_store import VectorStore


class IndexPipeline:
    """题库索引构建 Pipeline。

    Args:
        normalizer: FormulaNormalizer 实例。
        embedder: Embedder 实例。
        sqlite_store: SQLiteStore 实例（已调用 create_tables）。
        vector_store: VectorStore 实例。

    Example:
        pipeline = IndexPipeline(normalizer, embedder, sqlite_store, vector_store)
        stats = pipeline.run(questions)
    """

    def __init__(
        self,
        normalizer: FormulaNormalizer,
        embedder: Embedder,
        sqlite_store: SQLiteStore,
        vector_store: VectorStore,
    ) -> None:
        self._normalizer = normalizer
        self._embedder = embedder
        self._sqlite = sqlite_store
        self._vector = vector_store

    def run(
        self,
        questions: list[Question],
        embed_batch_size: int = 32,
    ) -> dict[str, Any]:
        """执行完整的索引构建流程。

        流程：
          1. 公式归一化（填充 normalized_stem / normalized_explanation）
          2. 批量计算 embedding（使用 normalized_stem，无则退回 stem）
          3. 写入 SQLite
          4. 写入 Chroma

        Args:
            questions: 待索引的题目列表。
            embed_batch_size: Embedding 批大小，影响显存占用。

        Returns:
            统计字典，包含各阶段耗时和结果数量。
        """
        total_start = time.perf_counter()
        stats: dict[str, Any] = {"total": len(questions)}

        # ------------------------------------------------------------------ #
        # Step 1：公式归一化                                                   #
        # ------------------------------------------------------------------ #
        logger.info("Step 1/3 公式归一化，共 {} 道题…", len(questions))
        t0 = time.perf_counter()

        normalized: list[Question] = []
        for q in questions:
            q_copy = q.model_copy(
                update={
                    "normalized_stem": self._normalizer.normalize(q.stem),
                    "normalized_explanation": self._normalizer.normalize(q.explanation),
                }
            )
            normalized.append(q_copy)

        stats["normalize_sec"] = round(time.perf_counter() - t0, 2)
        logger.info("公式归一化完成，耗时 {}s", stats["normalize_sec"])

        # ------------------------------------------------------------------ #
        # Step 2：批量 Embedding                                              #
        # ------------------------------------------------------------------ #
        logger.info("Step 2/3 批量生成 Embedding…")
        t0 = time.perf_counter()

        # 用 normalized_stem 作为索引文本（有归一化结果则用，否则用原始 stem）
        texts = [q.normalized_stem or q.stem for q in normalized]
        embeddings = self._embedder.embed_documents(texts, batch_size=embed_batch_size)

        stats["embed_sec"] = round(time.perf_counter() - t0, 2)
        stats["embed_dim"] = len(embeddings[0]) if embeddings else 0
        logger.info(
            "Embedding 完成，维度={}，耗时 {}s",
            stats["embed_dim"],
            stats["embed_sec"],
        )

        # ------------------------------------------------------------------ #
        # Step 3a：写入 SQLite                                                #
        # ------------------------------------------------------------------ #
        logger.info("Step 3/3 写入存储层…")
        t0 = time.perf_counter()

        self._sqlite.add_questions(normalized)
        stats["sqlite_count"] = self._sqlite.count()

        # ------------------------------------------------------------------ #
        # Step 3b：写入 Chroma                                                #
        # ------------------------------------------------------------------ #
        self._vector.add_questions(normalized, embeddings)
        stats["chroma_count"] = self._vector.count()

        stats["store_sec"] = round(time.perf_counter() - t0, 2)
        logger.info(
            "存储完成：SQLite={} 条，Chroma={} 条，耗时 {}s",
            stats["sqlite_count"],
            stats["chroma_count"],
            stats["store_sec"],
        )

        stats["total_sec"] = round(time.perf_counter() - total_start, 2)
        return stats
