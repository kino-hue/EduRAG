"""BGE Cross-Encoder 精排模块。

精排在 HybridRetriever 的 RRF 融合之后执行，对候选题目做更精确的相关性打分。

为什么需要 Reranker：
  - BM25 和向量检索都是 bi-encoder 架构，效率高但精度有限
  - Cross-encoder 对 (query, document) 联合编码，相关性判断更准确
  - 两阶段策略：粗排（召回 30）→ 精排（取 top 10）是工业界的常见做法

使用 BGE-reranker-base：
  - 比 bge-large-zh-v1.5 小得多（~200MB），精排 30 条速度可接受
  - 通过 sentence-transformers 的 CrossEncoder 接口加载
"""

from edurag.logger import logger
from edurag.schemas.response import RetrievedQuestion


class Reranker:
    """BGE cross-encoder 精排器。

    Args:
        model_name: HuggingFace 模型名，默认 BAAI/bge-reranker-base。
        device: 推理设备，cpu / cuda / mps。
        batch_size: 单批处理的 (query, doc) 对数量。

    Example:
        reranker = Reranker()
        reranked = reranker.rerank("导数的几何意义", candidates, top_k=5)
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._batch_size = batch_size
        self._model = None  # 延迟加载

    def _ensure_model(self) -> None:
        """懒加载 cross-encoder 模型（首次调用时下载，约 200MB）。"""
        if self._model is not None:
            return
        logger.info("正在加载 Reranker 模型 {}…", self._model_name)
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(
            self._model_name,
            device=self._device,
            # BGE reranker 输出 logit，不需要额外 sigmoid
            default_activation_function=None,
        )
        logger.info("Reranker 模型加载完成")

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedQuestion],
        top_k: int = 10,
    ) -> list[RetrievedQuestion]:
        """对候选题目做 cross-encoder 精排。

        对每个候选计算 (query, question.stem) 的相关性分数，
        按分数降序返回 top_k，并更新 score 和 source_stage。

        Args:
            query: 检索查询文本。
            candidates: HybridRetriever 返回的候选列表。
            top_k: 精排后返回的数量。

        Returns:
            按 reranker 分数降序排列的 RetrievedQuestion 列表（长度 ≤ top_k）。
        """
        if not candidates:
            return []

        self._ensure_model()
        top_k = min(top_k, len(candidates))

        # 构建 (query, document) 对，document 用 normalized_stem 优先
        pairs = [
            (query, c.question.normalized_stem or c.question.stem)
            for c in candidates
        ]

        scores = self._model.predict(  # type: ignore[union-attr]
            pairs,
            batch_size=self._batch_size,
            show_progress_bar=False,
        )

        # 按分数降序排序，取 top_k
        ranked = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]

        return [
            RetrievedQuestion(
                question=cand.question,
                score=float(score),
                rank=new_rank,
                source_stage="rerank",
            )
            for new_rank, (cand, score) in enumerate(ranked, start=1)
        ]
