"""出题主流程编排。

GENERATE 路径完整链路：
  1. 查询改写（补全出题需求描述）
  2. ConstraintExtractor 抽取结构化约束
  3. HybridRetriever + StructuredFilter 召回候选（含硬约束过滤）
  4. Reranker 精排取 min(count*3, 30) 条
  5. Embedder 对精排结果生成向量，MMR 选出 count 道多样化题目
  6. grouped_sample 做知识点覆盖兜底
  7. 生成 coverage_report（知识点、难度、题型分布统计）
  8. 返回 GenerateResponse
"""

from collections import Counter

from edurag.indexing.embedder import Embedder
from edurag.diversity.grouped_sampling import grouped_sample
from edurag.diversity.mmr import mmr_select
from edurag.logger import logger
from edurag.query_understanding.constraint_extractor import ConstraintExtractor
from edurag.query_understanding.query_rewriter import QueryRewriter
from edurag.rerank.reranker import Reranker
from edurag.retrieval.hybrid_retriever import HybridRetriever
from edurag.schemas.response import GenerateResponse, RetrievedQuestion


class GeneratePipeline:
    """出题路径完整 Pipeline。

    Args:
        query_rewriter: 查询改写器。
        constraint_extractor: 结构化约束抽取器。
        hybrid_retriever: 混合检索器（含结构化过滤）。
        reranker: Cross-encoder 精排器。
        embedder: 用于 MMR 的题目向量生成器。

    Example:
        pipeline = GeneratePipeline(rewriter, extractor, retriever, reranker, embedder)
        response = pipeline.run("出 5 道高二数学导数选择题，中等难度")
    """

    def __init__(
        self,
        query_rewriter: QueryRewriter,
        constraint_extractor: ConstraintExtractor,
        hybrid_retriever: HybridRetriever,
        reranker: Reranker,
        embedder: Embedder,
    ) -> None:
        self._rewriter = query_rewriter
        self._extractor = constraint_extractor
        self._retriever = hybrid_retriever
        self._reranker = reranker
        self._embedder = embedder

    def run(self, raw_text: str) -> GenerateResponse:
        """执行完整出题流程。

        Args:
            raw_text: 用户原始输入文本。

        Returns:
            包含组卷结果和覆盖报告的 GenerateResponse。
        """
        logger.info("GeneratePipeline 开始 | raw_text={!r}", raw_text[:60])

        # Step 1：查询改写（GENERATE 路径补全出题条件）
        rewritten = self._rewriter.rewrite(raw_text, "GENERATE")
        logger.debug("改写结果：{!r}", rewritten[:80])

        # Step 2：抽取结构化约束
        constraint = self._extractor.extract(rewritten)
        target_count = constraint.count
        logger.info(
            "约束：subject={} grade={} count={} kp={}",
            constraint.subject, constraint.grade, target_count, constraint.knowledge_points
        )

        # Step 3：混合检索（含结构化过滤硬约束）
        candidates = self._retriever.retrieve(rewritten, constraint=constraint, top_k=30)
        logger.info("混合检索召回 {} 条候选", len(candidates))

        if not candidates:
            logger.warning("检索结果为空，返回空 GenerateResponse")
            return GenerateResponse(
                intent="GENERATE",
                query=rewritten,
                constraint=constraint,
                questions=[],
                coverage_report={"warning": "未找到符合条件的题目，请放宽约束条件。"},
            )

        # Step 4：Reranker 精排，取 min(count*3, 30) 条作为 MMR 候选池
        rerank_top_k = min(target_count * 3, 30)
        reranked = self._reranker.rerank(rewritten, candidates, top_k=rerank_top_k)
        logger.info("精排后保留 {} 条", len(reranked))

        # 候选不足时直接用现有结果（不报错，体验更友好）
        if len(reranked) < target_count:
            logger.warning(
                "精排结果 {} 条少于目标 {} 道，将返回全部可用题目",
                len(reranked), target_count,
            )
            final = _reassign_rank(reranked)
            return GenerateResponse(
                intent="GENERATE",
                query=rewritten,
                constraint=constraint,
                questions=final,
                coverage_report=_build_coverage_report(final, target_count),
            )

        # Step 5：MMR 多样性选题（需要题目的 embedding 向量）
        query_emb = self._embedder.embed_query(rewritten)
        candidate_stems = [
            r.question.normalized_stem or r.question.stem for r in reranked
        ]
        candidate_embs = self._embedder.embed_documents(candidate_stems)

        mmr_results = mmr_select(
            query_embedding=query_emb,
            candidates=reranked,
            candidate_embeddings=candidate_embs,
            k=target_count,
        )
        logger.info("MMR 选出 {} 道题", len(mmr_results))

        # Step 6：grouped_sample 做知识点覆盖兜底
        final = grouped_sample(mmr_results, target_count=target_count, group_by="knowledge_points")
        logger.info("grouped_sample 最终输出 {} 道题", len(final))

        # Step 7：构建覆盖报告并返回
        coverage_report = _build_coverage_report(final, target_count)
        logger.info("GeneratePipeline 完成 | 实际返回 {} 道", len(final))

        return GenerateResponse(
            intent="GENERATE",
            query=rewritten,
            constraint=constraint,
            questions=final,
            coverage_report=coverage_report,
        )


def _reassign_rank(questions: list[RetrievedQuestion]) -> list[RetrievedQuestion]:
    """重新编排 rank（从 1 开始）。"""
    return [
        RetrievedQuestion(
            question=q.question,
            score=q.score,
            rank=i,
            source_stage=q.source_stage,
        )
        for i, q in enumerate(questions, start=1)
    ]


def _build_coverage_report(questions: list[RetrievedQuestion], target_count: int) -> dict:
    """统计组卷结果的覆盖情况。

    Args:
        questions: 最终入选的题目列表。
        target_count: 期望题目数量（用于计算完成率）。

    Returns:
        包含知识点、难度、题型分布及完成率的统计字典。
    """
    kp_counter: Counter = Counter()
    difficulty_counter: Counter = Counter()
    type_counter: Counter = Counter()

    for rq in questions:
        q = rq.question
        for kp in (q.knowledge_points or []):
            kp_counter[kp] += 1
        difficulty_counter[str(q.difficulty)] += 1
        type_counter[q.question_type] += 1

    return {
        "total": len(questions),
        "target": target_count,
        "completion_rate": round(len(questions) / target_count, 2) if target_count else 1.0,
        "by_knowledge_point": dict(kp_counter.most_common()),
        "by_difficulty": dict(sorted(difficulty_counter.items())),
        "by_question_type": dict(type_counter.most_common()),
    }
