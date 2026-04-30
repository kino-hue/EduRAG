"""搜题主流程编排。

SEARCH 路径完整链路：
  1. 查询改写（口语化 → 规范检索描述）
  2. HybridRetriever 召回 30 条候选
  3. Reranker 精排取 top_k
  4. LLM 生成相似性解释
  5. 返回 SearchResponse
"""

from edurag.llm.client import LLMClient
from edurag.llm.prompt_loader import PromptLoader
from edurag.logger import logger
from edurag.query_understanding.query_rewriter import QueryRewriter
from edurag.rerank.reranker import Reranker
from edurag.retrieval.hybrid_retriever import HybridRetriever
from edurag.schemas.response import SearchResponse


class SearchPipeline:
    """搜题路径完整 Pipeline。

    Args:
        query_rewriter: 查询改写器。
        hybrid_retriever: 混合检索器（BM25 + 向量 + RRF）。
        reranker: Cross-encoder 精排器。
        llm: LLM 客户端，用于生成相似性解释。
        prompt_loader: Prompt 模板加载器。

    Example:
        pipeline = SearchPipeline(rewriter, retriever, reranker, llm, loader)
        response = pipeline.run("帮我找一道二次函数顶点的题")
    """

    def __init__(
        self,
        query_rewriter: QueryRewriter,
        hybrid_retriever: HybridRetriever,
        reranker: Reranker,
        llm: LLMClient,
        prompt_loader: PromptLoader,
    ) -> None:
        self._rewriter = query_rewriter
        self._retriever = hybrid_retriever
        self._reranker = reranker
        self._llm = llm
        self._loader = prompt_loader

    def run(self, raw_text: str, top_k: int = 10) -> SearchResponse:
        """执行完整搜题流程。

        Args:
            raw_text: 用户原始输入文本。
            top_k: 最终返回的题目数量。

        Returns:
            包含检索结果和相似性解释的 SearchResponse。
        """
        logger.info("SearchPipeline 开始 | raw_text={!r}", raw_text[:60])

        # Step 1：查询改写
        rewritten = self._rewriter.rewrite(raw_text, "SEARCH")
        logger.debug("改写结果：{!r}", rewritten[:80])

        # Step 2：混合检索召回 30 条
        candidates = self._retriever.retrieve(rewritten, constraint=None, top_k=30)
        logger.info("混合检索召回 {} 条候选", len(candidates))

        if not candidates:
            logger.warning("检索结果为空，返回空 SearchResponse")
            return SearchResponse(
                intent="SEARCH",
                query=rewritten,
                results=[],
                explanation="未找到相关题目，请尝试更换关键词。",
            )

        # Step 3：Reranker 精排
        results = self._reranker.rerank(rewritten, candidates, top_k=top_k)
        logger.info("精排后返回 {} 条结果", len(results))

        # Step 4：LLM 生成相似性解释
        explanation = self._generate_explanation(rewritten, results)

        logger.info("SearchPipeline 完成 | 返回 {} 条结果", len(results))
        return SearchResponse(
            intent="SEARCH",
            query=rewritten,
            results=results,
            explanation=explanation,
        )

    def _generate_explanation(self, query: str, results: list) -> str:
        """调用 LLM 解释检索结果与查询的相关性。

        Args:
            query: 改写后的查询文本。
            results: Reranker 返回的结果列表。

        Returns:
            相似性解释文本。
        """
        if not results:
            return "未找到相关题目。"

        # 构建题目摘要（只取前 5 条，避免 prompt 过长）
        lines = []
        for r in results[:5]:
            stem_preview = r.question.stem[:60].replace("\n", " ")
            lines.append(f"- [{r.question.subject}] {stem_preview}…")
        results_text = "\n".join(lines)

        try:
            system, user = self._loader.load(
                "similarity_explanation",
                query=query,
                results_text=results_text,
            )
            return self._llm.call_text(system, user, temperature=0.3)
        except Exception as e:
            # 解释生成失败不影响主链路，降级返回默认文案
            logger.warning("相似性解释生成失败：{}", e)
            kps = set()
            for r in results:
                kps.update(r.question.knowledge_points or [])
            kp_str = "、".join(list(kps)[:3]) if kps else "相关知识点"
            return f'以上题目均与\u201c{query}\u201d相关，主要涉及 {kp_str} 等知识点。'
