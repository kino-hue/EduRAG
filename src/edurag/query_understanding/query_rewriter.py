"""查询改写模块。

职责：
- SEARCH 路径：把口语化描述改写为规范的题目检索描述，提升向量检索召回率
- GENERATE 路径：把模糊需求改写为包含完整约束条件的明确出题需求，
  方便后续 ConstraintExtractor 抽取结构化字段

两种路径使用不同的 prompt，因为改写目标不同：
- SEARCH 改写目标是「更像一道题的描述」
- GENERATE 改写目标是「更完整的出题条件描述」
"""

from edurag.llm.client import LLMClient
from edurag.llm.prompt_loader import PromptLoader
from edurag.logger import logger
from edurag.schemas.query import Intent


class QueryRewriter:
    """查询改写器，根据意图选择不同的改写策略。

    Args:
        llm: LLMClient 实例。
        prompt_loader: PromptLoader 实例。

    Example:
        rewriter = QueryRewriter(llm, prompt_loader)
        rewritten = rewriter.rewrite("帮我找一道导数的题", "SEARCH")
    """

    def __init__(self, llm: LLMClient, prompt_loader: PromptLoader) -> None:
        self._llm = llm
        self._loader = prompt_loader

    def rewrite(self, raw_text: str, intent: Intent) -> str:
        """改写用户查询。

        CLARIFY 意图下直接返回原文（无需改写，等待用户补充信息）。

        Args:
            raw_text: 用户原始输入。
            intent: 意图分类结果，决定使用哪个 prompt。

        Returns:
            改写后的查询文本（CLARIFY 时返回原文）。
        """
        if intent == "CLARIFY":
            # 意图不明确时不改写，直接返回原文
            # 上层 pipeline 会基于 intent==CLARIFY 返回澄清问题，不走检索
            return raw_text

        prompt_name = (
            "query_rewrite_search" if intent == "SEARCH" else "query_rewrite_generate"
        )
        system, user = self._loader.load(prompt_name, raw_text=raw_text)
        # temperature=0.3：改写需要一点创造性，但不能偏离原意太多
        rewritten = self._llm.call_text(system, user, temperature=0.3)
        logger.debug("查询改写 [{}]：{!r} → {!r}", intent, raw_text[:40], rewritten[:60])
        return rewritten
