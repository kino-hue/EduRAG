"""结构化约束抽取模块。

职责：仅在 GENERATE 意图下调用，从改写后的出题需求文本中抽取
结构化的 QueryConstraint（学科、年级、难度范围、题型、知识点、数量等）。

为什么在改写之后再抽取约束：
  改写步骤已经把模糊需求规范化（补全默认值、明确表述），
  让 ConstraintExtractor 在更明确的文本上抽取，准确率更高。
"""

from edurag.llm.client import LLMClient
from edurag.llm.prompt_loader import PromptLoader
from edurag.logger import logger
from edurag.schemas.query import QueryConstraint


class ConstraintExtractor:
    """从出题需求文本中抽取结构化约束。

    Args:
        llm: LLMClient 实例。
        prompt_loader: PromptLoader 实例。

    Example:
        extractor = ConstraintExtractor(llm, prompt_loader)
        constraint = extractor.extract("出10道高二数学导数选择题，中等难度")
    """

    def __init__(self, llm: LLMClient, prompt_loader: PromptLoader) -> None:
        self._llm = llm
        self._loader = prompt_loader

    def extract(self, rewritten_text: str) -> QueryConstraint:
        """从改写后的出题需求中抽取结构化约束。

        Args:
            rewritten_text: QueryRewriter 改写后的出题需求文本。

        Returns:
            QueryConstraint 实例（无法抽取的字段为 None）。
        """
        system, user = self._loader.load(
            "constraint_extraction", rewritten_text=rewritten_text
        )
        constraint = self._llm.call_structured(
            system, user, QueryConstraint, temperature=0.0
        )
        logger.debug(
            "约束抽取结果：subject={} grade={} count={} kp={}",
            constraint.subject,
            constraint.grade,
            constraint.count,
            constraint.knowledge_points,
        )
        return constraint
