"""意图分类模块。

职责：判断用户输入属于 SEARCH（搜题）、GENERATE（出题）还是 CLARIFY（需澄清）。
使用 LLM + prompt 实现，结果用 Pydantic 校验保证类型安全。
"""

from pydantic import BaseModel

from edurag.llm.client import LLMClient
from edurag.llm.prompt_loader import PromptLoader
from edurag.logger import logger
from edurag.schemas.query import Intent


class _IntentResult(BaseModel):
    """LLM 返回的意图分类结果（内部用，不对外暴露）。"""

    intent: Intent
    reason: str


class IntentClassifier:
    """用户查询意图分类器。

    Args:
        llm: LLMClient 实例。
        prompt_loader: PromptLoader 实例。

    Example:
        classifier = IntentClassifier(llm, prompt_loader)
        intent = classifier.classify("帮我找一道二次函数的题")
        # intent == "SEARCH"
    """

    def __init__(self, llm: LLMClient, prompt_loader: PromptLoader) -> None:
        self._llm = llm
        self._loader = prompt_loader

    def classify(self, raw_text: str) -> Intent:
        """对用户输入进行意图分类。

        Args:
            raw_text: 用户原始输入文本。

        Returns:
            意图类型：SEARCH / GENERATE / CLARIFY。
        """
        system, user = self._loader.load("intent_classification", raw_text=raw_text)
        result = self._llm.call_structured(system, user, _IntentResult, temperature=0.0)
        logger.debug("意图分类：{} | 理由：{}", result.intent, result.reason)
        return result.intent
