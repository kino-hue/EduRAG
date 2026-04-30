"""LLM 抽象层。

对外暴露 LLMClient 和 PromptLoader，业务代码只需从这里 import。
"""

from edurag.llm.client import LLMClient
from edurag.llm.prompt_loader import PromptLoader

__all__ = ["LLMClient", "PromptLoader"]
