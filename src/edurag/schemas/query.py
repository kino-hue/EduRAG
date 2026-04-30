"""查询相关数据模型。

定义用户查询（UserQuery）、意图类型（Intent）、
结构化约束（QueryConstraint）和解析后查询（ParsedQuery）。
"""

from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal["SEARCH", "GENERATE", "CLARIFY"]


class UserQuery(BaseModel):
    """用户原始查询。

    Attributes:
        raw_text: 用户输入的自然语言文本。
        top_k: 搜题路径下期望返回的结果数量。
    """

    raw_text: str
    top_k: int = 10


class QueryConstraint(BaseModel):
    """出题路径下从自然语言中抽取的结构化约束。

    所有字段均可为 None，表示该维度不做限制。
    count 默认 5，最多 50，防止一次请求过大。
    """

    subject: str | None = None
    grade: str | None = None
    difficulty_min: int | None = Field(default=None, ge=1, le=5)
    difficulty_max: int | None = Field(default=None, ge=1, le=5)
    question_types: list[str] | None = None
    knowledge_points: list[str] | None = None
    count: int = Field(default=5, ge=1, le=50)
    extra_requirements: str | None = None


class ParsedQuery(BaseModel):
    """LLM 解析后的结构化查询。

    Attributes:
        intent: 意图分类结果。
        rewritten_text: 改写后的查询文本（更规范，利于检索）。
        constraint: 出题路径下的结构化约束，SEARCH 路径为 None。
        clarification_question: CLARIFY 意图时返回的澄清提问。
    """

    intent: Intent
    rewritten_text: str
    constraint: QueryConstraint | None = None
    clarification_question: str | None = None
