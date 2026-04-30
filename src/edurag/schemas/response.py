"""API 响应数据模型。

定义搜题（SearchResponse）和出题（GenerateResponse）两种响应结构，
以及它们共用的 RetrievedQuestion 条目类型。
"""

from typing import Literal

from pydantic import BaseModel

from edurag.schemas.query import QueryConstraint
from edurag.schemas.question import Question


class RetrievedQuestion(BaseModel):
    """检索到的单道题目，附带排名和来源信息。

    Attributes:
        question: 完整题目数据。
        score: 该条目的相关性分数（越高越相关）。
        rank: 在当前结果列表中的排名，从 1 开始。
        source_stage: 该分数来自哪个阶段，便于调试和消融实验。
            取值范围：bm25 / vector / rerank / mmr。
    """

    question: Question
    score: float
    rank: int
    source_stage: str  # "bm25" / "vector" / "rerank" / "mmr"


class SearchResponse(BaseModel):
    """搜题路径的 API 响应。

    Attributes:
        intent: 固定为 "SEARCH"。
        query: 原始或改写后的查询文本。
        results: TopK 检索结果列表。
        explanation: LLM 生成的「为什么这些题相关」说明。
    """

    intent: Literal["SEARCH"]
    query: str
    results: list[RetrievedQuestion]
    explanation: str


class GenerateResponse(BaseModel):
    """出题路径的 API 响应。

    Attributes:
        intent: 固定为 "GENERATE"。
        query: 原始或改写后的查询文本。
        constraint: 从查询中抽取的结构化约束。
        questions: 组卷结果，每道题带溯源 ID。
        coverage_report: 知识点覆盖、难度分布等统计信息。
    """

    intent: Literal["GENERATE"]
    query: str
    constraint: QueryConstraint
    questions: list[RetrievedQuestion]
    coverage_report: dict
