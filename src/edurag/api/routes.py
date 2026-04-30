"""FastAPI 路由定义。

端点：
  POST /api/v1/search   - 搜题
  POST /api/v1/generate - 出题
  POST /api/v1/chat     - 自动意图路由（search + generate 统一入口）
  GET  /api/v1/stats    - 题库统计
  GET  /health          - 健康检查
"""

from collections import Counter
from typing import Union

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from edurag.api.deps import (
    get_generate_pipeline,
    get_intent_classifier,
    get_search_pipeline,
    get_sqlite,
)
from edurag.logger import logger
from edurag.pipeline.generate_pipeline import GeneratePipeline
from edurag.pipeline.search_pipeline import SearchPipeline
from edurag.query_understanding.intent_classifier import IntentClassifier
from edurag.schemas.response import GenerateResponse, SearchResponse
from edurag.storage.sqlite_store import SQLiteStore

router = APIRouter()


# ------------------------------------------------------------------ #
# 请求体 Schema                                                        #
# ------------------------------------------------------------------ #

class SearchRequest(BaseModel):
    """搜题请求体。"""
    text: str = Field(description="搜题描述或题目内容")
    top_k: int = Field(default=10, ge=1, le=50, description="返回结果数量")


class GenerateRequest(BaseModel):
    """出题请求体。"""
    text: str = Field(description="出题需求描述，例如：出 5 道高二数学导数选择题")


class ChatRequest(BaseModel):
    """统一入口请求体，自动判断意图。"""
    text: str = Field(description="自然语言输入，系统自动判断 SEARCH / GENERATE")
    top_k: int = Field(default=10, ge=1, le=50, description="SEARCH 路径返回数量")


# ------------------------------------------------------------------ #
# 路由实现                                                              #
# ------------------------------------------------------------------ #

@router.post(
    "/search",
    response_model=SearchResponse,
    summary="搜题",
    description="根据描述检索相似题目，经过 HybridRetriever + Reranker 精排后返回。",
)
def search(
    body: SearchRequest,
    pipeline: SearchPipeline = Depends(get_search_pipeline),
) -> SearchResponse:
    """搜题端点：BM25 + 向量混合检索 → Reranker 精排 → LLM 解释。"""
    logger.info("POST /search | text={!r} top_k={}", body.text[:60], body.top_k)
    try:
        return pipeline.run(body.text, top_k=body.top_k)
    except Exception as e:
        logger.exception("搜题失败：{}", e)
        raise HTTPException(status_code=500, detail=f"搜题处理失败：{e}")


@router.post(
    "/generate",
    response_model=GenerateResponse,
    summary="出题",
    description="根据出题需求组卷，经过约束抽取 → 混合检索 → MMR 多样性选题后返回。",
)
def generate(
    body: GenerateRequest,
    pipeline: GeneratePipeline = Depends(get_generate_pipeline),
) -> GenerateResponse:
    """出题端点：约束抽取 → HybridRetriever → Reranker → MMR → grouped_sample。"""
    logger.info("POST /generate | text={!r}", body.text[:60])
    try:
        return pipeline.run(body.text)
    except Exception as e:
        logger.exception("出题失败：{}", e)
        raise HTTPException(status_code=500, detail=f"出题处理失败：{e}")


@router.post(
    "/chat",
    response_model=Union[SearchResponse, GenerateResponse],
    summary="统一对话入口（自动意图路由）",
    description="先做意图分类，再路由到 search 或 generate pipeline。CLARIFY 意图返回 400。",
)
def chat(
    body: ChatRequest,
    classifier: IntentClassifier = Depends(get_intent_classifier),
    search_pipeline: SearchPipeline = Depends(get_search_pipeline),
    generate_pipeline: GeneratePipeline = Depends(get_generate_pipeline),
) -> Union[SearchResponse, GenerateResponse]:
    """统一入口：意图分类 → 路由到对应 pipeline。"""
    logger.info("POST /chat | text={!r}", body.text[:60])
    try:
        # 意图分类，CLARIFY 意图返回 400，SEARCH/GENERATE 分别路由
        intent = classifier.classify(body.text)
        logger.info("意图分类结果：{}", intent)

        if intent == "CLARIFY":
            raise HTTPException(
                status_code=400,
                detail={
                    "intent": "CLARIFY",
                    "message": (
                        "您的输入比较模糊，请补充以下信息之一：\n"
                        "  - 搜题：描述题目知识点或内容\n"
                        "  - 出题：说明学科、年级、数量、难度、题型等条件"
                    ),
                },
            )

        if intent == "SEARCH":
            return search_pipeline.run(body.text, top_k=body.top_k)
        else:  # GENERATE
            return generate_pipeline.run(body.text)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("chat 处理失败：{}", e)
        raise HTTPException(status_code=500, detail=f"处理失败：{e}")


@router.get(
    "/stats",
    summary="题库统计",
    description="返回题库总量及按学科、年级的分布统计。",
)
def stats(sqlite: SQLiteStore = Depends(get_sqlite)) -> dict:
    """统计题库中题目总数及各维度分布。"""
    logger.info("GET /stats")
    all_questions = sqlite.get_all()
    total = len(all_questions)

    by_subject: Counter = Counter()
    by_grade: Counter = Counter()
    by_type: Counter = Counter()
    by_difficulty: Counter = Counter()

    for q in all_questions:
        by_subject[q.subject] += 1
        by_grade[q.grade] += 1
        by_type[q.question_type] += 1
        by_difficulty[str(q.difficulty)] += 1

    return {
        "total_questions": total,
        "by_subject": dict(by_subject.most_common()),
        "by_grade": dict(sorted(by_grade.items())),
        "by_question_type": dict(by_type.most_common()),
        "by_difficulty": dict(sorted(by_difficulty.items())),
    }
