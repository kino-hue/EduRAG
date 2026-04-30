"""FastAPI 应用入口。

启动方式：
    uvicorn edurag.api.main:app --reload --host 0.0.0.0 --port 8000
    python -m edurag.api.main
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from edurag.api.deps import build_app_state
from edurag.api.routes import router
from edurag.logger import logger, setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan：启动时初始化所有组件，关闭时清理。

    使用 lifespan 而非旧的 @app.on_event("startup") 是 FastAPI 0.93+ 的推荐方式。
    所有重型模型在此预热，确保第一条请求不会超时。
    """
    logger.info("EduRAG API 正在启动，初始化组件…")
    app.state.app_state = build_app_state()  # type: ignore[attr-defined]
    setup_logging(
        app.state.app_state.settings.logging.level,
        app.state.app_state.settings.logging.file,
    )
    logger.info("EduRAG API 启动完成，所有组件就绪")
    yield
    logger.info("EduRAG API 关闭")


app = FastAPI(
    title="EduRAG API",
    description=(
        "高中题库混合检索系统。支持搜题（SEARCH）和出题（GENERATE）两种场景，"
        "基于 BM25 + 向量检索 + RRF 融合 + BGE Reranker 精排。"
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# 注册业务路由，统一前缀 /api/v1
app.include_router(router, prefix="/api/v1")


@app.get("/health", summary="健康检查", tags=["运维"])
def health() -> JSONResponse:
    """服务存活检查，返回 {"status": "ok"}。"""
    return JSONResponse({"status": "ok"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "edurag.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )
