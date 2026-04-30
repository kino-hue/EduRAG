"""交互式 CLI（开发期快速验证工具）。

启动一个简单的 REPL：用户输入自然语言查询，系统输出检索或组卷结果。
按 Ctrl+C 或输入 "exit" / "quit" 退出。

用法：
    python -m edurag.cli.interactive
"""

import sys
import textwrap
from pathlib import Path

from edurag.config import get_settings
from edurag.indexing.embedder import Embedder
from edurag.llm.client import LLMClient
from edurag.llm.prompt_loader import PromptLoader
from edurag.logger import logger, setup_logging
from edurag.pipeline.generate_pipeline import GeneratePipeline
from edurag.pipeline.search_pipeline import SearchPipeline
from edurag.query_understanding.constraint_extractor import ConstraintExtractor
from edurag.query_understanding.intent_classifier import IntentClassifier
from edurag.query_understanding.query_rewriter import QueryRewriter
from edurag.rerank.reranker import Reranker
from edurag.retrieval.bm25_retriever import BM25Retriever
from edurag.retrieval.hybrid_retriever import HybridRetriever
from edurag.retrieval.structured_filter import StructuredFilter
from edurag.retrieval.vector_retriever import VectorRetriever
from edurag.schemas.response import GenerateResponse, SearchResponse
from edurag.storage.bm25_store import BM25Store
from edurag.storage.sqlite_store import SQLiteStore
from edurag.storage.vector_store import VectorStore


def _build_components():
    """初始化并返回所有 pipeline 所需组件。

    将所有重型模型（BGE embedding、reranker）都在这里完成懒加载触发，
    确保 REPL 启动后第一条查询不会卡顿。

    Returns:
        (intent_classifier, search_pipeline, generate_pipeline)
    """
    settings = get_settings()
    setup_logging(settings.logging.level, settings.logging.file)

    project_root = Path(__file__).parent.parent.parent.parent
    prompts_dir = project_root / "prompts"

    print("正在初始化组件，首次运行可能需要加载模型…")

    # ---------- 基础组件 ----------
    llm = LLMClient(settings.llm)
    loader = PromptLoader(prompts_dir)

    # ---------- 存储 ----------
    sqlite = SQLiteStore(Path(settings.storage.sqlite_path))
    sqlite.create_tables()

    vector_store = VectorStore(
        persist_dir=Path(settings.storage.chroma_persist_dir),
        collection_name="questions",
    )

    # BM25 在内存中重建（从 SQLite 加载所有题目）
    all_questions = sqlite.get_all()
    if not all_questions:
        print("警告：SQLite 中没有题目数据。请先运行 build_index 建立索引。")

    bm25_store = BM25Store()
    if all_questions:
        bm25_store.build_from_questions(all_questions)

    # ---------- 模型 ----------
    embedder = Embedder(
        model_name=settings.embedding.model,
        device=settings.embedding.device,
        query_prefix=settings.embedding.query_prefix,
    )
    reranker = Reranker(
        model_name=settings.reranker.model,
        device=settings.reranker.device,
        batch_size=settings.reranker.batch_size,
    )

    # ---------- 检索层 ----------
    bm25_retriever = BM25Retriever(bm25_store, sqlite)
    vector_retriever = VectorRetriever(vector_store, sqlite, embedder)
    structured_filter = StructuredFilter(sqlite)
    hybrid_retriever = HybridRetriever(bm25_retriever, vector_retriever, structured_filter, sqlite)

    # ---------- Query 理解 ----------
    intent_classifier = IntentClassifier(llm, loader)
    query_rewriter = QueryRewriter(llm, loader)
    constraint_extractor = ConstraintExtractor(llm, loader)

    # ---------- Pipeline ----------
    search_pipeline = SearchPipeline(query_rewriter, hybrid_retriever, reranker, llm, loader)
    generate_pipeline = GeneratePipeline(
        query_rewriter, constraint_extractor, hybrid_retriever, reranker, embedder
    )

    print("初始化完成！\n")
    return intent_classifier, search_pipeline, generate_pipeline


def _print_search_response(resp: SearchResponse) -> None:
    """格式化打印搜题结果。"""
    print(f"\n{'═' * 60}")
    print(f"  意图：SEARCH   改写查询：{resp.query}")
    print(f"{'─' * 60}")
    print(f"  找到 {len(resp.results)} 道题：\n")

    for rq in resp.results:
        q = rq.question
        stem_preview = textwrap.shorten(q.stem.replace("\n", " "), width=70, placeholder="…")
        kp_str = "、".join(q.knowledge_points or [])[:30] if q.knowledge_points else "—"
        print(f"  #{rq.rank:2d}  [{q.id}] {q.subject} {q.grade or ''} "
              f"{q.question_type} 难度{q.difficulty}")
        print(f"       {stem_preview}")
        print(f"       知识点：{kp_str}  精排分：{rq.score:.4f}")
        print()

    print(f"  [相关性说明] {resp.explanation}")
    print(f"{'═' * 60}\n")


def _print_generate_response(resp: GenerateResponse) -> None:
    """格式化打印出题结果。"""
    c = resp.constraint
    print(f"\n{'═' * 60}")
    print(f"  意图：GENERATE   改写查询：{resp.query}")
    constraint_parts = []
    if c.subject:
        constraint_parts.append(f"学科={c.subject}")
    if c.grade:
        constraint_parts.append(f"年级={c.grade}")
    if c.question_types:
        constraint_parts.append(f"题型={'|'.join(c.question_types)}")
    if c.difficulty_min is not None or c.difficulty_max is not None:
        dmin = c.difficulty_min or 1
        dmax = c.difficulty_max or 5
        constraint_parts.append(f"难度{dmin}~{dmax}")
    if c.knowledge_points:
        constraint_parts.append(f"知识点={'|'.join(c.knowledge_points[:3])}")
    constraint_parts.append(f"数量={c.count}")
    print(f"  约束：{'  '.join(constraint_parts)}")
    print(f"{'─' * 60}")

    cr = resp.coverage_report
    completion = cr.get("completion_rate", 1.0)
    print(f"  组卷结果：{cr.get('total', 0)}/{cr.get('target', c.count)} 道"
          f"（完成率 {completion:.0%}）\n")

    for rq in resp.questions:
        q = rq.question
        stem_preview = textwrap.shorten(q.stem.replace("\n", " "), width=70, placeholder="…")
        kp_str = "、".join(q.knowledge_points or [])[:30] if q.knowledge_points else "—"
        print(f"  #{rq.rank:2d}  [{q.id}] {q.subject} {q.grade or ''} "
              f"{q.question_type} 难度{q.difficulty}")
        print(f"       {stem_preview}")
        print(f"       知识点：{kp_str}")
        print()

    # 覆盖报告摘要
    by_kp = cr.get("by_knowledge_point", {})
    by_diff = cr.get("by_difficulty", {})
    by_type = cr.get("by_question_type", {})
    if by_kp:
        kp_summary = "  ".join(f"{k}({v})" for k, v in list(by_kp.items())[:5])
        print(f"  [知识点分布] {kp_summary}")
    if by_diff:
        diff_summary = "  ".join(f"难度{k}({v}道)" for k, v in by_diff.items())
        print(f"  [难度分布]   {diff_summary}")
    if by_type:
        type_summary = "  ".join(f"{k}({v}道)" for k, v in by_type.items())
        print(f"  [题型分布]   {type_summary}")
    print(f"{'═' * 60}\n")


def main() -> None:
    """交互式 REPL 主入口。"""
    # Windows 终端强制 UTF-8
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

    print("=" * 60)
    print("  EduRAG 交互式 CLI  （输入 exit/quit 退出）")
    print("=" * 60)

    try:
        intent_classifier, search_pipeline, generate_pipeline = _build_components()
    except Exception as e:
        print(f"初始化失败：{e}")
        sys.exit(1)

    while True:
        try:
            raw = input(">>> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n再见！")
            break

        if not raw:
            continue
        if raw.lower() in {"exit", "quit", "q"}:
            print("再见！")
            break

        try:
            # 意图分类
            intent = intent_classifier.classify(raw)
            logger.debug("意图：{}", intent)

            if intent == "CLARIFY":
                print(
                    "\n您的问题比较模糊，请补充以下信息之一：\n"
                    "  - 想找题：描述题目的知识点或题目内容\n"
                    "  - 想出题：说明学科、年级、数量、难度、题型等条件\n"
                    "  例：「出 5 道高二数学导数选择题，难度中等」\n"
                )
                continue

            if intent == "SEARCH":
                resp = search_pipeline.run(raw, top_k=10)
                _print_search_response(resp)
            else:  # GENERATE
                resp = generate_pipeline.run(raw)
                _print_generate_response(resp)

        except KeyboardInterrupt:
            print("\n已取消当前请求。")
            continue
        except Exception as e:
            logger.exception("处理请求时发生错误：{}", e)
            print(f"\n处理请求失败：{e}\n请检查日志获取详情。\n")


if __name__ == "__main__":
    main()
