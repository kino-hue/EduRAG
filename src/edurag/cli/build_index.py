"""索引构建 CLI。

从 JSONL 题库文件读取题目，执行公式归一化 + Embedding，写入 SQLite 和 Chroma。

用法：
    python -m edurag.cli.build_index --input data/seed_questions.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path

from pydantic import ValidationError

from edurag.config import get_settings
from edurag.indexing.embedder import Embedder
from edurag.indexing.formula_normalizer import FormulaNormalizer
from edurag.indexing.pipeline import IndexPipeline
from edurag.logger import logger, setup_logging
from edurag.schemas.question import Question
from edurag.storage.sqlite_store import SQLiteStore
from edurag.storage.vector_store import VectorStore


def _load_questions(path: Path) -> list[Question]:
    """加载 JSONL 文件，跳过无法解析的行，对重复 ID 保留最后一条。

    LLM 批量生成时可能跨批次产生重复 ID，这里做去重防止 Chroma upsert 报错。
    """
    seen: dict[str, Question] = {}  # id → Question，后出现的覆盖先出现的
    skipped = 0
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                q = Question.model_validate(data)
                seen[q.id] = q
            except (json.JSONDecodeError, ValidationError) as e:
                logger.warning("第 {} 行跳过（{}）", i, str(e)[:80])
                skipped += 1

    questions = list(seen.values())
    dup_count = (i - skipped - len(questions)) if skipped < i else 0  # 近似统计
    logger.info("加载 {} 道题（去重后），跳过无效行 {}，重复 ID 约 {}", len(questions), skipped, max(0, dup_count))
    return questions


def main() -> None:
    # Windows 终端默认 GBK，强制 stdout 用 UTF-8 避免打印中文/LaTeX 时报错
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

    parser = argparse.ArgumentParser(description="EduRAG 索引构建工具")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/seed_questions.jsonl"),
        help="题库 JSONL 文件路径",
    )
    parser.add_argument("--config", type=Path, default=None, help="config.yaml 路径")
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Embedding 批大小（影响显存占用）"
    )
    args = parser.parse_args()

    settings = get_settings(args.config)
    setup_logging(settings.logging.level, settings.logging.file)

    wall_start = time.perf_counter()
    logger.info("=== EduRAG 索引构建开始 ===")
    logger.info("输入文件：{}", args.input)

    # 检查输入文件
    if not args.input.exists():
        logger.error("输入文件不存在：{}", args.input)
        sys.exit(1)

    # 加载题目
    questions = _load_questions(args.input)
    if not questions:
        logger.error("题目列表为空，退出")
        sys.exit(1)

    # 初始化各组件
    normalizer = FormulaNormalizer()
    embedder = Embedder(
        model_name=settings.embedding.model,
        device=settings.embedding.device,
        query_prefix=settings.embedding.query_prefix,
    )
    sqlite_store = SQLiteStore(Path(settings.storage.sqlite_path))
    sqlite_store.create_tables()
    vector_store = VectorStore(
        persist_dir=Path(settings.storage.chroma_persist_dir),
        collection_name="questions",
    )

    # 运行 pipeline
    pipeline = IndexPipeline(normalizer, embedder, sqlite_store, vector_store)
    stats = pipeline.run(questions, embed_batch_size=args.batch_size)

    # ------------------------------------------------------------------ #
    # 打印验收报告                                                          #
    # ------------------------------------------------------------------ #
    wall_sec = round(time.perf_counter() - wall_start, 1)
    logger.info("=== 索引构建完成 ===")

    print("\n" + "=" * 50)
    print("  EduRAG 索引构建报告")
    print("=" * 50)
    print(f"  输入题目数        : {stats['total']}")
    print(f"  SQLite 记录数     : {stats['sqlite_count']}")
    print(f"  Chroma 向量数     : {stats['chroma_count']}")
    print(f"  Embedding 维度    : {stats['embed_dim']}")
    print(f"  --- 耗时 ---")
    print(f"  公式归一化        : {stats['normalize_sec']}s")
    print(f"  Embedding 生成    : {stats['embed_sec']}s")
    print(f"  存储写入          : {stats['store_sec']}s")
    print(f"  总耗时（含加载）  : {wall_sec}s")
    print("=" * 50)

    # 抽取 3 道含公式的题目展示归一化效果
    formula_qs = [q for q in questions if q.has_formula][:3]
    if formula_qs:
        print("\n--- normalized_stem 示例（前 3 道含公式题）---")
        for q in formula_qs:
            # 重新归一化展示（pipeline 内已写入，这里仅用于展示）
            from edurag.indexing.formula_normalizer import FormulaNormalizer as FN
            norm_stem = FN().normalize(q.stem)
            print(f"\n  [{q.id}] {q.subject} {q.grade} 难度{q.difficulty}")
            print(f"  原始: {q.stem[:80]}")
            print(f"  归一: {norm_stem[:80]}")
    print()


if __name__ == "__main__":
    main()
