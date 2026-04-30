"""评测主脚本。

对所有 baseline 跑完评测集，计算指标，输出 markdown 汇总表格。

用法：
    python -m edurag.evaluation.run_eval
    python -m edurag.evaluation.run_eval --eval-file data/eval_queries.jsonl
    python -m edurag.evaluation.run_eval --output evaluation/results/
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from edurag.config import get_settings
from edurag.evaluation.baselines import (
    BaselineBM25Only,
    BaselineFullSystem,
    BaselineSimpleFusion,
    BaselineVectorOnly,
)
from edurag.evaluation.metrics import (
    constraint_satisfaction_rate,
    diversity_score,
    mrr,
    ndcg_at_k,
    recall_at_k,
)
from edurag.indexing.embedder import Embedder
from edurag.llm.client import LLMClient
from edurag.llm.prompt_loader import PromptLoader
from edurag.query_understanding.query_rewriter import QueryRewriter
from edurag.schemas.query import QueryConstraint
from edurag.schemas.question import Question
from edurag.storage.sqlite_store import SQLiteStore


def _load_eval_queries(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------------------- #
# Rewrite cache — 每个 (raw_text, intent) 只 LLM 调用一次                    #
# --------------------------------------------------------------------------- #
_rewrite_llm: LLMClient | None = None
_rewrite_loader: PromptLoader | None = None


def _init_rewrite() -> None:
    global _rewrite_llm, _rewrite_loader
    if _rewrite_llm is not None:
        return
    settings = get_settings()
    _rewrite_llm = LLMClient(settings.llm)
    project_root = Path(__file__).parent.parent.parent.parent
    _rewrite_loader = PromptLoader(project_root / "prompts")


@lru_cache(maxsize=200)
def _rewrite_query_cached(raw_text: str, intent: str) -> str:
    """带缓存的查询改写，同一 (text, intent) 只调 LLM 一次。"""
    _init_rewrite()
    rewriter = QueryRewriter(_rewrite_llm, _rewrite_loader)  # type: ignore[arg-type]
    return rewriter.rewrite(raw_text, intent)


def _rewrite_query(raw_text: str, intent: str) -> str:
    """对外接口，内部委托给有缓存的版本。"""
    return _rewrite_query_cached(raw_text, intent)


def _get_question_by_id(sqlite: SQLiteStore, qid: str) -> Question | None:
    results = sqlite.get_by_ids([qid])
    for q in results:
        if q.id == qid:
            return q
    return None


def _get_questions_by_ids(sqlite: SQLiteStore, ids: list[str]) -> list[Question]:
    results = sqlite.get_by_ids(ids)
    id_to_q = {q.id: q for q in results}
    return [id_to_q[qid] for qid in ids if qid in id_to_q]


def run_search_eval(
    baseline,
    eval_queries: list[dict],
    sqlite: SQLiteStore,
    verbose: bool = False,
) -> dict:
    """评测单个 baseline 的 SEARCH 查询。

    Returns:
        {"recall@5": float, "recall@10": float, "mrr": float, "ndcg@10": float, "count": int}
    """
    recall5, recall10, mrr_sum, ndcg10_sum, count = 0.0, 0.0, 0.0, 0.0, 0

    for item in eval_queries:
        if item["intent"] != "SEARCH":
            continue
        raw = item["raw_text"]
        gt = item.get("ground_truth_ids", [])

        # Rewrite with caching (each unique query only rewritten once)
        rewritten = _rewrite_query(raw, "SEARCH")
        sys.stdout.write(f"  rewrote: {item['query_id']} → {rewritten[:40]!r}\n")
        sys.stdout.flush()

        t0 = time.time()
        top_ids = baseline.retrieve(rewritten, constraint=None, top_k=10)
        elapsed = time.time() - t0

        r5 = recall_at_k(top_ids, gt, k=5)
        r10 = recall_at_k(top_ids, gt, k=10)
        mr = mrr(top_ids, gt)
        nd10 = ndcg_at_k(top_ids, gt, k=10)

        recall5 += r5
        recall10 += r10
        mrr_sum += mr
        ndcg10_sum += nd10
        count += 1

        if verbose:
            print(
                f"  {item['query_id']} | r5={r5:.2f} r10={r10:.2f} "
                f"mrr={mr:.2f} nd10={nd10:.2f} ({elapsed:.1f}s)",
                flush=True,
            )

    if count == 0:
        return {"recall@5": 0, "recall@10": 0, "mrr": 0, "ndcg@10": 0, "count": 0}

    return {
        "recall@5": round(recall5 / count, 4),
        "recall@10": round(recall10 / count, 4),
        "mrr": round(mrr_sum / count, 4),
        "ndcg@10": round(ndcg10_sum / count, 4),
        "count": count,
    }


def run_generate_eval(
    baseline,
    eval_queries: list[dict],
    sqlite: SQLiteStore,
    verbose: bool = False,
) -> dict:
    """评测单个 baseline 的 GENERATE 查询。

    Returns aggregated constraint satisfaction + diversity.
    """
    sat_scores: list[float] = []
    div_kps: list[int] = []
    div_diffs: list[float] = []
    div_types: list[float] = []
    count = 0

    for item in eval_queries:
        if item["intent"] != "GENERATE":
            continue
        raw = item["raw_text"]
        ec_dict = item.get("expected_constraint", {})
        constraint = QueryConstraint.model_validate(ec_dict)
        rewritten = _rewrite_query(raw, "GENERATE")
        sys.stdout.write(f"  rewrote: {item['query_id']} → {rewritten[:40]!r}\n")
        sys.stdout.flush()

        t0 = time.time()
        top_ids = baseline.retrieve(rewritten, constraint=constraint, top_k=constraint.count)
        elapsed = time.time() - t0

        questions = _get_questions_by_ids(sqlite, top_ids)
        sat = constraint_satisfaction_rate(questions, constraint)
        div = diversity_score(questions)

        sat_scores.append(sat["overall_score"])
        div_kps.append(div["knowledge_point_coverage"])
        div_diffs.append(div["difficulty_spread"])
        div_types.append(div["type_entropy"])
        count += 1

        if verbose:
            print(
                f"  {item['query_id']} | sat={sat['overall_score']:.3f} "
                f"kp={div['knowledge_point_coverage']} ({elapsed:.1f}s)",
                flush=True,
            )

    if count == 0:
        return {"csat_overall": 0, "kp_coverage_avg": 0, "count": 0}

    return {
        "csat_overall": round(sum(sat_scores) / count, 4),
        "kp_coverage_avg": round(sum(div_kps) / count, 2),
        "difficulty_spread_avg": round(sum(div_diffs) / count, 4),
        "type_entropy_avg": round(sum(div_types) / count, 4),
        "count": count,
    }


def _format_row(name: str, search: dict, generate: dict) -> str:
    s = search
    g = generate
    return (
        f"| {name:<20} | "
        f"{s.get('recall@5', 0):>8.2f} | "
        f"{s.get('recall@10', 0):>9.2f} | "
        f"{s.get('mrr', 0):>6.2f} | "
        f"{s.get('ndcg@10', 0):>7.2f} | "
        f"{g.get('csat_overall', 0):>9.3f} | "
        f"{g.get('kp_coverage_avg', 0):>13.2f} |"
    )


def _build_markdown_table(results: dict[str, dict], eval_file: Path) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    header = (
        "| Method              | Recall@5 | Recall@10 |   MRR | NDCG@10 | CSatScore | KP Coverage |"
    )
    sep = "|---------------------|----------|-----------|-------|---------|------------|-------------|"

    rows.append(f"## EduRAG 评测报告\n")
    rows.append(f"_生成时间：{now}  |  评测集：{eval_file.name}_")
    rows.append("")
    rows.append("### 搜题指标（越高越好）\n")
    rows.append(header)
    rows.append(sep)

    for name in ["BM25Only", "VectorOnly", "SimpleFusion", "FullSystem"]:
        r = results[name]
        rows.append(_format_row(name, r["search"], r["generate"]))

    rows.append("")
    rows.append("_**指标说明**：Recall@K = 前K结果命中率；MRR = 首个命中排名倒数均值；NDCG@10 = 归一化DCG@10_")
    rows.append("")
    rows.append("### GENERATE 指标\n")
    rows.append("| Method              | CSatScore | KP Coverage | DiffSpread | TypeEntropy |")
    rows.append("|---------------------|-----------|-------------|------------|--------------|")

    for name in ["BM25Only", "VectorOnly", "SimpleFusion", "FullSystem"]:
        r = results[name]
        g = r["generate"]
        s = r["search"]
        rows.append(
            f"| {name:<20} | "
            f"{g.get('csat_overall', 0):>9.3f} | "
            f"{g.get('kp_coverage_avg', 0):>11.2f} | "
            f"{g.get('difficulty_spread_avg', 0):>10.4f} | "
            f"{g.get('type_entropy_avg', 0):>12.4f} |"
        )

    rows.append("")
    rows.append("_**指标说明**：CSatScore = 约束满足综合分(0~1)；KP Coverage = 知识点覆盖数均值；DiffSpread = 难度标准差均值；TypeEntropy = 题型熵均值_")

    # 分析
    rows.append("")
    rows.append("### 分析\n")
    full_search = results["FullSystem"]["search"]
    full_gen = results["FullSystem"]["generate"]
    full_recall10 = full_search.get("recall@10", 0)
    full_mrr = full_search.get("mrr", 0)
    full_ndcg = full_search.get("ndcg@10", 0)
    full_csat = full_gen.get("csat_overall", 0)

    others_recall10 = [results[n]["search"]["recall@10"] for n in ["BM25Only", "VectorOnly", "SimpleFusion"]]
    others_mrr = [results[n]["search"]["mrr"] for n in ["BM25Only", "VectorOnly", "SimpleFusion"]]
    others_csat = [results[n]["generate"]["csat_overall"] for n in ["BM25Only", "VectorOnly", "SimpleFusion"]]

    best_recall10 = max(others_recall10)
    best_mrr = max(others_mrr)
    best_csat = max(others_csat)

    rows.append(f"- **FullSystem** Recall@10 = {full_recall10:.2f} | Best other = {best_recall10:.2f} | "
                f"{'✓ 优于所有 baseline' if full_recall10 >= best_recall10 else '✗ 未优于 baseline'}")
    rows.append(f"- **FullSystem** MRR = {full_mrr:.2f} | Best other = {best_mrr:.2f} | "
                f"{'✓ 优于所有 baseline' if full_mrr >= best_mrr else '✗ 未优于 baseline'}")
    rows.append(f"- **FullSystem** NDCG@10 = {full_ndcg:.2f}")
    rows.append(f"- **FullSystem** CSatScore = {full_csat:.3f} | Best other = {best_csat:.3f} | "
                f"{'✓ 优于所有 baseline' if full_csat >= best_csat else '✗ 未优于 baseline'}")

    return "\n".join(rows)


def main() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

    parser = argparse.ArgumentParser(description="EduRAG 评测")
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=Path("data/eval_queries.jsonl"),
        help="评测集 JSONL 路径",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/results/"),
        help="结果输出目录",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    if not args.eval_file.exists():
        print(f"评测集不存在：{args.eval_file}")
        sys.exit(1)

    eval_queries = _load_eval_queries(args.eval_file)
    search_n = sum(1 for q in eval_queries if q["intent"] == "SEARCH")
    gen_n = sum(1 for q in eval_queries if q["intent"] == "GENERATE")
    print(f"加载评测集：{len(eval_queries)} 条（SEARCH={search_n} GENERATE={gen_n}）", flush=True)

    # 初始化 SQLite（用于获取题目详情）
    settings = get_settings()
    sqlite = SQLiteStore(Path(settings.storage.sqlite_path))
    sqlite.create_tables()

    # 创建各 baseline（懒加载，首次 retrieve 时初始化）
    baselines: dict[str, object] = {
        "BM25Only": BaselineBM25Only(),
        "VectorOnly": BaselineVectorOnly(),
        "SimpleFusion": BaselineSimpleFusion(),
        "FullSystem": BaselineFullSystem(),
    }

    results: dict[str, dict] = {}

    for name, baseline in baselines.items():
        print(f"\n{'='*60}")
        print(f"  评测：{name}")
        print(f"{'='*60}")

        search_start = time.time()
        search_metrics = run_search_eval(baseline, eval_queries, sqlite, verbose=args.verbose)
        search_time = time.time() - search_start

        gen_start = time.time()
        gen_metrics = run_generate_eval(baseline, eval_queries, sqlite, verbose=args.verbose)
        gen_time = time.time() - gen_start

        results[name] = {"search": search_metrics, "generate": gen_metrics}

        print(
            f"  SEARCH ({search_metrics['count']} 条, {search_time:.1f}s) | "
            f"Recall@5={search_metrics['recall@5']:.2f} "
            f"Recall@10={search_metrics['recall@10']:.2f} "
            f"MRR={search_metrics['mrr']:.2f} "
            f"NDCG@10={search_metrics['ndcg@10']:.2f}",
            flush=True,
        )
        print(
            f"  GENERATE ({gen_metrics['count']} 条, {gen_time:.1f}s) | "
            f"CSatScore={gen_metrics['csat_overall']:.3f} "
            f"KPCoverage={gen_metrics['kp_coverage_avg']:.2f}",
            flush=True,
        )

    # 输出 markdown
    args.output.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = args.output / f"{timestamp}_summary.md"

    markdown = _build_markdown_table(results, args.eval_file)
    report_path.write_text(markdown, encoding="utf-8")

    print(f"\n{'='*60}")
    print("评测完成！")
    print(f"报告已保存：{report_path}")
    print(f"\n{markdown}")


if __name__ == "__main__":
    main()
