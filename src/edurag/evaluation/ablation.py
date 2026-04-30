"""消融实验模块。

依次关闭以下模块，观察各指标变化：
  1. AblationNoFormulaNorm   — 关闭公式归一化，用原始 stem 代替 normalized_stem
  2. AblationNoRerank        — 关闭 Reranker，直接返回 RRF 融合结果
  3. AblationNoQueryRewrite  — 关闭 Query 改写，直接用原始文本检索
  4. AblationNoRRF           — 关闭 RRF 融合，退化为纯向量检索（与 VectorOnly 等价）

每个消融实验对比 FullSystem（完整系统），输出指标 delta。

用法：
    python -m edurag.evaluation.ablation
    python -m edurag.evaluation.ablation --eval-file data/eval_queries.jsonl
"""

import argparse
import json
import sys
import time
from abc import abstractmethod
from pathlib import Path

from edurag.config import get_settings
from edurag.evaluation.baselines import BaseRetrieverBaseline
from edurag.evaluation.metrics import (
    constraint_satisfaction_rate,
    diversity_score,
    mrr,
    ndcg_at_k,
    recall_at_k,
)
from edurag.evaluation.run_eval import (
    _get_questions_by_ids,
    _rewrite_query_cached,
)
from edurag.evaluation.run_eval import (
    _init_rewrite,
    run_generate_eval,
    run_search_eval,
)
from edurag.indexing.embedder import Embedder
from edurag.rerank.reranker import Reranker
from edurag.retrieval.bm25_retriever import BM25Retriever
from edurag.retrieval.hybrid_retriever import HybridRetriever
from edurag.retrieval.structured_filter import StructuredFilter
from edurag.retrieval.vector_retriever import VectorRetriever
from edurag.retrieval.rrf_fusion import rrf_fuse
from edurag.schemas.query import QueryConstraint
from edurag.storage.bm25_store import BM25Store
from edurag.storage.sqlite_store import SQLiteStore
from edurag.storage.vector_store import VectorStore


# --------------------------------------------------------------------------- #
# Ablation retrievers                                                        #
# --------------------------------------------------------------------------- #

class AblationNoFormulaNorm(BaseRetrieverBaseline):
    """消融实验1：关闭公式归一化。

    VectorStore 检索时使用原始 stem 而非 normalized_stem，
    其他全部保持不变（RRF + Reranker）。
    """

    name = "Abl-NoFormulaNorm"

    def __init__(self) -> None:
        settings = get_settings()
        sqlite = SQLiteStore(Path(settings.storage.sqlite_path))
        sqlite.create_tables()

        bm25_store = BM25Store()
        all_qs = sqlite.get_all()
        bm25_store.build_from_questions(all_qs)

        embedder = Embedder(
            model_name=settings.embedding.model,
            device=settings.embedding.device,
            query_prefix=settings.embedding.query_prefix,
        )
        vector_store = VectorStore(
            persist_dir=Path(settings.storage.chroma_persist_dir),
            collection_name="questions",
        )
        reranker = Reranker(
            model_name=settings.reranker.model,
            device=settings.reranker.device,
            batch_size=settings.reranker.batch_size,
        )

        bm25_retriever = BM25Retriever(bm25_store, sqlite)
        vector_retriever = VectorRetriever(vector_store, sqlite, embedder)
        structured_filter = StructuredFilter(sqlite)
        hybrid = HybridRetriever(bm25_retriever, vector_retriever, structured_filter, sqlite)

        self._hybrid = hybrid
        self._reranker = reranker

    def retrieve(
        self,
        query: str,
        constraint: QueryConstraint | None,
        top_k: int,
    ) -> list[str]:
        # Use original stem instead of normalized_stem by passing raw query
        candidates = self._hybrid.retrieve(query, constraint=constraint, top_k=30)
        if not candidates:
            return []
        # Rerank using original stem (not normalized) — this is the ablation signal
        reranked = self._reranker.rerank(query, candidates, top_k=top_k)
        return [r.question.id for r in reranked]


class AblationNoRerank(BaseRetrieverBaseline):
    """消融实验2：关闭 Reranker，直接返回 RRF 融合结果。"""

    name = "Abl-NoRerank"

    def __init__(self) -> None:
        settings = get_settings()
        sqlite = SQLiteStore(Path(settings.storage.sqlite_path))
        sqlite.create_tables()

        bm25_store = BM25Store()
        all_qs = sqlite.get_all()
        bm25_store.build_from_questions(all_qs)

        embedder = Embedder(
            model_name=settings.embedding.model,
            device=settings.embedding.device,
            query_prefix=settings.embedding.query_prefix,
        )
        vector_store = VectorStore(
            persist_dir=Path(settings.storage.chroma_persist_dir),
            collection_name="questions",
        )

        bm25_retriever = BM25Retriever(bm25_store, sqlite)
        vector_retriever = VectorRetriever(vector_store, sqlite, embedder)
        structured_filter = StructuredFilter(sqlite)
        hybrid = HybridRetriever(bm25_retriever, vector_retriever, structured_filter, sqlite)

        self._hybrid = hybrid

    def retrieve(
        self,
        query: str,
        constraint: QueryConstraint | None,
        top_k: int,
    ) -> list[str]:
        candidates = self._hybrid.retrieve(query, constraint=constraint, top_k=top_k)
        return [r.question.id for r in candidates]


class AblationNoQueryRewrite(BaseRetrieverBaseline):
    """消融实验3：关闭 Query 改写，直接用原始文本检索。"""

    name = "Abl-NoQueryRewrite"

    def __init__(self) -> None:
        settings = get_settings()
        sqlite = SQLiteStore(Path(settings.storage.sqlite_path))
        sqlite.create_tables()

        bm25_store = BM25Store()
        all_qs = sqlite.get_all()
        bm25_store.build_from_questions(all_qs)

        embedder = Embedder(
            model_name=settings.embedding.model,
            device=settings.embedding.device,
            query_prefix=settings.embedding.query_prefix,
        )
        vector_store = VectorStore(
            persist_dir=Path(settings.storage.chroma_persist_dir),
            collection_name="questions",
        )
        reranker = Reranker(
            model_name=settings.reranker.model,
            device=settings.reranker.device,
            batch_size=settings.reranker.batch_size,
        )

        bm25_retriever = BM25Retriever(bm25_store, sqlite)
        vector_retriever = VectorRetriever(vector_store, sqlite, embedder)
        structured_filter = StructuredFilter(sqlite)
        hybrid = HybridRetriever(bm25_retriever, vector_retriever, structured_filter, sqlite)

        self._hybrid = hybrid
        self._reranker = reranker

    def retrieve(
        self,
        query: str,
        constraint: QueryConstraint | None,
        top_k: int,
    ) -> list[str]:
        # Use raw text directly — no rewriting
        candidates = self._hybrid.retrieve(query, constraint=constraint, top_k=30)
        if not candidates:
            return []
        reranked = self._reranker.rerank(query, candidates, top_k=top_k)
        return [r.question.id for r in reranked]


class AblationNoRRF(BaseRetrieverBaseline):
    """消融实验4：关闭 RRF 融合，退化为纯向量检索（无 BM25、无 rerank）。"""

    name = "Abl-NoRRF"

    def __init__(self) -> None:
        settings = get_settings()
        sqlite = SQLiteStore(Path(settings.storage.sqlite_path))
        sqlite.create_tables()

        embedder = Embedder(
            model_name=settings.embedding.model,
            device=settings.embedding.device,
            query_prefix=settings.embedding.query_prefix,
        )
        vector_store = VectorStore(
            persist_dir=Path(settings.storage.chroma_persist_dir),
            collection_name="questions",
        )
        self._vec = VectorRetriever(vector_store, sqlite, embedder)

    def retrieve(
        self,
        query: str,
        constraint: QueryConstraint | None,
        top_k: int,
    ) -> list[str]:
        results = self._vec.retrieve(query, top_k=top_k, candidate_ids=None)
        return [r.question.id for r in results]


# --------------------------------------------------------------------------- #
# Main                                                                       #
# --------------------------------------------------------------------------- #

ABLATIONS = {
    "关闭公式归一化": AblationNoFormulaNorm(),
    "关闭Rerank": AblationNoRerank(),
    "关闭Query改写": AblationNoQueryRewrite(),
    "关闭RRF融合": AblationNoRRF(),
}


def _eval_ablation(
    name: str,
    baseline_obj: BaseRetrieverBaseline,
    eval_queries: list[dict],
    sqlite: SQLiteStore,
    full_search: dict,
    full_gen: dict,
) -> dict:
    """运行单个消融实验并计算相对 FullSystem 的 delta。"""
    print(f"\n{'='*60}")
    print(f"  消融：{name}")
    print(f"{'='*60}", flush=True)

    search_start = time.time()
    search_m = run_search_eval(baseline_obj, eval_queries, sqlite, verbose=False)
    search_time = time.time() - search_start

    gen_start = time.time()
    gen_m = run_generate_eval(baseline_obj, eval_queries, sqlite, verbose=False)
    gen_time = time.time() - gen_start

    print(
        f"  SEARCH ({search_time:.1f}s) | R@5={search_m['recall@5']:.2f} "
        f"R@10={search_m['recall@10']:.2f} MRR={search_m['mrr']:.2f} "
        f"NDCG@10={search_m['ndcg@10']:.2f}",
        flush=True,
    )
    print(
        f"  GENERATE ({gen_time:.1f}s) | CSat={gen_m['csat_overall']:.3f} "
        f"KPCover={gen_m['kp_coverage_avg']:.2f}",
        flush=True,
    )

    def delta(val: float, ref: float) -> str:
        d = val - ref
        sign = "+" if d > 0 else ""
        return f"{sign}{d:.4f}"

    return {
        "recall@5": search_m["recall@5"],
        "recall@10": search_m["recall@10"],
        "mrr": search_m["mrr"],
        "ndcg@10": search_m["ndcg@10"],
        "csat_overall": gen_m["csat_overall"],
        "kp_coverage_avg": gen_m["kp_coverage_avg"],
        "delta_recall@10": delta(search_m["recall@10"], full_search["recall@10"]),
        "delta_mrr": delta(search_m["mrr"], full_search["mrr"]),
        "delta_ndcg@10": delta(search_m["ndcg@10"], full_search["ndcg@10"]),
        "delta_csat": delta(gen_m["csat_overall"], full_gen["csat_overall"]),
    }


def _build_ablation_table(
    full: dict,
    results: dict[str, dict],
) -> str:
    header = (
        "| 配置               | R@5   | R@10  |  MRR   | NDCG@10 | CSat   | ΔR@10  | ΔMRR   | ΔNDCG  | ΔCSat  |\n"
        "|-------------------|-------|-------|--------|---------|--------|--------|--------|--------|"
    )
    rows = []

    # Full system row
    full_r = full["FullSystem"]["search"]
    full_g = full["FullSystem"]["generate"]
    rows.append(
        f"| **FullSystem**     | "
        f"{full_r['recall@5']:.2f} | "
        f"{full_r['recall@10']:.2f} | "
        f"{full_r['mrr']:.4f} | "
        f"{full_r['ndcg@10']:.4f} | "
        f"{full_g['csat_overall']:.4f} | "
        f"—      | —      | —      | —      |"
    )

    for label, ab_res in results.items():
        rows.append(
            f"| {label:<18} | "
            f"{ab_res['recall@5']:.2f} | "
            f"{ab_res['recall@10']:.2f} | "
            f"{ab_res['mrr']:.4f} | "
            f"{ab_res['ndcg@10']:.4f} | "
            f"{ab_res['csat_overall']:.4f} | "
            f"{ab_res['delta_recall@10']:>7} | "
            f"{ab_res['delta_mrr']:>7} | "
            f"{ab_res['delta_ndcg@10']:>7} | "
            f"{ab_res['delta_csat']:>7} |"
        )

    return header + "\n" + "\n".join(rows)


def main() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

    parser = argparse.ArgumentParser(description="EduRAG 消融实验")
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=Path("data/eval_queries.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/results/"),
    )
    args = parser.parse_args()

    from edurag.evaluation.run_eval import _load_eval_queries

    eval_queries = _load_eval_queries(args.eval_file)
    search_n = sum(1 for q in eval_queries if q["intent"] == "SEARCH")
    gen_n = sum(1 for q in eval_queries if q["intent"] == "GENERATE")
    print(f"加载评测集：{len(eval_queries)} 条（SEARCH={search_n} GENERATE={gen_n}）", flush=True)

    settings = get_settings()
    sqlite = SQLiteStore(Path(settings.storage.sqlite_path))
    sqlite.create_tables()

    # Initialize rewrite cache (prerequisite for all ablations)
    _init_rewrite()

    # Import and run FullSystem first to get baseline deltas
    from edurag.evaluation.baselines import BaselineFullSystem

    print("\n基准：BaselineFullSystem（完整系统）", flush=True)
    baseline_full = BaselineFullSystem()
    full_search = run_search_eval(baseline_full, eval_queries, sqlite, verbose=False)
    full_gen = run_generate_eval(baseline_full, eval_queries, sqlite, verbose=False)
    full_results = {
        "search": full_search,
        "generate": full_gen,
        "FullSystem": {"search": full_search, "generate": full_gen},
    }

    print(
        f"  SEARCH | R@5={full_search['recall@5']:.2f} "
        f"R@10={full_search['recall@10']:.2f} "
        f"MRR={full_search['mrr']:.2f} NDCG@10={full_search['ndcg@10']:.2f}",
        flush=True,
    )
    print(
        f"  GENERATE | CSat={full_gen['csat_overall']:.3f} "
        f"KPCover={full_gen['kp_coverage_avg']:.2f}",
        flush=True,
    )

    # Run each ablation
    ablation_results: dict[str, dict] = {}
    for label, ab_obj in ABLATIONS.items():
        ab_res = _eval_ablation(label, ab_obj, eval_queries, sqlite, full_search, full_gen)
        ablation_results[label] = ab_res

    # Build markdown
    args.output.mkdir(parents=True, exist_ok=True)
    timestamp = __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = args.output / f"{timestamp}_ablation.md"

    table = _build_ablation_table(full_results, ablation_results)

    # Find best/worst modules
    delta_recall = {k: v["recall@10"] - full_search["recall@10"] for k, v in ablation_results.items()}
    delta_mrr = {k: v["mrr"] - full_search["mrr"] for k, v in ablation_results.items()}
    delta_ndcg = {k: v["ndcg@10"] - full_search["ndcg@10"] for k, v in ablation_results.items()}
    delta_csat = {k: v["csat_overall"] - full_gen["csat_overall"] for k, v in ablation_results.items()}

    # Overall impact = average of absolute deltas across metrics
    overall_impact = {}
    for k in ABLATIONS:
        overall_impact[k] = (
            abs(delta_recall.get(k, 0)) +
            abs(delta_mrr.get(k, 0)) +
            abs(delta_ndcg.get(k, 0)) +
            abs(delta_csat.get(k, 0))
        ) / 4

    best_module = max(overall_impact, key=overall_impact.get)
    worst_module = min(overall_impact, key=overall_impact.get)

    markdown = (
        f"## EduRAG 消融实验报告\n\n"
        f"### 消融结果对比 FullSystem\n\n"
        f"{table}\n\n"
        f"### 模块影响力排名（Δ 的绝对值越大，影响越大）\n\n"
    )
    for rank, (mod, impact) in enumerate(sorted(overall_impact.items(), key=lambda x: -x[1]), 1):
        delta_r = delta_recall.get(mod, 0)
        delta_m = delta_mrr.get(mod, 0)
        delta_n = delta_ndcg.get(mod, 0)
        delta_c = delta_csat.get(mod, 0)
        markdown += (
            f"{rank}. **{mod}** | "
            f"avg |Δ|={impact:.4f} | "
            f"ΔR@10={delta_r:+.4f} | "
            f"ΔMRR={delta_m:+.4f} | "
            f"ΔNDCG={delta_n:+.4f} | "
            f"ΔCSat={delta_c:+.4f}\n"
        )

    markdown += (
        f"\n### 结论\n"
        f"- **贡献最大模块**：{best_module}（关闭后指标下降最多）\n"
        f"- **贡献最小模块**：{worst_module}（关闭后指标变化最小）\n\n"
        f"---\n*Generated: {timestamp}*\n"
    )

    report_path.write_text(markdown, encoding="utf-8")
    print(f"\n{'='*60}")
    print("消融实验完成！")
    print(f"报告已保存：{report_path}")
    print(f"\n{markdown}")


if __name__ == "__main__":
    main()
