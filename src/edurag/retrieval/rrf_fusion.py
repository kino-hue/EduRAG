"""Reciprocal Rank Fusion（RRF）融合算法。

为什么选 RRF 而非加权求和：
  - 加权求和需要手动调权重，且不同检索器的分数量纲不同（BM25 分数无界，余弦距离在 0-2）
  - RRF 只使用排名信息，对分数量纲不敏感，无需归一化
  - 经验上 k=60 效果稳定，对各路召回质量差异的容忍度高
  - 参考论文：Cormack et al. 2009, "Reciprocal Rank Fusion outperforms Condorcet and
    individual Rank Learning Methods"

算法公式：
    RRF_score(d) = Σ_i  1 / (k + rank_i(d))

其中：
  - k = 60（平滑参数，防止头部文档权重过大）
  - rank_i(d) 是文档 d 在第 i 个检索器结果中的排名（从 1 开始）
  - 文档未出现在某检索器中时，该项贡献为 0（而非惩罚）
"""


def rrf_fuse(
    ranked_lists: list[list[tuple[str, float]]],
    k: int = 60,
    top_k: int = 30,
) -> list[tuple[str, float]]:
    """将多路检索结果用 RRF 融合为单一排序列表。

    Args:
        ranked_lists: 多路检索结果，每路为 [(doc_id, score), ...] 按各自分数降序。
                      score 仅用于确定排名，具体数值不参与 RRF 计算。
        k: RRF 平滑参数，默认 60。较大的 k 降低头部文档的相对优势。
        top_k: 返回融合结果的最大数量。

    Returns:
        融合后的 [(doc_id, rrf_score), ...]，按 RRF 分数降序，截取 top_k 条。

    Example:
        bm25_results = [("Q001", 3.2), ("Q002", 2.1), ("Q003", 1.5)]
        vec_results  = [("Q002", 0.9), ("Q001", 0.8), ("Q004", 0.7)]
        fused = rrf_fuse([bm25_results, vec_results])
        # Q001 和 Q002 均在两路中出现，RRF 分数最高
    """
    # 累加每个文档在各路结果中的 RRF 贡献
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, (doc_id, _score) in enumerate(ranked, start=1):
            # 排名从 1 开始；_score 在此不使用，只用排名
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    # 按 RRF 分数降序，截取 top_k
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return fused[:top_k]
