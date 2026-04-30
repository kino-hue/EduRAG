"""Maximal Marginal Relevance（MMR）多样性选择算法。

出题场景下，rerank 后的候选题集可能在语义上高度相似（比如 10 道都是导数求极值题）。
MMR 在「与 query 相关」和「与已选题目不相似」之间做权衡，保证组卷的多样性。

算法公式：
    MMR(q, S, C) = argmax_{d ∈ C}
        [ λ · Sim(q, d) - (1-λ) · max_{d' ∈ S} Sim(d, d') ]

其中：
  - q：查询向量
  - S：已选文档集合（初始为空）
  - C：候选文档集合
  - λ：相关性 vs 多样性的权衡系数（0=纯多样性，1=纯相关性），默认 0.5
  - Sim：余弦相似度（输入向量已归一化时等于点积）

参考论文：Carbonell & Goldstein, 1998, "The Use of MMR, Diversity-Based Reranking for
Reordering Documents and Producing Summaries"
"""

import numpy as np

from edurag.schemas.response import RetrievedQuestion


def _cosine_sim(a: list[float], b: list[float]) -> float:
    """计算两个向量的余弦相似度。

    BGE 模型输出已 L2 归一化，此时余弦相似度 = 点积，直接 np.dot 即可。
    """
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    norm_a = np.linalg.norm(va)
    norm_b = np.linalg.norm(vb)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def mmr_select(
    query_embedding: list[float],
    candidates: list[RetrievedQuestion],
    candidate_embeddings: list[list[float]],
    k: int,
    lambda_param: float = 0.5,
) -> list[RetrievedQuestion]:
    """用 MMR 算法从候选集中选出 k 个兼顾相关性和多样性的结果。

    Args:
        query_embedding: 查询向量（已 L2 归一化）。
        candidates: 候选 RetrievedQuestion 列表，与 candidate_embeddings 一一对应。
        candidate_embeddings: 各候选题目的 embedding 向量列表。
        k: 期望选出的数量。若候选数量 < k，则返回全部候选。
        lambda_param: 相关性权重（0~1）。
            - 1.0 = 纯贪心最相关（与 rerank 效果类似）
            - 0.0 = 纯最大多样性
            - 0.5 = 均衡（默认）

    Returns:
        按 MMR 顺序排列的 RetrievedQuestion 列表（长度 ≤ k）。
    """
    if not candidates:
        return []
    k = min(k, len(candidates))

    # 预计算所有候选与 query 的相似度（避免循环中重复计算）
    sim_to_query = [_cosine_sim(query_embedding, emb) for emb in candidate_embeddings]

    selected_indices: list[int] = []
    remaining_indices = list(range(len(candidates)))

    for _ in range(k):
        best_idx = -1
        best_score = float("-inf")

        for idx in remaining_indices:
            relevance = lambda_param * sim_to_query[idx]

            if not selected_indices:
                # 第一轮：没有已选项，多样性项为 0，直接按相关性选
                diversity_penalty = 0.0
            else:
                # 多样性惩罚 = 与已选集中最相似者的相似度
                max_sim_to_selected = max(
                    _cosine_sim(candidate_embeddings[idx], candidate_embeddings[sel])
                    for sel in selected_indices
                )
                diversity_penalty = (1 - lambda_param) * max_sim_to_selected

            score = relevance - diversity_penalty
            if score > best_score:
                best_score = score
                best_idx = idx

        selected_indices.append(best_idx)
        remaining_indices.remove(best_idx)

    # 按选出顺序返回，更新 rank
    result = []
    for new_rank, idx in enumerate(selected_indices, start=1):
        q = candidates[idx]
        result.append(
            RetrievedQuestion(
                question=q.question,
                score=sim_to_query[idx],
                rank=new_rank,
                source_stage="mmr",
            )
        )
    return result
