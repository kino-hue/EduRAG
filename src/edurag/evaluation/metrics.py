"""评测指标模块。

提供搜题（SEARCH）和出题（GENERATE）两条路径的量化评估指标。

- 搜题指标：Recall@K、MRR、NDCG@K
- 出题指标：约束满足率、多样性得分
"""

import math
import re
from collections import Counter

from edurag.schemas.question import Question
from edurag.schemas.query import QueryConstraint


# ============================================================================
# 搜题指标
# ============================================================================


def recall_at_k(predicted_ids: list[str], ground_truth: list[str], k: int) -> float:
    """Recall@K：前 K 个结果中命中的 ground truth 比例。

    Args:
        predicted_ids: 系统返回的题目 ID 列表（按排序）。
        ground_truth: 标准答案 ID 列表。
        k: 取前 K 个结果参与计算。

    Returns:
        0.0 ~ 1.0 的召回率。ground_truth 为空时返回 0.0。
    """
    if not ground_truth:
        return 0.0
    k = min(k, len(predicted_ids))
    top_k = set(predicted_ids[:k])
    hits = top_k & set(ground_truth)
    return len(hits) / len(ground_truth)


def mrr(predicted_ids: list[str], ground_truth: list[str]) -> float:
    """MRR（Mean Reciprocal Rank）：首个命中结果排名的倒数，多 query 取平均。

    Args:
        predicted_ids: 系统返回的题目 ID 列表（按排序）。
        ground_truth: 标准答案 ID 列表。

    Returns:
        MRR 值，0.0 ~ 1.0。ground_truth 为空时返回 0.0。
    """
    if not ground_truth:
        return 0.0
    gt_set = set(ground_truth)
    for rank, pid in enumerate(predicted_ids, start=1):
        if pid in gt_set:
            return 1.0 / rank
    return 0.0


def _dcg(gains: list[float], k: int) -> float:
    """DCG@k：Discounted Cumulative Gain。"""
    dcg_val = 0.0
    for i, g in enumerate(gains[:k], start=1):
        dcg_val += g / math.log2(i + 1)  # i=1 时分母 = log2(2) = 1，i=2 时分母 = log2(3)
    return dcg_val


def ndcg_at_k(predicted_ids: list[str], ground_truth: list[str], k: int) -> float:
    """NDCG@K（Normalized Discounted Cumulative Gain）：归一化后的 DCG。

    命中相关度固定为 1.0（题目要么命中要么没命中，不分级）。

    Args:
        predicted_ids: 系统返回的题目 ID 列表（按排序）。
        ground_truth: 标准答案 ID 列表。
        k: 截断位置。

    Returns:
        NDCG@K，0.0 ~ 1.0。ground_truth 为空时返回 0.0。
    """
    if not ground_truth:
        return 0.0
    k = min(k, len(predicted_ids))
    gt_set = set(ground_truth)

    # 理想情况：所有 ground truth 都排在最前面
    ideal_gains = [1.0] * len(ground_truth)
    idcg = _dcg(ideal_gains, k)
    if idcg == 0:
        return 0.0

    # 实际：按 predicted_ids 的顺序赋予 gains（命中=1，未命中=0）
    actual_gains = [1.0 if pid in gt_set else 0.0 for pid in predicted_ids[:k]]
    dcg = _dcg(actual_gains, k)

    return dcg / idcg


# ============================================================================
# 出题指标
# ============================================================================


def constraint_satisfaction_rate(
    retrieved: list[Question],
    constraint: QueryConstraint,
) -> dict:
    """评估检索结果对结构化约束的满足程度。

    Args:
        retrieved: 实际返回的题目列表。
        constraint: 期望的结构化约束。

    Returns:
        包含各项满足率及综合得分的字典。
    """
    n = len(retrieved)
    c = constraint

    # ── 数量匹配 ──────────────────────────────────────────────────────────────
    count_match = (n == c.count) if c.count else True

    # ── 学科匹配率 ────────────────────────────────────────────────────────────
    subject_match_rate = 0.0
    if c.subject:
        if n > 0:
            subject_match_rate = sum(1 for q in retrieved if q.subject == c.subject) / n
        else:
            subject_match_rate = 0.0

    # ── 年级匹配率 ────────────────────────────────────────────────────────────
    grade_match_rate = 0.0
    if c.grade:
        if n > 0:
            grade_match_rate = sum(1 for q in retrieved if q.grade == c.grade) / n
        else:
            grade_match_rate = 0.0

    # ── 题型匹配率 ────────────────────────────────────────────────────────────
    type_match_rate = 0.0
    if c.question_types:
        if n > 0:
            type_match_rate = sum(
                1 for q in retrieved if q.question_type in c.question_types
            ) / n
        else:
            type_match_rate = 0.0

    # ── 难度匹配率 ───────────────────────────────────────────────────────────
    difficulty_match_rate = 0.0
    if c.difficulty_min is not None or c.difficulty_max is not None:
        if n > 0:
            dmin = c.difficulty_min or 1
            dmax = c.difficulty_max or 5
            difficulty_match_rate = sum(
                1 for q in retrieved if dmin <= q.difficulty <= dmax
            ) / n
        else:
            difficulty_match_rate = 0.0

    # ── 知识点覆盖率 ──────────────────────────────────────────────────────────
    # 要求每个指定知识点至少出现一次
    knowledge_coverage = 0.0
    if c.knowledge_points:
        if n > 0:
            covered = set()
            for q in retrieved:
                q_kps = set(q.knowledge_points or [])
                covered |= q_kps & set(c.knowledge_points)
            knowledge_coverage = len(covered) / len(c.knowledge_points)
        else:
            knowledge_coverage = 0.0

    # ── 综合得分（加权平均）───────────────────────────────────────────────────
    # 权重：知识点覆盖最重要（0.4），其次是难度（0.25），然后是学科/题型/数量
    # count_match 只在用户显式指定了 count 时才计入（c.count is not None）
    overall_score = (
        knowledge_coverage * 0.4
        + difficulty_match_rate * 0.25
        + subject_match_rate * 0.15
        + type_match_rate * 0.15
        + (1.0 if (c.count is not None and count_match) else 0.0) * 0.05
    )

    return {
        "count_match": count_match,
        "difficulty_match_rate": round(difficulty_match_rate, 4),
        "subject_match_rate": round(subject_match_rate, 4),
        "grade_match_rate": round(grade_match_rate, 4),
        "type_match_rate": round(type_match_rate, 4),
        "knowledge_coverage": round(knowledge_coverage, 4),
        "overall_score": round(overall_score, 4),
    }


def diversity_score(retrieved: list[Question]) -> dict:
    """评估出题结果的多样性。

    Args:
        retrieved: 入选的题目列表。

    Returns:
        包含知识点覆盖数、难度标准差、题型熵的字典。
    """
    n = len(retrieved)

    if n == 0:
        return {
            "knowledge_point_coverage": 0,
            "difficulty_spread": 0.0,
            "type_entropy": 0.0,
        }

    # ── 知识点覆盖数 ────────────────────────────────────────────────────────
    all_kps: set[str] = set()
    for q in retrieved:
        all_kps.update(q.knowledge_points or [])
    kp_coverage = len(all_kps)

    # ── 难度标准差 ──────────────────────────────────────────────────────────
    difficulties = [q.difficulty for q in retrieved]
    mean_d = sum(difficulties) / n
    variance = sum((d - mean_d) ** 2 for d in difficulties) / n
    difficulty_spread = math.sqrt(variance)

    # ── 题型熵（信息熵）──────────────────────────────────────────────────────
    type_counter = Counter(q.question_type for q in retrieved)
    type_probs = [cnt / n for cnt in type_counter.values()]
    type_entropy = -sum(p * math.log2(p) for p in type_probs if p > 0)

    return {
        "knowledge_point_coverage": kp_coverage,
        "difficulty_spread": round(difficulty_spread, 4),
        "type_entropy": round(type_entropy, 4),
    }
