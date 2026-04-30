"""RRF 融合算法单元测试。PRD 要求 ≥ 5 个用例。"""

import pytest

from edurag.retrieval.rrf_fusion import rrf_fuse


# --------------------------------------------------------------------------- #
# 辅助                                                                         #
# --------------------------------------------------------------------------- #

def _ids(results: list[tuple[str, float]]) -> list[str]:
    return [r[0] for r in results]


def _scores(results: list[tuple[str, float]]) -> list[float]:
    return [r[1] for r in results]


# --------------------------------------------------------------------------- #
# PRD 明确要求的 3 个用例                                                      #
# --------------------------------------------------------------------------- #

def test_identical_lists_preserve_order():
    """两个完全一致的列表融合后，顺序不变。

    原理：两路排名一致时，每个文档的 RRF 分数差距完全由排名决定，头部文档分数最高。
    """
    lst = [("A", 3.0), ("B", 2.0), ("C", 1.0)]
    result = rrf_fuse([lst, lst])
    assert _ids(result) == ["A", "B", "C"]


def test_reversed_lists_produce_symmetric_scores():
    """两个完全相反的列表融合后，对称位置的文档得分相等。

    list1: A(rank1) > B(rank2) > C(rank3) > D(rank4)
    list2: D(rank1) > C(rank2) > B(rank3) > A(rank4)

    数学性质：
      score(A) = 1/(k+1) + 1/(k+4)
      score(D) = 1/(k+4) + 1/(k+1)  → score(A) == score(D)  ✓
      score(B) = 1/(k+2) + 1/(k+3)
      score(C) = 1/(k+3) + 1/(k+2)  → score(B) == score(C)  ✓
      score(A) > score(B) 因为 1/(k+1)+1/(k+4) > 1/(k+2)+1/(k+3)（头部 rank=1 有优势）

    注意：与直觉相反，RRF 并不会让"两路中间位置"的文档超过"一路第一"，
    因为 k=60 的平滑不足以抵消 rank=1 的加成。这是 RRF 的已知行为。
    """
    list1 = [("A", 4.0), ("B", 3.0), ("C", 2.0), ("D", 1.0)]
    list2 = [("D", 4.0), ("C", 3.0), ("B", 2.0), ("A", 1.0)]
    result = rrf_fuse([list1, list2])
    score_map = {doc_id: score for doc_id, score in result}

    # 对称位置得分相等
    assert abs(score_map["A"] - score_map["D"]) < 1e-9, "A 和 D 位置对称，分数应相等"
    assert abs(score_map["B"] - score_map["C"]) < 1e-9, "B 和 C 位置对称，分数应相等"
    # A/D 得分 > B/C 得分（rank=1 的优势大于 rank=2 居中的稳定性）
    assert score_map["A"] > score_map["B"], "rank=1 的头部优势使 A/D 分数高于 B/C"


def test_doc_only_in_one_list_is_included():
    """只出现在一路中的文档仍应包含在结果里（贡献部分 RRF 分数）。"""
    list1 = [("A", 2.0), ("B", 1.0)]
    list2 = [("A", 2.0), ("C", 1.0)]  # C 只在 list2，B 只在 list1
    result = rrf_fuse([list1, list2])
    ids = _ids(result)
    assert "B" in ids, "B 只在 list1 中，仍应出现在融合结果里"
    assert "C" in ids, "C 只在 list2 中，仍应出现在融合结果里"
    # A 在两路中都是第 1，分数应最高
    assert ids[0] == "A", f"A 应排第一，实际：{ids}"


# --------------------------------------------------------------------------- #
# 额外测试用例                                                                 #
# --------------------------------------------------------------------------- #

def test_top_k_limits_output():
    """top_k 参数正确截断输出长度。"""
    lst = [(f"Q{i:03d}", float(10 - i)) for i in range(10)]
    result = rrf_fuse([lst], top_k=3)
    assert len(result) == 3


def test_single_list_preserves_relative_order():
    """单路输入时，输出顺序应与输入一致（RRF 退化为原始排名）。"""
    lst = [("X", 5.0), ("Y", 3.0), ("Z", 1.0)]
    result = rrf_fuse([lst])
    assert _ids(result) == ["X", "Y", "Z"]


def test_scores_are_positive_and_decreasing():
    """所有 RRF 分数应为正数，且按降序排列。"""
    list1 = [("A", 3.0), ("B", 2.0), ("C", 1.0)]
    list2 = [("B", 3.0), ("C", 2.0), ("A", 1.0)]
    result = rrf_fuse([list1, list2])
    scores = _scores(result)
    assert all(s > 0 for s in scores), "所有 RRF 分数应为正数"
    assert scores == sorted(scores, reverse=True), "分数应按降序排列"


def test_empty_lists_returns_empty():
    """空输入返回空列表，不崩溃。"""
    assert rrf_fuse([]) == []
    assert rrf_fuse([[]]) == []
    assert rrf_fuse([[], []]) == []


def test_k_parameter_affects_score_magnitude():
    """k 参数影响分数大小：k 越大，分数越小（分母越大）。"""
    lst = [("A", 1.0)]
    score_k60 = rrf_fuse([lst], k=60)[0][1]
    score_k10 = rrf_fuse([lst], k=10)[0][1]
    assert score_k10 > score_k60, "k 越小分数越大（分母越小）"


def test_three_way_fusion():
    """三路融合：在所有三路中都排名靠前的文档应得到最高 RRF 分数。"""
    champion = "BEST"
    list1 = [(champion, 9.0), ("X", 5.0), ("Y", 3.0)]
    list2 = [(champion, 8.0), ("Y", 4.0), ("Z", 2.0)]
    list3 = [(champion, 7.0), ("Z", 3.0), ("X", 1.0)]
    result = rrf_fuse([list1, list2, list3])
    assert result[0][0] == champion, f"三路第一的 {champion} 应在融合后排第一"
