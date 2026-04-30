"""MMR 和 grouped_sampling 单元测试。PRD 要求 mmr.py ≥ 5 个用例。"""

import pytest

from edurag.diversity.grouped_sampling import grouped_sample
from edurag.diversity.mmr import mmr_select, _cosine_sim
from edurag.schemas.question import Question
from edurag.schemas.response import RetrievedQuestion


# --------------------------------------------------------------------------- #
# 辅助工厂函数                                                                 #
# --------------------------------------------------------------------------- #

def _make_question(qid: str, kps: list[str] | None = None, qtype: str = "选择题", diff: int = 3) -> Question:
    return Question(
        id=qid,
        subject="数学",
        grade="高一",
        difficulty=diff,
        question_type=qtype,
        knowledge_points=kps or [],
        stem=f"题目 {qid}",
        answer="A",
        explanation="解析",
    )


def _make_rq(qid: str, score: float = 1.0, kps: list[str] | None = None,
             qtype: str = "选择题", diff: int = 3) -> RetrievedQuestion:
    return RetrievedQuestion(
        question=_make_question(qid, kps, qtype, diff),
        score=score,
        rank=1,
        source_stage="rerank",
    )


def _unit_vec(dim: int, idx: int) -> list[float]:
    """返回第 idx 维为 1、其余为 0 的单位向量（相互正交，余弦相似度=0）。"""
    v = [0.0] * dim
    v[idx] = 1.0
    return v


# --------------------------------------------------------------------------- #
# _cosine_sim 基础测试                                                         #
# --------------------------------------------------------------------------- #

def test_cosine_sim_identical_vectors():
    v = [1.0, 0.0, 0.0]
    assert abs(_cosine_sim(v, v) - 1.0) < 1e-6


def test_cosine_sim_orthogonal_vectors():
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert abs(_cosine_sim(a, b)) < 1e-6


def test_cosine_sim_zero_vector_returns_zero():
    assert _cosine_sim([0.0, 0.0], [1.0, 0.0]) == 0.0


# --------------------------------------------------------------------------- #
# mmr_select 测试                                                              #
# --------------------------------------------------------------------------- #

def test_mmr_returns_exactly_k():
    """mmr_select 返回恰好 k 个结果（候选充足时）。"""
    query_emb = [1.0, 0.0, 0.0, 0.0]
    candidates = [_make_rq(f"Q{i:03d}") for i in range(6)]
    embeddings = [_unit_vec(4, i % 4) for i in range(6)]
    result = mmr_select(query_emb, candidates, embeddings, k=3)
    assert len(result) == 3


def test_mmr_returns_all_when_candidates_less_than_k():
    """候选数量 < k 时，返回全部候选。"""
    query_emb = [1.0, 0.0]
    candidates = [_make_rq("Q001"), _make_rq("Q002")]
    embeddings = [[1.0, 0.0], [0.0, 1.0]]
    result = mmr_select(query_emb, candidates, embeddings, k=10)
    assert len(result) == 2


def test_mmr_first_selected_is_most_relevant():
    """第一个选出的文档应与 query 最相似（lambda=1 时纯贪心）。"""
    query_emb = [1.0, 0.0, 0.0]
    # Q001 与 query 最相似（同方向），Q002/Q003 与 query 不相关
    candidates = [_make_rq("Q001"), _make_rq("Q002"), _make_rq("Q003")]
    embeddings = [
        [1.0, 0.0, 0.0],   # Q001：与 query 完全一致
        [0.0, 1.0, 0.0],   # Q002：与 query 正交
        [0.0, 0.0, 1.0],   # Q003：与 query 正交
    ]
    result = mmr_select(query_emb, candidates, embeddings, k=3, lambda_param=1.0)
    assert result[0].question.id == "Q001", f"期望 Q001 第一，实际：{[r.question.id for r in result]}"


def test_mmr_lambda_0_maximizes_diversity():
    """lambda=0 时纯最大多样性：选出的向量应尽量正交。"""
    # 准备 4 个向量：Q001/Q002 相互平行，Q003/Q004 方向各异
    query_emb = [1.0, 0.0, 0.0, 0.0]
    candidates = [_make_rq(f"Q{i:03d}") for i in range(4)]
    embeddings = [
        [1.0, 0.0, 0.0, 0.0],   # Q000：与 query 同向
        [0.99, 0.14, 0.0, 0.0], # Q001：几乎与 Q000 相同
        [0.0, 1.0, 0.0, 0.0],   # Q002：与 Q000 正交
        [0.0, 0.0, 1.0, 0.0],   # Q003：与 Q000 和 Q002 均正交
    ]
    result = mmr_select(query_emb, candidates, embeddings, k=3, lambda_param=0.0)
    selected_ids = {r.question.id for r in result}
    # 纯多样性下，Q001（与 Q000 高度相似）不应同时和 Q000 都被选中
    assert not ({"Q000", "Q001"}.issubset(selected_ids)), \
        "lambda=0 时不应同时选出高度相似的 Q000 和 Q001"


def test_mmr_source_stage_is_mmr():
    """mmr_select 输出的 source_stage 应为 'mmr'。"""
    query_emb = [1.0, 0.0]
    candidates = [_make_rq("Q001"), _make_rq("Q002")]
    embeddings = [[1.0, 0.0], [0.0, 1.0]]
    result = mmr_select(query_emb, candidates, embeddings, k=2)
    assert all(r.source_stage == "mmr" for r in result)


def test_mmr_empty_candidates():
    """空候选集返回空列表，不崩溃。"""
    result = mmr_select([1.0, 0.0], [], [], k=3)
    assert result == []


def test_mmr_rank_is_reassigned():
    """mmr_select 输出的 rank 应从 1 开始重新编号。"""
    query_emb = [1.0, 0.0, 0.0]
    candidates = [_make_rq(f"Q{i:03d}") for i in range(3)]
    embeddings = [_unit_vec(3, i) for i in range(3)]
    result = mmr_select(query_emb, candidates, embeddings, k=3)
    assert [r.rank for r in result] == [1, 2, 3]


# --------------------------------------------------------------------------- #
# grouped_sample 测试                                                          #
# --------------------------------------------------------------------------- #

def test_grouped_sample_covers_all_knowledge_points():
    """每个知识点至少应出现一道题（保底覆盖）。"""
    candidates = [
        _make_rq("Q001", score=0.9, kps=["导数"]),
        _make_rq("Q002", score=0.8, kps=["导数"]),
        _make_rq("Q003", score=0.7, kps=["导数"]),
        _make_rq("Q004", score=0.6, kps=["极值"]),
        _make_rq("Q005", score=0.5, kps=["函数单调性"]),
    ]
    result = grouped_sample(candidates, target_count=3, group_by="knowledge_points")
    kps_covered = {kp for r in result for kp in r.question.knowledge_points}
    assert "导数" in kps_covered
    assert "极值" in kps_covered
    assert "函数单调性" in kps_covered


def test_grouped_sample_respects_target_count():
    """输出数量不超过 target_count。"""
    candidates = [_make_rq(f"Q{i:03d}", score=float(10 - i), kps=[f"kp{i}"]) for i in range(8)]
    result = grouped_sample(candidates, target_count=5)
    assert len(result) <= 5


def test_grouped_sample_by_question_type():
    """按题型分组时，选择题和填空题各出现至少一道。"""
    candidates = [
        _make_rq("Q001", score=0.9, qtype="选择题"),
        _make_rq("Q002", score=0.8, qtype="选择题"),
        _make_rq("Q003", score=0.7, qtype="填空题"),
    ]
    result = grouped_sample(candidates, target_count=2, group_by="question_type")
    types = {r.question.question_type for r in result}
    assert "选择题" in types
    assert "填空题" in types


def test_grouped_sample_empty_candidates():
    """空候选集返回空列表，不崩溃。"""
    assert grouped_sample([], target_count=5) == []


def test_grouped_sample_rank_starts_from_1():
    """输出的 rank 从 1 开始连续编号。"""
    candidates = [_make_rq(f"Q{i:03d}", score=float(5 - i), kps=["kp"]) for i in range(4)]
    result = grouped_sample(candidates, target_count=3)
    assert [r.rank for r in result] == [1, 2, 3]
