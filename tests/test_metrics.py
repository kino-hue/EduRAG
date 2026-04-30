"""evaluation/metrics.py 的单元测试。

覆盖：
- recall_at_k：标准命中、k=0、空 ground_truth、部分重叠
- mrr：首个命中、中间命中、无命中、空 ground_truth
- ndcg_at_k：完美排序、部分乱序、无命中、空 ground_truth
- constraint_satisfaction_rate：全匹配、部分匹配、空结果
- diversity_score：均匀分布、高度集中、空结果
"""

import pytest

from edurag.evaluation.metrics import (
    constraint_satisfaction_rate,
    diversity_score,
    mrr,
    ndcg_at_k,
    recall_at_k,
)
from edurag.schemas.question import Question
from edurag.schemas.query import QueryConstraint


# ============================================================================
# Fixtures
# ============================================================================

def _q(subject="数学", grade="高一", difficulty=3, question_type="选择题",
       knowledge_points=None, qid="Q000001"):
    return Question(
        id=qid,
        subject=subject,  # type: ignore[arg-type]
        grade=grade,  # type: ignore[arg-type]
        difficulty=difficulty,
        question_type=question_type,  # type: ignore[arg-type]
        knowledge_points=knowledge_points or [],
        stem="stem",
        answer="A",
        explanation="explanation",
    )


# ============================================================================
# recall_at_k
# ============================================================================

class TestRecallAtK:
    def test_perfect_hit(self):
        predicted = ["Q001", "Q002", "Q003"]
        ground_truth = ["Q001", "Q002", "Q003"]
        assert recall_at_k(predicted, ground_truth, k=3) == 1.0

    def test_partial_hit(self):
        predicted = ["Q001", "Q002", "Q003"]
        ground_truth = ["Q001", "Q004", "Q005"]
        assert recall_at_k(predicted, ground_truth, k=3) == 1 / 3

    def test_no_hit(self):
        predicted = ["Q001", "Q002", "Q003"]
        ground_truth = ["Q004", "Q005"]
        assert recall_at_k(predicted, ground_truth, k=3) == 0.0

    def test_k_smaller_than_predicted(self):
        predicted = ["Q001", "Q002", "Q003", "Q004"]
        ground_truth = ["Q003", "Q004"]
        assert recall_at_k(predicted, ground_truth, k=2) == 0.0  # top-2 无命中
        assert recall_at_k(predicted, ground_truth, k=3) == 0.5  # top-3 有 Q003

    def test_empty_ground_truth(self):
        predicted = ["Q001", "Q002"]
        assert recall_at_k(predicted, [], k=5) == 0.0

    def test_duplicate_in_predicted(self):
        """重复 ID 只计一次。"""
        predicted = ["Q001", "Q001", "Q002"]
        ground_truth = ["Q001"]
        assert recall_at_k(predicted, ground_truth, k=3) == 1.0


# ============================================================================
# mrr
# ============================================================================

class TestMRR:
    def test_first_hit(self):
        predicted = ["Q001", "Q002", "Q003"]
        ground_truth = ["Q001"]
        assert mrr(predicted, ground_truth) == 1.0

    def test_second_hit(self):
        predicted = ["Q999", "Q001", "Q003"]
        ground_truth = ["Q001"]
        assert mrr(predicted, ground_truth) == 1 / 2

    def test_last_hit(self):
        predicted = ["Q999", "Q998", "Q001"]
        ground_truth = ["Q001"]
        assert mrr(predicted, ground_truth) == 1 / 3

    def test_no_hit(self):
        predicted = ["Q001", "Q002", "Q003"]
        ground_truth = ["Q004"]
        assert mrr(predicted, ground_truth) == 0.0

    def test_multiple_gt_takes_first(self):
        """多个 ground truth 时，取排名最靠前的那个。"""
        predicted = ["Q999", "Q002", "Q001"]
        ground_truth = ["Q001", "Q002"]
        # Q002 排第 2（Q001 排第 3），MRR = 1/2 = 0.5
        assert mrr(predicted, ground_truth) == 1 / 2

    def test_empty_ground_truth(self):
        assert mrr(["Q001"], []) == 0.0


# ============================================================================
# ndcg_at_k
# ============================================================================

class TestNDCGAtK:
    def test_perfect_ranking(self):
        predicted = ["Q001", "Q002", "Q003"]
        ground_truth = ["Q001", "Q002", "Q003"]
        assert ndcg_at_k(predicted, ground_truth, k=3) == 1.0

    def test_no_hit(self):
        predicted = ["Q001", "Q002", "Q003"]
        ground_truth = ["Q004", "Q005"]
        assert ndcg_at_k(predicted, ground_truth, k=3) == 0.0

    def test_partial_hit(self):
        """只命中第一个；NDCG < 1 因为理想排序把所有 GT 都排在前3位。"""
        predicted = ["Q001", "Q002", "Q003"]
        ground_truth = ["Q001", "Q004", "Q005"]
        # DCG = 1/log2(2) = 1.0
        # IDCG = 1/log2(2) + 1/log2(3) + 1/log2(4) = 1 + 0.631 + 0.5 = 2.131
        # NDCG = 1.0 / 2.131 ≈ 0.469
        assert ndcg_at_k(predicted, ground_truth, k=3) == pytest.approx(0.4693, rel=1e-3)

    def test_shuffled_ranking(self):
        """预测顺序与 GT 完全颠倒。"""
        predicted = ["Q003", "Q002", "Q001"]
        ground_truth = ["Q001", "Q002", "Q003"]
        # DCG = 1/log2(4) + 1/log2(3) + 1/log2(2)
        #     = 0.5 + 0.631 + 1.0 = 2.131
        # IDCG = 1/log2(2) + 1/log2(3) + 1/log2(4)
        #     = 1.0 + 0.631 + 0.5 = 2.131
        # NDCG = 1.0
        assert ndcg_at_k(predicted, ground_truth, k=3) == 1.0  # 顺序不同但集合相同

    def test_k_truncation(self):
        """k=1 时，若 top-1 命中则 NDCG=1.0。"""
        predicted = ["Q001", "Q002", "Q003"]
        ground_truth = ["Q999", "Q001", "Q002"]
        # top-1 = Q001 ∈ GT → gain=1, DCG=1, IDCG=1, NDCG=1.0
        assert ndcg_at_k(predicted, ground_truth, k=1) == 1.0

    def test_empty_ground_truth(self):
        assert ndcg_at_k(["Q001"], [], k=5) == 0.0


# ============================================================================
# constraint_satisfaction_rate
# ============================================================================

class TestConstraintSatisfactionRate:
    def test_full_match(self):
        constraint = QueryConstraint(
            subject="数学",
            grade="高一",
            difficulty_min=2,
            difficulty_max=4,
            question_types=["选择题"],
            knowledge_points=["导数"],
            count=2,
        )
        retrieved = [
            _q(subject="数学", grade="高一", difficulty=3, question_type="选择题",
               knowledge_points=["导数"], qid="Q001"),
            _q(subject="数学", grade="高一", difficulty=3, question_type="选择题",
               knowledge_points=["导数", "函数"], qid="Q002"),
        ]
        result = constraint_satisfaction_rate(retrieved, constraint)
        assert result["count_match"] is True
        assert result["subject_match_rate"] == 1.0
        assert result["grade_match_rate"] == 1.0
        assert result["type_match_rate"] == 1.0
        assert result["difficulty_match_rate"] == 1.0
        assert result["knowledge_coverage"] == 1.0
        assert result["overall_score"] == 1.0

    def test_partial_subject_mismatch(self):
        constraint = QueryConstraint(subject="数学", count=2)
        retrieved = [
            _q(subject="数学", qid="Q001"),
            _q(subject="物理", qid="Q002"),
        ]
        result = constraint_satisfaction_rate(retrieved, constraint)
        assert result["subject_match_rate"] == 0.5
        # score = subject(0.5×0.15) + count_match bonus(0.05) = 0.075 + 0.05 = 0.125
        assert result["overall_score"] == 0.125

    def test_difficulty_out_of_range(self):
        constraint = QueryConstraint(difficulty_min=3, difficulty_max=5, count=2)
        retrieved = [
            _q(difficulty=2, qid="Q001"),
            _q(difficulty=5, qid="Q002"),
        ]
        result = constraint_satisfaction_rate(retrieved, constraint)
        assert result["difficulty_match_rate"] == 0.5

    def test_knowledge_coverage_partial(self):
        constraint = QueryConstraint(knowledge_points=["导数", "极限", "微分"], count=3)
        retrieved = [
            _q(knowledge_points=["导数", "函数"], difficulty=3, qid="Q001"),
            _q(knowledge_points=["导数", "微分"], difficulty=3, qid="Q002"),
            _q(knowledge_points=["积分"], difficulty=3, qid="Q003"),
        ]
        result = constraint_satisfaction_rate(retrieved, constraint)
        # covered: 导数 + 微分 = 2/3 ≈ 0.667
        assert result["knowledge_coverage"] == pytest.approx(2 / 3, rel=1e-3)
        # score = knowledge(0.667×0.4) + count_match(1.0×0.05) = 0.267 + 0.05 = 0.317
        assert result["overall_score"] == pytest.approx(0.317, rel=1e-2)

    def test_empty_retrieved(self):
        constraint = QueryConstraint(subject="数学", count=1)
        result = constraint_satisfaction_rate([], constraint)
        assert result["subject_match_rate"] == 0.0
        assert result["knowledge_coverage"] == 0.0
        assert result["overall_score"] == 0.0

    def test_count_mismatch(self):
        constraint = QueryConstraint(count=5)
        retrieved = [_q(qid=f"Q{i:03d}") for i in range(3)]
        result = constraint_satisfaction_rate(retrieved, constraint)
        assert result["count_match"] is False


# ============================================================================
# diversity_score
# ============================================================================

class TestDiversityScore:
    def test_high_diversity(self):
        """各知识点、难度、题型都不同 → 高熵、大标准差。"""
        retrieved = [
            _q(knowledge_points=["函数"], difficulty=1, question_type="选择题", qid="Q001"),
            _q(knowledge_points=["导数"], difficulty=3, question_type="填空题", qid="Q002"),
            _q(knowledge_points=["极限"], difficulty=5, question_type="解答题", qid="Q003"),
        ]
        result = diversity_score(retrieved)
        assert result["knowledge_point_coverage"] == 3
        assert result["difficulty_spread"] > 0  # 标准差 > 0
        # 题型熵：3 种题型各 1/3，熵 = -3 * (1/3 * log2(1/3)) = log2(3) ≈ 1.585
        assert abs(result["type_entropy"] - 1.585) < 0.01

    def test_low_diversity(self):
        """全部相同 → 熵 = 0，标准差 = 0。"""
        retrieved = [
            _q(knowledge_points=["导数"], difficulty=3, question_type="选择题", qid="Q001"),
            _q(knowledge_points=["导数"], difficulty=3, question_type="选择题", qid="Q002"),
            _q(knowledge_points=["导数"], difficulty=3, question_type="选择题", qid="Q003"),
        ]
        result = diversity_score(retrieved)
        assert result["knowledge_point_coverage"] == 1
        assert result["difficulty_spread"] == 0.0
        assert result["type_entropy"] == 0.0

    def test_empty_retrieved(self):
        result = diversity_score([])
        assert result["knowledge_point_coverage"] == 0
        assert result["difficulty_spread"] == 0.0
        assert result["type_entropy"] == 0.0
