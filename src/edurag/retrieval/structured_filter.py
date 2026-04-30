"""结构化过滤封装。

将 QueryConstraint 转换为 SQLiteStore.filter() 调用，
返回满足硬约束的候选 ID 集合，供 BM25/向量检索在候选范围内检索。
"""

from edurag.schemas.query import QueryConstraint
from edurag.storage.sqlite_store import SQLiteStore


class StructuredFilter:
    """结构化字段过滤器。

    Args:
        sqlite_store: SQLiteStore 实例。
    """

    def __init__(self, sqlite_store: SQLiteStore) -> None:
        self._sqlite = sqlite_store

    def get_candidate_ids(self, constraint: QueryConstraint) -> set[str] | None:
        """根据结构化约束返回候选 ID 集合。

        若约束为空（所有字段均为 None），返回 None 表示不过滤。
        这样可以避免在没有约束时做无意义的全表扫描。

        Args:
            constraint: 结构化约束，来自 ConstraintExtractor。

        Returns:
            满足条件的 question_id 集合，或 None（不限制）。
        """
        has_constraint = any([
            constraint.subject,
            constraint.grade,
            constraint.difficulty_min is not None,
            constraint.difficulty_max is not None,
            constraint.question_types,
            constraint.knowledge_points,
        ])

        if not has_constraint:
            return None

        ids = self._sqlite.filter(
            subject=constraint.subject,
            grade=constraint.grade,
            difficulty_min=constraint.difficulty_min,
            difficulty_max=constraint.difficulty_max,
            question_types=constraint.question_types,
            knowledge_points=constraint.knowledge_points,
        )
        return set(ids)
