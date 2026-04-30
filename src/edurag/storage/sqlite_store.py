"""SQLite 元数据存储模块。

职责：
  - 存储题目完整数据（所有字段）
  - 支持按学科、年级、难度、题型、知识点做结构化过滤
  - 过滤接口只返回 ID 列表，供后续与向量检索结果取交集

为什么用 SQLite 而非纯内存：
  - 题库规模（300-10000 题）下 SQLite 完全够用，无需引入独立数据库服务
  - 持久化方便调试和断点续传
  - SQLModel 提供 Pydantic-like 的 ORM，和 Question schema 无缝转换
"""

import json
from pathlib import Path

from sqlmodel import Field, Session, SQLModel, col, create_engine, select

from edurag.logger import logger
from edurag.schemas.question import Question


class QuestionTable(SQLModel, table=True):
    """SQLite 题目表定义。

    list 类型字段（knowledge_points、options、image_paths）序列化为 JSON 字符串存储，
    避免引入额外的关联表，保持 schema 简单。
    """

    __tablename__ = "questions"  # type: ignore[assignment]

    id: str = Field(primary_key=True)
    subject: str = Field(index=True)
    grade: str = Field(index=True)
    difficulty: int = Field(index=True)
    question_type: str = Field(index=True)
    knowledge_points_json: str  # JSON list
    stem: str
    options_json: str | None = None  # JSON list or null
    answer: str
    explanation: str
    has_formula: bool = False
    has_image: bool = False
    image_paths_json: str = "[]"
    source: str = "self_generated"
    normalized_stem: str | None = None
    normalized_explanation: str | None = None


def _to_table(q: Question) -> QuestionTable:
    """将 Question Pydantic 模型转换为 SQLModel 表行。"""
    return QuestionTable(
        id=q.id,
        subject=q.subject,
        grade=q.grade,
        difficulty=q.difficulty,
        question_type=q.question_type,
        knowledge_points_json=json.dumps(q.knowledge_points, ensure_ascii=False),
        stem=q.stem,
        options_json=json.dumps(q.options, ensure_ascii=False) if q.options else None,
        answer=q.answer,
        explanation=q.explanation,
        has_formula=q.has_formula,
        has_image=q.has_image,
        image_paths_json=json.dumps(q.image_paths, ensure_ascii=False),
        source=q.source,
        normalized_stem=q.normalized_stem,
        normalized_explanation=q.normalized_explanation,
    )


def _from_table(row: QuestionTable) -> Question:
    """将 SQLModel 表行转换为 Question Pydantic 模型。"""
    return Question(
        id=row.id,
        subject=row.subject,  # type: ignore[arg-type]
        grade=row.grade,  # type: ignore[arg-type]
        difficulty=row.difficulty,
        question_type=row.question_type,  # type: ignore[arg-type]
        knowledge_points=json.loads(row.knowledge_points_json),
        stem=row.stem,
        options=json.loads(row.options_json) if row.options_json else None,
        answer=row.answer,
        explanation=row.explanation,
        has_formula=row.has_formula,
        has_image=row.has_image,
        image_paths=json.loads(row.image_paths_json),
        source=row.source,
        normalized_stem=row.normalized_stem,
        normalized_explanation=row.normalized_explanation,
    )


class SQLiteStore:
    """SQLite 题目元数据存储。

    Args:
        db_path: SQLite 文件路径，从 config.storage.sqlite_path 传入。

    Example:
        store = SQLiteStore(Path("data/edurag.db"))
        store.create_tables()
        store.add_questions([question1, question2])
        ids = store.filter(subject="数学", grade="高二")
    """

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._engine = create_engine(f"sqlite:///{db_path}", echo=False)
        logger.debug("SQLiteStore 初始化，db_path={}", db_path)

    def create_tables(self) -> None:
        """创建表结构（幂等，已存在则跳过）。"""
        SQLModel.metadata.create_all(self._engine)
        logger.debug("SQLite 表结构确认完成")

    def add_questions(self, questions: list[Question]) -> None:
        """批量写入题目，已存在的 ID 会被覆盖（upsert 语义）。

        Args:
            questions: 题目列表。
        """
        with Session(self._engine) as session:
            for q in questions:
                row = _to_table(q)
                session.merge(row)  # merge = INSERT OR REPLACE
            session.commit()
        logger.info("SQLiteStore 写入 {} 道题", len(questions))

    def get_by_id(self, question_id: str) -> Question | None:
        """按 ID 查询单道题目。

        Args:
            question_id: 题目 ID。

        Returns:
            Question 实例，不存在则返回 None。
        """
        with Session(self._engine) as session:
            row = session.get(QuestionTable, question_id)
            return _from_table(row) if row else None

    def get_by_ids(self, question_ids: list[str]) -> list[Question]:
        """按 ID 列表批量查询题目，保持输入顺序。

        Args:
            question_ids: 题目 ID 列表。

        Returns:
            找到的题目列表（顺序与 question_ids 一致，找不到的跳过）。
        """
        if not question_ids:
            return []
        with Session(self._engine) as session:
            stmt = select(QuestionTable).where(col(QuestionTable.id).in_(question_ids))
            rows = session.exec(stmt).all()
        # 按输入顺序返回
        row_map = {r.id: r for r in rows}
        return [_from_table(row_map[qid]) for qid in question_ids if qid in row_map]

    def filter(
        self,
        subject: str | None = None,
        grade: str | None = None,
        difficulty_min: int | None = None,
        difficulty_max: int | None = None,
        question_types: list[str] | None = None,
        knowledge_points: list[str] | None = None,
    ) -> list[str]:
        """按结构化条件过滤，返回满足条件的 question_id 列表。

        只返回 ID，不返回完整题目，是因为这个结果会和向量检索结果取交集，
        取交集只需要 ID，拉完整数据留到最后一步（减少 IO）。

        Args:
            subject: 学科，None 表示不限。
            grade: 年级，None 表示不限。
            difficulty_min: 最低难度（含），None 表示不限。
            difficulty_max: 最高难度（含），None 表示不限。
            question_types: 题型列表，None 表示不限。
            knowledge_points: 知识点列表，满足其中任一即可，None 表示不限。

        Returns:
            满足条件的 question_id 列表。
        """
        with Session(self._engine) as session:
            stmt = select(QuestionTable.id)

            if subject:
                stmt = stmt.where(QuestionTable.subject == subject)
            if grade:
                stmt = stmt.where(QuestionTable.grade == grade)
            if difficulty_min is not None:
                stmt = stmt.where(QuestionTable.difficulty >= difficulty_min)
            if difficulty_max is not None:
                stmt = stmt.where(QuestionTable.difficulty <= difficulty_max)
            if question_types:
                stmt = stmt.where(col(QuestionTable.question_type).in_(question_types))

            rows = session.exec(stmt).all()
            ids = list(rows)

        # 知识点过滤：SQLite 不支持 JSON 数组查询，在 Python 层过滤
        # 题库规模 <10000，Python 层过滤可接受
        if knowledge_points:
            kp_set = set(knowledge_points)
            result_ids = []
            for qid in ids:
                q = self.get_by_id(qid)
                if q and kp_set.intersection(q.knowledge_points):
                    result_ids.append(qid)
            return result_ids

        return ids

    def count(self) -> int:
        """返回题库中题目总数。"""
        with Session(self._engine) as session:
            all_ids = session.exec(select(QuestionTable.id)).all()
            return len(all_ids)

    def get_all(self) -> list[Question]:
        """返回全部题目，用于 BM25 索引重建。"""
        with Session(self._engine) as session:
            rows = session.exec(select(QuestionTable)).all()
        return [_from_table(r) for r in rows]
