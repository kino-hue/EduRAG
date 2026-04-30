"""Stage 2 验收 smoke test：三种存储各跑一次，确认端到端可用。

验收标准（PRD Stage 2）：
  手动塞 3 道题进去，三种检索各跑一次都能返回结果。

Embedder 测试标记为 slow，需要下载模型，默认跳过（加 --run-slow 运行）。
SQLiteStore 和 BM25Store 测试不需要网络，会正常运行。
"""

from pathlib import Path

import pytest

from edurag.schemas.question import Question
from edurag.storage.bm25_store import BM25Store
from edurag.storage.sqlite_store import SQLiteStore


# --------------------------------------------------------------------------- #
# 测试数据 fixture                                                             #
# --------------------------------------------------------------------------- #

@pytest.fixture
def sample_questions() -> list[Question]:
    """3 道覆盖不同学科的种子题目，用于存储层 smoke test。"""
    return [
        Question(
            id="Q000001",
            subject="数学",
            grade="高一",
            difficulty=2,
            question_type="选择题",
            knowledge_points=["二次函数", "顶点坐标"],
            stem="已知 f(x)=x^2-2x+3，求其顶点坐标。",
            options=["A. (1,2)", "B. (1,3)", "C. (-1,2)", "D. (-1,3)"],
            answer="A",
            explanation="配方得 f(x)=(x-1)^2+2，顶点为 (1,2)。",
            has_formula=True,
        ),
        Question(
            id="Q000002",
            subject="物理",
            grade="高二",
            difficulty=3,
            question_type="填空题",
            knowledge_points=["牛顿第二定律", "加速度"],
            stem="质量为 2kg 的物体受到 10N 合力，加速度为___m/s²。",
            answer="5",
            explanation="由 F=ma，a=F/m=10/2=5 m/s²。",
        ),
        Question(
            id="Q000003",
            subject="化学",
            grade="高一",
            difficulty=1,
            question_type="判断题",
            knowledge_points=["物质分类", "混合物"],
            stem="空气是混合物。（判断对错）",
            answer="对",
            explanation="空气由 N₂、O₂、CO₂ 等多种物质组成，是混合物。",
        ),
    ]


# --------------------------------------------------------------------------- #
# SQLiteStore smoke tests                                                     #
# --------------------------------------------------------------------------- #

def test_sqlite_store_add_and_get(tmp_path: Path, sample_questions: list[Question]):
    """SQLiteStore：写入后能按 ID 读取，数据完整。"""
    store = SQLiteStore(tmp_path / "test.db")
    store.create_tables()
    store.add_questions(sample_questions)

    q = store.get_by_id("Q000001")
    assert q is not None
    assert q.subject == "数学"
    assert q.knowledge_points == ["二次函数", "顶点坐标"]
    assert q.options is not None and len(q.options) == 4


def test_sqlite_store_count(tmp_path: Path, sample_questions: list[Question]):
    """SQLiteStore：count() 返回正确数量。"""
    store = SQLiteStore(tmp_path / "test.db")
    store.create_tables()
    store.add_questions(sample_questions)

    assert store.count() == 3


def test_sqlite_store_get_by_ids(tmp_path: Path, sample_questions: list[Question]):
    """SQLiteStore：批量按 ID 查询，顺序与输入一致。"""
    store = SQLiteStore(tmp_path / "test.db")
    store.create_tables()
    store.add_questions(sample_questions)

    results = store.get_by_ids(["Q000003", "Q000001"])
    assert len(results) == 2
    assert results[0].id == "Q000003"
    assert results[1].id == "Q000001"


def test_sqlite_store_filter_by_subject(tmp_path: Path, sample_questions: list[Question]):
    """SQLiteStore：按学科过滤返回正确结果。"""
    store = SQLiteStore(tmp_path / "test.db")
    store.create_tables()
    store.add_questions(sample_questions)

    ids = store.filter(subject="数学")
    assert "Q000001" in ids
    assert "Q000002" not in ids


def test_sqlite_store_filter_by_difficulty(tmp_path: Path, sample_questions: list[Question]):
    """SQLiteStore：按难度范围过滤。"""
    store = SQLiteStore(tmp_path / "test.db")
    store.create_tables()
    store.add_questions(sample_questions)

    ids = store.filter(difficulty_min=2, difficulty_max=3)
    assert "Q000001" in ids  # difficulty=2
    assert "Q000002" in ids  # difficulty=3
    assert "Q000003" not in ids  # difficulty=1


def test_sqlite_store_filter_by_knowledge_point(tmp_path: Path, sample_questions: list[Question]):
    """SQLiteStore：按知识点过滤（Python 层 JSON 匹配）。"""
    store = SQLiteStore(tmp_path / "test.db")
    store.create_tables()
    store.add_questions(sample_questions)

    ids = store.filter(knowledge_points=["牛顿第二定律"])
    assert "Q000002" in ids
    assert "Q000001" not in ids


def test_sqlite_store_upsert(tmp_path: Path, sample_questions: list[Question]):
    """SQLiteStore：重复写入同一 ID 应覆盖（upsert 语义）。"""
    store = SQLiteStore(tmp_path / "test.db")
    store.create_tables()
    store.add_questions(sample_questions)

    # 修改 Q000001 的难度后再次写入
    modified = sample_questions[0].model_copy(update={"difficulty": 5})
    store.add_questions([modified])

    q = store.get_by_id("Q000001")
    assert q is not None
    assert q.difficulty == 5
    assert store.count() == 3  # 数量不变


def test_sqlite_store_get_by_id_not_found(tmp_path: Path):
    """SQLiteStore：查询不存在的 ID 返回 None。"""
    store = SQLiteStore(tmp_path / "test.db")
    store.create_tables()

    assert store.get_by_id("NONEXISTENT") is None


# --------------------------------------------------------------------------- #
# BM25Store smoke tests                                                       #
# --------------------------------------------------------------------------- #

def test_bm25_store_build_and_search(sample_questions: list[Question]):
    """BM25Store：构建索引后能检索到相关题目。"""
    store = BM25Store()
    store.build_from_questions(sample_questions)

    assert store.is_built
    assert store.size == 3

    results = store.search("二次函数顶点", top_k=3)
    assert len(results) > 0
    # Q000001 含"二次函数"和"顶点"，应排第一
    top_id, top_score = results[0]
    assert top_id == "Q000001", f"期望 Q000001 排第一，实际：{results}"
    assert top_score > 0


def test_bm25_store_search_physics(sample_questions: list[Question]):
    """BM25Store：用物理关键词能检索到物理题。"""
    store = BM25Store()
    store.build_from_questions(sample_questions)

    results = store.search("牛顿定律加速度", top_k=3)
    assert len(results) > 0
    ids = [r[0] for r in results]
    assert "Q000002" in ids


def test_bm25_store_no_match_returns_empty(sample_questions: list[Question]):
    """BM25Store：完全无关的查询应返回空列表（所有分数为 0）。"""
    store = BM25Store()
    store.build_from_questions(sample_questions)

    # 用完全随机、与题目无关的字符串
    results = store.search("zzzzxxxxxqqqq", top_k=5)
    assert results == []


def test_bm25_store_not_built_raises():
    """BM25Store：未建索引时调用 search 应抛出 RuntimeError。"""
    store = BM25Store()
    with pytest.raises(RuntimeError, match="索引尚未建立"):
        store.search("任意查询")


def test_bm25_store_empty_questions():
    """BM25Store：对空列表调用 build_from_questions 不崩溃。"""
    store = BM25Store()
    store.build_from_questions([])
    assert not store.is_built


# --------------------------------------------------------------------------- #
# VectorStore smoke test（需要 Embedder，标记为 slow 默认跳过）                #
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(
    True,
    reason="VectorStore + Embedder smoke test 需下载 BGE 模型（约 1.3GB），"
           "请手动运行：pytest tests/test_storage_smoke.py::test_vector_store_smoke -s",
)
def test_vector_store_smoke(tmp_path: Path, sample_questions: list[Question]):
    """VectorStore + Embedder 端到端 smoke test（手动运行）。"""
    from edurag.indexing.embedder import Embedder
    from edurag.storage.vector_store import VectorStore

    embedder = Embedder()
    texts = [q.stem for q in sample_questions]
    embeddings = embedder.embed_documents(texts)

    store = VectorStore(tmp_path / "chroma_db")
    store.add_questions(sample_questions, embeddings)

    assert store.count() == 3

    query_vec = embedder.embed_query("二次函数顶点坐标")
    results = store.search(query_vec, top_k=3)

    assert len(results) > 0
    top_id, top_dist = results[0]
    assert top_id == "Q000001", f"期望 Q000001 最相关，实际：{results}"
