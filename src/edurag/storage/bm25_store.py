"""BM25 内存索引模块。

职责：
  - 用 rank_bm25 库对题目文本建内存索引
  - 服务启动时从 SQLite 加载全部题目重建，无需持久化
  - 使用 jieba 做中文分词，提升中文关键词匹配效果

为什么不持久化 BM25 索引：
  - BM25 索引重建很快（300 题约 <1s），没必要引入序列化复杂度
  - 内存索引在小规模题库下性能完全够用
  - 持久化反而增加"索引与数据不同步"的风险
"""

import jieba
from rank_bm25 import BM25Okapi

from edurag.logger import logger
from edurag.schemas.question import Question


def _tokenize(text: str) -> list[str]:
    """中文分词，使用 jieba 精确模式。

    拼接 stem + explanation 后分词，保证关键词覆盖更全。
    jieba 首次调用会加载词典（约 0.5s），后续调用无额外开销。

    Args:
        text: 待分词文本。

    Returns:
        token 列表（已过滤空字符串）。
    """
    tokens = list(jieba.cut(text, cut_all=False))
    return [t.strip() for t in tokens if t.strip()]


class BM25Store:
    """BM25 内存检索索引。

    服务启动时调用 build_from_questions() 建立索引，
    后续通过 search() 做关键词检索。

    Example:
        store = BM25Store()
        store.build_from_questions(questions)
        results = store.search("二次函数顶点坐标", top_k=10)
    """

    def __init__(self) -> None:
        self._bm25: BM25Okapi | None = None
        self._id_map: list[str] = []  # index → question_id

    def build_from_questions(self, questions: list[Question]) -> None:
        """从题目列表构建 BM25 索引。

        索引文本 = 题干 + 解析 + 知识点（拼接后分词），
        三者拼接是为了让知识点标签也能被关键词匹配到。

        Args:
            questions: 题目列表（应包含所有题目，即来自 SQLiteStore.get_all()）。
        """
        if not questions:
            logger.warning("BM25Store.build_from_questions 收到空列表，索引未建立")
            return

        logger.info("开始构建 BM25 索引，共 {} 道题…", len(questions))

        corpus: list[list[str]] = []
        self._id_map = []

        for q in questions:
            # 拼接题干、解析、知识点作为索引文本
            combined = " ".join([
                q.normalized_stem or q.stem,
                q.normalized_explanation or q.explanation,
                " ".join(q.knowledge_points),
            ])
            tokens = _tokenize(combined)
            corpus.append(tokens)
            self._id_map.append(q.id)

        self._bm25 = BM25Okapi(corpus)
        logger.info("BM25 索引构建完成，词表大小约 {} tokens", len(self._bm25.idf))

    def search(self, query: str, top_k: int = 30) -> list[tuple[str, float]]:
        """BM25 关键词检索。

        Args:
            query: 查询文本（自然语言，会自动分词）。
            top_k: 返回数量。

        Returns:
            [(question_id, bm25_score), ...]，按分数降序，过滤掉分数为 0 的结果。

        Raises:
            RuntimeError: 索引尚未建立（未调用 build_from_questions）。
        """
        if self._bm25 is None:
            raise RuntimeError(
                "BM25 索引尚未建立，请先调用 build_from_questions()。"
            )

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)

        # 取 top_k，过滤分数为 0 的（完全没有关键词重叠）
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in indexed[:top_k]:
            if score <= 0:
                break
            results.append((self._id_map[idx], float(score)))

        return results

    @property
    def is_built(self) -> bool:
        """索引是否已建立。"""
        return self._bm25 is not None

    @property
    def size(self) -> int:
        """索引中的文档数量。"""
        return len(self._id_map)
