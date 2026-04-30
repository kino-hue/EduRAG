"""BGE Embedding 封装模块。

封装 sentence-transformers 加载 BGE 中文模型，提供查询和文档两种 embedding 接口。

BGE 模型特殊要求：
  - 查询 embedding 需要加前缀 "为这个句子生成表示以用于检索相关文章:"
  - 文档 embedding 不需要加前缀
  这是 BGE 模型训练时的约定，不加前缀会导致检索效果下降。
"""

from pathlib import Path

from edurag.logger import logger


class Embedder:
    """BGE 中文 Embedding 模型封装。

    首次实例化时会下载模型（约 1.3GB），后续从本地缓存加载。
    支持批量文档 embedding（带进度条）。

    Args:
        model_name: HuggingFace 模型名，默认 BAAI/bge-large-zh-v1.5。
        device: 推理设备，cpu / cuda / mps。
        query_prefix: BGE 查询前缀，从 config 传入保证可配置。

    Example:
        embedder = Embedder()
        query_vec = embedder.embed_query("二次函数顶点坐标")
        doc_vecs = embedder.embed_documents(["题目1", "题目2"])
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-zh-v1.5",
        device: str = "cpu",
        query_prefix: str = "为这个句子生成表示以用于检索相关文章:",
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._query_prefix = query_prefix
        self._model = None  # 延迟加载，避免 import 时就触发下载

    def _ensure_model(self) -> None:
        """懒加载模型，首次调用时触发下载/加载，并打印进度提示。"""
        if self._model is not None:
            return

        logger.info(
            "正在加载 Embedding 模型 {}（首次运行需下载约 1.3GB，请耐心等待）…",
            self._model_name,
        )

        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self._model_name, device=self._device)
        logger.info("Embedding 模型加载完成，设备：{}", self._device)

    def embed_query(self, text: str) -> list[float]:
        """对单条查询文本生成 embedding。

        自动加 BGE 要求的查询前缀。查询前缀是 BGE 模型训练时的约定：
        加了前缀的查询向量与文档向量的余弦相似度更高，不加会导致召回率下降。

        Args:
            text: 用户查询文本（不含前缀，方法内部会自动添加）。

        Returns:
            归一化后的 embedding 向量（list[float]）。
        """
        self._ensure_model()
        prefixed = self._query_prefix + text
        vector = self._model.encode(  # type: ignore[union-attr]
            prefixed,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()

    def embed_documents(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> list[list[float]]:
        """批量对文档文本生成 embedding（带进度条）。

        文档 embedding 不加查询前缀，这是 BGE 的非对称检索设计。

        Args:
            texts: 文档文本列表。
            batch_size: 每批处理的文本数量，影响显存占用和速度。

        Returns:
            与输入顺序对应的 embedding 向量列表。
        """
        if not texts:
            return []

        self._ensure_model()
        logger.info("开始批量生成 embedding，共 {} 条文本，batch_size={}", len(texts), batch_size)

        vectors = self._model.encode(  # type: ignore[union-attr]
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,  # sentence-transformers 内置 tqdm 进度条
        )

        logger.info("Embedding 生成完成，维度：{}", vectors.shape[1] if len(vectors) > 0 else 0)
        return [v.tolist() for v in vectors]
