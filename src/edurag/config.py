"""配置加载模块。

从 config.yaml 读取所有配置项，通过 pydantic-settings 提供强类型访问。
config.yaml 中的 api_key_env 存的是环境变量名，真实 key 从环境变量读取，
保证 key 不会进入版本库。
"""

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# --------------------------------------------------------------------------- #
# 子配置块                                                                     #
# --------------------------------------------------------------------------- #

class LLMConfig(BaseModel):
    provider: Literal["qwen", "local_vllm", "ollama"] = "qwen"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key_env: str = "DASHSCOPE_API_KEY"
    model: str = "qwen2.5-7b-instruct"
    timeout: int = 30
    max_retries: int = 3
    temperature: float = 0.0

    @property
    def api_key(self) -> str:
        """从环境变量读取真实 API key，避免 key 硬编码或出现在配置文件里。"""
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise EnvironmentError(
                f"环境变量 {self.api_key_env!r} 未设置，"
                "请参考 .env.example 配置后再启动服务。"
            )
        return key


class EmbeddingConfig(BaseModel):
    model: str = "BAAI/bge-large-zh-v1.5"
    device: str = "cpu"
    batch_size: int = 32
    query_prefix: str = "为这个句子生成表示以用于检索相关文章:"


class RerankerConfig(BaseModel):
    model: str = "BAAI/bge-reranker-base"
    device: str = "cpu"
    batch_size: int = 16


class StorageConfig(BaseModel):
    sqlite_path: str = "data/edurag.db"
    chroma_persist_dir: str = "data/chroma_db"


class RetrievalConfig(BaseModel):
    bm25_top_k: int = 30
    vector_top_k: int = 30
    rrf_k: int = 60
    final_top_k: int = 10


class DiversityConfig(BaseModel):
    mmr_lambda: float = Field(default=0.5, ge=0.0, le=1.0)


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000


class LoggingConfig(BaseModel):
    level: str = "INFO"
    file: str = "logs/edurag.log"


# --------------------------------------------------------------------------- #
# 顶层 Settings                                                                #
# --------------------------------------------------------------------------- #

class Settings(BaseSettings):
    """全局配置，从 config.yaml 加载。

    使用方式：
        from edurag.config import get_settings
        settings = get_settings()
        print(settings.llm.model)
    """

    model_config = SettingsConfigDict(
        # 不从环境变量直接注入顶层字段（env 仅用于 LLMConfig.api_key_env 解析）
        env_ignore_empty=True,
        extra="ignore",
    )

    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    diversity: DiversityConfig = Field(default_factory=DiversityConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def _load_yaml(path: Path) -> dict:
    """读取 YAML 文件，文件不存在时返回空 dict（允许纯默认值运行）。"""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_dotenv(env_path: Path) -> None:
    """将 .env 文件中的变量加载到 os.environ。

    优先级规则：已在 os.environ 中存在的变量不会被覆盖（Shell 里手动 export 的优先级最高）。
    格式支持：KEY=VALUE、KEY="VALUE"、KEY='VALUE'，井号开头为注释行。
    不引入 python-dotenv 依赖，用 stdlib 实现，保持依赖列表干净。
    """
    if not env_path.exists():
        return
    with env_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            # 去掉首尾引号（支持 KEY="val" 和 KEY='val'）
            value = value.strip()
            if len(value) >= 2 and value[0] in ('"', "'") and value[-1] == value[0]:
                value = value[1:-1]
            # 不覆盖已有环境变量：Shell 里 export 的 key 优先级高于 .env
            if key and key not in os.environ:
                os.environ[key] = value


def get_settings(config_path: Path | None = None) -> Settings:
    """加载配置，优先级：os.environ（含 .env）> config.yaml > 默认值。

    .env 文件在 config.yaml 之前加载，确保 LLMConfig.api_key 能读到
    DASHSCOPE_API_KEY 等环境变量。

    Args:
        config_path: 配置文件路径，默认为项目根目录下的 config.yaml。

    Returns:
        Settings 实例。
    """
    # 推断项目根目录（src/edurag/config.py → 上溯三级）
    project_root = Path(__file__).parent.parent.parent

    # 先加载 .env（不覆盖 Shell 中已有的变量）
    _load_dotenv(project_root / ".env")

    if config_path is None:
        config_path = project_root / "config.yaml"

    raw = _load_yaml(config_path)
    return Settings.model_validate(raw)
