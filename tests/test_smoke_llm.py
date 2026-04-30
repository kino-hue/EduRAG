"""Stage 1 smoke test：验证 LLMClient 和 PromptLoader 基本可用。

运行前提：
  - 已设置环境变量 DASHSCOPE_API_KEY（或 config.yaml 中对应的 api_key_env）
  - 网络可访问 DashScope API（或已配置本地 vLLM/Ollama）

跳过条件：
  - 环境变量未设置时自动跳过，不阻塞 CI。
"""

import os
from pathlib import Path

import pytest

from edurag.config import LLMConfig
from edurag.llm.client import LLMClient
from edurag.llm.prompt_loader import PromptLoader
from edurag.schemas.query import ParsedQuery


# --------------------------------------------------------------------------- #
# 辅助：跳过没有 API key 的环境                                                #
# --------------------------------------------------------------------------- #

def _get_api_key() -> str | None:
    return os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY")


requires_api_key = pytest.mark.skipif(
    not _get_api_key(),
    reason="未设置 DASHSCOPE_API_KEY / OPENAI_API_KEY，跳过需要真实 LLM 的测试",
)


# --------------------------------------------------------------------------- #
# LLMClient smoke tests                                                        #
# --------------------------------------------------------------------------- #

@requires_api_key
def test_llm_client_call_text_returns_string():
    """call_text 能正常调通 API 并返回非空字符串。"""
    config = LLMConfig()
    client = LLMClient(config)

    result = client.call_text(
        system_prompt="你是一个助手，用中文简短回答。",
        user_prompt="你好，请用一句话回复我。",
    )

    assert isinstance(result, str)
    assert len(result) > 0


@requires_api_key
def test_llm_client_call_structured_returns_model():
    """call_structured 能返回符合 Pydantic schema 的结构化对象。"""
    from pydantic import BaseModel

    class SimpleResponse(BaseModel):
        message: str
        language: str

    config = LLMConfig()
    client = LLMClient(config)

    result = client.call_structured(
        system_prompt="你是一个助手，只返回 JSON。",
        user_prompt='返回一个 JSON，包含字段 message（内容为"你好"）和 language（值为"Chinese"）。',
        output_model=SimpleResponse,
    )

    assert isinstance(result, SimpleResponse)
    assert result.language == "Chinese"


# --------------------------------------------------------------------------- #
# PromptLoader 单元测试（不需要 API key）                                      #
# --------------------------------------------------------------------------- #

def test_prompt_loader_renders_variables(tmp_path: Path):
    """PromptLoader 能正确加载 YAML 并替换 Jinja2 变量。"""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()

    (prompts_dir / "test_prompt.yaml").write_text(
        "system: |\n  你是助手，学科：{{ subject }}\n"
        "user: |\n  用户输入：{{ raw_text }}\n",
        encoding="utf-8",
    )

    loader = PromptLoader(prompts_dir)
    system, user = loader.load("test_prompt", subject="数学", raw_text="求导数")

    assert "数学" in system
    assert "求导数" in user


def test_prompt_loader_missing_file_raises(tmp_path: Path):
    """加载不存在的 prompt 文件时抛出 FileNotFoundError。"""
    loader = PromptLoader(tmp_path / "prompts")

    with pytest.raises(FileNotFoundError):
        loader.load("nonexistent_prompt")


def test_prompt_loader_missing_variable_raises(tmp_path: Path):
    """模板中引用了未传入的变量时抛出 TemplateError。"""
    from jinja2 import TemplateError

    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "bad_prompt.yaml").write_text(
        "system: 系统\nuser: 需要变量 {{ missing_var }}\n",
        encoding="utf-8",
    )

    loader = PromptLoader(prompts_dir)

    with pytest.raises(TemplateError):
        loader.load("bad_prompt")  # 没传 missing_var


# --------------------------------------------------------------------------- #
# Schema smoke tests（纯本地，无需 API）                                       #
# --------------------------------------------------------------------------- #

def test_question_schema_validates():
    """Question schema 能正常校验合法输入。"""
    from edurag.schemas.question import Question

    q = Question(
        id="Q000001",
        subject="数学",
        grade="高一",
        difficulty=3,
        question_type="选择题",
        knowledge_points=["二次函数", "顶点坐标"],
        stem="已知 f(x)=x²-2x+3，求顶点坐标。",
        options=["A. (1,2)", "B. (1,3)", "C. (-1,2)", "D. (-1,3)"],
        answer="A",
        explanation="配方得 f(x)=(x-1)²+2，顶点为 (1,2)。",
    )

    assert q.id == "Q000001"
    assert q.difficulty == 3
    assert q.has_formula is False


def test_query_constraint_validates():
    """QueryConstraint 能正常校验，并拒绝非法 difficulty 值。"""
    from pydantic import ValidationError

    from edurag.schemas.query import QueryConstraint

    c = QueryConstraint(subject="数学", grade="高二", difficulty_min=2, difficulty_max=4, count=10)
    assert c.count == 10

    with pytest.raises(ValidationError):
        QueryConstraint(difficulty_min=0)  # ge=1 约束


def test_settings_loads_defaults():
    """Settings 在没有 config.yaml 时能用默认值正常实例化。"""
    from edurag.config import Settings

    s = Settings()
    assert s.llm.model == "qwen2.5-7b-instruct"
    assert s.retrieval.rrf_k == 60
    assert s.diversity.mmr_lambda == 0.5
