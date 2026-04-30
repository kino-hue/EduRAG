"""pytest 公共 fixtures。"""

import os
from pathlib import Path

import pytest

from edurag.config import LLMConfig, Settings, StorageConfig


@pytest.fixture
def llm_config() -> LLMConfig:
    """返回指向真实 Qwen API 的 LLMConfig（需要环境变量 DASHSCOPE_API_KEY）。"""
    return LLMConfig()


@pytest.fixture
def settings() -> Settings:
    """返回默认 Settings（无需 config.yaml，全用默认值）。"""
    return Settings()


@pytest.fixture
def prompts_dir(tmp_path: Path) -> Path:
    """提供一个临时 prompts 目录，用于测试 PromptLoader。"""
    return tmp_path / "prompts"
