"""YAML prompt 模板加载器。

所有 LLM prompt 以 YAML 文件存储在 prompts/ 目录，
通过 Jinja2 完成变量替换，保证 prompt 与业务代码解耦。

YAML 文件格式：
    version: "1.0"
    description: "..."
    system: |
      你是...{{ variable }}
    user: |
      用户输入：{{ raw_text }}
"""

from pathlib import Path

import yaml
from jinja2 import Environment, StrictUndefined, TemplateError


class PromptLoader:
    """从 prompts/ 目录加载并渲染 Jinja2 prompt 模板。

    Args:
        prompts_dir: prompts YAML 文件所在目录。

    Example:
        loader = PromptLoader(Path("prompts"))
        system, user = loader.load("intent_classification", raw_text="帮我找题")
    """

    def __init__(self, prompts_dir: Path) -> None:
        self._dir = prompts_dir
        # StrictUndefined：模板中引用了未传入的变量时立即报错，
        # 避免静默产出含 "Undefined" 字符串的 prompt。
        self._jinja_env = Environment(undefined=StrictUndefined, autoescape=False)
        self._cache: dict[str, dict] = {}

    def load(self, name: str, **variables: object) -> tuple[str, str]:
        """加载并渲染指定 prompt 文件。

        Args:
            name: YAML 文件名（不含扩展名），如 "intent_classification"。
            **variables: 传入模板的变量。

        Returns:
            (system_prompt, user_prompt) 元组，均已完成 Jinja2 变量替换。

        Raises:
            FileNotFoundError: 指定的 YAML 文件不存在。
            TemplateError: Jinja2 渲染失败（通常是变量未传入）。
        """
        raw = self._load_raw(name)

        try:
            system = self._render(raw.get("system", ""), variables)
            user = self._render(raw.get("user", ""), variables)
        except TemplateError as e:
            raise TemplateError(
                f"渲染 prompt '{name}' 失败：{e}。"
                f"请检查传入的变量：{list(variables.keys())}"
            ) from e

        return system, user

    def _load_raw(self, name: str) -> dict:
        """加载 YAML 文件，使用内存缓存避免重复 IO。"""
        if name not in self._cache:
            path = self._dir / f"{name}.yaml"
            if not path.exists():
                raise FileNotFoundError(
                    f"Prompt 文件不存在：{path}。"
                    f"请在 {self._dir} 目录下创建 {name}.yaml。"
                )
            with path.open(encoding="utf-8") as f:
                self._cache[name] = yaml.safe_load(f) or {}
        return self._cache[name]

    def _render(self, template_str: str, variables: dict) -> str:
        """用 Jinja2 渲染模板字符串。"""
        template = self._jinja_env.from_string(template_str)
        return template.render(**variables).strip()
