"""统一 LLM 调用入口。

所有 LLM 调用必须通过 LLMClient，不允许在业务代码中直接使用 openai SDK。
这样做的好处：
  1. 切换底层 LLM 提供商只需改配置，业务代码零改动。
  2. 重试、超时、日志等横切关注点统一管理。
  3. 方便测试时整体 mock。
"""

import json
from typing import TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from edurag.config import LLMConfig
from edurag.logger import logger

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    """统一 LLM 调用客户端。

    使用 AsyncOpenAI 以支持未来异步扩展，本期通过 asyncio.run() 同步阻塞调用。
    内置指数退避重试（最多 3 次）和请求超时（30 秒）。

    Args:
        config: LLMConfig 实例，包含 base_url、model、timeout 等参数。
    """

    def __init__(self, config: LLMConfig) -> None:
        self._config = config
        # 用 AsyncOpenAI 是为了未来可无缝切换到 async 接口；
        # 当前所有 public 方法都是同步的，内部用 asyncio.run() 驱动。
        self._client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
            max_retries=0,  # 重试由 tenacity 统一管理，不用 openai 内置重试
        )

    # ------------------------------------------------------------------ #
    # 公开接口                                                              #
    # ------------------------------------------------------------------ #

    def call_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
    ) -> str:
        """调用 LLM，返回纯文本响应。

        Args:
            system_prompt: system 角色的 prompt。
            user_prompt: user 角色的 prompt。
            temperature: 温度，None 时使用配置默认值。

        Returns:
            LLM 返回的文本内容（已 strip）。
        """
        import asyncio

        return asyncio.run(self._async_call_text(system_prompt, user_prompt, temperature))

    def call_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        output_model: type[T],
        temperature: float | None = None,
    ) -> T:
        """调用 LLM，返回经 Pydantic 校验的结构化对象。

        用 response_format={"type": "json_object"} 强约束 JSON 输出，
        然后用 Pydantic 解析。解析失败最多重试 2 次（在 tenacity 重试之外）。

        Args:
            system_prompt: system 角色的 prompt。
            user_prompt: user 角色的 prompt。
            output_model: 目标 Pydantic 模型类型。
            temperature: 温度，None 时使用配置默认值。

        Returns:
            output_model 的实例。
        """
        import asyncio

        return asyncio.run(
            self._async_call_structured(system_prompt, user_prompt, output_model, temperature)
        )

    # ------------------------------------------------------------------ #
    # 内部异步实现                                                          #
    # ------------------------------------------------------------------ #

    async def _async_call_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None,
    ) -> str:
        """实际的异步文本调用，由 tenacity 管理重试。"""
        temp = temperature if temperature is not None else self._config.temperature

        @retry(
            retry=retry_if_exception_type(Exception),
            stop=stop_after_attempt(self._config.max_retries),
            wait=wait_exponential(multiplier=1, min=2, max=10),
            reraise=True,
        )
        async def _call() -> str:
            logger.debug(
                "LLM call_text | model={} | system_len={} | user_len={}",
                self._config.model,
                len(system_prompt),
                len(user_prompt),
            )
            response = await self._client.chat.completions.create(
                model=self._config.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                extra_body={"reasoning_split": True},
                temperature=temp,
            )
            content = response.choices[0].message.content or ""
            logger.debug("LLM response | len={}", len(content))
            return content.strip()

        return await _call()

    async def _async_call_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        output_model: type[T],
        temperature: float | None,
    ) -> T:
        """实际的异步结构化调用。

        先请求 JSON 格式输出，再用 Pydantic 解析。
        若 Pydantic 校验失败，最多额外重试 2 次（告知 LLM 上次输出的错误）。
        """
        temp = temperature if temperature is not None else self._config.temperature
        last_error: str = ""

        for attempt in range(3):  # 最多 3 次解析尝试
            prompt = user_prompt
            if last_error:
                # 把上次失败原因喂回给 LLM，帮它修正
                prompt = (
                    f"{user_prompt}\n\n"
                    f"[上次输出解析失败，错误：{last_error}，请修正 JSON 格式后重新输出]"
                )

            @retry(
                retry=retry_if_exception_type(Exception),
                stop=stop_after_attempt(self._config.max_retries),
                wait=wait_exponential(multiplier=1, min=2, max=10),
                reraise=True,
            )
            async def _call(p: str = prompt) -> str:
                # 不使用 response_format=json_object：部分模型（如开启 reasoning_split 的
                # DeepSeek/Qwen-Thinking）在 json_object 模式下会把内容放入 reasoning 字段，
                # 导致 message.content 为空。改为纯文本模式，在 system prompt 里要求 JSON，
                # 再从文本中提取。
                response = await self._client.chat.completions.create(
                    model=self._config.model,
                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt + "\n\n必须只输出合法的 JSON，不要有任何其他文字。",
                        },
                        {"role": "user", "content": p},
                    ],
                    temperature=temp,
                    extra_body={"reasoning_split": True},
                )
                content = response.choices[0].message.content or ""
                # 如果 content 为空（reasoning_split 模型把内容放到了 reasoning），
                # 尝试从 reasoning_content 字段取（非标准字段，做安全访问）
                if not content.strip():
                    reasoning = getattr(response.choices[0].message, "reasoning_content", "") or ""
                    content = reasoning
                return content.strip()

            raw = await _call()

            try:
                # 清理 markdown 代码块包裹（```json ... ``` 或 ``` ... ```）
                cleaned = raw.strip()
                if cleaned.startswith("```"):
                    lines = cleaned.splitlines()
                    cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
                # 如果返回的是数组而非对象（模型偶尔会多包一层），取第一个元素
                data = json.loads(cleaned)
                if isinstance(data, list) and data:
                    data = data[0]
                return output_model.model_validate(data)
            except Exception as e:
                last_error = str(e)
                logger.warning(
                    "structured parse attempt {}/{} failed: {}", attempt + 1, 3, last_error
                )

        raise ValueError(
            f"LLM 返回的 JSON 连续 3 次无法解析为 {output_model.__name__}，"
            f"最后一次错误：{last_error}"
        )
