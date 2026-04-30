"""日志初始化模块。

封装 loguru 配置，整个项目统一通过 `from edurag.logger import logger` 使用。
调用 `setup_logging()` 完成初始化（通常在服务启动入口调用一次）。
"""

import sys
from pathlib import Path

from loguru import logger


def setup_logging(level: str = "INFO", log_file: str | None = None) -> None:
    """配置 loguru sink。

    Args:
        level: 日志级别，如 "DEBUG" / "INFO" / "WARNING"。
        log_file: 日志文件路径。None 表示只输出到 stderr。
    """
    # 移除 loguru 默认 sink，避免重复输出
    logger.remove()

    # stderr sink（开发 / 容器环境）
    logger.add(
        sys.stderr,
        level=level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_path,
            level=level,
            rotation="10 MB",
            retention="7 days",
            encoding="utf-8",
            format=(
                "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | "
                "{name}:{function}:{line} - {message}"
            ),
        )


# 提供一个已配置好的默认 logger 供直接 import 使用。
# 在服务启动前调用 setup_logging() 可覆盖此默认行为。
setup_logging()

__all__ = ["logger", "setup_logging"]
