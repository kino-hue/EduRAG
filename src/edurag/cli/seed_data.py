"""种子数据生成 CLI。

从手写的少量示例题出发，调用 LLM 批量生成符合 Question schema 的题目，
扩充到指定数量。

用法：
    python -m edurag.cli.seed_data --count 300 --output data/seed_questions.jsonl

特性：
    - 断点续传：输出文件已存在时，只生成差额（不重复调用）
    - 每批生成后立即 flush 到文件（防止中途崩溃丢数据）
    - LLM 校验失败的题目自动丢弃（不计入总数），直到凑够为止
    - 打印实时进度
"""

import argparse
import json
import random
import sys
from pathlib import Path

from pydantic import ValidationError

from edurag.config import get_settings
from edurag.llm.client import LLMClient
from edurag.llm.prompt_loader import PromptLoader
from edurag.logger import logger, setup_logging
from edurag.schemas.question import Question


# --------------------------------------------------------------------------- #
# 断点续传：统计输出文件中已有多少道题                                          #
# --------------------------------------------------------------------------- #

def _count_existing(output_path: Path) -> int:
    """统计输出文件中已有的合法题目数（每行一个 JSON 对象）。"""
    if not output_path.exists():
        return 0
    count = 0
    with output_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                count += 1
    return count


def _load_jsonl(path: Path) -> list[dict]:
    """加载 JSONL 文件，返回 dict 列表。"""
    results = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    results.append(json.loads(line))
                except json.JSONDecodeError as e:
                    logger.warning("跳过非法 JSON 行：{}", e)
    return results


# --------------------------------------------------------------------------- #
# 单批生成：调 LLM 生成 batch_size 道题，返回通过校验的 Question 列表          #
# --------------------------------------------------------------------------- #

def _generate_batch(
    client: LLMClient,
    prompt_loader: PromptLoader,
    few_shot_pool: list[dict],
    batch_size: int,
    start_id: int,
) -> list[Question]:
    """调用 LLM 生成一批题目，校验并返回通过 Pydantic 校验的题目。

    Args:
        client: LLMClient 实例。
        prompt_loader: PromptLoader 实例。
        few_shot_pool: 可用的 few-shot 示例池（随机从中抽取）。
        batch_size: 每批期望生成的题目数。
        start_id: 本批题目 ID 的起始编号（如 42 → Q000042）。

    Returns:
        通过校验的 Question 列表（可能少于 batch_size）。
    """
    # 随机抽取 few-shot 示例（最多 5 条，避免 prompt 过长）
    few_shot_count = min(5, len(few_shot_pool))
    few_shot_sample = random.sample(few_shot_pool, few_shot_count)
    few_shot_json = json.dumps(few_shot_sample, ensure_ascii=False, indent=2)

    system_prompt, user_prompt = prompt_loader.load(
        "seed_generation",
        batch_size=batch_size,
        few_shot_count=few_shot_count,
        few_shot_json=few_shot_json,
        start_id=f"Q{start_id:06d}",
    )

    # LLMClient.call_text 返回原始字符串，手动解析 JSON 数组
    raw = client.call_text(system_prompt, user_prompt, temperature=0.8)

    questions: list[Question] = []
    try:
        # LLM 可能返回 markdown 代码块包裹的 JSON，做简单清理
        raw_clean = raw.strip()
        if raw_clean.startswith("```"):
            lines = raw_clean.split("\n")
            raw_clean = "\n".join(lines[1:-1])  # 去掉首尾的 ``` 行

        data = json.loads(raw_clean)
        if not isinstance(data, list):
            logger.warning("LLM 返回的不是数组，跳过本批")
            return []

        for item in data:
            try:
                q = Question.model_validate(item)
                questions.append(q)
            except ValidationError as e:
                logger.warning("题目校验失败，丢弃：{}", str(e)[:200])

    except json.JSONDecodeError as e:
        logger.warning("JSON 解析失败，丢弃本批：{}", str(e)[:200])

    return questions


# --------------------------------------------------------------------------- #
# 主流程                                                                       #
# --------------------------------------------------------------------------- #

def main() -> None:
    """种子数据生成主流程。"""
    parser = argparse.ArgumentParser(description="EduRAG 种子数据生成器")
    parser.add_argument("--count", type=int, default=300, help="目标题目总数（含手写种子）")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/seed_questions.jsonl"),
        help="输出文件路径",
    )
    parser.add_argument(
        "--seed",
        type=Path,
        default=Path("data/seed_questions_handwritten.jsonl"),
        help="手写种子题文件路径",
    )
    parser.add_argument("--batch-size", type=int, default=5, help="每次调用 LLM 生成的题目数")
    parser.add_argument("--config", type=Path, default=None, help="config.yaml 路径")
    args = parser.parse_args()

    # 初始化日志
    settings = get_settings(args.config)
    # 从env中读取api_key_env，确保在日志里不直接暴露真实 key
    settings.llm.api_key_env = settings.llm.api_key_env or "UNSET"
    setup_logging(settings.logging.level, settings.logging.file)

    # 检查种子文件
    if not args.seed.exists():
        logger.error("种子文件不存在：{}，请先手写种子题", args.seed)
        sys.exit(1)

    seed_questions_raw = _load_jsonl(args.seed)
    if not seed_questions_raw:
        logger.error("种子文件为空：{}", args.seed)
        sys.exit(1)
    logger.info("加载手写种子题 {} 道", len(seed_questions_raw))

    # 初始化输出文件（断点续传）
    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing_count = _count_existing(args.output)
    logger.info("输出文件已有 {} 道题，目标 {} 道", existing_count, args.count)

    if existing_count >= args.count:
        logger.info("已达到目标数量，无需继续生成")
        return

    # 如果输出文件是空的，先把手写种子题写入
    if existing_count == 0:
        with args.output.open("w", encoding="utf-8") as f:
            for item in seed_questions_raw:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        existing_count = len(seed_questions_raw)
        logger.info("已将 {} 道手写种子题写入输出文件", existing_count)

    # 初始化 LLM
    client = LLMClient(settings.llm)
    prompts_dir = Path(__file__).parent.parent.parent.parent / "prompts"
    prompt_loader = PromptLoader(prompts_dir)

    # few-shot 池 = 手写种子题
    few_shot_pool = seed_questions_raw

    # 生成循环
    generated_total = existing_count
    next_id = generated_total + 1  # 简单自增 ID，避免与已有题目冲突

    with args.output.open("a", encoding="utf-8") as out_f:
        while generated_total < args.count:
            remaining = args.count - generated_total
            batch_size = min(args.batch_size, remaining)

            logger.info(
                "正在生成第 {}/{} 批，本批 {} 道（已有 {}/{}）…",
                (generated_total - len(seed_questions_raw)) // args.batch_size + 1,
                (args.count - len(seed_questions_raw) + args.batch_size - 1) // args.batch_size,
                batch_size,
                generated_total,
                args.count,
            )

            batch = _generate_batch(
                client=client,
                prompt_loader=prompt_loader,
                few_shot_pool=few_shot_pool,
                batch_size=batch_size,
                start_id=next_id,
            )

            if not batch:
                logger.warning("本批生成失败，重试…")
                continue

            for q in batch:
                out_f.write(q.model_dump_json(ensure_ascii=False) + "\n")
            out_f.flush()  # 每批立即刷盘，防止中途崩溃丢数据

            generated_total += len(batch)
            next_id += len(batch)
            logger.info("本批写入 {} 道，累计 {}/{}", len(batch), generated_total, args.count)

    logger.info("生成完成！共 {} 道题已写入 {}", generated_total, args.output)


if __name__ == "__main__":
    main()
