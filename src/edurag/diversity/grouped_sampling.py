"""分组采样模块（出题场景专用）。

出题时如果只用 MMR 选题，可能某个知识点因为候选集中题目数量多而占据多个名额，
导致其他知识点完全没有覆盖。

分组采样策略：
  1. 按指定维度分组（默认按知识点）
  2. 循环轮询各组，每组先各取一道（保底覆盖）
  3. 剩余名额按各组内分数从高到低继续补充
  4. 最终按原始 score 降序重排

这样保证「每个要求的知识点至少出现一道题」，再用剩余名额补充高分题。
"""

from typing import Literal

from edurag.schemas.response import RetrievedQuestion


def grouped_sample(
    candidates: list[RetrievedQuestion],
    target_count: int,
    group_by: Literal["knowledge_points", "question_type", "difficulty"] = "knowledge_points",
) -> list[RetrievedQuestion]:
    """按指定维度分组采样，保证各组覆盖度。

    Args:
        candidates: 候选 RetrievedQuestion 列表（已按 score 降序）。
        target_count: 期望输出的题目数量。
        group_by: 分组维度。
            - knowledge_points：按知识点分组（一道题可属于多个组）
            - question_type：按题型分组
            - difficulty：按难度分组

    Returns:
        采样后的 RetrievedQuestion 列表，长度 ≤ target_count，已重新编排 rank。
    """
    if not candidates:
        return []
    target_count = min(target_count, len(candidates))

    # ------------------------------------------------------------------ #
    # 构建分组                                                              #
    # ------------------------------------------------------------------ #
    def _get_groups(q: RetrievedQuestion) -> list[str]:
        """返回该题目所属的组标签列表（knowledge_points 可返回多个）。"""
        if group_by == "knowledge_points":
            return q.question.knowledge_points or ["(无知识点)"]
        elif group_by == "question_type":
            return [q.question.question_type]
        else:  # difficulty
            return [str(q.question.difficulty)]

    # group_label → 该组的候选列表（按 score 降序，保持原始顺序）
    groups: dict[str, list[RetrievedQuestion]] = {}
    for cand in candidates:
        for label in _get_groups(cand):
            groups.setdefault(label, []).append(cand)

    # ------------------------------------------------------------------ #
    # 轮询采样（Round-Robin）                                              #
    # ------------------------------------------------------------------ #
    selected: list[RetrievedQuestion] = []
    selected_ids: set[str] = set()

    # 获取每组当前指针（已从各组取出了多少道）
    group_ptrs: dict[str, int] = {label: 0 for label in groups}
    group_labels = list(groups.keys())

    # 第一轮：每组各取一道（保底覆盖）
    for label in group_labels:
        if len(selected) >= target_count:
            break
        pool = groups[label]
        while group_ptrs[label] < len(pool):
            candidate = pool[group_ptrs[label]]
            group_ptrs[label] += 1
            if candidate.question.id not in selected_ids:
                selected.append(candidate)
                selected_ids.add(candidate.question.id)
                break

    # 后续轮次：按分数补充剩余名额
    if len(selected) < target_count:
        # 将所有未选中的候选按分数排序，补充剩余
        remaining = [c for c in candidates if c.question.id not in selected_ids]
        for cand in remaining:
            if len(selected) >= target_count:
                break
            if cand.question.id not in selected_ids:
                selected.append(cand)
                selected_ids.add(cand.question.id)

    # ------------------------------------------------------------------ #
    # 重新按 score 降序排列并更新 rank                                      #
    # ------------------------------------------------------------------ #
    selected.sort(key=lambda q: q.score, reverse=True)
    return [
        RetrievedQuestion(
            question=q.question,
            score=q.score,
            rank=new_rank,
            source_stage=q.source_stage,
        )
        for new_rank, q in enumerate(selected, start=1)
    ]
