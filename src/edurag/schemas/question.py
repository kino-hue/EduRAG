"""题目数据模型。

Question 是整个系统的核心数据结构，既用于 API 输入输出，
也用于 SQLite 存储和向量索引的元数据。
"""

from typing import Literal

from pydantic import BaseModel, Field

# 枚举类型用 Literal 而非 Enum，方便 JSON 序列化和 Pydantic 校验
Subject = Literal["数学", "物理", "化学", "生物", "语文", "英语"]
Grade = Literal["高一", "高二", "高三"]
QuestionType = Literal["选择题", "填空题", "解答题", "判断题"]


class Question(BaseModel):
    """题目完整数据模型。

    Attributes:
        id: 唯一 ID，格式为 Q000001。
        subject: 学科。
        grade: 年级。
        difficulty: 难度，1（最易）到 5（最难）。
        question_type: 题型。
        knowledge_points: 知识点标签列表。
        stem: 题干文本。
        options: 选项列表，选择题必填，其他题型为 None。
        answer: 答案。
        explanation: 解析。
        has_formula: 题目是否含数学公式。
        has_image: 题目是否含图片。
        image_paths: 图片相对路径列表（仅存路径，不做 OCR）。
        source: 题目来源标识。
        normalized_stem: 公式归一化后的题干（索引构建时填充）。
        normalized_explanation: 公式归一化后的解析（索引构建时填充）。
    """

    id: str = Field(description="唯一 ID，如 Q000001")
    subject: Subject
    grade: Grade
    difficulty: int = Field(ge=1, le=5, description="难度 1-5")
    question_type: QuestionType
    knowledge_points: list[str] = Field(description="知识点标签")
    stem: str = Field(description="题干")
    options: list[str] | None = Field(default=None, description="选项，选择题必填")
    answer: str = Field(description="答案")
    explanation: str = Field(description="解析")
    has_formula: bool = False
    has_image: bool = False
    image_paths: list[str] = Field(default_factory=list)
    source: str = Field(default="self_generated", description="来源")

    # 索引辅助字段，离线构建时填充，不参与用户输入
    normalized_stem: str | None = None
    normalized_explanation: str | None = None
