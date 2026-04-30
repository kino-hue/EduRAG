"""公式归一化模块。

目标：把题干中各种非标准形式的数学符号统一成 LaTeX 标准形式，
减小 embedding 漂移（同一公式因书写方式不同而得到截然不同的向量）。

处理顺序（顺序很重要，避免互相干扰）：
  1. Unicode 上标数字  → ^N
  2. Unicode 下标数字  → _N
  3. 比较运算符        → \leq / \geq / \neq / \approx
  4. 算术运算符        → \times / \div / \cdot
  5. 正负号 & 无穷     → \pm / \mp / \infty
  6. 集合符号          → \in / \cup / \cap 等
  7. 求和/积分符号     → \sum / \prod / \int
  8. 箭头符号          → \to / \leftarrow 等
  9. 希腊字母全名      → \alpha / \beta 等（词边界匹配，防误替）
  10. SymPy LaTeX 重整形（对 $...$ 包围的表达式，失败则静默保留）
"""

import re

from edurag.logger import logger

# --------------------------------------------------------------------------- #
# 常量：字符级替换映射表                                                       #
# --------------------------------------------------------------------------- #

# Rule 1：Unicode 上标数字和常用上标符号
# 用 str.maketrans 做 O(1) 单次扫描，比多次 str.replace 快
_SUPERSCRIPT_MAP: dict[int, str] = {
    ord("⁰"): "^0",
    ord("¹"): "^1",
    ord("²"): "^2",
    ord("³"): "^3",
    ord("⁴"): "^4",
    ord("⁵"): "^5",
    ord("⁶"): "^6",
    ord("⁷"): "^7",
    ord("⁸"): "^8",
    ord("⁹"): "^9",
    ord("⁻"): "^{-}",  # 上标负号，如 x⁻¹ → x^{-}^1，后续可手工合并
}

# Rule 2：Unicode 下标数字
_SUBSCRIPT_MAP: dict[int, str] = {
    ord("₀"): "_0",
    ord("₁"): "_1",
    ord("₂"): "_2",
    ord("₃"): "_3",
    ord("₄"): "_4",
    ord("₅"): "_5",
    ord("₆"): "_6",
    ord("₇"): "_7",
    ord("₈"): "_8",
    ord("₉"): "_9",
}

# 合并为单一 translate 表（一次扫描完成 Rule 1 + Rule 2）
_UNICODE_MATH_TABLE = str.maketrans({**_SUPERSCRIPT_MAP, **_SUBSCRIPT_MAP})

# --------------------------------------------------------------------------- #
# Rules 3-8：符号替换表（按顺序执行，key 中若含 LaTeX 前缀则跳过二次替换）      #
# --------------------------------------------------------------------------- #

# 注意：长字符串优先匹配（Python dict 保序，按插入顺序替换）
_SYMBOL_REPLACEMENTS: list[tuple[str, str]] = [
    # Rule 3：比较运算符
    ("≤", r"\leq "),
    ("≥", r"\geq "),
    ("≠", r"\neq "),
    ("≈", r"\approx "),
    # Rule 4：算术运算符
    ("×", r"\times "),
    ("÷", r"\div "),
    ("·", r"\cdot "),
    # Rule 5：正负号 & 无穷
    ("±", r"\pm "),
    ("∓", r"\mp "),
    ("∞", r"\infty "),
    # Rule 6：集合符号
    ("∈", r"\in "),
    ("∉", r"\notin "),
    ("⊂", r"\subset "),
    ("⊃", r"\supset "),
    ("⊆", r"\subseteq "),
    ("⊇", r"\supseteq "),
    ("∪", r"\cup "),
    ("∩", r"\cap "),
    ("∅", r"\emptyset "),
    # Rule 7：求和 / 积分符号
    ("∑", r"\sum "),
    ("∏", r"\prod "),
    ("∫", r"\int "),
    ("∬", r"\iint "),
    # Rule 8：箭头符号（长的先匹配，防止 ⟹ 被 → 的规则误匹配）
    ("⟹", r"\Rightarrow "),
    ("⟺", r"\Leftrightarrow "),
    ("→", r"\to "),
    ("←", r"\leftarrow "),
    ("↔", r"\leftrightarrow "),
]

# --------------------------------------------------------------------------- #
# Rule 9：希腊字母全名 → LaTeX 命令                                            #
# 使用词边界 \b 防止将 "alphabet" 中的 "alpha" 替换。                          #
# 按字符串长度从长到短排列，避免 "theta" 被 "eta" 先匹配。                     #
# --------------------------------------------------------------------------- #

_GREEK_NAMES: list[tuple[str, str]] = [
    ("theta", r"\theta"),
    ("alpha", r"\alpha"),
    ("delta", r"\delta"),
    ("sigma", r"\sigma"),
    ("omega", r"\omega"),
    ("gamma", r"\gamma"),
    ("kappa", r"\kappa"),
    ("lambda", r"\lambda"),
    ("beta", r"\beta"),
    ("zeta", r"\zeta"),
    ("eta", r"\eta"),
    ("iota", r"\iota"),
    ("mu", r"\mu"),
    ("nu", r"\nu"),
    ("xi", r"\xi"),
    ("pi", r"\pi"),
    ("rho", r"\rho"),
    ("tau", r"\tau"),
    ("phi", r"\phi"),
    ("chi", r"\chi"),
    ("psi", r"\psi"),
]

# 预编译希腊字母正则，大小写不敏感。
# 为什么不用 \b：Python 的 \w 包含 Unicode 字母（含汉字），导致 ASCII 字母与汉字之间
# 不产生 \b 边界，"beta射线" 中的 beta 无法被匹配。
# 改用 ASCII 限定的 lookaround：(?<![a-zA-Z]) 和 (?![a-zA-Z])，
# 既能保护 "alphabet"（前后有 ASCII 字母），又能匹配 "beta射线"（后跟汉字）。
_GREEK_PATTERNS: list[tuple[re.Pattern, str]] = [
    # (?<![a-zA-Z\\])：排除前面是字母（如 alphabet）或反斜杠（如 \pi 中的 pi）的情况
    (re.compile(r"(?<![a-zA-Z\\])" + name + r"(?![a-zA-Z])", re.IGNORECASE), latex)
    for name, latex in _GREEK_NAMES
]

# --------------------------------------------------------------------------- #
# Rule 10：SymPy LaTeX 重整形                                                  #
# 匹配 $...$ 包围的 LaTeX 片段，尝试 sympy 解析后重新格式化。                  #
# --------------------------------------------------------------------------- #

_LATEX_INLINE_PATTERN = re.compile(r"\$(.+?)\$")


def _try_sympy_reformat(latex_str: str) -> str:
    """尝试用 sympy 解析并重新格式化 LaTeX 字符串。

    解析失败时静默返回原字符串，不抛异常。
    这里做的是「锦上添花」，不是核心功能，所以宽容失败。
    """
    try:
        from sympy import latex as sympy_latex
        from sympy.parsing.latex import parse_latex

        expr = parse_latex(latex_str)
        return sympy_latex(expr)
    except Exception:
        # sympy 解析实验性，失败很常见，静默跳过
        return latex_str


# --------------------------------------------------------------------------- #
# 主类                                                                         #
# --------------------------------------------------------------------------- #


class FormulaNormalizer:
    """数学公式归一化器。

    将题目文本中的 Unicode 数学符号、希腊字母全名等统一转换为
    标准 LaTeX 形式，以减少同义公式在 embedding 空间中的漂移。

    Example:
        normalizer = FormulaNormalizer()
        text = "已知 f(x)=x²-2x+3，x≥0，求最小值。"
        result = normalizer.normalize(text)
        # result 含 "x^2" 和 "\\geq"
    """

    def normalize(self, text: str) -> str:
        """对输入文本做公式归一化，返回归一化后的文本。

        Args:
            text: 原始题目文本（题干或解析）。

        Returns:
            归一化后的文本，非公式部分保持不变。
        """
        if not text:
            return text

        # Rule 1 + 2：Unicode 上标/下标数字（单次 O(n) 扫描）
        text = text.translate(_UNICODE_MATH_TABLE)

        # Rules 3-8：符号逐一替换
        # 先检查是否已经是 LaTeX（以反斜杠开头），避免重复替换：
        # 例如 \leq 中不含 ≤，所以不会触发；字符替换是幂等的。
        for src, dst in _SYMBOL_REPLACEMENTS:
            text = text.replace(src, dst)

        # Rule 9：希腊字母全名（词边界正则）
        # 用 lambda 而非字符串作为替换参数，避免 Python 3.12 对替换字符串中
        # \d、\s 等序列抛出 re.error（replacement 字符串里 \d 会被当作非法转义）。
        for pattern, latex_cmd in _GREEK_PATTERNS:
            text = pattern.sub(lambda m, cmd=latex_cmd: cmd, text)

        # Rule 10：SymPy LaTeX 重整形（$...$ 包围的片段）
        def _reformat_match(m: re.Match) -> str:
            inner = m.group(1)
            reformatted = _try_sympy_reformat(inner)
            return f"${reformatted}$"

        text = _LATEX_INLINE_PATTERN.sub(_reformat_match, text)

        # 清理多余空格（Rules 3-8 的替换会在末尾加空格）
        text = re.sub(r" {2,}", " ", text)

        return text

    def extract_formulas(self, text: str) -> list[str]:
        """提取文本中的公式片段，辅助调试。

        提取策略：
        - $...$ 包围的 LaTeX 片段
        - 连续的 LaTeX 命令序列（\cmd{...} 或 \cmd 后跟空格/数字）

        Args:
            text: 待提取的文本。

        Returns:
            提取到的公式片段列表（可能为空）。
        """
        formulas: list[str] = []

        # 提取 $...$ 片段
        formulas.extend(_LATEX_INLINE_PATTERN.findall(text))

        # 提取独立的 LaTeX 命令（\xxx 后跟非字母字符或字符串结束）
        latex_cmd_pattern = re.compile(r"\\[a-zA-Z]+(?:\{[^}]*\}|\s+\S+)?")
        formulas.extend(latex_cmd_pattern.findall(text))

        return formulas
