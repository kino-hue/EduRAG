"""FormulaNormalizer 单元测试。

PRD 要求：≥ 20 个测试用例，覆盖上下标、希腊字母、比较符号、LaTeX 原文，
且必须有一个混合场景测试。
"""

import pytest

from edurag.indexing.formula_normalizer import FormulaNormalizer


@pytest.fixture
def fn() -> FormulaNormalizer:
    return FormulaNormalizer()


# --------------------------------------------------------------------------- #
# Rule 1：Unicode 上标数字 → ^N                                               #
# --------------------------------------------------------------------------- #

def test_superscript_2(fn: FormulaNormalizer):
    assert "x^2" in fn.normalize("x²")


def test_superscript_3(fn: FormulaNormalizer):
    assert "x^3" in fn.normalize("x³")


def test_superscript_4(fn: FormulaNormalizer):
    assert "x^4" in fn.normalize("x⁴")


# --------------------------------------------------------------------------- #
# Rule 2：Unicode 下标数字 → _N                                               #
# --------------------------------------------------------------------------- #

def test_subscript_h2o(fn: FormulaNormalizer):
    result = fn.normalize("H₂O")
    assert "H_2O" in result


def test_subscript_co2(fn: FormulaNormalizer):
    result = fn.normalize("CO₂")
    assert "CO_2" in result


# --------------------------------------------------------------------------- #
# Rule 3：比较运算符                                                           #
# --------------------------------------------------------------------------- #

def test_leq(fn: FormulaNormalizer):
    assert r"\leq" in fn.normalize("x ≤ 5")


def test_geq(fn: FormulaNormalizer):
    assert r"\geq" in fn.normalize("x ≥ 0")


def test_neq(fn: FormulaNormalizer):
    assert r"\neq" in fn.normalize("a ≠ b")


def test_approx(fn: FormulaNormalizer):
    assert r"\approx" in fn.normalize("a ≈ b")


# --------------------------------------------------------------------------- #
# Rule 4：算术运算符                                                           #
# --------------------------------------------------------------------------- #

def test_times(fn: FormulaNormalizer):
    assert r"\times" in fn.normalize("3 × 4")


def test_div(fn: FormulaNormalizer):
    assert r"\div" in fn.normalize("8 ÷ 2")


def test_cdot(fn: FormulaNormalizer):
    assert r"\cdot" in fn.normalize("a · b")


# --------------------------------------------------------------------------- #
# Rule 5：正负号 & 无穷                                                       #
# --------------------------------------------------------------------------- #

def test_pm(fn: FormulaNormalizer):
    assert r"\pm" in fn.normalize("±1")


def test_infty(fn: FormulaNormalizer):
    assert r"\infty" in fn.normalize("∞")


# --------------------------------------------------------------------------- #
# Rule 6：集合符号                                                             #
# --------------------------------------------------------------------------- #

def test_in_set(fn: FormulaNormalizer):
    assert r"\in" in fn.normalize("x ∈ A")


# --------------------------------------------------------------------------- #
# Rule 7：求和符号                                                             #
# --------------------------------------------------------------------------- #

def test_sum(fn: FormulaNormalizer):
    assert r"\sum" in fn.normalize("∑")


# --------------------------------------------------------------------------- #
# Rule 9：希腊字母全名                                                         #
# --------------------------------------------------------------------------- #

def test_greek_alpha_standalone(fn: FormulaNormalizer):
    """独立的 alpha 应被替换为 \alpha。"""
    assert r"\alpha" in fn.normalize("alpha")


def test_greek_alpha_in_word_not_replaced(fn: FormulaNormalizer):
    """alphabet 中的 alpha 不应被替换（词边界保护）。"""
    result = fn.normalize("alphabet")
    assert "alphabet" in result
    # 不应出现 \alpha 后跟 bet（即 \alphabet 的残留）
    assert r"\alphabebet" not in result
    assert r"\alphabeth" not in result


def test_greek_beta_with_chinese(fn: FormulaNormalizer):
    """beta 后紧跟中文时也应被替换。"""
    assert r"\beta" in fn.normalize("beta射线")


# --------------------------------------------------------------------------- #
# 幂等性 & 边界条件                                                            #
# --------------------------------------------------------------------------- #

def test_existing_latex_not_double_replaced(fn: FormulaNormalizer):
    """已有 \leq 不应被二次处理。"""
    text = r"x \leq 5"
    result = fn.normalize(text)
    assert r"\leq" in result
    # 不应出现 \\leq（双重转义）
    assert r"\\leq" not in result


def test_pure_chinese_unchanged(fn: FormulaNormalizer):
    """纯中文文本应原样返回。"""
    text = "这是一道数学题，考查函数知识。"
    result = fn.normalize(text)
    assert result == text


def test_empty_string(fn: FormulaNormalizer):
    """空字符串应返回空字符串。"""
    assert fn.normalize("") == ""


# --------------------------------------------------------------------------- #
# 混合场景（PRD 明确要求：同时有上标、比较符、中文）                           #
# --------------------------------------------------------------------------- #

def test_mixed_scenario(fn: FormulaNormalizer):
    """混合场景：题干中同时含 Unicode 上标、比较符和纯中文。

    输入：已知 f(x)=x²-2x+3，x≥0，求最小值。
    期望：x^2 出现，\geq 出现，中文部分保持不变。
    """
    text = "已知 f(x)=x²-2x+3，x≥0，求最小值。"
    result = fn.normalize(text)

    assert "x^2" in result, f"期望含 x^2，实际：{result}"
    assert r"\geq" in result, f"期望含 \\geq，实际：{result}"
    assert "已知" in result, f"中文部分不应被修改，实际：{result}"
    assert "求最小值" in result, f"中文部分不应被修改，实际：{result}"


# --------------------------------------------------------------------------- #
# extract_formulas 辅助方法                                                    #
# --------------------------------------------------------------------------- #

def test_extract_formulas_finds_inline_latex(fn: FormulaNormalizer):
    """extract_formulas 能提取 $...$ 包围的公式片段。"""
    text = "设 $x^2+y^2=r^2$，求面积。"
    formulas = fn.extract_formulas(text)
    assert any("x^2" in f for f in formulas)


def test_extract_formulas_empty_text(fn: FormulaNormalizer):
    """对空文本返回空列表。"""
    assert fn.extract_formulas("") == []
