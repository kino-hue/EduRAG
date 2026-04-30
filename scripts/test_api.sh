#!/usr/bin/env bash
# EduRAG API 端点冒烟测试
# 用法：bash scripts/test_api.sh [BASE_URL]
# 默认 BASE_URL=http://localhost:8000

set -euo pipefail

BASE="${1:-http://localhost:8000}"
PASS=0
FAIL=0

# 颜色
GREEN='\033[0;32m'
RED='\033[0;31m'
CYAN='\033[0;36m'
BOLD='\033[1m'
RESET='\033[0m'

sep() { echo -e "${CYAN}$(printf '─%.0s' {1..60})${RESET}"; }

run_test() {
    local name="$1"
    local expected_code="$2"
    shift 2
    local args=("$@")

    echo -e "\n${BOLD}▶ $name${RESET}"
    sep

    # 执行 curl，捕获 HTTP 状态码和响应体
    local body
    local code
    body=$(curl -s -w "\n__HTTP_STATUS__%{http_code}" "${args[@]}" 2>&1)
    code=$(echo "$body" | grep '__HTTP_STATUS__' | sed 's/__HTTP_STATUS__//')
    body=$(echo "$body" | grep -v '__HTTP_STATUS__')

    echo -e "  ${CYAN}HTTP $code${RESET}"
    # 用 python 格式化 JSON，失败时原样输出
    echo "$body" | python -m json.tool 2>/dev/null || echo "$body"

    if [ "$code" = "$expected_code" ]; then
        echo -e "  ${GREEN}✓ PASS${RESET} (expected $expected_code)"
        PASS=$((PASS + 1))
    else
        echo -e "  ${RED}✗ FAIL${RESET} (expected $expected_code, got $code)"
        FAIL=$((FAIL + 1))
    fi
}

echo -e "${BOLD}EduRAG API 冒烟测试${RESET}  →  $BASE"

# ── 1. 健康检查 ─────────────────────────────────────────────────────
run_test "GET /health" "200" \
    "$BASE/health"

# ── 2. 题库统计 ─────────────────────────────────────────────────────
run_test "GET /api/v1/stats" "200" \
    "$BASE/api/v1/stats"

# ── 3. 搜题（SEARCH）───────────────────────────────────────────────
run_test "POST /api/v1/search - 二次函数顶点" "200" \
    -X POST "$BASE/api/v1/search" \
    -H "Content-Type: application/json" \
    -d '{"text": "帮我找一道二次函数顶点坐标的题", "top_k": 3}'

# ── 4. 搜题 top_k 边界值 ────────────────────────────────────────────
run_test "POST /api/v1/search - top_k=1" "200" \
    -X POST "$BASE/api/v1/search" \
    -H "Content-Type: application/json" \
    -d '{"text": "导数的几何意义", "top_k": 1}'

# ── 5. 出题（GENERATE）─────────────────────────────────────────────
run_test "POST /api/v1/generate - 物理力学题" "200" \
    -X POST "$BASE/api/v1/generate" \
    -H "Content-Type: application/json" \
    -d '{"text": "给我出 3 道物理力学题"}'

# ── 6. Chat 路由到 SEARCH ───────────────────────────────────────────
run_test "POST /api/v1/chat - SEARCH 路由" "200" \
    -X POST "$BASE/api/v1/chat" \
    -H "Content-Type: application/json" \
    -d '{"text": "帮我找一道关于抛物线焦点的题", "top_k": 3}'

# ── 7. Chat 路由到 GENERATE ─────────────────────────────────────────
run_test "POST /api/v1/chat - GENERATE 路由" "200" \
    -X POST "$BASE/api/v1/chat" \
    -H "Content-Type: application/json" \
    -d '{"text": "出 2 道高一数学选择题"}'

# ── 8. Chat CLARIFY（模糊输入 → 400）──────────────────────────────
run_test "POST /api/v1/chat - CLARIFY → 400" "400" \
    -X POST "$BASE/api/v1/chat" \
    -H "Content-Type: application/json" \
    -d '{"text": "随便来点"}'

# ── 9. 参数校验（top_k 超出范围 → 422）─────────────────────────────
run_test "POST /api/v1/search - 参数非法 top_k=999 → 422" "422" \
    -X POST "$BASE/api/v1/search" \
    -H "Content-Type: application/json" \
    -d '{"text": "随便", "top_k": 999}'

# ── 汇总 ─────────────────────────────────────────────────────────────
sep
echo -e "\n${BOLD}测试结果：${GREEN}$PASS 通过${RESET}  ${RED}$FAIL 失败${RESET}\n"
[ "$FAIL" -eq 0 ] && exit 0 || exit 1
