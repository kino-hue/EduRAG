"""EduRAG API 冒烟测试脚本。

用法：
    python scripts/test_api.py [BASE_URL]
默认 BASE_URL=http://localhost:8000
"""

import json
import sys
import time
import urllib.error
import urllib.request

# Windows GBK 终端强制 UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
PASS = 0
FAIL = 0
SEP = "─" * 62


def call(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    url = BASE + path
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def run_test(name: str, expected: int, method: str, path: str, body=None):
    global PASS, FAIL
    print(f"\n▶ {name}")
    print(SEP)
    t0 = time.time()
    code, resp = call(method, path, body)
    elapsed = time.time() - t0

    status_mark = "✓ PASS" if code == expected else f"✗ FAIL (got {code})"
    print(f"  HTTP {code}  ({elapsed:.1f}s)  {status_mark}")

    # 精简打印关键字段
    if isinstance(resp, dict):
        if "intent" in resp:
            print(f"  intent: {resp['intent']}")
            print(f"  query:  {resp.get('query','')}")
        if "results" in resp:
            results = resp["results"]
            print(f"  results: {len(results)} 条")
            for r in results[:3]:
                q = r["question"]
                stem = q["stem"][:55].replace("\n", " ")
                print(f"    #{r['rank']} [{q['id']}] {q['subject']} {q['grade']} "
                      f"{q['question_type']} 难度{q['difficulty']} "
                      f"score={r['score']:.4f}")
                print(f"       {stem}…")
        if "questions" in resp:
            qs = resp["questions"]
            c = resp.get("constraint", {})
            print(f"  constraint: subject={c.get('subject')} grade={c.get('grade')} "
                  f"count={c.get('count')} kp={c.get('knowledge_points')}")
            print(f"  questions: {len(qs)} 道")
            cr = resp.get("coverage_report", {})
            print(f"  coverage: total={cr.get('total')} target={cr.get('target')} "
                  f"rate={cr.get('completion_rate')}")
            for r in qs[:3]:
                q = r["question"]
                stem = q["stem"][:55].replace("\n", " ")
                print(f"    #{r['rank']} [{q['id']}] {q['subject']} {q['grade']} "
                      f"{q['question_type']} 难度{q['difficulty']}")
                print(f"       {stem}…")
        if "explanation" in resp:
            print(f"  explanation: {resp['explanation'][:80]}")
        if "total_questions" in resp:
            print(f"  total_questions: {resp['total_questions']}")
            print(f"  by_subject: {json.dumps(resp.get('by_subject',{}), ensure_ascii=False)}")
            print(f"  by_grade:   {json.dumps(resp.get('by_grade',{}), ensure_ascii=False)}")
        if "status" in resp:
            print(f"  status: {resp['status']}")
        if "detail" in resp:
            detail = resp["detail"]
            if isinstance(detail, dict):
                print(f"  intent: {detail.get('intent')}")
                print(f"  message: {detail.get('message','')[:120]}")
            else:
                print(f"  detail: {str(detail)[:120]}")

    if code == expected:
        PASS += 1
    else:
        FAIL += 1
    print(f"  {'✓ PASS' if code == expected else '✗ FAIL (expected ' + str(expected) + ')'}")


# ─────────────────────────────────────────────────────────────────────────────
print(f"EduRAG API 冒烟测试  →  {BASE}\n" + "═" * 62)

# 1. 健康检查
run_test("GET /health", 200, "GET", "/health")

# 2. 题库统计
run_test("GET /api/v1/stats", 200, "GET", "/api/v1/stats")

# 3. 搜题 top_k=3
run_test(
    "POST /api/v1/search — 二次函数顶点", 200,
    "POST", "/api/v1/search",
    {"text": "帮我找一道二次函数顶点坐标的题", "top_k": 3},
)

# 4. 搜题 top_k=1
run_test(
    "POST /api/v1/search — top_k=1", 200,
    "POST", "/api/v1/search",
    {"text": "导数的几何意义", "top_k": 1},
)

# 5. 出题
run_test(
    "POST /api/v1/generate — 物理力学题", 200,
    "POST", "/api/v1/generate",
    {"text": "给我出 3 道物理力学题"},
)

# 6. Chat → SEARCH
run_test(
    "POST /api/v1/chat — SEARCH 路由", 200,
    "POST", "/api/v1/chat",
    {"text": "帮我找一道关于抛物线焦点的题", "top_k": 3},
)

# 7. Chat → GENERATE
run_test(
    "POST /api/v1/chat — GENERATE 路由", 200,
    "POST", "/api/v1/chat",
    {"text": "出 2 道高一数学选择题"},
)

# 8. Chat → CLARIFY → 400
run_test(
    "POST /api/v1/chat — CLARIFY → 400", 400,
    "POST", "/api/v1/chat",
    {"text": "随便来点"},
)

# 9. 参数非法 top_k=999 → 422
run_test(
    "POST /api/v1/search — top_k=999 → 422", 422,
    "POST", "/api/v1/search",
    {"text": "随便", "top_k": 999},
)

# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'═' * 62}")
print(f"结果：✓ {PASS} 通过  ✗ {FAIL} 失败")
sys.exit(0 if FAIL == 0 else 1)
