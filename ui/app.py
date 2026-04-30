"""Streamlit UI for EduRAG.

Run:
    streamlit run ui/app.py
    # or with docker-compose: http://localhost:8501
"""

import streamlit as st
import requests

API_BASE = "http://localhost:8000/api/v1"


def call_search(query: str) -> dict:
    resp = requests.post(f"{API_BASE}/search", json={"query": query}, timeout=60)
    resp.raise_for_status()
    return resp.json()


def call_generate(query: str) -> dict:
    resp = requests.post(f"{API_BASE}/generate", json={"query": query}, timeout=60)
    resp.raise_for_status()
    return resp.json()


st.set_page_config(page_title="EduRAG", page_icon="📚", layout="wide")
st.title("📚 EduRAG — 智能题库问答")


with st.sidebar:
    st.header("设置")
    intent = st.radio("交互意图", ["SEARCH — 搜相似题", "GENERATE — 智能出题"])
    intent_code = "SEARCH" if intent.startswith("SEARCH") else "GENERATE"
    st.divider()
    st.caption("API 地址可在 `config.yaml` 中修改")

    if intent_code == "GENERATE":
        st.info(
            "GENERATE 路径支持自然语言约束，\n"
            "例如：「出5道高二数学导数选择题，难度中等」"
        )
    else:
        st.info(
            "SEARCH 路径根据语义相似度召回，\n"
            "例如：「二次函数顶点坐标的题」"
        )


query = st.text_input(
    "输入查询",
    placeholder="例如：帮我找一道二次函数顶点坐标的题" if intent_code == "SEARCH" else "例如：出5道高二数学导数选择题，难度中等",
    label_visibility="collapsed",
)

run = st.button("🔍 执行", type="primary", disabled=not query)

if run and query:
    with st.spinner("正在检索..."):
        try:
            if intent_code == "SEARCH":
                result = call_search(query)
                st.success(f"检索到 {len(result.get('questions', []))} 道相似题")

                questions = result.get("questions", [])
                if questions:
                    for i, q in enumerate(questions, 1):
                        with st.container():
                            col1, col2 = st.columns([1, 4])
                            with col1:
                                st.metric("排名", f"#{i}")
                            with col2:
                                st.markdown(f"**{q.get('stem', '')}**")
                                meta = q.get("metadata", {})
                                cols = st.columns(4)
                                with cols[0]:
                                    st.caption(f"📖 {meta.get('subject', 'N/A')}")
                                with cols[1]:
                                    st.caption(f"🏫 {meta.get('grade', 'N/A')}")
                                with cols[2]:
                                    st.caption(f"📝 {meta.get('question_type', 'N/A')}")
                                with cols[3]:
                                    st.caption(f"⭐ 难度 {meta.get('difficulty', 'N/A')}")
                                kps = meta.get("knowledge_points", [])
                                if kps:
                                    st.caption(f"🏷️ {' / '.join(kps)}")
                                st.divider()

            else:  # GENERATE
                result = call_generate(query)
                st.success(
                    f"出题完成：约束满足率 {result.get('constraint_satisfaction_rate', 0):.1%}，"
                    f"知识点覆盖 {result.get('knowledge_point_coverage', 0)} 个"
                )

                questions = result.get("questions", [])
                if questions:
                    for i, q in enumerate(questions, 1):
                        with st.container():
                            col1, col2 = st.columns([1, 4])
                            with col1:
                                st.metric("题号", f"#{i}")
                            with col2:
                                st.markdown(f"**{q.get('stem', '')}**")
                                meta = q.get("metadata", {})
                                cols = st.columns(4)
                                with cols[0]:
                                    st.caption(f"📖 {meta.get('subject', 'N/A')}")
                                with cols[1]:
                                    st.caption(f"🏫 {meta.get('grade', 'N/A')}")
                                with cols[2]:
                                    st.caption(f"📝 {meta.get('question_type', 'N/A')}")
                                with cols[3]:
                                    st.caption(f"⭐ 难度 {meta.get('difficulty', 'N/A')}")
                                kps = meta.get("knowledge_points", [])
                                if kps:
                                    st.caption(f"🏷️ {' / '.join(kps)}")
                                st.divider()

                # Show constraint analysis
                analysis = result.get("constraint_analysis", {})
                if analysis:
                    with st.expander("📊 约束满足详情"):
                        for k, v in analysis.items():
                            st.write(f"- **{k}**: {v}")

        except requests.exceptions.ConnectionError:
            st.error("无法连接到 EduRAG API，请确认服务已启动（`uvicorn edurag.api.main:app`）")
        except Exception as e:
            st.error(f"请求失败：{e}")
