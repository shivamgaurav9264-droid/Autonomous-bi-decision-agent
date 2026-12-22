import streamlit as st
import plotly.express as px
from agents.sql_analyst import run_sql_analysis
from agents.rag_researcher import retrieve_context
from agents.decision_engine import generate_decision_brief

st.set_page_config(
    page_title="Autonomous Business Intelligence & Decision-Making Agent",
    layout="wide",
)

st.title("Autonomous Business Intelligence & Decision-Making Agent")
st.caption("Multi-Agent Text-to-SQL, Hybrid RAG & Verified Executive Decision Engine")

default_query = "Why did Q3 gross margins drop in the North region, and what actions should we take to recover margin?"
query = st.text_area("Enter Business Question or Decision Goal:", value=default_query, height=80)

if st.button("Run Autonomous Analysis", type="primary"):
    with st.spinner("1/3 Querying structured ERP database via Text-to-SQL..."):
        sql_out = run_sql_analysis(query)

    with st.spinner("2/3 Retrieving & reranking internal SOPs and logistics memos..."):
        rag_docs = retrieve_context(query)

    with st.spinner("3/3 Simulating interventions & verifying citations..."):
        report = generate_decision_brief(query, sql_out, rag_docs)

    # Top Verification Banner
    if report.get("verification_status") == "PASS":
        st.success("Verification Guardrail: PASSED (All figures grounded in SQL & policy citations)")
    else:
        st.warning("Verification Guardrail: REVIEW RECOMMENDED")

    # Executive Summary
    st.subheader("Executive Summary")
    st.write(report["executive_summary"])

    # Two-Column Layout: Data Table + Auto Chart
    col1, col2 = st.columns([1.1, 1])
    with col1:
        st.subheader("Structured SQL Evidence")
        st.code(sql_out["sql"], language="sql")
        st.dataframe(sql_out["dataframe"], use_container_width=True)

    with col2:
        st.subheader("Visual Metric Breakdown")
        df = sql_out["dataframe"]
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        cat_cols = df.select_dtypes(exclude="number").columns.tolist()
        if numeric_cols and cat_cols:
            fig = px.bar(df, x=cat_cols[0], y=numeric_cols[-1], color=cat_cols[1] if len(cat_cols) > 1 else None, barmode="group")
            st.plotly_chart(fig, use_container_width=True)

    # Root Causes & Recommended Interventions
    st.divider()
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Diagnosed Root Causes")
        for rc in report.get("root_causes", []):
            st.markdown(f"- **{rc['driver']}**: {rc['evidence']}")

    with c_right:
        st.subheader("Recommended Interventions (Human-in-the-Loop)")
        for idx, act in enumerate(report.get("recommended_actions", []), 1):
            with st.expander(f"Option {idx}: {act['action_title']} ({act['risk_level']} Risk)", expanded=True):
                st.write(f"**Estimated Impact:** {act['estimated_impact']}")
                st.write(f"**Policy Reference:** `{act['policy_reference']}`")
                st.checkbox(f"Approve Action #{idx} for execution", key=f"approve_{idx}")

    # Retrieved Citations
    with st.expander("Inspect Reranked Qdrant Documents"):
        for d in rag_docs:
            st.markdown(f"**{d['source']}** (Rerank Score: `{d['relevance_score']}`)")
            st.write(d["text"])