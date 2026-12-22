import streamlit as st
import plotly.express as px
from config import DUCKDB_PATH, QDRANT_PATH, COLLECTION_NAME
from agents.sql_analyst import run_sql_analysis, get_dynamic_schema
from agents.rag_researcher import retrieve_context
from agents.decision_engine import generate_decision_brief
from agents.verifier import verify_decision_report
from tools.python_executor import compute_deterministic_metrics
from tools.data_ingestor import (
    ingest_tabular_file,
    ingest_policy_files,
    CUSTOM_DUCKDB_PATH,
    CUSTOM_QDRANT_PATH,
    CUSTOM_COLLECTION,
)

st.set_page_config(
    page_title="Autonomous Business Intelligence & Decision-Making Agent",
    layout="wide",
)

# --- Sidebar: Data Source & Custom Uploader ---
with st.sidebar:
    st.header("Data & Knowledge Sources")
    data_mode = st.radio(
        "Active Workspace:",
        ["Demo ERP Dataset", "Custom Uploaded Files"],
        index=0,
    )

    if data_mode == "Custom Uploaded Files":
        st.subheader("1. Structured Data (.csv / .xlsx)")
        table_file = st.file_uploader("Upload business metrics table", type=["csv", "xlsx", "xls"])
        if table_file is not None:
            meta = ingest_tabular_file(table_file)
            st.success(f"Loaded `{meta['table_name']}` ({meta['rows']} rows)")

        st.subheader("2. Policy & SOP Docs (.pdf / .txt / .md)")
        doc_files = st.file_uploader(
            "Upload SOPs, contracts, or memos",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        if doc_files and st.button("Index Policy Documents"):
            with st.spinner("Chunking & embedding into Qdrant..."):
                count = ingest_policy_files(doc_files)
            st.success(f"Indexed {count} policy chunks into Qdrant.")

active_db = CUSTOM_DUCKDB_PATH if data_mode == "Custom Uploaded Files" else DUCKDB_PATH
active_qdrant = CUSTOM_QDRANT_PATH if data_mode == "Custom Uploaded Files" else QDRANT_PATH
active_collection = CUSTOM_COLLECTION if data_mode == "Custom Uploaded Files" else COLLECTION_NAME

with st.sidebar.expander("Inspect Active SQL Schema"):
    try:
        st.code(get_dynamic_schema(active_db), language="text")
    except Exception:
        st.info("Upload a CSV or Excel file to inspect its schema.")

# --- Main Workspace ---
st.title("Autonomous Business Intelligence & Decision-Making Agent")
st.caption("Multi-Agent Text-to-SQL, Deterministic Python Sandbox, Hybrid RAG & Critic Guardrail")

default_query = (
    "Why did Q3 gross margins drop in the North region, and what actions should we take to recover margin?"
    if data_mode == "Demo ERP Dataset"
    else "Summarize key revenue or cost trends in the uploaded dataset and recommend actions based on our policy documents."
)
query = st.text_area("Enter Business Question or Decision Goal:", value=default_query, height=80)

if st.button("Run Autonomous Analysis", type="primary"):
    with st.spinner("1/4 Querying structured database via Dynamic Text-to-SQL..."):
        sql_out = run_sql_analysis(query, db_path=active_db)

    with st.spinner("2/4 Running deterministic Python KPI & scenario simulations..."):
        py_metrics = compute_deterministic_metrics(sql_out["dataframe"])

    with st.spinner("3/4 Retrieving & reranking policy documents from Qdrant..."):
        rag_docs = retrieve_context(
            query,
            qdrant_path=active_qdrant,
            collection_name=active_collection,
        )

    with st.spinner("4/4 Generating executive decision brief & running critic verification..."):
        report = generate_decision_brief(query, sql_out, py_metrics, rag_docs)
        audit = verify_decision_report(report, rag_docs, sql_out["records"])

    if audit["status"] == "PASS":
        st.success(f"Verification Guardrail: PASSED ({audit['verified_sources_count']} policy sources verified)")
    else:
        st.warning("Verification Guardrail: REVIEW RECOMMENDED — " + "; ".join(audit["issues"]))

    st.subheader("Executive Summary")
    st.write(report["executive_summary"])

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
            fig = px.bar(
                df,
                x=cat_cols[0],
                y=numeric_cols[-1],
                color=cat_cols[1] if len(cat_cols) > 1 else None,
                barmode="group",
            )
            st.plotly_chart(fig, use_container_width=True)

    if py_metrics.get("simulations"):
        st.subheader("Deterministic Python What-If Simulations")
        st.dataframe(py_metrics["simulations"], use_container_width=True)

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

    with st.expander("Inspect Reranked Qdrant Documents"):
        if not rag_docs:
            st.info("No policy documents indexed for this workspace yet.")
        for d in rag_docs:
            st.markdown(f"**{d['source']}** (Rerank Score: `{d['relevance_score']}`)")
            st.write(d["text"])
