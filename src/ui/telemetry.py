import json
import streamlit as st
import pandas as pd
from src.common.config import settings


def load_runs_data() -> pd.DataFrame:
    """Loads run history logs from runs.jsonl file."""
    records = []
    log_path = settings.RUNS_LOG_PATH
    if not log_path.exists():
        return pd.DataFrame()
    
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        records.append(json.loads(line.strip()))
                    except Exception:
                        pass
    except Exception:
        pass
    
    return pd.DataFrame(records)


def render_telemetry():
    st.markdown("## 📊 Experiment Telemetry Dashboard")
    st.markdown(
        "Monitor historical queries, run latencies, groundedness evaluation metrics, "
        "and generator performance statistics."
    )

    df_runs = load_runs_data()

    if df_runs.empty:
        st.info("No experiment logs found yet. Run a query in the workspace to start tracking metrics.")
        return

    # Sort by timestamp descending
    if "timestamp" in df_runs.columns:
        df_runs["timestamp"] = pd.to_datetime(df_runs["timestamp"])
        df_runs = df_runs.sort_values(by="timestamp", ascending=False)

    # 1. Performance KPI Metric Row
    st.markdown("### 📈 Performance Indicators")
    total_runs = len(df_runs)
    avg_latency = df_runs["latency_ms"].mean() if "latency_ms" in df_runs.columns else 0.0
    avg_groundedness = df_runs["groundedness_score"].mean() * 100.0 if "groundedness_score" in df_runs.columns else 0.0
    
    # Calculate audit pass rate
    pass_rate = 0.0
    if "audit_status" in df_runs.columns:
        passes = len(df_runs[df_runs["audit_status"] == "PASS"])
        pass_rate = (passes / total_runs) * 100.0

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(label="Total Runs Logged", value=total_runs)
    with col2:
        st.metric(label="Average Latency", value=f"{avg_latency:.0f} ms")
    with col3:
        st.metric(label="Avg Groundedness", value=f"{avg_groundedness:.1f}%")
    with col4:
        st.metric(label="Audit Pass Rate", value=f"{pass_rate:.1f}%")

    st.markdown("---")

    # 2. Charts Section
    st.markdown("### 📊 Metrics Trend Visualizations")
    chart_df = df_runs.copy()
    if "timestamp" in chart_df.columns:
        chart_df = chart_df.sort_values("timestamp") # plot in chronological order
    
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Latency Trend (ms)**")
        if "latency_ms" in chart_df.columns:
            st.line_chart(chart_df["latency_ms"])
        else:
            st.info("Latency data not available.")

    with c2:
        st.markdown("**Groundedness Evaluation Trend**")
        if "groundedness_score" in chart_df.columns:
            st.area_chart(chart_df["groundedness_score"])
        else:
            st.info("Groundedness score data not available.")

    st.markdown("---")

    # 3. Raw Logs Explorer Table
    st.markdown("### 📜 Experiment Runs Log Explorer")
    display_df = df_runs.copy()
    
    # Select subset of columns to keep the UI clean
    cols_to_show = ["timestamp", "query", "latency_ms", "groundedness_score", "audit_status", "generator"]
    existing_cols = [c for c in cols_to_show if c in display_df.columns]
    
    st.dataframe(
        display_df[existing_cols].rename(columns={
            "timestamp": "Timestamp",
            "query": "User Query",
            "latency_ms": "Latency (ms)",
            "groundedness_score": "Groundedness Score",
            "audit_status": "Audit Status",
            "generator": "LLM Engine"
        }),
        use_container_width=True,
        hide_index=True
    )
