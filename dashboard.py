import streamlit as st
import pandas as pd
from pathlib import Path


def show_dashboard():

    st.subheader("RAG Performance Benchmark")

    path = Path(__file__).parent / "benchmark_results.csv"

    if not path.exists():
        st.warning("Run benchmark.py first.")
        return

    df = pd.read_csv(path)

    metrics = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall"
    ]

    summary = df.groupby("pipeline")[metrics].mean().T

    st.caption(f"Evaluated questions: {df['question'].nunique()}")

    st.bar_chart(summary)

    st.subheader("Average Evaluation Scores")
    st.dataframe(summary.round(4))

    st.subheader("Response Latency (seconds)")

    latency = df.groupby("pipeline")["latency"].mean()

    st.bar_chart(latency)

    with st.expander("Detailed benchmark results"):
        st.dataframe(df)