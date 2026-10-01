import os
import streamlit as st
import pandas as pd

@st.fragment
def render(db):
    st.header("Metrics")
    # Load CSV
    df = pd.read_csv(f"{os.getenv('STATS_EXPORT_PATH')}/experiments.csv")

    # Display interactive table
    st.subheader("Experiment Logs")
    st.dataframe(df, use_container_width=True, hide_index=True)