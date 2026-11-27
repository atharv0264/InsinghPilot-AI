import streamlit as st

from visualization import show_test_chart


st.title("📊 InsightPilot Visualization Test")

st.write(
    "If you can see a chart below, "
    "the visualization module is working."
)

show_test_chart()