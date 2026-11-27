import streamlit as st
import pandas as pd


def show_dynamic_visualization(df):

    st.subheader("📊 Visual Analysis")

    # --------------------------------------------------------
    # CHECK DATA
    # --------------------------------------------------------

    if df is None or df.empty:

        st.warning(
            "No data available for visualization."
        )

        return

    # --------------------------------------------------------
    # DETECT AVAILABLE COLUMNS
    # --------------------------------------------------------

    all_columns = df.columns.tolist()

    numeric_columns = (
        df.select_dtypes(
            include=["number"]
        ).columns.tolist()
    )

    if not numeric_columns:

        st.warning(
            "No numeric columns available for Y-axis."
        )

        return

    # --------------------------------------------------------
    # X-AXIS COLUMNS
    # --------------------------------------------------------

    # Allow:
    # - text/category columns
    # - date columns
    # - numeric columns
    #
    # This makes the visualization work with
    # different datasets.

    x_columns = []

    for column in all_columns:

        if (
            df[column].dtype == "object"
            or str(df[column].dtype) == "category"
            or "datetime" in str(df[column].dtype)
        ):

            x_columns.append(column)

    # If no categorical/date columns exist,
    # allow numeric columns as X-axis too.

    if not x_columns:

        x_columns = all_columns.copy()

    # --------------------------------------------------------
    # CONTROLS
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        x_column = st.selectbox(
            "X-axis",
            options=x_columns,
            key="visual_x_axis"
        )

    with col2:

        y_column = st.selectbox(
            "Y-axis",
            options=numeric_columns,
            key="visual_y_axis"
        )

    with col3:

        aggregation = st.selectbox(
            "Aggregation",
            options=[
                "Sum",
                "Average",
                "Minimum",
                "Maximum",
                "Count"
            ],
            key="visual_aggregation"
        )

    # --------------------------------------------------------
    # PREPARE DATA
    # --------------------------------------------------------

    chart_df = df.copy()

    # Convert date column when selected

    if (
        "datetime" in str(
            chart_df[x_column].dtype
        )
    ):

        chart_df[x_column] = pd.to_datetime(
            chart_df[x_column],
            errors="coerce"
        )

        chart_df = chart_df.dropna(
            subset=[x_column]
        )

    # --------------------------------------------------------
    # AGGREGATION
    # --------------------------------------------------------

    if aggregation == "Sum":

        result = (
            chart_df
            .groupby(x_column)[y_column]
            .sum()
            .reset_index()
        )

    elif aggregation == "Average":

        result = (
            chart_df
            .groupby(x_column)[y_column]
            .mean()
            .reset_index()
        )

    elif aggregation == "Minimum":

        result = (
            chart_df
            .groupby(x_column)[y_column]
            .min()
            .reset_index()
        )

    elif aggregation == "Maximum":

        result = (
            chart_df
            .groupby(x_column)[y_column]
            .max()
            .reset_index()
        )

    else:

        result = (
            chart_df
            .groupby(x_column)[y_column]
            .count()
            .reset_index()
        )

    # --------------------------------------------------------
    # SORT DATE / NUMERIC X-AXIS
    # --------------------------------------------------------

    if (
        pd.api.types.is_datetime64_any_dtype(
            result[x_column]
        )
    ):

        result = result.sort_values(
            x_column
        )

    # --------------------------------------------------------
    # DISPLAY CHART
    # --------------------------------------------------------

    st.bar_chart(
        result.set_index(x_column)[y_column]
    )

def show_key_insights(df):

    st.subheader("💡 Key Dataset Insights")

    if df is None or df.empty:
        st.warning("No dataset available.")
        return

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if not numeric_columns:
        st.info("No numeric columns available.")
        return

    # Select numeric column
    selected_column = st.selectbox(
        "Select a column for detailed insights",
        numeric_columns,
        key="insights_column"
    )

    # Calculate statistics
    series = df[selected_column].dropna()

    if series.empty:
        st.warning("No valid numeric values available.")
        return

    highest = series.max()
    lowest = series.min()
    average = series.mean()
    median = series.median()

    # Display metric cards
    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)

    col1.metric(
        "Highest Value",
        f"{highest:,.2f}"
    )

    col2.metric(
        "Lowest Value",
        f"{lowest:,.2f}"
    )

    col3.metric(
        "Average",
        f"{average:,.2f}"
    )

    col4.metric(
        "Median",
        f"{median:,.2f}"
    )

    # Complete statistical summary
    st.markdown("### 📊 Statistical Summary")

    summary = df[numeric_columns].describe().T

    summary["Median"] = df[numeric_columns].median()

    st.dataframe(
        summary,
        use_container_width=True
    )

    # Additional insights
    st.markdown("### 🔍 Automatic Findings")

    st.write(
        f"• The highest {selected_column} is **{highest:,.2f}**."
    )

    st.write(
        f"• The lowest {selected_column} is **{lowest:,.2f}**."
    )

    st.write(
        f"• The average {selected_column} is **{average:,.2f}**."
    )

    st.write(
        f"• The median {selected_column} is **{median:,.2f}**."
    )