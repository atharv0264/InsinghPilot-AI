import os
import json

import pandas as pd
import streamlit as st

from dotenv import load_dotenv
from google import genai

from agent_engine import DataAnalystAgent
from agent_planner import AgentPlanner

from visualization import show_dynamic_visualization

from visualization import (show_key_insights)


# =========================================================
# 1. CONFIGURATION
# =========================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# You can change this in .env later if needed.
MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

if not GEMINI_API_KEY:
    st.error(
        "GEMINI_API_KEY was not found in your .env file."
    )
    st.stop()


client = genai.Client(
    api_key=GEMINI_API_KEY
)


# =========================================================
# 2. STREAMLIT CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="InsightPilot AI",
    page_icon="🤖",
    layout="wide"
)


# =========================================================
# 3. HEADER
# =========================================================

st.title("🤖 InsightPilot AI")

st.caption(
    "AI-powered Data Analyst • Gemini + Python + Pandas"
)


# =========================================================
# 4. SIDEBAR
# =========================================================

st.sidebar.title("📂 Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload your CSV",
    type=["csv"]
)


# =========================================================
# 5. WELCOME SCREEN
# =========================================================

if uploaded_file is None:

    st.info(
        "Upload a CSV file from the sidebar to start."
    )

    st.markdown(
        """
        ## What can InsightPilot do?

        Ask questions such as:

        ### 📊 Business Analysis

        - Which region has the highest revenue?
        - Which product performs best?
        - What is the average revenue?
        - Which category generates the most sales?

        ### 📈 Data Analysis

        - What are the top-performing regions?
        - What is the relationship between two columns?
        - Are there unusual values?

        ### 🔎 Data Quality

        - Are there missing values?
        - Which columns contain missing data?
        - Are there potential outliers?

        ### 🧠 AI Insights

        - What are the most important findings?
        - What should the business focus on?
        """
    )

    st.stop()


# =========================================================
# 6. LOAD CSV
# =========================================================

try:

    df = pd.read_csv(uploaded_file)

except Exception as e:

    st.error(
        f"Unable to read the CSV file: {e}"
    )

    st.stop()


# =========================================================
# 7. DETECT COLUMN TYPES
# =========================================================

numeric_columns = list(
    df.select_dtypes(
        include="number"
    ).columns
)


categorical_columns = list(
    df.select_dtypes(
        include=["object", "category"]
    ).columns
)


missing_values = int(
    df.isna().sum().sum()
)


# =========================================================
# 8. DATASET INFORMATION
# =========================================================

st.success(
    f"Dataset loaded: "
    f"{len(df):,} rows × {len(df.columns)} columns"
)


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Rows",
        f"{len(df):,}"
    )


with col2:

    st.metric(
        "Columns",
        len(df.columns)
    )


with col3:

    st.metric(
        "Numeric Columns",
        len(numeric_columns)
    )


with col4:

    st.metric(
        "Missing Values",
        f"{missing_values:,}"
    )

# ==================================================
# KEY DATASET INSIGHTS
# ==================================================

if df is not None and not df.empty:

    show_key_insights(df)


# =========================================================
# 9. DATA PREVIEW
# =========================================================

with st.expander(
    "👀 Preview Dataset"
):

    st.dataframe(
        df.head(20),
        use_container_width=True
    )


# =========================================================
# 10. GEMINI PLANNER
# =========================================================

def create_analysis_plan(question):

    prompt = f"""
You are the planning module of an AI Data Analyst.

The user wants to analyze a dataset.

Dataset columns:
{list(df.columns)}

Numeric columns:
{numeric_columns}

Categorical columns:
{categorical_columns}

User question:
{question}

Choose the best analysis type.

Return ONLY valid JSON.

Use exactly this structure:

{{
    "analysis_type": "summary | group_ranking | comparison | correlation | outlier | trend | general",
    "column": "numeric column or null",
    "group_by": "categorical column or null",
    "operation": "sum | mean | count | max | min | none",
    "reason": "short explanation"
}}

Example:

If the user asks:

Which region has the highest revenue?

and the dataset contains:

Revenue
Region

then return:

{{
    "analysis_type": "group_ranking",
    "column": "Revenue",
    "group_by": "Region",
    "operation": "sum",
    "reason": "Calculate total revenue for each region and rank the regions."
}}

Return JSON only.

Do not use markdown.
"""


    try:

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )


        text = response.text.strip()


        # Remove markdown fences if Gemini adds them.
        text = text.replace(
            "```json",
            ""
        )

        text = text.replace(
            "```",
            ""
        )

        text = text.strip()


        return json.loads(text)


    except Exception as e:

        st.error(
            f"AI planning failed: {e}"
        )

        return None


# =========================================================
# 11. PYTHON DATA ANALYSIS ENGINE
# =========================================================

def perform_analysis(plan):

    analysis_type = plan.get(
        "analysis_type",
        "general"
    )


    column = plan.get(
        "column"
    )


    group_by = plan.get(
        "group_by"
    )


    operation = plan.get(
        "operation",
        "none"
    )


    # =====================================================
    # GROUP RANKING
    # =====================================================

    if analysis_type == "group_ranking":

        if column not in df.columns:

            return {
                "error":
                f"Column '{column}' was not found."
            }


        if group_by not in df.columns:

            return {
                "error":
                f"Group column '{group_by}' was not found."
            }


        if operation == "sum":

            result = (
                df.groupby(group_by)[column]
                .sum()
                .sort_values(
                    ascending=False
                )
            )


        elif operation == "mean":

            result = (
                df.groupby(group_by)[column]
                .mean()
                .sort_values(
                    ascending=False
                )
            )


        elif operation == "count":

            result = (
                df.groupby(group_by)
                .size()
                .sort_values(
                    ascending=False
                )
            )


        elif operation == "max":

            result = (
                df.groupby(group_by)[column]
                .max()
                .sort_values(
                    ascending=False
                )
            )


        elif operation == "min":

            result = (
                df.groupby(group_by)[column]
                .min()
                .sort_values(
                    ascending=False
                )
            )


        else:

            result = (
                df.groupby(group_by)[column]
                .sum()
                .sort_values(
                    ascending=False
                )
            )


        ranking = []


        for category, value in result.items():

            ranking.append(
                {
                    "category": str(category),
                    "value": float(value)
                }
            )


        return {
            "analysis": "group_ranking",
            "column": column,
            "group_by": group_by,
            "operation": operation,
            "ranking": ranking
        }


    # =====================================================
    # COMPARISON
    # =====================================================

    if analysis_type == "comparison":

        if column not in numeric_columns:

            return {
                "error":
                f"'{column}' is not a numeric column."
            }


        return {

            "analysis": "comparison",

            "column": column,

            "count":
                int(
                    df[column].count()
                ),

            "sum":
                float(
                    df[column].sum()
                ),

            "mean":
                float(
                    df[column].mean()
                ),

            "minimum":
                float(
                    df[column].min()
                ),

            "maximum":
                float(
                    df[column].max()
                )
        }


    # =====================================================
    # CORRELATION
    # =====================================================

    if analysis_type == "correlation":

        if len(numeric_columns) < 2:

            return {
                "error":
                "At least two numeric columns are required."
            }


        correlation = (
            df[numeric_columns]
            .corr()
            .round(3)
        )


        return {

            "analysis": "correlation",

            "correlation":
                correlation.to_dict()
        }


    # =====================================================
    # OUTLIER DETECTION
    # =====================================================

    if analysis_type == "outlier":

        if column not in numeric_columns:

            return {
                "error":
                f"'{column}' is not a numeric column."
            }


        series = df[column].dropna()


        q1 = series.quantile(
            0.25
        )


        q3 = series.quantile(
            0.75
        )


        iqr = q3 - q1


        lower_bound = (
            q1 - 1.5 * iqr
        )


        upper_bound = (
            q3 + 1.5 * iqr
        )


        outliers = df[
            (df[column] < lower_bound)
            |
            (df[column] > upper_bound)
        ]


        return {

            "analysis": "outlier",

            "column": column,

            "q1": float(q1),

            "q3": float(q3),

            "lower_bound":
                float(lower_bound),

            "upper_bound":
                float(upper_bound),

            "outlier_count":
                int(len(outliers))
        }


    # =====================================================
    # TREND
    # =====================================================

    if analysis_type == "trend":

        if column not in numeric_columns:

            return {
                "error":
                f"'{column}' is not a numeric column."
            }


        return {

            "analysis": "trend",

            "column": column,

            "count":
                int(
                    df[column].count()
                ),

            "mean":
                float(
                    df[column].mean()
                ),

            "minimum":
                float(
                    df[column].min()
                ),

            "maximum":
                float(
                    df[column].max()
                )
        }


    # =====================================================
    # SUMMARY
    # =====================================================

    if analysis_type == "summary":

        summary = (
            df[numeric_columns]
            .describe()
            .round(2)
            .to_dict()
        )


        return {

            "analysis": "summary",

            "rows": len(df),

            "columns": len(
                df.columns
            ),

            "numeric_summary":
                summary
        }


    # =====================================================
    # GENERAL
    # =====================================================

    return {

        "analysis": "general",

        "rows": len(df),

        "columns":
            list(df.columns),

        "numeric_columns":
            numeric_columns,

        "categorical_columns":
            categorical_columns,

        "missing_values":
            missing_values
    }


# =========================================================
# 12. GEMINI INSIGHT GENERATOR
# =========================================================

def generate_insight(
    question,
    plan,
    results
):

    prompt = f"""
You are InsightPilot, a professional AI Data Analyst.

User question:

{question}

Analysis plan:

{json.dumps(
    plan,
    indent=2
)}

Calculated Python results:

{json.dumps(
    results,
    indent=2,
    default=str
)}

Write a concise professional analyst report.

IMPORTANT RULES:

1. Use ONLY the calculated results.
2. Never invent numbers.
3. Never change numbers.
4. Do not output JSON.
5. Do not repeat the analysis plan.
6. Do not describe your internal reasoning.
7. Explain the result clearly.
8. If there is insufficient evidence, say so.
9. Keep the language simple and professional.

Use EXACTLY these sections:

### 📊 Answer

Give the direct answer in 1–2 sentences.

### 🏆 Key Findings

Give 2–5 useful bullet points.

### 💡 Insight

Explain what the result means from a business/data perspective.

### 🚀 Recommendation

Give 1–3 practical recommendations.
"""


    try:

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )


        return response.text.strip()


    except Exception as e:

        return (
            "Unable to generate the final report: "
            f"{e}"
        )

    


# =========================================================
# 13. ASK INSIGHTPILOT
# =========================================================

st.divider()

st.header(
    "💬 Ask InsightPilot"
)


question = st.text_input(
    "Ask a question about your dataset",
    placeholder=
    "Example: Which region has the highest revenue?"
)


# ============================================================
# 14. ANALYZE
# ============================================================

if st.button(
    "🔎 Analyze",
    type="primary"
):

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

        st.stop()

    # ========================================================
    # STEP 1 — CREATE AGENT
    # ========================================================

    agent = DataAnalystAgent(df)

    planner = AgentPlanner(
        client=client
    )

    # ========================================================
    # STEP 2 — CREATE ANALYSIS PLAN
    # ========================================================

    with st.spinner(
        "🧠 Agent is understanding your question..."
    ):

        try:

            plan = planner.create_plan(
                question,
                df
            )

        except Exception as e:

            st.error(
                f"Agent planning failed: {e}"
            )

            st.stop()

    # ========================================================
    # STEP 3 — GET PLAN VALUES
    # ========================================================

    operation = plan.get(
        "operation"
    )

    group_column = plan.get(
        "group_column"
    )

    value_column = plan.get(
        "value_column"
    )

    # ========================================================
    # STEP 4 — EXECUTE ANALYSIS
    # ========================================================

    with st.spinner(
        "🔧 Agent is analyzing the dataset..."
    ):

        try:

            evidence = agent.execute(
                operation=operation,
                group_column=group_column,
                value_column=value_column
            )
            st.session_state["analysis_evidence"] = evidence

            

        except Exception as e:

            st.error(
                f"Data analysis failed: {e}"
            )

            st.stop()

if df is not None and not df.empty:

    show_dynamic_visualization(df)

        



        

    

    

    

            

    # ========================================================
    # STEP 5 — SHOW VERIFIED EVIDENCE
    # ========================================================

    # ========================================================
# EVIDENCE SECTION
# ========================================================

st.subheader("📊 Evidence")

if "evidence" in locals() and evidence is not None:

    if isinstance(evidence, pd.Series):
        st.dataframe(
            evidence.reset_index()
        )

    elif isinstance(evidence, pd.DataFrame):
        st.dataframe(evidence)

    else:
        st.write(evidence)

    # ========================================================
    # STEP 6 — GEMINI INTERPRETS THE EVIDENCE
    # ========================================================

    with st.spinner(
        "🤖 Gemini is generating business insights..."
    ):

        try:

            if isinstance(
                evidence,
                pd.Series
            ):

                evidence_text = (
                    evidence
                    .to_string()
                )

            else:

                evidence_text = str(
                    evidence
                )

            interpretation_prompt = f"""
You are InsightPilot AI, an AI Data Analyst.

The user asked:

{question}

The analysis agent created this plan:

{json.dumps(plan, indent=2)}

The Python/Pandas analysis produced this VERIFIED evidence:

{evidence_text}

IMPORTANT RULES:

1. Use only the verified evidence.
2. Do not invent numbers.
3. Do not change calculated values.
4. Clearly answer the user's question.
5. Give useful business insights.
6. Give practical recommendations.
7. Keep the response understandable for a business user.

Return the response using exactly these sections:

ANSWER
KEY FINDINGS
INSIGHT
RECOMMENDATION
"""

            response = client.models.generate_content(
                model="gemini-3.5-flash",
                contents=interpretation_prompt
            )

            final_answer = response.text

        except Exception as e:

            st.error(
                f"Gemini interpretation failed: {e}"
            )

            st.stop()

    # ========================================================
    # STEP 7 — FINAL REPORT
    # ========================================================

    st.divider()

    st.header(
        "📋 InsightPilot Report"
    )

    st.markdown(
        final_answer
    )

    # ========================================================
    # STEP 8 — AGENT STATUS
    # ========================================================

    st.divider()

    st.caption(
        "🤖 InsightPilot Agent → "
        "Question Understanding → "
        "Planning → "
        "Pandas Analysis → "
        "Evidence Verification → "
        "Gemini Interpretation"
    )


    # -----------------------------------------------------
    # TECHNICAL DETAILS
    # -----------------------------------------------------

    with st.expander(
        "🔧 Technical Details"
    ):

        st.markdown(
            "### Agent Plan"
        )


        st.json(
            plan
        )


        st.markdown(
            "### Python Evidence"
        )


        