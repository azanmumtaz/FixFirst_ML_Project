import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.predict import load, predict_text
from src.analytics import build_review_level_summary

st.set_page_config(
    page_title="FixFirst - Restaurant Feedback Analysis",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for polished dashboard look
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 15px;
        border-left: 5px solid #1E88E5;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .badge-positive {
        background-color: #d4edda;
        color: #155724;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85em;
    }
    .badge-negative {
        background-color: #f8d7da;
        color: #721c24;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85em;
    }
    .badge-neutral {
        background-color: #fff3cd;
        color: #856404;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85em;
    }
    .badge-conflict {
        background-color: #e2e3e5;
        color: #383d41;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85em;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return load()


model_bundle = get_model()

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/restaurant.png", width=64)
    st.title("FixFirst ABSA")
    st.markdown("**Customer Feedback Analysis for Restaurant Improvement**")
    st.markdown("---")
    st.markdown("""
    **Core Capabilities:**
    - **Stage 1:** Multi-label Aspect Detection (`food`, `service`, `price`, `ambience`, `anecdotes/miscellaneous`).
    - **Stage 2:** Category-specific Sentiment Classification (`positive`, `negative`, `neutral`, `conflict`).
    - **Clause Isolation:** Separates mixed opinions across contrast words (`but`, `however`).
    """)
    st.markdown("---")
    
    sample_csv_path = "data/sample_reviews.csv"
    if os.path.exists(sample_csv_path):
        with open(sample_csv_path, "rb") as f:
            st.download_button(
                label="📥 Download Sample Reviews CSV",
                data=f.read(),
                file_name="sample_reviews.csv",
                mime="text/csv",
                help="Use this sample file to test the batch upload tab."
            )
    st.caption("Sukkur IBA University | ML Theory Fall 2026")

# Header
st.title("🍽️ FixFirst: Aspect-Based Feedback Intelligence")
st.markdown(
    "Identify specific restaurant aspects discussed in customer reviews and quantify actionable complaint areas "
    "to help owners decide which operational issues to **fix first**."
)

tab1, tab2 = st.tabs(["🔍 Live Single Review", "📊 Batch CSV Analytics"])

# -------------------------------------------------------------
# TAB 1: SINGLE REVIEW ANALYSIS
# -------------------------------------------------------------
with tab1:
    st.subheader("Analyze an Individual Review")
    
    col_input, col_action = st.columns([4, 1])
    with col_input:
        default_example = "The food was excellent, but the service was painfully slow."
        review_input = st.text_area(
            "Enter customer review text:",
            value=default_example,
            height=100,
            placeholder="Type or paste a customer review here..."
        )
    with col_action:
        st.write("")
        st.write("")
        analyze_btn = st.button("🚀 Analyze Review", use_container_width=True, type="primary")

    if analyze_btn:
        if not review_input.strip():
            st.warning("Please enter a customer review first.")
        else:
            results = predict_text(review_input.strip(), model_bundle)
            if not results:
                st.info("No specific restaurant aspects were detected in this review.")
            else:
                df_res = pd.DataFrame(results)
                st.markdown("### 📋 Detected Aspects & Polarities")

                result_cols = st.columns(min(len(results), 3))
                for i, result in enumerate(results):
                    with result_cols[i % len(result_cols)]:
                        with st.container(border=True):
                            st.markdown(f"**{result['category'].title()}**")
                            st.caption(result['sentiment'].upper())
                            st.write(result['clause'])

                with st.expander("View Raw Output Table"):
                    st.dataframe(df_res, use_container_width=True)

# -------------------------------------------------------------
# TAB 2: BATCH CSV ANALYTICS
# -------------------------------------------------------------
with tab2:
    st.subheader("Batch Review Intelligence (Restaurant Owner Dashboard)")
    st.markdown("Upload a CSV file containing customer feedback. The file must contain a `review_text` column.")
    
    col_upload, col_sample = st.columns([3, 1])
    with col_upload:
        uploaded_file = st.file_uploader("Upload Reviews CSV", type=["csv"])
    with col_sample:
        st.write("")
        st.write("")
        load_sample_btn = st.button("📂 Load Built-in Sample CSV", use_container_width=True)

    df_to_analyze = None
    if uploaded_file is not None:
        try:
            df_to_analyze = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Error reading uploaded CSV: {e}")
    elif load_sample_btn and os.path.exists(sample_csv_path):
        df_to_analyze = pd.read_csv(sample_csv_path)
        st.success("Loaded `data/sample_reviews.csv` successfully!")

    if df_to_analyze is not None:
        if "review_text" not in df_to_analyze.columns:
            st.error("The CSV file must contain a column named `review_text`.")
        else:
            rows = []
            valid_review_count = 0

            with st.spinner("Analyzing customer reviews sentence by sentence..."):
                # enumerate() gives each physical CSV row a unique internal key,
                # even when the uploaded file contains duplicate review_id values.
                for row_number, (_, row) in enumerate(df_to_analyze.iterrows(), start=1):
                    raw_text = row["review_text"]
                    if pd.isna(raw_text):
                        continue
                    review_text = str(raw_text).strip()
                    if not review_text:
                        continue

                    valid_review_count += 1
                    if "review_id" in df_to_analyze.columns and pd.notna(row.get("review_id")):
                        review_id = row["review_id"]
                    else:
                        review_id = row_number

                    for pred in predict_text(review_text, model_bundle):
                        pred["review_id"] = review_id
                        pred["_review_row"] = row_number
                        rows.append(pred)

            out_df = pd.DataFrame(rows)

            if valid_review_count == 0:
                st.warning("The uploaded CSV contains no non-empty review texts.")
            elif out_df.empty:
                st.warning("No aspects or sentiments could be identified from the uploaded reviews.")
            else:
                summary = build_review_level_summary(out_df)
                summary["negative_rate_pct"] = (
                    summary["negative_rate"] * 100
                ).round(1).astype(str) + "%"

                total_reviews = valid_review_count
                total_aspect_mentions = int(summary["total_mentions"].sum())
                total_complaints = int(summary["negative_mentions"].sum())
                top_complaint = (
                    summary.iloc[0]["category"].title()
                    if (
                        not summary.empty
                        and int(summary.iloc[0]["negative_mentions"]) > 0
                    )
                    else "None"
                )

                # High-level KPI cards
                st.markdown("### 📌 Executive Summary")
                kpi1, kpi2, kpi3, kpi4 = st.columns(4)
                kpi1.metric("Total Reviews Analyzed", total_reviews)
                kpi2.metric("Aspect Mentions", total_aspect_mentions)
                kpi3.metric("Total Complaints / Conflicts", total_complaints)
                kpi4.metric(
                    "🚨 Top Priority to Fix",
                    top_complaint,
                    help="Aspect with highest complaint volume",
                )

                st.markdown("---")

                # Charts
                col_chart1, col_chart2 = st.columns([3, 2])
                with col_chart1:
                    st.markdown("#### 🚨 Action Priority Ranking: Mentions vs. Complaints")
                    fig_bar = go.Figure()
                    fig_bar.add_trace(go.Bar(
                        x=summary["category"],
                        y=summary["total_mentions"],
                        name="Total Mentions",
                        marker_color="#1E88E5",
                    ))
                    fig_bar.add_trace(go.Bar(
                        x=summary["category"],
                        y=summary["negative_mentions"],
                        name="Negative/Conflict Mentions",
                        marker_color="#E53935",
                    ))
                    fig_bar.update_layout(
                        barmode="group",
                        xaxis_title="Aspect Category",
                        yaxis_title="Review Count",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)

                with col_chart2:
                    st.markdown("#### 📊 Clause-Level Sentiment Breakdown")
                    sent_counts = out_df["sentiment"].value_counts().reset_index()
                    sent_counts.columns = ["sentiment", "count"]
                    color_map = {
                        "positive": "#4CAF50",
                        "negative": "#F44336",
                        "neutral": "#FFC107",
                        "conflict": "#9C27B0",
                    }
                    fig_pie = px.pie(
                        sent_counts,
                        names="sentiment",
                        values="count",
                        color="sentiment",
                        color_discrete_map=color_map,
                        hole=0.45,
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)

                # Aspect summary table
                st.markdown("### 📋 Aspect Summary Table")
                st.dataframe(
                    summary.rename(columns={
                        "category": "Aspect Category",
                        "total_mentions": "Total Reviews Mentioned",
                        "negative_mentions": "Negative / Complaint Reviews",
                        "negative_rate_pct": "Complaint Rate (%)",
                    })[[
                        "Aspect Category",
                        "Total Reviews Mentioned",
                        "Negative / Complaint Reviews",
                        "Complaint Rate (%)",
                    ]],
                    use_container_width=True,
                    hide_index=True,
                )

                # Supporting clauses are retained individually for traceability.
                st.markdown("### 🔎 Supporting Complaint Excerpts")
                selected_cat = st.selectbox(
                    "Filter excerpts by Aspect Category:",
                    ["All"] + list(summary["category"].unique()),
                )
                filtered_complaints = out_df[
                    out_df["sentiment"].isin(["negative", "conflict"])
                ].copy()
                if selected_cat != "All":
                    filtered_complaints = filtered_complaints[
                        filtered_complaints["category"] == selected_cat
                    ]

                excerpt_columns = [
                    "_review_row", "review_id", "category", "sentiment", "clause"
                ]
                st.dataframe(
                    filtered_complaints[excerpt_columns].rename(columns={
                        "_review_row": "Input Row",
                        "review_id": "Review ID",
                        "category": "Aspect",
                        "sentiment": "Polarity",
                        "clause": "Supporting Clause",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )

                export_df = out_df.rename(columns={"_review_row": "input_row"})
                st.download_button(
                    label="📥 Export Full Analysis to CSV",
                    data=export_df.to_csv(index=False),
                    file_name="fixfirst_predictions.csv",
                    mime="text/csv",
                )
