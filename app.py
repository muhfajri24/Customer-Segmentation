from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
SEGMENTED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "customer_segments_labeled.csv"
PROFILE_PATH = PROJECT_ROOT / "reports" / "cluster_profile_summary.csv"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics_summary.csv"


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    segmented_df = pd.read_csv(SEGMENTED_DATA_PATH)
    profile_df = pd.read_csv(PROFILE_PATH)
    metrics_df = pd.read_csv(METRICS_PATH)
    return segmented_df, profile_df, metrics_df


st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

st.title("Customer Segmentation Dashboard")
st.caption("Portfolio dashboard for exploring customer segments, cluster profiles, and PCA visualization.")

segmented_df, profile_df, metrics_df = load_data()

segment_options = ["All"] + sorted(segmented_df["segment_name"].dropna().unique().tolist())
gender_options = ["All"] + sorted(segmented_df["gender"].dropna().unique().tolist())

selected_segment = st.sidebar.selectbox("Segment", segment_options)
selected_gender = st.sidebar.selectbox("Gender", gender_options)

filtered_df = segmented_df.copy()
if selected_segment != "All":
    filtered_df = filtered_df.loc[filtered_df["segment_name"] == selected_segment]
if selected_gender != "All":
    filtered_df = filtered_df.loc[filtered_df["gender"] == selected_gender]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Customers", f"{len(filtered_df):,}")
col2.metric("Avg Income (k$)", f"{filtered_df['annual_income_k'].mean():.1f}")
col3.metric("Avg Spending Score", f"{filtered_df['spending_score'].mean():.1f}")
col4.metric("Active Segments", f"{filtered_df['segment_name'].nunique()}")

st.subheader("Cluster Quality")
st.dataframe(metrics_df, use_container_width=True)

st.subheader("Segment Profiles")
st.dataframe(profile_df, use_container_width=True)

left, right = st.columns(2)

with left:
    scatter_income = px.scatter(
        filtered_df,
        x="annual_income_k",
        y="spending_score",
        color="segment_name",
        hover_data=["customer_id", "age", "gender"],
        title="Income vs Spending by Segment",
    )
    st.plotly_chart(scatter_income, use_container_width=True)

with right:
    scatter_pca = px.scatter(
        filtered_df,
        x="pca_1",
        y="pca_2",
        color="segment_name",
        hover_data=["customer_id", "age", "annual_income_k", "spending_score"],
        title="PCA Projection of Customer Clusters",
    )
    st.plotly_chart(scatter_pca, use_container_width=True)

bar_profile = px.bar(
    profile_df.sort_values("spending_score_mean", ascending=False),
    x="segment_name",
    y="customer_count",
    color="segment_name",
    title="Customer Count by Segment",
)
bar_profile.update_layout(showlegend=False)
st.plotly_chart(bar_profile, use_container_width=True)

st.subheader("Filtered Customer Table")
st.dataframe(
    filtered_df[
        [
            "customer_id",
            "gender",
            "age",
            "annual_income_k",
            "spending_score",
            "segment_name",
        ]
    ],
    use_container_width=True,
)
