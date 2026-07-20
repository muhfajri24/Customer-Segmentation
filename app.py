import json

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import ARTIFACT_PATHS, SCENARIOS
from src.config import PROJECT_ROOT as ROOT
from src.customer_matcher import match_customer
from src.customer_segmentation_pipeline import build_scenario_preview

PATHS = {
    "clean": ARTIFACT_PATHS["clean"], "segmented": ARTIFACT_PATHS["segmented"], "metrics": ARTIFACT_PATHS["comparison"], "stability": ARTIFACT_PATHS["stability"], "ranking": ARTIFACT_PATHS["ranking"], "gender": ARTIFACT_PATHS["gender"], "profiles": ARTIFACT_PATHS["profiles"], "playbook": ARTIFACT_PATHS["playbook"], "metadata": ARTIFACT_PATHS["metadata"],
}

def missing_artifacts(): return [str(p.relative_to(ROOT)) for p in PATHS.values() if not p.exists()]

@st.cache_data
def load_artifacts():
    if missing_artifacts(): raise FileNotFoundError("Artefak analisis belum lengkap. Jalankan: python run_pipeline.py")
    return {key: pd.read_csv(path) for key, path in PATHS.items() if key != "metadata"} | {"metadata": json.loads(PATHS["metadata"].read_text(encoding="utf-8"))}

def scenario_projection(df, scenario_id, k):
    return build_scenario_preview(df, scenario_id, int(k))

st.set_page_config(page_title="Customer Segment Design Lab", layout="wide")
st.title("Customer Segment Design Lab")
st.caption("Compare segment designs, explore evidence-based personas, and match customer profiles to the final design.")
try: data = load_artifacts()
except (FileNotFoundError, ValueError) as exc:
    st.error(str(exc)); st.code("python run_pipeline.py"); st.stop()

design, personas, matcher = st.tabs(["Segment Design Lab", "Persona Explorer", "Customer Matcher"])
with design:
    st.subheader("How do features and K change the usefulness of customer segments?")
    st.write("A higher mathematical score is evidence—not an automatic marketing decision. Compare separation, stability, balance, interpretability, and feature dominance together.")
    labels = {config["label"]: sid for sid, config in SCENARIOS.items()}; scenario_label = st.selectbox("Feature scenario", list(labels)); sid = labels[scenario_label]
    descriptions = {"classic_marketing_map": "Maps income against spending score for a compact, campaign-friendly view.", "lifecycle_persona": "Adds age to distinguish lifecycle-related customer profiles.", "gender_diagnostic": "Adds gender only to diagnose whether it dominates distance and cluster identity."}
    st.info(descriptions[sid])
    ks = sorted(data["metrics"].query("scenario_id == @sid").cluster_count.unique()); k = st.select_slider("Cluster count (K)", options=ks, value=int(data["metadata"]["selected_k"]))
    selected_metrics = data["metrics"].query("scenario_id == @sid and cluster_count == @k").iloc[0]; selected_stability = data["stability"].query("scenario_id == @sid and cluster_count == @k").iloc[0]; cols = st.columns(6)
    cols[0].metric("Silhouette ↑", f"{selected_metrics.silhouette_score:.3f}", help="Higher means customers are more separated from neighboring clusters."); cols[1].metric("Calinski–Harabasz ↑", f"{selected_metrics.calinski_harabasz_score:.1f}", help="Higher indicates compact clusters with stronger between-cluster separation."); cols[2].metric("Davies–Bouldin ↓", f"{selected_metrics.davies_bouldin_score:.3f}", help="Lower means clusters are more distinct relative to their spread."); cols[3].metric("Mean stability ↑", f"{selected_stability.mean_stability_ari:.3f}", help="Mean Adjusted Rand Index across random seeds; higher means assignments repeat reliably."); cols[4].metric("Minimum share ↑", f"{selected_metrics.smallest_cluster_share:.1%}", help="Share of customers in the smallest cluster."); cols[5].metric("Size CV ↓", f"{selected_metrics.cluster_size_coefficient_of_variation:.2f}", help="Lower means cluster sizes are more balanced.")
    projected = scenario_projection(data["clean"], sid, int(k)); left, right = st.columns(2)
    left.plotly_chart(px.scatter(projected, x="annual_income_k", y="spending_score", color="cluster", title="Income–spending map", hover_data=["age", "gender"]), use_container_width=True)
    right.plotly_chart(px.scatter(projected, x="pca_1", y="pca_2", color="cluster", title="PCA projection"), use_container_width=True)
    st.plotly_chart(px.bar(projected.groupby("cluster", as_index=False).size(), x="cluster", y="size", title="Cluster sizes"), use_container_width=True)
    final = data["metadata"]["selected_scenario"]; strongest = data["metrics"].sort_values("silhouette_score", ascending=False).iloc[0]
    a, b = st.columns(2); a.success(f"Recommended marketing design: {final['label']}, K={data['metadata']['selected_k']}"); b.warning(f"Highest silhouette candidate: {strongest.scenario_label}, K={int(strongest.cluster_count)} ({strongest.silhouette_score:.3f})")
    st.caption("The recommendation uses a documented multi-criteria ranking and is not described as objectively optimal.")
    gender_view = data["gender"].groupby("scenario_label", as_index=False).agg(gender_pure_clusters=("is_gender_pure", "sum"), clusters=("cluster", "count"), mean_gender_entropy=("gender_entropy_bits", "mean"))
    st.plotly_chart(px.bar(gender_view, x="scenario_label", y="gender_pure_clusters", color="scenario_label", text="gender_pure_clusters", title="Gender Diagnostic: Pure Clusters Concentrate in the Gender-Inclusive Design", labels={"gender_pure_clusters": "Gender-pure clusters"}), width="stretch")
with personas:
    choices = st.multiselect("Compare personas", data["profiles"].persona_name.tolist(), default=data["profiles"].persona_name.tolist())
    selected_profiles = data["profiles"].query("persona_name in @choices")
    st.plotly_chart(px.bar(selected_profiles, x="persona_name", y="customer_count", color="persona_name", title="Final Persona Sizes Reflect Meaningfully Different Customer Bases"), width="stretch")
    heat = data["profiles"].set_index("persona_name")[["age_mean", "annual_income_k_mean", "spending_score_mean"]]; heat = (heat - heat.mean()) / heat.std(ddof=0)
    st.plotly_chart(px.imshow(heat.loc[choices] if choices else heat.iloc[0:0], text_auto=".1f", color_continuous_scale="RdBu_r", zmin=-2, zmax=2, title="Normalized Profiles Reveal What Differentiates Each Persona"), width="stretch")
    st.plotly_chart(px.scatter(data["segmented"], x="annual_income_k", y="spending_score", color="persona_name", title="Final Personas Occupy Distinct Income–Spending Regions", hover_data=["age"]), width="stretch")
    for _, row in data["profiles"].iterrows():
        with st.expander(f"{row.persona_name} — {row.customer_count} customers ({row.customer_share:.1%})"):
            st.write(row.description); st.write(f"**Age / income / spending profile:** {row.defining_characteristics}"); st.write(f"**Opportunity:** {row.marketing_opportunity}"); st.write(f"**Campaign hypothesis:** {row.recommended_campaign}"); st.write(f"**Channel:** {row.recommended_channel}"); st.write(f"**KPI:** {row.suggested_kpi}"); st.warning(row.caution_or_limitation)
with matcher:
    with st.form("matcher"):
        age = st.number_input("Age", 18, 100, 35); income = st.number_input("Annual income (k$)", 0, 1000, 60); spend = st.slider("Spending score", 1, 100, 50); submitted = st.form_submit_button("Match customer")
    if submitted:
        try: result = match_customer(age, income, spend)
        except (ValueError, FileNotFoundError) as exc: st.error(str(exc)); result = None
        if result:
            st.success(result["persona_name"]); st.caption(f"Technical cluster reference: {result['cluster']}"); st.metric("Distance to center", f"{result['distance_to_cluster_center']:.2f}"); st.write(result["similarity_interpretation"]); st.write(result["persona_description"]); st.write(f"**Opportunity:** {result['marketing_opportunity']}"); st.write(f"**Campaign hypothesis:** {result['suggested_campaign']}"); st.write(f"**Channel:** {result['suggested_channel']}"); st.write(f"**KPI:** {result['suggested_kpi']}")
            st.info("The matcher assigns this profile to the nearest existing K-Means center. It does not predict future purchase behavior.")
            chart = px.scatter(data["segmented"], x="annual_income_k", y="spending_score", color="persona_name", title="Submitted Profile within the Final Persona Map"); chart.add_scatter(x=[income], y=[spend], mode="markers", marker={"size": 18, "symbol": "star", "color": "black"}, name="Input profile"); st.plotly_chart(chart, width="stretch")
