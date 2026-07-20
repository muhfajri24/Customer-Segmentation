from __future__ import annotations

import io
import json
import math
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import DIAGNOSTICS_DIR as DIAGNOSTICS
from src.config import EXPECTED_COLUMNS, K_MAX, K_MIN, RANDOM_STATE, SCENARIOS
from src.config import FIGURES_DIR as FIGURES
from src.config import METRICS_DIR as METRICS
from src.config import MODELS_DIR as MODELS
from src.config import PERSONAS_DIR as PERSONAS
from src.config import PROCESSED_DIR as PROCESSED
from src.config import PROJECT_ROOT as ROOT
from src.config import RAW_DATA_PATH as RAW
from src.config import REPORTS_DIR as REPORTS
from src.config import STABILITY_SEEDS as SEEDS
from src.exceptions import DatasetNotFoundError, DatasetSchemaError, InvalidClusterCountError, ScenarioConfigurationError


def ensure_directories() -> None:
    for path in (PROCESSED, MODELS, METRICS, DIAGNOSTICS, PERSONAS, FIGURES): path.mkdir(parents=True, exist_ok=True)


def write_csv_if_changed(df: pd.DataFrame, path: Path) -> None:
    """Avoid needless rewrites, which also makes reruns safer on Windows."""
    path = Path(path)
    content = df.to_csv(index=False, lineterminator="\n")
    if path.exists():
        try:
            pd.testing.assert_frame_equal(pd.read_csv(path), df.reset_index(drop=True), check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
            return
        except (AssertionError, OSError, pd.errors.ParserError):
            pass
    path.write_text(content, encoding="utf-8", newline="")


def write_text_if_changed(content: str, path: Path) -> None:
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return
    path.write_text(content, encoding="utf-8")


def dump_joblib_if_changed(value: object, path: Path) -> None:
    if path.exists():
        try:
            existing = joblib.load(path)
            equivalent = type(existing) is type(value)
            for attribute in ("n_clusters", "cluster_centers_", "mean_", "scale_", "components_", "explained_variance_ratio_"):
                if hasattr(value, attribute):
                    equivalent = equivalent and hasattr(existing, attribute) and np.allclose(np.asarray(getattr(existing, attribute)), np.asarray(getattr(value, attribute)), rtol=1e-12, atol=1e-12)
            if equivalent:
                return
        except (OSError, EOFError, ValueError):
            pass
    joblib.dump(value, path)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy(); out.columns = [str(c).strip() for c in out.columns]
    return out.rename(columns={"CustomerID": "customer_id", "Gender": "gender", "Age": "age", "Annual Income (k$)": "annual_income_k", "Spending Score (1-100)": "spending_score"})


def validate_customer_data(df: pd.DataFrame) -> pd.DataFrame:
    out, errors = normalize_columns(df), []
    required = set(EXPECTED_COLUMNS)
    missing = sorted(required - set(out.columns))
    if missing: raise DatasetSchemaError(f"Kolom wajib tidak ditemukan: {missing}")
    for col in ("customer_id", "age", "annual_income_k", "spending_score"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if out[col].isna().any(): errors.append(f"{col}: {out[col].isna().sum()} nilai kosong/bukan numerik")
    out["gender"] = out.gender.astype("string").str.strip().str.title()
    bad = sorted(out.loc[~out.gender.isin(["Female", "Male"]), "gender"].dropna().unique())
    if bad or out.gender.isna().any(): errors.append(f"gender tidak valid: {bad}; kosong={out.gender.isna().sum()}")
    if out.customer_id.duplicated(keep=False).any(): errors.append(f"customer_id duplikat: {out.customer_id.duplicated(keep=False).sum()} baris")
    if out.duplicated(keep=False).any(): errors.append(f"rekaman duplikat: {out.duplicated(keep=False).sum()} baris")
    for col, lo, hi in (("customer_id", 1, np.inf), ("age", 18, 100), ("annual_income_k", 0, 1000), ("spending_score", 1, 100)):
        invalid = ~out[col].between(lo, hi)
        if invalid.any(): errors.append(f"{col}: {invalid.sum()} nilai di luar {lo}–{hi}")
    if errors: raise DatasetSchemaError("Validasi data gagal:\n- " + "\n- ".join(errors))
    out["customer_id"] = out.customer_id.astype(int); out["gender_encoded"] = out.gender.map({"Female": 0, "Male": 1}).astype(int)
    return out.reset_index(drop=True)


def load_customer_data(path: Path = RAW) -> pd.DataFrame:
    if not Path(path).exists(): raise DatasetNotFoundError(f"Dataset tidak ditemukan: {path}")
    return validate_customer_data(pd.read_csv(path))


def get_scenario_features(scenario_id: str) -> list[str]:
    if scenario_id not in SCENARIOS: raise ScenarioConfigurationError(f"Skenario tidak dikenal: {scenario_id}")
    features = list(SCENARIOS[scenario_id]["features"])
    assert "customer_id" not in features, "customer_id tidak boleh menjadi fitur clustering"
    return features


def valid_cluster_counts(n_samples: int) -> list[int]:
    if n_samples < 3: raise InvalidClusterCountError("Clustering membutuhkan sedikitnya 3 pelanggan")
    return list(range(K_MIN, min(K_MAX, n_samples - 1) + 1))


def prepare_features(df: pd.DataFrame, scenario_id: str) -> tuple[StandardScaler, np.ndarray]:
    scaler = StandardScaler(); return scaler, scaler.fit_transform(df[get_scenario_features(scenario_id)])


def build_scenario_preview(df: pd.DataFrame, scenario_id: str, cluster_count: int) -> pd.DataFrame:
    """Build deterministic labels and PCA coordinates for the interactive lab."""
    if cluster_count not in valid_cluster_counts(len(df)):
        raise InvalidClusterCountError(f"K={cluster_count} tidak valid untuk {len(df)} pelanggan")
    _, scaled = prepare_features(df, scenario_id)
    labels = KMeans(n_clusters=cluster_count, random_state=RANDOM_STATE, n_init=20).fit_predict(scaled)
    projection = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(scaled)
    result = df.copy(); result["cluster"] = labels.astype(str); result["pca_1"], result["pca_2"] = projection[:, 0], projection[:, 1]
    return result


def _sizes(labels):
    counts = pd.Series(labels).value_counts(); shares = counts / counts.sum()
    return {"smallest_cluster_size": int(counts.min()), "largest_cluster_size": int(counts.max()), "smallest_cluster_share": float(shares.min()), "largest_cluster_share": float(shares.max()), "cluster_size_coefficient_of_variation": float(counts.std(ddof=0) / counts.mean())}


def evaluate_scenarios(df):
    metrics, stability = [], []
    for sid, config in SCENARIOS.items():
        _, values = prepare_features(df, sid)
        for k in valid_cluster_counts(len(df)):
            assignments, silhouettes = {}, []
            for seed in SEEDS:
                labels = KMeans(n_clusters=k, random_state=seed, n_init=20).fit_predict(values)
                assignments[seed] = labels; silhouettes.append(silhouette_score(values, labels))
            aris = [adjusted_rand_score(assignments[a], assignments[b]) for a, b in combinations(SEEDS, 2)]
            stability.append({"scenario_id": sid, "scenario_label": config["label"], "cluster_count": k, "mean_stability_ari": np.mean(aris), "minimum_stability_ari": np.min(aris), "silhouette_mean_across_seeds": np.mean(silhouettes), "silhouette_std_across_seeds": np.std(silhouettes)})
            model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20); labels = model.fit_predict(values)
            metrics.append({"scenario_id": sid, "scenario_label": config["label"], "feature_columns": "|".join(config["features"]), "cluster_count": k, "inertia": model.inertia_, "silhouette_score": silhouette_score(values, labels), "calinski_harabasz_score": calinski_harabasz_score(values, labels), "davies_bouldin_score": davies_bouldin_score(values, labels), **_sizes(labels)})
    return pd.DataFrame(metrics), pd.DataFrame(stability)


def rank_candidates(metrics, stability):
    out = metrics.merge(stability, on=["scenario_id", "scenario_label", "cluster_count"])
    pos = ["silhouette_score", "calinski_harabasz_score", "mean_stability_ari", "minimum_stability_ari", "smallest_cluster_share"]
    neg = ["davies_bouldin_score", "cluster_size_coefficient_of_variation", "silhouette_std_across_seeds"]
    for sid, config in SCENARIOS.items():
        out.loc[out.scenario_id == sid, "interpretability_score"] = config["interpretability"]; out.loc[out.scenario_id == sid, "actionability_score"] = config["actionability"]
    for col in pos + neg:
        scaled = MinMaxScaler().fit_transform(out[[col]]).ravel(); out["normalized_" + col] = 1 - scaled if col in neg else scaled
    weights = {"silhouette_score": .15, "calinski_harabasz_score": .1, "davies_bouldin_score": .1, "mean_stability_ari": .15, "minimum_stability_ari": .1, "smallest_cluster_share": .1, "cluster_size_coefficient_of_variation": .05, "silhouette_std_across_seeds": .05}
    out["quantitative_score"] = sum(out["normalized_" + k] * w for k, w in weights.items())
    out["decision_score"] = out.quantitative_score + .1 * out.interpretability_score + .1 * out.actionability_score
    out["rank"] = out.decision_score.rank(method="first", ascending=False).astype(int)
    out["framework_note"] = "Skor multi-kriteria; interpretabilitas/actionability adalah judgement desain terdokumentasi"
    return out.sort_values("rank").reset_index(drop=True)


def _entropy(series):
    p = series.value_counts(normalize=True); return float(-(p * np.log2(p)).sum())


def _cramers_v(gender, labels):
    observed = pd.crosstab(gender, labels).to_numpy(float); expected = np.outer(observed.sum(1), observed.sum(0)) / observed.sum()
    chi2 = np.divide((observed - expected) ** 2, expected, out=np.zeros_like(expected), where=expected > 0).sum()
    return math.sqrt(chi2 / (observed.sum() * max(1, min(observed.shape) - 1)))


def build_gender_diagnostics(df, ranking):
    detail, summary = [], []
    for sid in SCENARIOS:
        candidate = ranking[ranking.scenario_id == sid].iloc[0]; _, values = prepare_features(df, sid)
        labels = KMeans(n_clusters=int(candidate.cluster_count), random_state=RANDOM_STATE, n_init=20).fit_predict(values); rows = []
        for cluster in sorted(np.unique(labels)):
            genders = df.loc[labels == cluster, "gender"]; entropy = _entropy(genders)
            row = {"scenario_id": sid, "scenario_label": SCENARIOS[sid]["label"], "cluster_count": int(candidate.cluster_count), "cluster": int(cluster), "customer_count": len(genders), "female_share": (genders == "Female").mean(), "male_share": (genders == "Male").mean(), "gender_entropy_bits": entropy, "is_gender_pure": entropy == 0}
            rows.append(row); detail.append(row)
        pure = sum(r["is_gender_pure"] for r in rows)
        distance_share = np.nan
        if "gender_encoded" in get_scenario_features(sid):
            feature_frame = pd.DataFrame(values, columns=get_scenario_features(sid))
            squared_differences = (feature_frame.to_numpy()[:, None, :] - feature_frame.to_numpy()[None, :, :]) ** 2
            upper = np.triu_indices(len(df), k=1)
            totals = squared_differences[upper].sum(axis=1)
            gender_component = squared_differences[upper][:, get_scenario_features(sid).index("gender_encoded")]
            distance_share = float(np.mean(np.divide(gender_component, totals, out=np.zeros_like(totals), where=totals > 0)))
        summary.append({"scenario_id": sid, "scenario_label": SCENARIOS[sid]["label"], "cluster_count": int(candidate.cluster_count), "gender_pure_cluster_count": pure, "gender_pure_cluster_share": pure / len(rows), "cramers_v_gender_cluster": _cramers_v(df.gender, labels), "mean_cluster_gender_entropy_bits": np.mean([r["gender_entropy_bits"] for r in rows]), "mean_gender_share_of_pairwise_squared_distance": distance_share})
    return pd.DataFrame(detail), pd.DataFrame(summary)


def choose_final_candidate(ranking):
    best, non_gender = ranking.iloc[0], ranking[ranking.scenario_id != "gender_diagnostic"].iloc[0]
    return non_gender if best.scenario_id == "gender_diagnostic" and best.decision_score < non_gender.decision_score + .05 else best


def build_personas(df, labels):
    work = df.copy(); work["cluster"] = labels; overall = df[["age", "annual_income_k", "spending_score"]].mean()
    p = work.groupby("cluster", as_index=False).agg(customer_count=("customer_id", "count"), age_mean=("age", "mean"), age_median=("age", "median"), annual_income_k_mean=("annual_income_k", "mean"), annual_income_k_median=("annual_income_k", "median"), spending_score_mean=("spending_score", "mean"), spending_score_median=("spending_score", "median"), female_share=("gender", lambda x: (x == "Female").mean()), male_share=("gender", lambda x: (x == "Male").mean()))
    p["customer_share"] = p.customer_count / len(df)
    for f in ("age", "annual_income_k", "spending_score"): p[f + "_distance_from_overall"] = p[f + "_mean"] - overall[f]
    def base(r):
        hi, hs, young, old = r.annual_income_k_mean >= overall.annual_income_k, r.spending_score_mean >= overall.spending_score, r.age_mean <= overall.age - 5, r.age_mean >= overall.age + 5
        if hi and hs: return "Premium Enthusiasts"
        if hi: return "Affluent but Cautious"
        if hs and young: return "Emerging Spenders"
        if not hs and old: return "Value-Conscious Adults"
        if hs: return "Active Mainstream Shoppers"
        return "Mainstream Shoppers"
    seen, names = {}, []
    for name in p.apply(base, axis=1): seen[name] = seen.get(name, 0) + 1; names.append(name if seen[name] == 1 else f"{name} {seen[name]}")
    p["persona_name"] = names; p["description"] = p.apply(lambda r: f"Usia rata-rata {r.age_mean:.0f} tahun, pendapatan {r.annual_income_k_mean:.0f}k, dan skor belanja {r.spending_score_mean:.0f}.", axis=1)
    p["defining_characteristics"] = p.apply(lambda r: f"Median usia {r.age_median:.0f}; pendapatan {r.annual_income_k_median:.0f}k; belanja {r.spending_score_median:.0f}.", axis=1)
    p["primary_objective"] = np.where(p.spending_score_mean >= overall.spending_score, "Menguji relevansi penawaran bernilai tambah", "Menguji apakah insentif yang jelas meningkatkan respons")
    p["recommended_offer_type"] = np.where(p.annual_income_k_mean >= overall.annual_income_k, "Kurasi premium atau akses awal", "Paket hemat atau insentif percobaan")
    p["recommended_message_angle"] = np.where(p.spending_score_mean >= overall.spending_score, "Tekankan manfaat dan pengalaman", "Tekankan nilai, kejelasan harga, dan risiko percobaan yang rendah")
    p["marketing_opportunity"] = np.where(p.spending_score_mean >= overall.spending_score, "Uji penawaran bernilai tambah yang relevan dengan profil.", "Uji insentif ringan tanpa menyimpulkan alasan skor belanja yang rendah.")
    p["recommended_campaign"] = np.where(p.annual_income_k_mean >= overall.annual_income_k, "Eksperimen discovery penawaran premium yang dipersonalisasi", "Eksperimen paket hemat dengan ajakan bertindak yang terukur")
    p["recommended_channel"] = "Email atau paid social yang dapat diukur"; p["suggested_kpi"] = "Click-through rate dan conversion rate per persona"; p["implementation_priority"] = np.where(p.customer_share >= .18, "Tinggi—basis pelanggan relatif besar", "Menengah—uji pada sampel terbatas terlebih dahulu")
    p["profile_evidence"] = p.apply(lambda r: f"Pendapatan rata-rata {r.annual_income_k_mean:.1f}k; skor belanja {r.spending_score_mean:.1f}; share {r.customer_share:.1%}.", axis=1)
    p["caution_or_limitation"] = "Skor belanja tidak menjelaskan motivasi; kampanye adalah hipotesis yang harus diuji."
    cols = ["cluster", "persona_name", "primary_objective", "recommended_offer_type", "recommended_message_angle", "marketing_opportunity", "recommended_campaign", "recommended_channel", "suggested_kpi", "implementation_priority", "profile_evidence", "caution_or_limitation"]
    return p, p[cols].copy()


def save_figures(metrics, stability, ranking, gender, segmented, profiles):
    sns.set_theme(style="whitegrid")
    def save(name):
        plt.tight_layout(); buffer = io.BytesIO(); plt.savefig(buffer, format="png", dpi=180, bbox_inches="tight"); plt.close(); content = buffer.getvalue(); path = FIGURES / name
        if path.exists():
            try:
                if np.array_equal(plt.imread(path), plt.imread(io.BytesIO(content))): return
            except (OSError, ValueError):
                pass
        path.write_bytes(content)
    plt.figure(figsize=(10, 6)); sns.lineplot(data=metrics, x="cluster_count", y="silhouette_score", hue="scenario_label", marker="o"); plt.title("Feature Choice Changes Cluster Separation at Every K"); plt.xlabel("Number of clusters (K)"); plt.ylabel("Silhouette score (higher is better)"); save("scenario_metric_comparison.png")
    plt.figure(figsize=(10, 6)); sns.lineplot(data=stability, x="cluster_count", y="mean_stability_ari", hue="scenario_label", marker="o"); plt.title("Random-Seed Stability Depends on Both Features and K"); plt.xlabel("Number of clusters (K)"); plt.ylabel("Mean pairwise ARI (higher is more stable)"); save("cluster_stability_comparison.png")
    top = ranking.loc[ranking.groupby("scenario_id").decision_score.idxmax()]; plt.figure(figsize=(10, 5.5)); sns.barplot(data=top, x="scenario_label", y="decision_score", hue="scenario_label", legend=False); plt.xticks(rotation=10, ha="right"); plt.title("Classic Marketing Map Leads the Multi-Criteria Ranking"); plt.xlabel("Feature scenario"); plt.ylabel("Decision score"); save("feature_scenario_comparison.png")
    plt.figure(figsize=(11, 7)); sns.scatterplot(data=segmented, x="annual_income_k", y="spending_score", hue="persona_name", s=60); plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left"); plt.title("Five Personas Occupy Distinct Income–Spending Regions"); plt.xlabel("Annual income (k$)"); plt.ylabel("Spending score (1–100)"); save("final_persona_map.png")
    heat = profiles.set_index("persona_name")[["age_mean", "annual_income_k_mean", "spending_score_mean"]]; heat = (heat - heat.mean()) / heat.std(ddof=0); heat.columns = ["Age", "Annual income", "Spending score"]; plt.figure(figsize=(9.5, max(4.5, len(heat) * .7))); sns.heatmap(heat, annot=True, cmap="vlag", center=0, fmt=".1f", cbar_kws={"label": "Profile z-score"}); plt.title("Normalized Profiles Reveal Each Persona's Defining Attributes"); plt.xlabel("Profile attribute"); plt.ylabel("Persona"); plt.xticks(rotation=0); save("persona_profile_heatmap.png")
    plt.figure(figsize=(10, 5.5)); sns.barplot(data=profiles.sort_values("customer_count"), y="persona_name", x="customer_count", hue="persona_name", legend=False); plt.title("Mainstream Shoppers Form the Largest Final Persona"); plt.xlabel("Customer count"); plt.ylabel("Persona"); save("persona_size_distribution.png")
    plt.figure(figsize=(10, 5.5)); sns.barplot(data=gender, x="scenario_label", y="cramers_v_gender_cluster", hue="scenario_label", legend=False); plt.ylim(0, 1); plt.xticks(rotation=10, ha="right"); plt.title("Gender Nearly Determines Clusters in the Diagnostic Design"); plt.xlabel("Feature scenario"); plt.ylabel("Cramér's V: gender vs. cluster"); save("gender_dominance_comparison.png")


def write_reports(gender, profiles):
    write_text_if_changed("# Gender Diagnostic Summary\n\nGender dianalisis sebagai isu dominasi fitur dan desain segmentasi; bukan klaim fairness.\n\n" + gender.to_markdown(index=False) + "\n\nCramér's V mendekati 1 menandakan asosiasi kuat; entropy mendekati 0 menandakan cluster homogen.\n", DIAGNOSTICS / "gender_diagnostic_summary.md")
    cards = ["# Persona Cards", ""]
    for _, r in profiles.iterrows(): cards += [f"## {r.persona_name}", "", r.description, "", f"- Karakteristik: {r.defining_characteristics}", f"- Peluang: {r.marketing_opportunity}", f"- Kampanye: {r.recommended_campaign}", f"- Kanal: {r.recommended_channel}", f"- KPI: {r.suggested_kpi}", f"- Batasan: {r.caution_or_limitation}", ""]
    write_text_if_changed("\n".join(cards), PERSONAS / "persona_cards.md")
    dictionary = ["# Persona Dictionary", "", "Persona names are generated deterministically from the final cluster profiles. They describe observed attributes, not future behavior.", ""]
    playbook = ["# Marketing Playbook", "", "Every recommendation below is a testable hypothesis, not a predicted outcome.", ""]
    for _, r in profiles.iterrows():
        dictionary += [f"## {r.persona_name}", "", f"**Profile summary.** {r.description}", "", f"**What differentiates it.** {r.defining_characteristics}", "", f"**Marketing opportunity.** {r.marketing_opportunity}", "", f"**Possible campaign.** {r.recommended_campaign}", "", f"**Possible KPI.** {r.suggested_kpi}", "", "**What cannot be concluded.** The data cannot establish loyalty, purchase frequency, product preference, retention, or why a customer received a given spending score.", ""]
        playbook += [f"## {r.persona_name}", "", f"- Observed profile: {r.profile_evidence}", f"- Primary objective: {r.primary_objective}", f"- Offer type: {r.recommended_offer_type}", f"- Message angle: {r.recommended_message_angle}", f"- Suggested experiment: {r.recommended_campaign}", f"- Channel: {r.recommended_channel}", f"- KPI: {r.suggested_kpi}", f"- Priority: {r.implementation_priority}", f"- Caution: {r.caution_or_limitation}", ""]
    write_text_if_changed("\n".join(dictionary), PERSONAS / "PERSONA_DICTIONARY.md")
    write_text_if_changed("\n".join(playbook), PERSONAS / "MARKETING_PLAYBOOK.md")
    write_text_if_changed("# Limitations\n\n- Dataset hanya 200 pelanggan mall.\n- Spending score adalah indeks dengan konteks terbatas.\n- Tidak ada riwayat transaksi, frekuensi, recency, respons kampanye, atau preferensi produk.\n- Persona deskriptif, bukan kausal; rekomendasi pemasaran adalah hipotesis.\n- Gender hanya untuk diagnostik/profiling kecuali dijustifikasi.\n- Segmentasi mungkin tidak generalizable.\n- K-Means dan ranking memiliki asumsi metode serta bobot judgement desain.\n", REPORTS / "limitations.md")


def run_pipeline():
    ensure_directories(); df = load_customer_data(); write_csv_if_changed(df, PROCESSED / "customer_segmentation_cleaned.csv")
    metrics, stability = evaluate_scenarios(df); ranking = rank_candidates(metrics, stability); gender_detail, gender_summary = build_gender_diagnostics(df, ranking); selected = choose_final_candidate(ranking)
    sid, k = selected.scenario_id, int(selected.cluster_count); scaler, values = prepare_features(df, sid); model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20).fit(values); labels = model.labels_
    profiles, playbook = build_personas(df, labels); mapping = {str(int(r.cluster)): r.persona_name for _, r in profiles.iterrows()}; pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(values); xy = pca.transform(values)
    segmented = df.copy(); segmented["cluster"] = labels; segmented["persona_name"] = [mapping[str(x)] for x in labels]; segmented["pca_1"], segmented["pca_2"] = xy[:, 0], xy[:, 1]
    write_csv_if_changed(metrics, METRICS / "scenario_cluster_comparison.csv"); write_csv_if_changed(stability, METRICS / "cluster_stability.csv"); write_csv_if_changed(ranking, METRICS / "segment_design_ranking.csv"); write_csv_if_changed(gender_detail, DIAGNOSTICS / "gender_cluster_diagnostic.csv"); write_csv_if_changed(profiles, PERSONAS / "persona_profiles.csv"); write_csv_if_changed(playbook, PERSONAS / "marketing_playbook.csv"); write_csv_if_changed(segmented, PROCESSED / "customer_segments_labeled.csv")
    dump_joblib_if_changed(scaler, MODELS / "final_segment_scaler.joblib"); dump_joblib_if_changed(model, MODELS / "final_segment_model.joblib"); dump_joblib_if_changed(pca, MODELS / "final_segment_pca.joblib")
    m = metrics[(metrics.scenario_id == sid) & (metrics.cluster_count == k)].iloc[0]; s = stability[(stability.scenario_id == sid) & (stability.cluster_count == k)].iloc[0]
    metadata = {"selected_scenario": {"id": sid, "label": SCENARIOS[sid]["label"]}, "feature_columns": get_scenario_features(sid), "selected_k": k, "random_state": RANDOM_STATE, "evaluation_metrics": {x: float(m[x]) for x in ["inertia", "silhouette_score", "calinski_harabasz_score", "davies_bouldin_score", "smallest_cluster_share", "largest_cluster_share", "cluster_size_coefficient_of_variation"]}, "stability_metrics": {x: float(s[x]) for x in ["mean_stability_ari", "minimum_stability_ari", "silhouette_std_across_seeds"]}, "excluded_columns": [x for x in ["customer_id", "gender", "gender_encoded"] if x not in get_scenario_features(sid)], "persona_mapping": mapping, "selection_language": "Recommended under a documented multi-criteria framework; not objectively optimal."}
    write_text_if_changed(json.dumps(metadata, indent=2), MODELS / "final_segment_metadata.json"); write_reports(gender_summary, profiles); save_figures(metrics, stability, ranking, gender_summary, segmented, profiles)
    from src.artifact_validation import validate_artifacts
    validate_artifacts(ROOT, write_reports=True, fail_on_error=True)
    return {"selected_scenario": sid, "selected_k": k, "customers": len(df), "persona_count": len(profiles)}
