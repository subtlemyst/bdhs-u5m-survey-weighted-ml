"""Extract manuscript table statistics (phases 1-10, 12-13; skip SHAP)."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cmrs_pipeline as p  # noqa: E402

OUT = ROOT / "outputs" / "manuscript_stats.json"


def run_light_pipeline() -> dict:
    """Run pipeline through calibration/CRSS/robustness; skip SHAP phase 11."""
    results: dict = {}
    train_raw, test_raw = p.load_train_test_datasets()
    train_raw = p.add_derived_columns(p.create_target(train_raw))
    test_raw = p.add_derived_columns(p.create_target(test_raw))
    train_design = p.extract_survey_design(train_raw, train_raw.index)
    test_design = p.extract_survey_design(test_raw, test_raw.index)

    features = p.select_model_features(train_raw)
    train_num = p.coerce_numeric_features(train_raw, features)
    test_num = p.coerce_numeric_features(test_raw, features)
    cat_discrete = [c for c in features if c in p.STRICT_CATEGORICAL or c in p.CATEGORICAL_COLS]
    train_num = p._discretize_categorical_columns(train_num, cat_discrete)
    test_num = p._discretize_categorical_columns(test_num, cat_discrete)
    train_imp, test_imp, _ = p.hierarchical_impute(train_num, test_num, features)
    train_eng, test_eng = p.engineer_features(train_imp, test_imp)
    train_enc, test_enc, _ = p.encode_and_scale(train_eng, test_eng)

    y_train = train_raw.loc[train_enc.index, "target"]
    y_test = test_raw.loc[test_enc.index, "target"]
    w_train = train_design["sample_weight"]
    w_test = test_design["sample_weight"]
    clusters_train = p.wave_cluster_ids(train_raw, train_enc.index)
    if clusters_train is None:
        clusters_train = train_design.get("cluster")

    train_latent, test_latent, pca_meta = p.build_pca_exploratory_indices(train_imp, test_imp, y_train, w_train)
    final_features, _ = p.run_feature_selection(train_enc, y_train, w_train)
    X_train = train_enc[final_features].copy()
    X_test = test_enc[final_features].copy()

    model_comparison, fitted_models, _, _ = p.train_and_compare_models(
        X_train, y_train, X_test, y_test, w_train, w_test, clusters_train
    )
    temporal_report = p.temporal_validation_report(
        fitted_models, X_train, y_train, X_test, y_test, final_features, w_test, w_train
    )
    best_model_name, cal_results, cal_comparison = p.select_best_calibrated_model(
        fitted_models, X_train, y_train, X_test, y_test, w_train, w_test
    )
    p.calibrate_model(
        fitted_models[best_model_name], X_train, y_train, X_test, y_test, w_train, w_test, plot_curve=True
    )
    cal_proba = cal_results["results"][cal_results["best_method"]]["proba"]
    cal_model = cal_results["results"][cal_results["best_method"]]["model"]
    train_cal_proba = cal_model.predict_proba(X_train)[:, 1]
    operating_points = p.report_operating_points(
        y_train.values, train_cal_proba, y_test.values, cal_proba, w_train.values, w_test.values
    )
    p.plot_roc_pr_curves(
        y_test.values, cal_proba, w_test.values,
        p.OUTPUT_DIR / "roc_pr_curves.png",
        title=f"Calibrated U5M model — BDHS {p.TEST_WAVE} test",
    )
    p.plot_decision_curve(y_test.values, cal_proba, w_test.values, p.OUTPUT_DIR / "decision_curve_analysis.png")

    test_clusters = test_design.get("cluster")
    cluster_ci = {}
    if test_clusters is not None and test_clusters.nunique() >= 2:
        cl = test_clusters.loc[y_test.index]
        cluster_ci["roc_auc"] = p.cluster_bootstrap_ci(
            y_test.values, cal_proba, cl, "roc_auc", sample_weight=w_test.values, n_boot=200
        )
        cluster_ci["pr_auc"] = p.cluster_bootstrap_ci(
            y_test.values, cal_proba, cl, "pr_auc", sample_weight=w_test.values, n_boot=200
        )

    crss = p.compute_crss(
        cal_proba,
        test_latent["SVI_PCA_exploratory"],
        test_latent["HDS_PCA_exploratory"],
    )
    risk_cat = p.categorize_risk(crss)
    p.plot_crss_figure(crss, risk_cat, y_test)
    crss_rates = (
        pd.DataFrame({"cat": risk_cat, "y": y_test})
        .groupby("cat", observed=False)["y"]
        .mean()
        .to_dict()
    )
    crss_out = {
        "crss_mean": float(crss.mean()),
        "crss_std": float(crss.std()),
        "risk_distribution": {
            str(k): {
                "n": int((risk_cat == k).sum()),
                "rate_pct": round(float(crss_rates.get(k, 0)) * 100, 2),
            }
            for k in ["Low", "Moderate", "High", "Very High"]
        },
    }

    robustness = p.robustness_tests(
        cal_model,
        X_test,
        y_test,
        test_raw.loc[test_enc.index],
        final_features,
        w_test,
        test_design.get("cluster"),
        X_train,
        y_train,
        w_train,
    )
    fairness_df = robustness.get("fairness")
    if isinstance(fairness_df, pd.DataFrame):
        subgroup = fairness_df[
            fairness_df["operating_point"] == "youden_train_optimized"
        ].to_dict(orient="records")
    else:
        subgroup = []

    disc = operating_points["discrimination"]
    return {
        "train_n": int(train_raw.shape[0]),
        "test_n": int(test_raw.shape[0]),
        "train_waves": list(p.TRAIN_WAVES),
        "test_wave": p.TEST_WAVE,
        "train_mortality_pct": round(p.mortality_rate(train_raw, w_train) * 100, 2),
        "test_mortality_pct": round(p.mortality_rate(test_raw, w_test) * 100, 2),
        "final_features": final_features,
        "pca_variance": {
            k: round(float(v["explained_variance_ratio"]) * 100, 1)
            for k, v in pca_meta.items()
            if isinstance(v, dict) and "explained_variance_ratio" in v
        },
        "best_model": best_model_name,
        "calibration_method": cal_results["best_method"],
        "roc_auc": round(disc["roc_auc_weighted"], 4),
        "pr_auc": round(disc["pr_auc_weighted"], 4),
        "roc_ci": cluster_ci.get("roc_auc", {}),
        "pr_ci": cluster_ci.get("pr_auc", {}),
        "model_comparison": model_comparison.round(4).to_dict(orient="records"),
        "temporal_report": temporal_report.round(4).to_dict(orient="records"),
        "calibration_comparison": cal_comparison.round(4).to_dict(orient="records"),
        "feature_drift": temporal_report.attrs["feature_drift"].head(8).round(4).to_dict(orient="records"),
        "operating_points": operating_points["classification"].round(4).to_dict(orient="records"),
        "crss_mean": round(float(crss_out["crss_mean"]), 1),
        "crss_std": round(float(crss_out["crss_std"]), 1),
        "crss_risk_distribution": crss_out["risk_distribution"],
        "subgroup_performance": subgroup,
        "robustness": {k: v for k, v in robustness.items() if k != "subgroup_performance"},
    }


if __name__ == "__main__":
    stats = run_light_pipeline()
    OUT.write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    print(json.dumps(stats, indent=2, default=str))
    print(f"Saved {OUT}")
