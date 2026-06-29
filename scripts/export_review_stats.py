"""Export logistic coefficients and CRSS weight sensitivity for manuscript."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cmrs_pipeline as p  # noqa: E402

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def main() -> None:
    train_raw, test_raw = p.load_train_test_datasets()
    train_raw = p.add_derived_columns(p.create_target(train_raw))
    test_raw = p.add_derived_columns(p.create_target(test_raw))
    train_design = p.extract_survey_design(train_raw, train_raw.index)
    test_design = p.extract_survey_design(test_raw, test_raw.index)
    features = p.select_model_features(train_raw)
    train_num = p.coerce_numeric_features(train_raw, features)
    test_num = p.coerce_numeric_features(test_raw, features)
    train_imp, test_imp, _ = p.hierarchical_impute(train_num, test_num, features)
    train_eng, test_eng = p.engineer_features(train_imp, test_imp)
    train_enc, test_enc, _ = p.encode_and_scale(train_eng, test_eng)
    y_train = train_raw.loc[train_enc.index, "target"]
    y_test = test_raw.loc[test_enc.index, "target"]
    w_train = train_design["sample_weight"]
    w_test = test_design["sample_weight"]
    final_features, _ = p.run_feature_selection(train_enc, y_train, w_train)
    X_train = train_enc[final_features].copy()
    X_test = test_enc[final_features].copy()
    if X_train.isna().any().any():
        imp = SimpleImputer(strategy="median")
        X_train = pd.DataFrame(imp.fit_transform(X_train), columns=final_features, index=X_train.index)
        X_test = pd.DataFrame(imp.transform(X_test), columns=final_features, index=X_test.index)

    lr = LogisticRegression(max_iter=3000, random_state=42)
    lr.fit(X_train, y_train, sample_weight=w_train.values)
    coef = pd.Series(lr.coef_[0], index=final_features)
    coef_tbl = (
        pd.DataFrame({"feature": coef.index, "coefficient": coef.values, "abs_coef": coef.abs().values})
        .sort_values("abs_coef", ascending=False)
        .head(10)
    )
    coef_tbl.to_csv(OUT / "logistic_top_coefficients.csv", index=False)

    sample = X_test.sample(min(300, len(X_test)), random_state=42)
    explainer = shap.LinearExplainer(lr, sample, feature_perturbation="interventional")
    sv = explainer(sample).values
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    lin_shap = pd.Series(np.abs(sv).mean(0), index=sample.columns).sort_values(ascending=False).head(10)
    lin_tbl = lin_shap.reset_index()
    lin_tbl.columns = ["feature", "mean_abs_shap_linear"]
    lin_tbl.to_csv(OUT / "logistic_linear_shap_top10.csv", index=False)

    xgb_model = p.train_and_compare_models(
        X_train, y_train, X_test, y_test, w_train, w_test, train_design.get("cluster")
    )[1]["xgboost"]
    xgb_sample = X_test.sample(min(300, len(X_test)), random_state=42)
    xgb_sv, _ = p._shap_values_positive_class(shap.Explainer(xgb_model, xgb_sample), xgb_sample)
    xgb_shap = pd.Series(np.abs(xgb_sv).mean(0), index=xgb_sample.columns).sort_values(ascending=False).head(10)
    cmp_tbl = (
        pd.DataFrame({"feature": lin_shap.index})
        .merge(coef_tbl[["feature", "abs_coef"]], on="feature", how="outer")
        .merge(xgb_shap.reset_index().rename(columns={"index": "feature", 0: "mean_abs_shap_xgb"}), on="feature", how="outer")
    )
    cmp_tbl.to_csv(OUT / "shap_logistic_xgb_comparison.csv", index=False)

    train_latent, test_latent, _ = p.build_pca_exploratory_indices(train_imp, test_imp, y_train, w_train)
    proba = lr.predict_proba(X_test)[:, 1]
    svi = test_latent["SVI_PCA_exploratory"]
    hds = test_latent["HDS_PCA_exploratory"]
    y = y_test.values

    weight_sets = [
        (0.60, 0.25, 0.15, "default"),
        (0.50, 0.30, 0.20, "balanced"),
        (0.70, 0.20, 0.10, "prob_heavy"),
        (0.60, 0.15, 0.25, "hds_heavy"),
    ]
    rows = []
    for wp, ws, wh, label in weight_sets:
        z_p = (proba - proba.mean()) / (proba.std() + 1e-9)
        z_s = (svi.values - svi.mean()) / (svi.std() + 1e-9)
        z_h = (hds.values - hds.mean()) / (hds.std() + 1e-9)
        raw = wp * z_p + ws * z_s + wh * z_h
        crss = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9) * 100
        cat = p.categorize_risk(pd.Series(crss))
        for tier in ["Low", "Moderate", "High", "Very High"]:
            mask = cat == tier
            rate = float(y[mask].mean() * 100) if mask.sum() else float("nan")
            rows.append({"weights": label, "wp": wp, "ws": ws, "wh": wh, "tier": tier, "rate_pct": rate, "n": int(mask.sum())})
    pd.DataFrame(rows).to_csv(OUT / "crss_weight_sensitivity.csv", index=False)
    print("Wrote review stats to outputs/")


if __name__ == "__main__":
    main()
