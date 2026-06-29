"""Export cluster-bootstrap pairwise ROC-AUC differences for manuscript tables."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import cmrs_pipeline as p  # noqa: E402

OUT = ROOT / "outputs" / "pairwise_roc_auc_ci.csv"


def _prepare_splits():
    train_raw, val_raw, test_raw = p.load_datasets()
    train_raw = p.add_derived_columns(p.create_target(train_raw))
    val_raw = p.add_derived_columns(p.create_target(val_raw))
    test_raw = p.add_derived_columns(p.create_target(test_raw))
    train_design = p.extract_survey_design(train_raw, train_raw.index)
    val_design = p.extract_survey_design(val_raw, val_raw.index)
    test_design = p.extract_survey_design(test_raw, test_raw.index)

    features = p.select_model_features(train_raw)
    train_num = p.coerce_numeric_features(train_raw, features)
    val_num = p.coerce_numeric_features(val_raw, features)
    test_num = p.coerce_numeric_features(test_raw, features)
    cat_discrete = [c for c in features if c in p.STRICT_CATEGORICAL or c in p.CATEGORICAL_COLS]
    train_num = p._discretize_categorical_columns(train_num, cat_discrete)
    val_num = p._discretize_categorical_columns(val_num, cat_discrete)
    test_num = p._discretize_categorical_columns(test_num, cat_discrete)
    train_imp, val_imp, _ = p.hierarchical_impute(train_num, val_num, features)
    _, test_imp, _ = p.hierarchical_impute(train_num, test_num, features)
    train_eng, val_eng, test_eng = p.engineer_features_splits(train_imp, val_imp, test_imp)
    train_enc, val_enc, test_enc, _ = p.encode_and_scale_splits(train_eng, val_eng, test_eng)
    if train_enc.isna().any().any() or val_enc.isna().any().any() or test_enc.isna().any().any():
        train_enc, val_enc, test_enc = p.fillna_train_median(train_enc, val_enc, test_enc)

    y_train = train_raw.loc[train_enc.index, "target"]
    y_val = val_raw.loc[val_enc.index, "target"]
    y_test = test_raw.loc[test_enc.index, "target"]
    w_train = train_design["sample_weight"]
    w_val = val_design["sample_weight"]
    w_test = test_design["sample_weight"]
    clusters_val = p.wave_cluster_ids(val_raw, val_enc.index)
    if clusters_val is None:
        clusters_val = val_design.get("cluster")
    clusters_test = p.wave_cluster_ids(test_raw, test_enc.index)
    if clusters_test is None:
        clusters_test = test_design.get("cluster")

    final_features, _ = p.run_feature_selection(train_enc, y_train, w_train)
    X_train = train_enc[final_features].copy()
    X_val = val_enc[final_features].copy()
    X_test = test_enc[final_features].copy()
    clusters_train = p.wave_cluster_ids(train_raw, train_enc.index)
    if clusters_train is None:
        clusters_train = train_design.get("cluster")

    comparison, fitted_models, _, _ = p.train_and_compare_models(
        X_train, y_train, X_val, y_val, w_train, w_val, clusters_train
    )
    best_name, cal_results, _ = p.select_best_calibrated_model(
        fitted_models, X_train, y_train, X_val, y_val, w_train, w_val
    )
    method = cal_results["best_method"]
    cal_model = cal_results["results"][method]["model"]
    primary_proba = cal_model.predict_proba(X_test)[:, 1]

    ablation_features = p._columns_excluding_raw(final_features, ["m4", "m14", "m15", "m17"])
    spw = p._scale_pos_weight(y_train)
    import xgboost as xgb

    xgb_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=spw,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(
        train_enc[ablation_features],
        y_train,
        sample_weight=w_train.values,
    )
    _, sec_cal, _ = p.select_best_calibrated_model(
        {"xgboost": xgb_model},
        train_enc[ablation_features],
        y_train,
        val_enc[ablation_features],
        y_val,
        w_train,
        w_val,
        candidates=["xgboost"],
    )
    sec_model = sec_cal["results"][sec_cal["best_method"]]["model"]
    secondary_proba = sec_model.predict_proba(test_enc[ablation_features])[:, 1]

    val_probas = {
        "logistic_regression": fitted_models["logistic_regression"].predict_proba(X_val)[:, 1],
        "xgboost": fitted_models["xgboost"].predict_proba(X_val)[:, 1],
        "lightgbm": fitted_models["lightgbm"].predict_proba(X_val)[:, 1],
        "random_forest": fitted_models["random_forest"].predict_proba(X_val)[:, 1],
    }
    test_probas = {
        "primary_calibrated_xgb": primary_proba,
        "secondary_birth_time_xgb": secondary_proba,
    }
    return {
        "y_val": y_val,
        "w_val": w_val,
        "clusters_val": clusters_val.loc[y_val.index],
        "val_probas": val_probas,
        "y_test": y_test,
        "w_test": w_test,
        "clusters_test": clusters_test.loc[y_test.index],
        "test_probas": test_probas,
    }


def cluster_bootstrap_auc_diff(
    y_true: pd.Series,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    clusters: pd.Series,
    sample_weight: pd.Series,
    n_boot: int = 500,
    random_state: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(random_state)
    y = y_true.values.astype(int)
    w = sample_weight.values.astype(float)
    cl = clusters.astype(str)
    unique = cl.unique()
    diffs: list[float] = []
    for _ in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = cl.isin(sampled).values
        if len(np.unique(y[idx])) < 2:
            continue
        wa = w[idx]
        auc_a = roc_auc_score(y[idx], proba_a[idx], sample_weight=wa)
        auc_b = roc_auc_score(y[idx], proba_b[idx], sample_weight=wa)
        diffs.append(auc_a - auc_b)
    if not diffs:
        return {"diff": np.nan, "ci_low": np.nan, "ci_high": np.nan, "significant": np.nan}
    diffs_arr = np.asarray(diffs)
    ci_low, ci_high = np.quantile(diffs_arr, [0.025, 0.975])
    significant = bool(ci_low > 0 or ci_high < 0)
    return {
        "diff": float(np.mean(diffs_arr)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "significant": significant,
    }


def main() -> None:
    data = _prepare_splits()
    rows: list[dict] = []

    val_pairs = [
        ("XGBoost vs logistic regression", "xgboost", "logistic_regression"),
        ("XGBoost vs LightGBM", "xgboost", "lightgbm"),
        ("XGBoost vs random forest", "xgboost", "random_forest"),
    ]
    for label, a, b in val_pairs:
        stats = cluster_bootstrap_auc_diff(
            data["y_val"],
            data["val_probas"][a],
            data["val_probas"][b],
            data["clusters_val"],
            data["w_val"],
        )
        rows.append(
            {
                "split": "2017-18 validation",
                "comparison": label,
                "delta_roc_auc": stats["diff"],
                "ci_low": stats["ci_low"],
                "ci_high": stats["ci_high"],
                "non_overlapping_zero": stats["significant"],
            }
        )

    test_stats = cluster_bootstrap_auc_diff(
        data["y_test"],
        data["test_probas"]["primary_calibrated_xgb"],
        data["test_probas"]["secondary_birth_time_xgb"],
        data["clusters_test"],
        data["w_test"],
    )
    rows.append(
        {
            "split": "2022 locked test",
            "comparison": "Primary calibrated XGBoost vs secondary birth-time XGBoost",
            "delta_roc_auc": test_stats["diff"],
            "ci_low": test_stats["ci_low"],
            "ci_high": test_stats["ci_high"],
            "non_overlapping_zero": test_stats["significant"],
        }
    )

    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
