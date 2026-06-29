"""Run predictor sensitivity ablations, fairness mitigation, and CRSS comparison only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cmrs_pipeline import (  # noqa: E402
    OUTPUT_DIR,
    add_derived_columns,
    build_pca_exploratory_indices,
    coerce_numeric_features,
    compute_crss,
    create_target,
    crss_reference_stats,
    derive_crss_weights_external,
    encode_and_scale_splits,
    engineer_features_splits,
    extract_survey_design,
    fillna_train_median,
    hierarchical_impute,
    load_datasets,
    report_operating_points,
    run_sensitivity_ablation_battery,
    fairness_mitigation_analysis,
    compare_probability_vs_crss,
    verify_no_household_id_leakage,
    run_feature_selection,
    select_best_calibrated_model,
    select_model_features,
    _discretize_categorical_columns,
    STRICT_CATEGORICAL,
    CATEGORICAL_COLS,
    xgb,
    _scale_pos_weight,
)


def main() -> None:
    print("Loading and preprocessing data...")
    train_raw, val_raw, test_raw = load_datasets()
    train_raw = add_derived_columns(create_target(train_raw))
    val_raw = add_derived_columns(create_target(val_raw))
    test_raw = add_derived_columns(create_target(test_raw))
    train_design = extract_survey_design(train_raw, train_raw.index)
    val_design = extract_survey_design(val_raw, val_raw.index)
    test_design = extract_survey_design(test_raw, test_raw.index)

    features = select_model_features(train_raw)
    train_num = coerce_numeric_features(train_raw, features)
    val_num = coerce_numeric_features(val_raw, features)
    test_num = coerce_numeric_features(test_raw, features)
    cat_discrete = [c for c in features if c in STRICT_CATEGORICAL or c in CATEGORICAL_COLS]
    train_num = _discretize_categorical_columns(train_num, cat_discrete)
    val_num = _discretize_categorical_columns(val_num, cat_discrete)
    test_num = _discretize_categorical_columns(test_num, cat_discrete)
    train_imp, val_imp, _ = hierarchical_impute(train_num, val_num, features)
    _, test_imp, _ = hierarchical_impute(train_num, test_num, features)
    train_eng, val_eng, test_eng = engineer_features_splits(train_imp, val_imp, test_imp)
    train_enc, val_enc, test_enc, _ = encode_and_scale_splits(train_eng, val_eng, test_eng)
    train_enc, val_enc, test_enc = fillna_train_median(train_enc, val_enc, test_enc)

    y_train = train_raw.loc[train_enc.index, "target"]
    y_val = val_raw.loc[val_enc.index, "target"]
    y_test = test_raw.loc[test_enc.index, "target"]
    w_train = train_design["sample_weight"]
    w_val = val_design["sample_weight"]
    w_test = test_design["sample_weight"]

    print("Feature selection (once)...")
    final_features, _ = run_feature_selection(train_enc, y_train, w_train)
    X_train = train_enc[final_features]
    X_val = val_enc[final_features]
    X_test = test_enc[final_features]

    print("Training primary XGBoost + calibration...")
    spw = _scale_pos_weight(y_train)
    xgb_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=spw,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_train, y_train, sample_weight=w_train.values)
    _, cal_results, _ = select_best_calibrated_model(
        {"xgboost": xgb_model},
        X_train,
        y_train,
        X_val,
        y_val,
        w_train,
        w_val,
        candidates=["xgboost"],
    )
    cal_model = cal_results["results"][cal_results["best_method"]]["model"]
    cal_proba = cal_model.predict_proba(X_test)[:, 1]
    train_cal_proba = cal_model.predict_proba(X_train)[:, 1]
    val_cal_proba = cal_model.predict_proba(X_val)[:, 1]
    operating_points = report_operating_points(
        y_train.values, train_cal_proba, y_test.values, cal_proba, w_train.values, w_test.values
    )
    primary_roc = float(operating_points["discrimination"]["roc_auc_weighted"])
    primary_pr = float(operating_points["discrimination"]["pr_auc_weighted"])
    youden_thr = float(operating_points["thresholds"]["youden_train"])

    print("Sensitivity ablation battery...")
    sensitivity_df = run_sensitivity_ablation_battery(
        final_features,
        train_enc,
        val_enc,
        test_enc,
        y_train,
        y_val,
        y_test,
        w_train,
        w_val,
        w_test,
        primary_test_roc_auc=primary_roc,
        primary_test_pr_auc=primary_pr,
    )
    sensitivity_path = OUTPUT_DIR / "predictor_sensitivity_ablation.csv"
    sensitivity_df.to_csv(sensitivity_path, index=False)
    m4_path = OUTPUT_DIR / "m4_ablation_sensitivity.csv"
    sensitivity_df[
        (sensitivity_df["excluded"] == "")
        | (sensitivity_df["excluded"].str.contains("m4", na=False))
    ].to_csv(m4_path, index=False)

    print("Fairness mitigation...")
    mitigation_df = fairness_mitigation_analysis(
        val_raw.loc[val_enc.index],
        y_val,
        val_cal_proba,
        w_val,
        test_raw.loc[test_enc.index],
        y_test,
        cal_proba,
        w_test,
        youden_thr,
    )
    mitigation_path = OUTPUT_DIR / "fairness_mitigation_comparison.csv"
    mitigation_df.to_csv(mitigation_path, index=False)

    print("CRSS vs probability comparison...")
    train_latent, val_latent, _ = build_pca_exploratory_indices(train_imp, val_imp, y_train, w_train)
    _, test_latent, _ = build_pca_exploratory_indices(train_imp, test_imp, y_train, w_train)
    crss_derivation, _ = derive_crss_weights_external(
        val_cal_proba,
        val_latent["SVI_PCA_exploratory"],
        val_latent["HDS_PCA_exploratory"],
        y_val,
        w_val,
    )
    derived_weights = crss_derivation["weights"]
    crss_ref_stats = crss_reference_stats(
        val_cal_proba,
        val_latent["SVI_PCA_exploratory"],
        val_latent["HDS_PCA_exploratory"],
    )
    crss = compute_crss(
        cal_proba,
        test_latent["SVI_PCA_exploratory"],
        test_latent["HDS_PCA_exploratory"],
        weights=derived_weights,
        ref_stats=crss_ref_stats,
    )
    crss_vs_p = compare_probability_vs_crss(cal_proba, crss, y_test, w_test)
    crss_path = OUTPUT_DIR / "crss_vs_probability_stratification.csv"
    crss_vs_p.to_csv(crss_path, index=False)

    leakage = verify_no_household_id_leakage(final_features)
    summary = {
        "primary_roc_auc": primary_roc,
        "primary_pr_auc": primary_pr,
        "youden_threshold": youden_thr,
        "leakage_check": leakage,
        "sensitivity_path": str(sensitivity_path),
        "mitigation_path": str(mitigation_path),
        "crss_vs_p_path": str(crss_path),
        "sensitivity": sensitivity_df.to_dict(orient="records"),
        "fairness_mitigation": mitigation_df.to_dict(orient="records"),
        "crss_vs_probability": crss_vs_p.to_dict(orient="records"),
    }
    out_json = OUTPUT_DIR / "sensitivity_battery_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {sensitivity_path}, {mitigation_path}, {crss_path}")


if __name__ == "__main__":
    main()
