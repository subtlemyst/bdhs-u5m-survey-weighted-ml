"""Compute CRSS tier mortality rates with Wilson and cluster-bootstrap CIs."""
from __future__ import annotations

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
    crss_tier_summary_with_ci,
    derive_crss_weights_external,
    encode_and_scale_splits,
    engineer_features_splits,
    extract_survey_design,
    fillna_train_median,
    hierarchical_impute,
    load_datasets,
    run_feature_selection,
    select_best_calibrated_model,
    select_model_features,
    _discretize_categorical_columns,
    _scale_pos_weight,
    STRICT_CATEGORICAL,
    CATEGORICAL_COLS,
    xgb,
)


def main() -> None:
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
    clusters_test = test_design["cluster"].loc[test_enc.index]

    final_features, _ = run_feature_selection(train_enc, y_train, w_train)
    X_train = train_enc[final_features]
    X_val = val_enc[final_features]
    X_test = test_enc[final_features]

    spw = _scale_pos_weight(y_train)
    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        scale_pos_weight=spw, eval_metric="logloss", random_state=42, n_jobs=-1,
    )
    model.fit(X_train, y_train, sample_weight=w_train.values)
    _, cal_results, _ = select_best_calibrated_model(
        {"xgboost": model}, X_train, y_train, X_val, y_val, w_train, w_val, candidates=["xgboost"]
    )
    cal_model = cal_results["results"][cal_results["best_method"]]["model"]
    val_proba = cal_model.predict_proba(X_val)[:, 1]
    test_proba = cal_model.predict_proba(X_test)[:, 1]

    train_latent, val_latent, _ = build_pca_exploratory_indices(train_imp, val_imp, y_train, w_train)
    _, test_latent, _ = build_pca_exploratory_indices(train_imp, test_imp, y_train, w_train)
    crss_derivation, _ = derive_crss_weights_external(
        val_proba, val_latent["SVI_PCA_exploratory"], val_latent["HDS_PCA_exploratory"], y_val, w_val
    )
    ref_stats = crss_reference_stats(
        val_proba, val_latent["SVI_PCA_exploratory"], val_latent["HDS_PCA_exploratory"]
    )
    crss = compute_crss(
        test_proba,
        test_latent["SVI_PCA_exploratory"],
        test_latent["HDS_PCA_exploratory"],
        weights=crss_derivation["weights"],
        ref_stats=ref_stats,
    )

    tier_ci = crss_tier_summary_with_ci(crss, y_test, clusters_test, w_test)
    out = OUTPUT_DIR / "crss_tier_summary_with_ci.csv"
    tier_ci.to_csv(out, index=False)
    print(tier_ci.to_string(index=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
