"""
Pilot: compare proposed enhancements on honest temporal split.
Train: BDHS 2014 + 2017-18 (pooled) | Test: BDHS 2022 (BDKR81FL.DTA).
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
import xgboost as xgb

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cmrs_pipeline as p  # noqa: E402

OUT = ROOT / "outputs" / "enhancement_pilot_results.csv"

GEO_EXTRA = ["v023", "v024"]
HEALTH_EXTRA = ["m4", "m17", "h22", "m13"]


def survival_times(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Event=U5M; duration=age at death (b7) or age at interview (v008-b3)."""
    v008 = pd.to_numeric(df["v008"], errors="coerce")
    b3 = pd.to_numeric(df["b3"], errors="coerce")
    b7 = pd.to_numeric(df["b7"], errors="coerce")
    age_int = (v008 - b3).clip(lower=0, upper=60)
    dead = pd.to_numeric(df["b5"], errors="coerce") == 0
    duration = np.where(dead, b7, age_int)
    duration = pd.Series(duration, index=df.index).astype(float)
    event = p.create_target(df)["target"].astype(int)
    return duration, event


def prepare_extended_features(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    extra_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    train_raw = p.add_derived_columns(p.create_target(train_raw))
    test_raw = p.add_derived_columns(p.create_target(test_raw))
    train_design = p.extract_survey_design(train_raw, train_raw.index)
    test_design = p.extract_survey_design(test_raw, test_raw.index)

    base_feats = p.select_model_features(train_raw)
    all_feats = sorted(set(base_feats + [c for c in extra_cols if c in train_raw.columns]))
    train_num = p.coerce_numeric_features(train_raw, all_feats)
    test_num = p.coerce_numeric_features(test_raw, all_feats)
    train_imp, test_imp, _ = p.hierarchical_impute(train_num, test_num, all_feats)
    train_eng, test_eng = p.engineer_features(train_imp, test_imp)

    # geographic interactions
    if "v025" in train_eng.columns and "v024" in train_eng.columns:
        train_eng["res_x_region"] = train_eng["v025"] * train_eng["v024"]
        test_eng["res_x_region"] = test_eng["v025"] * test_eng["v024"]

    train_enc, test_enc, _ = p.encode_and_scale(train_eng, test_eng)
    y_train = train_raw.loc[train_enc.index, "target"]
    y_test = test_raw.loc[test_enc.index, "target"]
    w_train = train_design["sample_weight"]
    w_test = test_design["sample_weight"]

    # reuse baseline feature selection pool then add extras present
    final_base, _ = p.run_feature_selection(train_enc, y_train, w_train)
    extra_present = [c for c in train_enc.columns if c.startswith(("v023_", "v024_", "res_x_region"))]
    health_present = [c for c in HEALTH_EXTRA if c in train_enc.columns]
    for c in health_present:
        if c in train_enc.columns and c not in final_base:
            extra_present.append(c)
    features = list(dict.fromkeys(list(final_base) + extra_present))

    X_train = train_enc[features].copy()
    X_test = test_enc.reindex(columns=features, fill_value=0.0).copy()
    if X_train.isna().any().any():
        imp = SimpleImputer(strategy="median")
        X_train = pd.DataFrame(imp.fit_transform(X_train), columns=features, index=X_train.index)
        X_test = pd.DataFrame(imp.transform(X_test), columns=features, index=X_test.index)

    return X_train, X_test, y_train, y_test, w_train, w_test


def metrics(y, proba, w) -> dict[str, float]:
    wv = w.values
    return {
        "roc_auc": roc_auc_score(y, proba, sample_weight=wv),
        "pr_auc": average_precision_score(y, proba, sample_weight=wv),
        "brier": brier_score_loss(y, proba, sample_weight=wv),
    }


def fit_logistic(X_train, y_train, w_train, X_test, y_test, w_test) -> dict[str, float]:
    m = LogisticRegression(max_iter=3000, random_state=42)
    m.fit(X_train, y_train, sample_weight=w_train.values)
    proba = m.predict_proba(X_test)[:, 1]
    return metrics(y_test, proba, w_test)


def fit_calibrated_xgb(X_train, y_train, w_train, X_test, y_test, w_test) -> dict[str, float]:
    spw = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    base = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        scale_pos_weight=float(spw), eval_metric="logloss", random_state=42, n_jobs=-1,
    )
    base.fit(X_train, y_train, sample_weight=w_train.values)
    cal = CalibratedClassifierCV(base, method="sigmoid", cv=2)
    cal.fit(X_train, y_train, sample_weight=w_train.values)
    proba = cal.predict_proba(X_test)[:, 1]
    return metrics(y_test, proba, w_test)


def fit_cox_survival(train_raw: pd.DataFrame, test_raw: pd.DataFrame) -> dict[str, float]:
    try:
        from lifelines import CoxPHFitter
    except ImportError:
        return {"roc_auc": np.nan, "pr_auc": np.nan, "brier": np.nan, "note": "lifelines not installed"}

    train_raw = p.add_derived_columns(p.create_target(train_raw))
    test_raw = p.add_derived_columns(p.create_target(test_raw))
    w_train = p.extract_survey_design(train_raw, train_raw.index)["sample_weight"]
    w_test = p.extract_survey_design(test_raw, test_raw.index)["sample_weight"]

    feats = [c for c in ["v190", "v106", "v025", "h31", "h11", "m14", "bord", "v201"] if c in train_raw.columns]
    tr = train_raw[feats].copy()
    te = test_raw[feats].copy()
    imp = SimpleImputer(strategy="median")
    tr = pd.DataFrame(imp.fit_transform(tr), columns=feats, index=tr.index)
    te = pd.DataFrame(imp.transform(te), columns=feats, index=te.index)

    dur_tr, ev_tr = survival_times(train_raw)
    dur_te, ev_te = survival_times(test_raw)
    tr_df = tr.assign(duration=dur_tr.values, event=ev_tr.values, wt=w_train.values)
    te_df = te.assign(duration=dur_te.values, event=ev_te.values)

    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(tr_df, duration_col="duration", event_col="event", weights_col="wt", show_progress=False)
    surv = cph.predict_survival_function(te_df[feats], times=[60]).T.iloc[:, 0].values
    proba = 1.0 - surv
    proba = np.clip(proba, 0, 1)
    y_test = test_raw["target"]
    return metrics(y_test, proba, w_test)


def pooled_train_metrics() -> dict[str, str]:
    """2014+2017-18 pooled training requires a future test wave (2022) — not runnable without file."""
    return {
        "scenario": "train_2014_2017_18_test_2022",
        "status": "BLOCKED",
        "reason": "BDHS 2022 KR file (e.g. BDKR8*FL.DTA) not in data/",
    }


def main() -> None:
    train_raw, test_raw = p.load_train_test_datasets()
    rows: list[dict] = []

    # 1 baseline
    X_tr, X_te, y_tr, y_te, w_tr, w_te = prepare_extended_features(train_raw, test_raw, [])
    m = fit_logistic(X_tr, y_tr, w_tr, X_te, y_te, w_te)
    rows.append({"scenario": "baseline_logistic_15feat", **m})

    # 2 geographic
    X_tr, X_te, y_tr, y_te, w_tr, w_te = prepare_extended_features(train_raw, test_raw, GEO_EXTRA)
    m = fit_logistic(X_tr, y_tr, w_tr, X_te, y_te, w_te)
    rows.append({"scenario": "logistic_plus_geo", **m, "n_features": X_tr.shape[1]})

    # 3 health services
    X_tr, X_te, y_tr, y_te, w_tr, w_te = prepare_extended_features(
        train_raw, test_raw, GEO_EXTRA + HEALTH_EXTRA
    )
    m = fit_logistic(X_tr, y_tr, w_tr, X_te, y_te, w_te)
    rows.append({"scenario": "logistic_plus_geo_health", **m, "n_features": X_tr.shape[1]})

    # 4 calibrated xgb (baseline features)
    X_tr, X_te, y_tr, y_te, w_tr, w_te = prepare_extended_features(train_raw, test_raw, [])
    m = fit_calibrated_xgb(X_tr, y_tr, w_tr, X_te, y_te, w_te)
    rows.append({"scenario": "calibrated_xgb_baseline_feats", **m})

    # 5 calibrated xgb all extensions
    X_tr2, X_te2, y_tr2, y_te2, w_tr2, w_te2 = prepare_extended_features(
        train_raw, test_raw, GEO_EXTRA + HEALTH_EXTRA
    )
    m = fit_calibrated_xgb(X_tr2, y_tr2, w_tr2, X_te2, y_te2, w_te2)
    rows.append({"scenario": "calibrated_xgb_plus_geo_health", **m, "n_features": X_tr2.shape[1]})

    # 6 Cox survival
    m = fit_cox_survival(train_raw, test_raw)
    rows.append({"scenario": "cox_ph_survival", **m})

    # 7 multi-wave note
    rows.append(pooled_train_metrics())

    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
