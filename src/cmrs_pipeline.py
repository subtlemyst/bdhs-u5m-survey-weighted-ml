"""
Explainable Temporal Risk Modeling of Under-5 Mortality — BDHS multi-wave.

Train: BDHS 2014 | Validation: BDHS 2017-18 | Test: BDHS 2022 (locked holdout).

Survey-epidemiology corrections:
- No synthetic resampling (SMOTE removed); cost-sensitive learning only
- DHS sampling weights (v005) in all supervised fits
- PCA latent domain indices (not SHAP-fed-back into modeling)
- SHAP reserved for post-hoc interpretation (Phase 11) via XGBoost explainer
- Cluster-aware GroupKFold evaluation (v021, wave-prefixed when pooled)
"""

from __future__ import annotations

import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import xgboost as xgb
from boruta import BorutaPy
from lightgbm import LGBMClassifier
from scipy.spatial.distance import jensenshannon
from scipy.stats import norm, pearsonr, wasserstein_distance
from sklearn.linear_model import LinearRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

UNKNOWN_LABEL = "__unknown__"
CATEGORICAL_COLS = ["v025", "v106", "v190", "m3a", "v023", "v024"]
ORDINAL_TARGET_ENCODE_COLS = ["v106", "v190"]  # for exploratory PCA only
INTERACTION_COLS = ["edu_x_wealth", "bord_x_parity", "res_x_region"]

# DHS KR wave files (Bangladesh)
WAVE_FILES = {
    "2014": "BDKR72FL.DTA",
    "2017-18": "BDKR7RFL.DTA",
    "2022": "BDKR81FL.DTA",
}
TRAIN_WAVE = "2014"
VAL_WAVE = "2017-18"
TEST_WAVE = "2022"
TRAIN_WAVES = (TRAIN_WAVE,)  # backward-compatible alias

# Raw predictors that must survive feature selection (epidemiological core set)
MANDATORY_RAW_FEATURES = [
    "v012", "birth_interval", "bord", "v201", "v212", "prior_u5_sibling",
    "v025", "v106", "v190", "v023", "v024",
    "m14", "m3a", "m15", "m4", "m17", "h22",
    "h11", "h31", "edu_x_wealth", "bord_x_parity", "res_x_region",
]
# Single-column core predictors — never dropped when present (mother/child, WASH, HDS)
SINGLE_COLUMN_MANDATORY = [
    "v012", "birth_interval", "bord", "v201", "v212", "prior_u5_sibling",
    "m14", "m3a", "m15", "m4", "m17", "h22", "h11", "h31",
    "edu_x_wealth", "bord_x_parity", "res_x_region", "v025",
]
MAX_MODEL_FEATURES = 30

# Composite Risk Stratification Score (CRSS) — formerly CMRS
CRSS_DEFAULT_WEIGHTS = {"P": 0.60, "SVI": 0.25, "HDS": 0.15}
CRSS_PRIOR_SPECS: dict[str, tuple[float, float, float]] = {
    "default": (0.60, 0.25, 0.15),
    "balanced": (0.50, 0.30, 0.20),
    "prob_heavy": (0.70, 0.20, 0.10),
    "hds_heavy": (0.60, 0.15, 0.25),
}
CRSS_FORMULA = (
    f"z({CRSS_DEFAULT_WEIGHTS['P']:.2f}·P + "
    f"{CRSS_DEFAULT_WEIGHTS['SVI']:.2f}·SVI_exploratory + "
    f"{CRSS_DEFAULT_WEIGHTS['HDS']:.2f}·HDS_exploratory) → 0–100"
)

EVALUATION_NOTE = (
    "Primary evaluation uses DHS sampling weights (v005) for population-level inference. "
    "Discrimination (ROC-AUC, PR-AUC) is threshold-independent. Classification metrics "
    "(sensitivity, specificity, PPV, NPV, F1) are reported at default (0.50) and "
    "train-fitted optimized thresholds (Youden; prevalence-matched) to avoid "
    "misinterpretation under low U5M prevalence."
)

# Survey design columns (never used as predictors)
SURVEY_COLS = ["v005", "v021", "v022", "v023", "v024"]

# Domain feature definitions (Phase 3)
MATERNAL_FEATURES = ["v012", "v212"]
SVI_FEATURES = ["v190", "v106", "v025", "v023", "v024"]
HDS_FEATURES = ["m14", "m3a", "m15", "m4", "m17", "h22"]
BRI_FEATURES = ["bord", "v201", "birth_interval", "prior_u5_sibling"]

EXTRA_CANDIDATES = [
    "v012", "v130", "v131", "v157", "v159", "v161", "v166",
    "m13", "m18", "m57", "m60", "h11", "h12", "h21", "h31",
]

ALL_FEATURES = sorted(
    set(SVI_FEATURES + HDS_FEATURES + BRI_FEATURES + MATERNAL_FEATURES + EXTRA_CANDIDATES)
)
DOMAIN_MAP = {
    "SVI": SVI_FEATURES,
    "HDS": HDS_FEATURES,
    "BRI": BRI_FEATURES,
    "MATERNAL": MATERNAL_FEATURES,
}

DEPLOYMENT_TIME_FEATURES = sorted(
    set(SVI_FEATURES + HDS_FEATURES + BRI_FEATURES + MATERNAL_FEATURES + INTERACTION_COLS + ["h11", "h31"])
)

# Theory-driven DAG for consistency checks (not causal discovery)
CAUSAL_DAG = {
    "v106": ["target"],
    "v190": ["target"],
    "m14": ["target"],
    "m3a": ["target"],
    "m15": ["target"],
    "v025": ["v190", "m14", "target"],
    "v212": ["target"],
    "bord": ["target"],
}
# Adjustment sets for partial association / conditional independence tests
DAG_ADJUSTMENT_SETS: dict[str, list[str]] = {
    "v106": [],
    "v190": ["v025"],
    "m14": ["v025"],
    "m15": [],
    "m3a": [],
    "v025": ["v190", "m14"],
    "v212": ["v106", "v190"],
    "bord": ["v201"],
}


# =============================================================================
# PHASE 1 — DATA LOADING & TEMPORAL SETUP
# =============================================================================
def load_wave(data_dir: Path, wave: str) -> pd.DataFrame:
    """Load one BDHS KR wave and tag with survey_wave."""
    fname = WAVE_FILES[wave]
    df = pd.read_stata(data_dir / fname, convert_categoricals=False)
    df["survey_wave"] = wave
    return df


def load_datasets(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Temporal train / validation / test split:
    2014 (fit), 2017-18 (model & calibration selection), 2022 (locked final test).
    """
    train_df = load_wave(data_dir, TRAIN_WAVE)
    val_df = load_wave(data_dir, VAL_WAVE)
    test_df = load_wave(data_dir, TEST_WAVE)
    return train_df, val_df, test_df


def load_train_test_datasets(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Legacy helper: train + validation merged for scripts expecting two cohorts."""
    train_df, val_df, test_df = load_datasets(data_dir)
    return pd.concat([train_df, val_df], ignore_index=True), test_df


def wave_cluster_ids(df: pd.DataFrame, index: pd.Index) -> pd.Series | None:
    """Prefix PSU with survey wave so pooled clusters are unique."""
    sub = df.loc[index]
    if "v021" not in sub.columns:
        return None
    wave = sub["survey_wave"].astype(str) if "survey_wave" in sub.columns else "unknown"
    return wave + "_" + sub["v021"].fillna("UNKNOWN").astype(str)


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Under-5 mortality: died before age 60 months.
    DHS: b5=0 (dead), b7=age at death in months (completed months).
    """
    out = df.copy()
    b5 = pd.to_numeric(out["b5"], errors="coerce")
    b7 = pd.to_numeric(out.get("b7"), errors="coerce")
    dead = b5 == 0
    u5_dead = dead & (b7 < 60)
    out["target"] = u5_dead.astype(int)
    out["child_dead_any_age"] = dead.astype(int)
    out["excluded_post_u5_death"] = (dead & ~u5_dead).astype(int)
    return out


def add_mother_child_features(df: pd.DataFrame) -> pd.DataFrame:
    """Prior under-five sibling death in the same household (caseid)."""
    out = df.copy()
    if "caseid" not in out.columns or "bord" not in out.columns or "target" not in out.columns:
        out["prior_u5_sibling"] = 0
        return out
    out = out.sort_values(["caseid", "bord"])
    flags: list[float] = []
    for _, grp in out.groupby("caseid", sort=False):
        deaths = grp["target"].values.astype(int)
        for i in range(len(grp)):
            flags.append(float(deaths[:i].sum() > 0))
    out["prior_u5_sibling"] = flags
    return out


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["birth_interval"] = pd.to_numeric(out.get("b11"), errors="coerce")
    out = add_mother_child_features(out)
    return out


def extract_survey_design(df: pd.DataFrame, index: pd.Index) -> dict[str, pd.Series]:
    """DHS sampling weight, cluster (PSU), and stratum — for inference, not prediction."""
    sub = df.loc[index]
    weights = pd.to_numeric(sub["v005"], errors="coerce").fillna(1.0).clip(lower=1e-6)
    weights = weights / weights.mean()
    out: dict[str, pd.Series] = {"sample_weight": weights}
    if "v021" in sub.columns:
        out["cluster"] = sub["v021"].fillna("UNKNOWN").astype(str)
    if "v022" in sub.columns:
        out["stratum"] = sub["v022"].fillna("UNKNOWN").astype(str)
    return out


def survey_design_inference_note() -> str:
    """Document use of v005/v021/v022 for survey-appropriate inference."""
    return (
        "Prediction models use v005 sample weights at fit time. Population-level evaluation "
        "metrics are weighted by v005. Uncertainty uses PSU cluster bootstrap and a two-stage "
        "stratum-then-cluster bootstrap (v022, v021), plus Taylor-linearized cluster SE for "
        "weighted proportions. Full Taylor linearization for ROC-AUC would require specialized "
        "survey software; stratum-cluster bootstrap is our primary design-aware discrimination CI."
    )


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    clusters: pd.Series,
    statistic: str = "roc_auc",
    sample_weight: np.ndarray | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> dict[str, float]:
    """Cluster-bootstrap CI (PSU v021) for survey-weighted ROC-AUC or PR-AUC."""
    rng = np.random.default_rng(random_state)
    unique_clusters = clusters.unique()
    scores = []
    w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    for _ in range(n_boot):
        sampled = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
        idx = clusters.isin(sampled).values
        if len(np.unique(y_true[idx])) < 2:
            continue
        w_idx = None if w is None else w[idx]
        if statistic == "pr_auc":
            scores.append(average_precision_score(y_true[idx], y_score[idx], sample_weight=w_idx))
        else:
            scores.append(roc_auc_score(y_true[idx], y_score[idx], sample_weight=w_idx))
    if not scores:
        return {"statistic": statistic, "ci_low": np.nan, "ci_high": np.nan, "mean": np.nan}
    lo = float(np.quantile(scores, alpha / 2))
    hi = float(np.quantile(scores, 1 - alpha / 2))
    return {"statistic": statistic, "ci_low": lo, "ci_high": hi, "mean": float(np.mean(scores))}


def stratum_cluster_bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    clusters: pd.Series,
    strata: pd.Series,
    statistic: str = "roc_auc",
    sample_weight: np.ndarray | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> dict[str, float]:
    """
    Two-stage design bootstrap: resample strata (v022), then PSUs (v021) within strata.
    Closer to DHS stratified cluster sampling than PSU-only bootstrap.
    """
    rng = np.random.default_rng(random_state)
    frame = pd.DataFrame(
        {
            "y": np.asarray(y_true),
            "score": np.asarray(y_score),
            "cluster": clusters.astype(str).values,
            "stratum": strata.astype(str).values,
        }
    )
    if sample_weight is not None:
        frame["w"] = np.asarray(sample_weight, dtype=float)
    unique_strata = frame["stratum"].unique()
    scores: list[float] = []
    for _ in range(n_boot):
        sampled_strata = rng.choice(unique_strata, size=len(unique_strata), replace=True)
        parts: list[pd.DataFrame] = []
        for st in sampled_strata:
            st_frame = frame[frame["stratum"] == st]
            if st_frame.empty:
                continue
            cls = st_frame["cluster"].unique()
            sampled_cls = rng.choice(cls, size=len(cls), replace=True)
            for cl in sampled_cls:
                parts.append(st_frame[st_frame["cluster"] == cl])
        if not parts:
            continue
        boot = pd.concat(parts, ignore_index=True)
        if boot["y"].nunique() < 2:
            continue
        w_boot = boot["w"].values if "w" in boot.columns else None
        if statistic == "pr_auc":
            scores.append(average_precision_score(boot["y"], boot["score"], sample_weight=w_boot))
        else:
            scores.append(roc_auc_score(boot["y"], boot["score"], sample_weight=w_boot))
    if not scores:
        return {"statistic": statistic, "ci_low": np.nan, "ci_high": np.nan, "mean": np.nan}
    lo = float(np.quantile(scores, alpha / 2))
    hi = float(np.quantile(scores, 1 - alpha / 2))
    return {
        "statistic": statistic,
        "ci_low": lo,
        "ci_high": hi,
        "mean": float(np.mean(scores)),
        "method": "stratum_cluster_bootstrap",
    }


def taylor_linearized_weighted_proportion_se(
    y_true: np.ndarray,
    sample_weight: np.ndarray,
    clusters: pd.Series,
) -> dict[str, float]:
    """
    Ultimate-cluster Taylor linearization for a weighted proportion (Horvitz-Thompson style).
    Provides design-aware SE for prevalence / calibration targets.
    """
    y = np.asarray(y_true, dtype=float)
    w = np.asarray(sample_weight, dtype=float)
    w = w / w.sum()
    p_hat = float(np.average(y, weights=w))
    W = w.sum()
    cluster_residuals: list[float] = []
    cl_series = clusters.astype(str)
    for cl in cl_series.unique():
        mask = (cl_series == cl).values
        cluster_residuals.append(float(np.sum(w[mask] * (y[mask] - p_hat))))
    t = np.asarray(cluster_residuals, dtype=float)
    n_cl = max(len(t), 1)
    var = (n_cl / max(n_cl - 1, 1)) * float(np.sum(t**2)) / (W**2 + 1e-12)
    se = float(np.sqrt(max(var, 0.0)))
    return {
        "estimate": p_hat,
        "se": se,
        "ci_low": p_hat - 1.96 * se,
        "ci_high": p_hat + 1.96 * se,
        "method": "taylor_linearized_cluster",
    }


def sanitize_clusters(clusters: pd.Series | None, n_splits: int = 5) -> tuple[pd.Series | None, int]:
    """Ensure GroupKFold-safe cluster labels."""
    if clusters is None:
        return None, n_splits
    clean = clusters.fillna("UNKNOWN").astype(str)
    n_unique = clean.nunique()
    if n_unique < 2:
        return None, n_splits
    effective_splits = min(n_splits, n_unique)
    return clean, effective_splits


def profile_dataset(df: pd.DataFrame, name: str) -> pd.DataFrame:
    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_pct": (df.isna().mean() * 100).round(2),
            "n_unique": df.nunique(dropna=True),
        }
    )
    summary["dataset"] = name
    return summary


def mortality_rate(df: pd.DataFrame, weights: pd.Series | None = None) -> float:
    if weights is not None:
        return float(np.average(df["target"], weights=weights))
    return float(df["target"].mean())


def plot_target_distribution(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, df, title in zip(
        axes,
        [train_df, val_df, test_df],
        [f"BDHS {TRAIN_WAVE} (Train)", f"BDHS {VAL_WAVE} (Validation)", f"BDHS {TEST_WAVE} (Test)"],
    ):
        counts = df["target"].value_counts().sort_index()
        sns.barplot(
            x=counts.index.map({0: "Survived", 1: "Died"}),
            y=counts.values,
            ax=ax,
            palette=["#2ecc71", "#e74c3c"],
        )
        ax.set_title(f"{title}\nUnder-5 mortality: {df['target'].mean():.2%}")
        ax.set_ylabel("Count")
    plt.tight_layout()
    path = OUTPUT_DIR / "phase1_target_distribution.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


# =============================================================================
# PHASE 2 — DATA CLEANING & PREPROCESSING
# =============================================================================
def select_model_features(df: pd.DataFrame) -> list[str]:
    return [c for c in ALL_FEATURES if c in df.columns]


def coerce_numeric_features(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in features:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


DOMAIN_PROTECTED = set(SVI_FEATURES + HDS_FEATURES + BRI_FEATURES + MATERNAL_FEATURES)
STRICT_CATEGORICAL = set(CATEGORICAL_COLS + ["m17", "h22", "m4", "m13"])


def _discretize_categorical_columns(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Round survey code variables before imputation to prevent KNN fractional categories."""
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round()
    return out


def hierarchical_impute(
    train: pd.DataFrame, test: pd.DataFrame, features: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train_imp = train[features].copy()
    test_imp = test[features].copy()
    drop_cols: list[str] = []
    knn_cols: list[str] = []
    simple_cols: list[str] = []

    for col in features:
        miss = train_imp[col].isna().mean()
        if col in STRICT_CATEGORICAL:
            if 0 < miss < 1.0:
                simple_cols.append(col)
            continue
        if miss >= 0.20 and col not in DOMAIN_PROTECTED:
            drop_cols.append(col)
        elif miss >= 0.05 or (col in DOMAIN_PROTECTED and miss > 0):
            knn_cols.append(col)
        elif 0 < miss < 0.05:
            simple_cols.append(col)

    if knn_cols:
        knn = KNNImputer(n_neighbors=5)
        train_imp[knn_cols] = knn.fit_transform(train_imp[knn_cols])
        test_imp[knn_cols] = knn.transform(test_imp[knn_cols])

    for col in simple_cols:
        strategy = "median" if train_imp[col].dtype.kind in "biufc" else "most_frequent"
        imputer = SimpleImputer(strategy=strategy)
        train_imp[col] = imputer.fit_transform(train_imp[[col]]).ravel()
        test_imp[col] = imputer.transform(test_imp[[col]]).ravel()

    kept = [c for c in features if c not in drop_cols]
    return train_imp[kept], test_imp[kept], drop_cols


def detect_outliers_iqr(series: pd.Series, factor: float = 1.5) -> pd.Series:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return (series < q1 - factor * iqr) | (series > q3 + factor * iqr)


def plot_outlier_boxplots(train: pd.DataFrame, features: list[str]) -> Path:
    cols = [c for c in ["v012", "birth_interval", "v201"] if c in train.columns]
    if not cols:
        cols = [c for c in features[:3] if c in train.columns]
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 4))
    if len(cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, cols):
        sns.boxplot(y=train[col], ax=ax, color="#3498db")
        ax.set_title(f"IQR outliers: {col}")
    plt.tight_layout()
    path = OUTPUT_DIR / "phase2_outlier_boxplots.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def _one_hot_train_only(
    col: str, train: pd.Series, test: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Train-only one-hot encoding; unseen test levels → all-zero + unknown indicator."""
    train_str = train.astype(str)
    test_str = test.astype(str)
    categories = sorted(train_str.unique())

    tr = pd.get_dummies(train_str, prefix=col, dtype=float)
    te = pd.get_dummies(test_str, prefix=col, dtype=float)

    for cat in categories:
        dummy = f"{col}_{cat}"
        if dummy not in tr.columns:
            tr[dummy] = 0.0
        if dummy not in te.columns:
            te[dummy] = 0.0

    tr = tr[[c for c in tr.columns if c.startswith(f"{col}_")]]
    col_order = list(tr.columns)
    te = te.reindex(columns=col_order, fill_value=0.0)

    unknown_col = f"{col}_{UNKNOWN_LABEL}"
    unseen = ~test_str.isin([str(c) for c in categories])
    tr[unknown_col] = 0.0
    te[unknown_col] = unseen.astype(float).values

    meta = {
        "method": "one_hot_train_only",
        "categories": categories,
        "columns": list(tr.columns),
        "n_unknown_test": int(unseen.sum()),
    }
    return tr, te, meta


def _weighted_target_encode(
    train_s: pd.Series,
    test_s: pd.Series,
    y_train: pd.Series,
    sample_weight: pd.Series,
    smoothing: float = 20.0,
) -> tuple[pd.Series, pd.Series, dict[str, Any]]:
    """Survey-weighted target encoding (train-fit only; unseen → global weighted mean)."""
    train_str = train_s.astype(str)
    test_str = test_s.astype(str)
    w = sample_weight.values.astype(float)
    y = y_train.values.astype(float)
    global_mean = float(np.average(y, weights=w))

    mapping: dict[str, float] = {}
    for cat in train_str.unique():
        mask = (train_str == cat).values
        cnt = mask.sum()
        cat_mean = float(np.average(y[mask], weights=w[mask]))
        mapping[str(cat)] = (cat_mean * cnt + global_mean * smoothing) / (cnt + smoothing)

    train_enc = train_str.map(mapping).astype(float)
    test_enc = test_str.map(lambda x: mapping.get(x, global_mean)).astype(float)
    n_unseen = int((~test_str.isin(mapping.keys())).sum())
    return train_enc, test_enc, {"method": "weighted_target_encode", "n_unknown_test": n_unseen, "global_mean": global_mean}


def encode_and_scale(
    train: pd.DataFrame,
    test: pd.DataFrame,
    categorical: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Temporal-safe preprocessing for ML features:
    - Categorical → one-hot (train categories only + unknown indicator)
    - Continuous → train-only StandardScaler
    """
    categorical = categorical or CATEGORICAL_COLS
    cat_present = [c for c in categorical if c in train.columns]
    train_parts = [train.drop(columns=cat_present, errors="ignore")]
    test_parts = [test.drop(columns=cat_present, errors="ignore")]
    encoders: dict[str, Any] = {}

    for col in cat_present:
        tr_oh, te_oh, meta = _one_hot_train_only(col, train[col], test[col])
        train_parts.append(tr_oh)
        test_parts.append(te_oh)
        encoders[col] = meta

    train_enc = pd.concat(train_parts, axis=1)
    test_enc = pd.concat(test_parts, axis=1)

    continuous_cols = [c for c in train_enc.columns if not any(c.startswith(f"{cat}_") for cat in cat_present)]
    scaler_std = StandardScaler()
    if continuous_cols:
        train_enc[continuous_cols] = scaler_std.fit_transform(train_enc[continuous_cols])
        test_enc[continuous_cols] = scaler_std.transform(test_enc[continuous_cols])

    artifacts = {
        "encoders": encoders,
        "scaler_std": scaler_std,
        "categorical_cols": cat_present,
        "continuous_cols": continuous_cols,
        "encoding_method": "one_hot_train_only",
    }
    return train_enc, test_enc, artifacts


def encode_and_scale_splits(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    categorical: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Train-only encoding/scaling applied consistently to validation and test splits."""
    categorical = categorical or CATEGORICAL_COLS
    cat_present = [c for c in categorical if c in train.columns]
    train_parts = [train.drop(columns=cat_present, errors="ignore")]
    val_parts = [val.drop(columns=cat_present, errors="ignore")]
    test_parts = [test.drop(columns=cat_present, errors="ignore")]
    encoders: dict[str, Any] = {}

    for col in cat_present:
        tr_oh, va_oh, meta = _one_hot_train_only(col, train[col], val[col])
        _, te_oh, _ = _one_hot_train_only(col, train[col], test[col])
        train_parts.append(tr_oh)
        val_parts.append(va_oh)
        test_parts.append(te_oh)
        encoders[col] = meta

    train_enc = pd.concat(train_parts, axis=1)
    val_enc = pd.concat(val_parts, axis=1)
    test_enc = pd.concat(test_parts, axis=1)

    continuous_cols = [c for c in train_enc.columns if not any(c.startswith(f"{cat}_") for cat in cat_present)]
    scaler_std = StandardScaler()
    if continuous_cols:
        train_enc[continuous_cols] = scaler_std.fit_transform(train_enc[continuous_cols])
        val_enc[continuous_cols] = scaler_std.transform(val_enc[continuous_cols])
        test_enc[continuous_cols] = scaler_std.transform(test_enc[continuous_cols])

    artifacts = {
        "encoders": encoders,
        "scaler_std": scaler_std,
        "categorical_cols": cat_present,
        "continuous_cols": continuous_cols,
        "encoding_method": "one_hot_train_only",
    }
    return train_enc, val_enc, test_enc, artifacts


def fillna_train_median(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Median imputation fit on train only; preserves column count and dtypes."""
    train_f = train.copy()
    val_f = val.reindex(columns=train.columns).copy()
    test_f = test.reindex(columns=train.columns).copy()
    for col in train_f.columns:
        med = train_f[col].median()
        if pd.isna(med):
            med = 0.0
        train_f[col] = train_f[col].fillna(med)
        val_f[col] = val_f[col].fillna(med)
        test_f[col] = test_f[col].fillna(med)
    return train_f, val_f, test_f


def engineer_features_splits(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tr, va = engineer_features(train, val)
    _, te = engineer_features(train, test)
    return tr, va, te


# =============================================================================
# PHASE 3 — FEATURE STRUCTURING
# =============================================================================
def build_domain_structure() -> dict[str, list[str]]:
    return {k: v.copy() for k, v in DOMAIN_MAP.items()}


# =============================================================================
# PHASE 4 — FEATURE ENGINEERING (model features only; no latent indices here)
# =============================================================================
def engineer_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr, te = train.copy(), test.copy()
    if "v106" in tr.columns and "v190" in tr.columns:
        tr["edu_x_wealth"] = tr["v106"] * tr["v190"]
        te["edu_x_wealth"] = te["v106"] * te["v190"]
    if "bord" in tr.columns and "v201" in tr.columns:
        tr["bord_x_parity"] = tr["bord"] * tr["v201"]
        te["bord_x_parity"] = te["bord"] * te["v201"]
    if "v025" in tr.columns and "v024" in tr.columns:
        tr["res_x_region"] = tr["v025"] * tr["v024"]
        te["res_x_region"] = te["v025"] * te["v024"]
    return tr, te


# =============================================================================
# WEIGHTED EVALUATION METRICS (v005 — population-level primary)
# =============================================================================
def _binary_classification_rates(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> dict[str, float]:
    if sample_weight is None:
        w = np.ones(len(y_true), dtype=float) / len(y_true)
    else:
        w = np.asarray(sample_weight, dtype=float)
        w = w / w.sum()
    tp = float(np.sum(w * ((y_true == 1) & (y_pred == 1))))
    tn = float(np.sum(w * ((y_true == 0) & (y_pred == 0))))
    fp = float(np.sum(w * ((y_true == 0) & (y_pred == 1))))
    fn = float(np.sum(w * ((y_true == 1) & (y_pred == 0))))
    sensitivity = tp / (tp + fn + 1e-9)
    specificity = tn / (tn + fp + 1e-9)
    precision = tp / (tp + fp + 1e-9)
    npv = tn / (tn + fn + 1e-9)
    fnr = fn / (tp + fn + 1e-9)
    f1 = 2 * precision * sensitivity / (precision + sensitivity + 1e-9)
    return {
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "ppv": precision,
        "npv": npv,
        "recall": sensitivity,
        "fnr": fnr,
        "f1": f1,
    }


def compute_evaluation_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    proba: np.ndarray | pd.Series,
    sample_weight: np.ndarray | pd.Series | None = None,
) -> dict[str, float]:
    """Return weighted (primary) and unweighted (comparability) metrics."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    proba = np.asarray(proba)
    unweighted_rates = _binary_classification_rates(y_true, y_pred)
    metrics = {
        "accuracy_unweighted": float(accuracy_score(y_true, y_pred)),
        "f1_unweighted": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc_unweighted": float(roc_auc_score(y_true, proba)),
        "pr_auc_unweighted": float(average_precision_score(y_true, proba)),
        "brier_unweighted": float(brier_score_loss(y_true, proba)),
        "sensitivity_unweighted": unweighted_rates["sensitivity"],
        "specificity_unweighted": unweighted_rates["specificity"],
        "precision_unweighted": unweighted_rates["precision"],
        "recall_unweighted": unweighted_rates["recall"],
        "fnr_unweighted": unweighted_rates["fnr"],
        "npv_unweighted": unweighted_rates["npv"],
    }
    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=float)
        w = w / w.sum()
        weighted_rates = _binary_classification_rates(y_true, y_pred, w)
        metrics["accuracy_weighted"] = float(np.sum(w * (y_true == y_pred)))
        metrics["roc_auc_weighted"] = float(roc_auc_score(y_true, proba, sample_weight=w))
        metrics["pr_auc_weighted"] = float(average_precision_score(y_true, proba, sample_weight=w))
        metrics["brier_weighted"] = float(np.average((y_true - proba) ** 2, weights=w))
        metrics["sensitivity_weighted"] = weighted_rates["sensitivity"]
        metrics["specificity_weighted"] = weighted_rates["specificity"]
        metrics["precision_weighted"] = weighted_rates["precision"]
        metrics["recall_weighted"] = weighted_rates["recall"]
        metrics["fnr_weighted"] = weighted_rates["fnr"]
        metrics["npv_weighted"] = weighted_rates["npv"]
        prec = weighted_rates["precision"]
        rec = weighted_rates["recall"]
        metrics["f1_weighted"] = weighted_rates["f1"]
    return metrics


def optimal_threshold_youden(
    y_true: np.ndarray,
    proba: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> float:
    """Youden J = sensitivity + specificity - 1; threshold fit on reference sample (train)."""
    kwargs: dict[str, Any] = {}
    if sample_weight is not None:
        kwargs["sample_weight"] = np.asarray(sample_weight, dtype=float)
    fpr, tpr, thresholds = roc_curve(y_true, proba, **kwargs)
    if len(thresholds) == 0:
        return 0.5
    j = tpr - fpr
    return float(thresholds[int(np.argmax(j))])


def prevalence_matched_threshold(
    y_true: np.ndarray,
    proba: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> float:
    """Threshold where weighted predicted-positive rate equals weighted prevalence."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    if sample_weight is None:
        prevalence = float(y_true.mean())
        return float(np.quantile(proba, max(0.0, 1.0 - prevalence)))
    w = np.asarray(sample_weight, dtype=float)
    w = w / w.sum()
    prevalence = float(np.average(y_true, weights=w))
    order = np.argsort(-proba)
    cum = np.cumsum(w[order])
    idx = int(np.searchsorted(cum, prevalence, side="left"))
    idx = min(idx, len(proba) - 1)
    return float(proba[order[idx]])


def classification_at_threshold(
    y_true: np.ndarray | pd.Series,
    proba: np.ndarray | pd.Series,
    threshold: float,
    sample_weight: np.ndarray | pd.Series | None = None,
) -> dict[str, float]:
    """Threshold-dependent classification metrics (weighted primary when weights given)."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    y_pred = (proba >= threshold).astype(int)
    w = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None
    rates = _binary_classification_rates(y_true, y_pred, w)
    return {
        "threshold": float(threshold),
        "sensitivity": float(rates["sensitivity"]),
        "specificity": float(rates["specificity"]),
        "ppv": float(rates["ppv"]),
        "npv": float(rates["npv"]),
        "f1": float(rates["f1"]),
    }


def report_operating_points(
    y_train: np.ndarray | pd.Series,
    train_proba: np.ndarray | pd.Series,
    y_test: np.ndarray | pd.Series,
    test_proba: np.ndarray | pd.Series,
    train_weight: np.ndarray | pd.Series | None = None,
    test_weight: np.ndarray | pd.Series | None = None,
    default_threshold: float = 0.5,
) -> dict[str, Any]:
    """
    Structured evaluation for low-prevalence outcomes.

    Discrimination (threshold-independent): ROC-AUC, PR-AUC.
    Classification: default 0.50 vs train-fitted Youden and prevalence-matched thresholds.
    """
    y_test = np.asarray(y_test)
    test_proba = np.asarray(test_proba)
    tw = np.asarray(test_weight, dtype=float) if test_weight is not None else None
    trw = np.asarray(train_weight, dtype=float) if train_weight is not None else None

    disc_kwargs: dict[str, Any] = {}
    if tw is not None:
        disc_kwargs["sample_weight"] = tw / tw.sum()
    discrimination = {
        "roc_auc_weighted": float(roc_auc_score(y_test, test_proba, **disc_kwargs)) if tw is not None else np.nan,
        "pr_auc_weighted": float(average_precision_score(y_test, test_proba, **disc_kwargs)) if tw is not None else np.nan,
        "roc_auc_unweighted": float(roc_auc_score(y_test, test_proba)),
        "pr_auc_unweighted": float(average_precision_score(y_test, test_proba)),
    }

    youden_thr = optimal_threshold_youden(np.asarray(y_train), np.asarray(train_proba), trw)
    prev_thr = prevalence_matched_threshold(np.asarray(y_train), np.asarray(train_proba), trw)
    thresholds = {
        "default": default_threshold,
        "youden_train": youden_thr,
        "prevalence_matched_train": prev_thr,
        "weighted_prevalence_train": (
            float(np.average(np.asarray(y_train), weights=trw / trw.sum()))
            if trw is not None
            else float(np.asarray(y_train).mean())
        ),
    }

    rows = []
    for label, thr in [
        ("default_0.50", default_threshold),
        ("youden_train_optimized", youden_thr),
        ("prevalence_matched_train", prev_thr),
    ]:
        m = classification_at_threshold(y_test, test_proba, thr, tw)
        rows.append({"operating_point": label, **m})

    return {
        "discrimination": discrimination,
        "thresholds": thresholds,
        "classification": pd.DataFrame(rows),
        "interpretation_note": (
            "Low U5M prevalence makes default 0.50 threshold overly conservative; "
            "use discrimination metrics for ranking and optimized thresholds for "
            "case-finding trade-offs. Thresholds are fit on train and applied to test."
        ),
    }


def train_baseline_rf(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    sample_weight: pd.Series | None = None,
    test_weight: pd.Series | None = None,
) -> dict[str, Any]:
    sw = sample_weight.values if sample_weight is not None else None
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train, sample_weight=sw)
    pred = rf.predict(X_test)
    proba = rf.predict_proba(X_test)[:, 1]
    metrics = compute_evaluation_metrics(y_test, pred, proba, test_weight)
    return {
        "model": rf,
        "metrics": metrics,
        "accuracy": metrics.get("accuracy_weighted", metrics["accuracy_unweighted"]),
        "f1": metrics.get("f1_weighted", metrics["f1_unweighted"]),
        "roc_auc": metrics.get("roc_auc_weighted", metrics["roc_auc_unweighted"]),
        "report": classification_report(y_test, pred, zero_division=0),
    }


# =============================================================================
# PHASE 5 — EXPLORATORY PCA INDICES (NOT used in ML model)
# =============================================================================
def _prepare_exploratory_domain_frame(
    train_imp: pd.DataFrame,
    test_imp: pd.DataFrame,
    y_train: pd.Series,
    sample_weight: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Domain matrix: continuous scaled; categoricals via survey-weighted target encoding."""
    tr = pd.DataFrame(index=train_imp.index)
    te = pd.DataFrame(index=test_imp.index)
    all_domain_cols = sorted({c for cols in DOMAIN_MAP.values() for c in cols})

    for col in all_domain_cols:
        if col not in train_imp.columns:
            continue
        if col in CATEGORICAL_COLS:
            tr[col], te[col], _ = _weighted_target_encode(
                train_imp[col], test_imp[col], y_train, sample_weight
            )
        else:
            scaler = StandardScaler()
            tr[col] = scaler.fit_transform(train_imp[[col]].astype(float)).ravel()
            te[col] = scaler.transform(test_imp[[col]].astype(float)).ravel()
    return tr, te


def build_pca_exploratory_indices(
    train_imp: pd.DataFrame,
    test_imp: pd.DataFrame,
    y_train: pd.Series,
    sample_weight: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    EXPLORATORY ONLY — not used in feature selection or predictive modeling.
    PCA summarizes theoretical domains for CRSS stratification and descriptive epidemiology.
    """
    tr_dom, te_dom = _prepare_exploratory_domain_frame(train_imp, test_imp, y_train, sample_weight)
    tr = pd.DataFrame(index=train_imp.index)
    te = pd.DataFrame(index=test_imp.index)
    meta: dict[str, Any] = {"purpose": "exploratory_only_not_in_ml_model"}

    for domain, cols in DOMAIN_MAP.items():
        col_name = f"{domain}_PCA_exploratory"
        present = [c for c in cols if c in tr_dom.columns]
        if len(present) < 2:
            tr[col_name] = 0.0
            te[col_name] = 0.0
            continue
        pca = PCA(n_components=1, random_state=42)
        tr[col_name] = pca.fit_transform(tr_dom[present].astype(float)).ravel()
        te[col_name] = pca.transform(te_dom[present].astype(float)).ravel()
        meta[domain] = {
            "features": present,
            "loadings": dict(zip(present, pca.components_[0].tolist())),
            "explained_variance_ratio": float(pca.explained_variance_ratio_[0]),
        }
    return tr, te, meta


def build_pca_latent_indices(
    train_imp: pd.DataFrame,
    test_imp: pd.DataFrame,
    y_train: pd.Series,
    sample_weight: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Backward-compatible alias for build_pca_exploratory_indices."""
    return build_pca_exploratory_indices(train_imp, test_imp, y_train, sample_weight)


# =============================================================================
# PHASE 6 — FEATURE SELECTION (no SHAP in selection loop)
# =============================================================================
def correlation_filter(X: pd.DataFrame, threshold: float = 0.85) -> list[str]:
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    return [c for c in X.columns if c not in to_drop]


def _stratified_bootstrap_indices(y: pd.Series, rng: np.random.Generator) -> np.ndarray:
    """Stratified bootstrap resample indices preserving class ratio."""
    idx_parts = []
    for cls in y.unique():
        cls_idx = np.where(y.values == cls)[0]
        idx_parts.append(rng.choice(cls_idx, size=len(cls_idx), replace=True))
    return np.concatenate(idx_parts)


def bootstrap_mi_select(
    X: pd.DataFrame,
    y: pd.Series,
    sample_weight: pd.Series | None = None,
    n_boot: int = 10,
    top_k: int = 18,
) -> list[str]:
    mi_accum = pd.Series(0.0, index=X.columns)
    for b in range(n_boot):
        rng = np.random.default_rng(42 + b)
        idx = _stratified_bootstrap_indices(y, rng)
        mi = mutual_info_classif(X.iloc[idx], y.iloc[idx], random_state=42 + b)
        mi_accum += pd.Series(mi, index=X.columns)
    return (mi_accum / n_boot).sort_values(ascending=False).head(top_k).index.tolist()


def elastic_net_stability_select(
    X: pd.DataFrame,
    y: pd.Series,
    sample_weight: pd.Series | None = None,
    n_boot: int = 10,
    min_freq: float = 0.5,
) -> list[str]:
    """Bootstrap Elastic Net with percentile coefficient cutoff + sign-consistency."""
    selection_counts: Counter[str] = Counter()
    sign_votes: dict[str, list[float]] = {c: [] for c in X.columns}
    sw = sample_weight.values if sample_weight is not None else None

    for b in range(n_boot):
        rng = np.random.default_rng(100 + b)
        idx = _stratified_bootstrap_indices(y, rng)
        model = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            l1_ratio=0.5,
            C=0.5,
            max_iter=3000,
            random_state=100 + b,
        )
        try:
            model.fit(X.iloc[idx], y.iloc[idx], sample_weight=sw[idx] if sw is not None else None)
            coefs = pd.Series(model.coef_[0], index=X.columns)
            abs_coefs = coefs.abs()
            cutoff = abs_coefs.quantile(0.50)
            selected = abs_coefs[abs_coefs >= cutoff].index.tolist()
            for f in selected:
                if coefs[f] != 0:
                    selection_counts[f] += 1
                    sign_votes[f].append(np.sign(coefs[f]))
        except Exception:
            continue

    threshold = max(1, int(n_boot * min_freq))
    stable = []
    for f, count in selection_counts.items():
        if count < threshold:
            continue
        signs = sign_votes[f]
        if signs and abs(sum(signs)) / len(signs) >= 0.6:
            stable.append(f)
    return stable if stable else X.columns.tolist()[:12]


def boruta_select(X: pd.DataFrame, y: pd.Series, sample_weight: pd.Series | None = None) -> list[str]:
    if len(X) > 1200:
        idx = X.sample(1200, random_state=42).index
        X_b, y_b = X.loc[idx], y.loc[idx]
    else:
        X_b, y_b = X, y
    rf = RandomForestClassifier(n_estimators=40, max_depth=4, random_state=42, n_jobs=-1)
    boruta = BorutaPy(rf, n_estimators="auto", verbose=0, random_state=42, max_iter=10)
    try:
        boruta.fit(X_b.values, y_b.values)
        selected = X.columns[boruta.support_].tolist()
        tentative = X.columns[boruta.support_weak_].tolist()
        combined = selected + [c for c in tentative if c not in selected]
        return combined if combined else X.columns.tolist()[:12]
    except Exception:
        return X.columns.tolist()[:12]


def _feature_selection_by_stability(
    candidates: list[str],
    elastic_stable: list[str],
    mi_ranked: list[str],
    boruta_selected: list[str],
    min_votes: int = 2,
    max_features: int = 15,
) -> list[str]:
    """Retain features supported by >= min_votes methods; cap at max_features by MI rank."""
    votes: Counter[str] = Counter()
    for pool in [elastic_stable, mi_ranked, boruta_selected]:
        for f in pool:
            if f in candidates:
                votes[f] += 1
    mi_order = {f: i for i, f in enumerate(mi_ranked)}
    qualified = [f for f, v in votes.items() if v >= min_votes]
    if not qualified:
        qualified = mi_ranked[:max_features]
    qualified.sort(key=lambda f: (votes[f], -mi_order.get(f, 999)), reverse=True)
    return qualified[:max_features]


def _columns_for_raw_feature(all_columns: list[str], raw_name: str) -> list[str]:
    return [c for c in all_columns if c == raw_name or c.startswith(f"{raw_name}_")]


def enforce_mandatory_features(
    selected: list[str],
    all_columns: list[str],
    mandatory_raw: list[str] | None = None,
    max_features: int = MAX_MODEL_FEATURES,
) -> list[str]:
    """Ensure epidemiological core predictors are never dropped after selection."""
    mandatory_raw = mandatory_raw or MANDATORY_RAW_FEATURES
    single_present = [c for c in SINGLE_COLUMN_MANDATORY if c in all_columns]
    out = list(dict.fromkeys(single_present + list(dict.fromkeys(selected))))
    mandatory_set: set[str] = set(single_present)
    for raw in mandatory_raw:
        for col in _columns_for_raw_feature(all_columns, raw):
            mandatory_set.add(col)
            if col not in out:
                out.append(col)
    if len(out) > max_features:
        protected = set(single_present)
        optional = [c for c in out if c not in protected]
        out = single_present + optional[: max(0, max_features - len(protected))]
    return out[:max_features]


def _columns_excluding_raw(all_columns: list[str], excluded_raw: list[str]) -> list[str]:
    if not excluded_raw:
        return list(all_columns)
    out: list[str] = []
    for col in all_columns:
        if any(col == raw or col.startswith(f"{raw}_") for raw in excluded_raw):
            continue
        out.append(col)
    return out


def run_feature_selection(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sample_weight: pd.Series | None = None,
    target_n: int = 20,
    excluded_raw: list[str] | None = None,
) -> tuple[list[str], dict[str, list[str]]]:
    excluded_raw = excluded_raw or []
    keep_cols = _columns_excluding_raw(list(X_train.columns), excluded_raw)
    X_train = X_train[keep_cols]
    mandatory_raw = [r for r in MANDATORY_RAW_FEATURES if r not in excluded_raw]
    log: dict[str, list[str]] = {"excluded_raw": excluded_raw}
    s1 = correlation_filter(X_train)
    log["after_correlation"] = s1
    s2 = elastic_net_stability_select(X_train[s1], y_train, sample_weight)
    log["after_elastic_net"] = s2 if s2 else s1
    if not s2:
        s2 = s1
    s3 = bootstrap_mi_select(X_train[s2], y_train, sample_weight, top_k=target_n + 10)
    log["after_bootstrap_mi"] = s3
    s4 = boruta_select(X_train[s3], y_train, sample_weight)
    log["after_boruta"] = s4
    final = _feature_selection_by_stability(s3, s2, s3, s4, min_votes=2, max_features=MAX_MODEL_FEATURES)
    if len(final) < 12:
        final = bootstrap_mi_select(X_train, y_train, sample_weight, top_k=target_n + 5)[:target_n]
    final = enforce_mandatory_features(
        final, list(X_train.columns), mandatory_raw=mandatory_raw, max_features=MAX_MODEL_FEATURES
    )
    log["final"] = final
    return final, log


# =============================================================================
# PHASE 7 — COST-SENSITIVE LEARNING (replaces SMOTE; DHS-appropriate)
# =============================================================================
def document_cost_sensitive_strategy(y: pd.Series) -> pd.DataFrame:
    n_neg = int((y == 0).sum())
    n_pos = int((y == 1).sum())
    ratio = n_neg / max(n_pos, 1)
    return pd.DataFrame(
        [
            {"strategy": "sample_weight_v005", "applies_to": "LR, RF, LightGBM", "value": "survey weights only"},
            {"strategy": "scale_pos_weight", "applies_to": "XGBoost", "value": round(ratio, 2)},
            {"strategy": "sample_weight_v005", "applies_to": "XGBoost", "value": "also applied at fit"},
            {"strategy": "smote_removed", "applies_to": "N/A", "value": "Inappropriate for clustered survey data"},
        ]
    )


# =============================================================================
# PHASE 8 — SURVEY-WEIGHTED MODEL TRAINING
# =============================================================================
def _scale_pos_weight(y: pd.Series) -> float:
    return float((y == 0).sum() / max((y == 1).sum(), 1))


def train_and_compare_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    sample_weight: pd.Series | None = None,
    test_weight: pd.Series | None = None,
    clusters: pd.Series | None = None,
    auc_lambda: float = 0.15,
    ece_mu: float = 0.10,
) -> tuple[pd.DataFrame, dict[str, Any], str, pd.DataFrame]:
    sw = sample_weight.values if sample_weight is not None else None
    tw = test_weight.values if test_weight is not None else None
    spw = _scale_pos_weight(y_train)

    models: dict[str, Any] = {
        "logistic_regression": LogisticRegression(max_iter=3000, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "xgboost": xgb.XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            scale_pos_weight=spw, eval_metric="logloss", random_state=42, n_jobs=-1,
        ),
        "lightgbm": LGBMClassifier(n_estimators=200, random_state=42, verbose=-1, n_jobs=-1),
    }

    rows = []
    fitted: dict[str, Any] = {}
    for name, model in models.items():
        fit_kwargs: dict[str, Any] = {}
        if sw is not None:
            fit_kwargs["sample_weight"] = sw
        model.fit(X_train, y_train, **fit_kwargs)
        train_proba = model.predict_proba(X_train)[:, 1]
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        ece = expected_calibration_error(y_test.values, proba, sample_weight=tw)
        m = compute_evaluation_metrics(y_test, pred, proba, tw)
        proba_shift = abs(float(proba.mean() - train_proba.mean()))
        auc_primary = m.get("roc_auc_weighted", m["roc_auc_unweighted"])
        composite = auc_primary - ece_mu * ece - auc_lambda * proba_shift
        rows.append({
            "model": name,
            "roc_auc_weighted": m.get("roc_auc_weighted", np.nan),
            "roc_auc_unweighted": m["roc_auc_unweighted"],
            "pr_auc_weighted": m.get("pr_auc_weighted", np.nan),
            "pr_auc_unweighted": m["pr_auc_unweighted"],
            "brier_weighted": m.get("brier_weighted", np.nan),
            "brier_unweighted": m["brier_unweighted"],
            "ece_test": ece,
            "proba_shift": proba_shift,
            "composite_score": composite,
        })
        fitted[name] = model

    comparison = pd.DataFrame(rows).sort_values("composite_score", ascending=False)
    best_name = comparison.iloc[0]["model"]
    if comparison.iloc[0]["model"] != "xgboost":
        xgb_row = comparison.loc[comparison["model"] == "xgboost"]
        if not xgb_row.empty and (comparison.iloc[0]["composite_score"] - xgb_row["composite_score"].iloc[0]) < 0.01:
            best_name = "xgboost"

    cluster_cv = cluster_group_kfold_cv(fitted["xgboost"], X_train, y_train, clusters, sample_weight)
    return comparison, fitted, best_name, cluster_cv


def cluster_group_kfold_cv(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    clusters: pd.Series | None,
    sample_weight: pd.Series | None = None,
    n_splits: int = 5,
) -> pd.DataFrame:
    clusters, n_splits = sanitize_clusters(clusters, n_splits)
    if clusters is None:
        return pd.DataFrame([{"note": "cluster column v021 unavailable or insufficient PSUs"}])

    sw = sample_weight.values if sample_weight is not None else None
    gkf = GroupKFold(n_splits=n_splits)
    rows = []
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups=clusters)):
        m = xgb.XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.05,
            scale_pos_weight=_scale_pos_weight(y.iloc[tr]),
            eval_metric="logloss", random_state=42, n_jobs=-1,
        )
        fit_kw = {"sample_weight": sw[tr]} if sw is not None else {}
        m.fit(X.iloc[tr], y.iloc[tr], **fit_kw)
        proba = m.predict_proba(X.iloc[va])[:, 1]
        rows.append({
            "fold": fold,
            "roc_auc": roc_auc_score(y.iloc[va], proba),
            "f1": f1_score(y.iloc[va], (proba >= 0.5).astype(int), zero_division=0),
            "n_clusters_val": clusters.iloc[va].nunique(),
        })
    return pd.DataFrame(rows)


def population_stability_index(
    expected: np.ndarray, actual: np.ndarray, n_bins: int = 10, eps: float = 1e-6
) -> float:
    """PSI with training-quantile bins (deciles) and Laplace smoothing."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    quantiles = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    if len(quantiles) < 3:
        quantiles = np.linspace(expected.min(), expected.max(), n_bins + 1)
    quantiles[0] -= eps
    quantiles[-1] += eps
    exp_hist, _ = np.histogram(expected, bins=quantiles)
    act_hist, _ = np.histogram(actual, bins=quantiles)
    exp_pct = (exp_hist + eps) / (exp_hist.sum() + eps * len(exp_hist))
    act_pct = (act_hist + eps) / (act_hist.sum() + eps * len(act_hist))
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return psi


def temporal_validation_report(
    models: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    features: list[str],
    test_weight: pd.Series | None = None,
    train_weight: pd.Series | None = None,
) -> pd.DataFrame:
    rows = []
    threshold_rows = []
    operating_point_rows = []
    tw = test_weight.values if test_weight is not None else None
    trw = train_weight.values if train_weight is not None else None

    for name, model in models.items():
        train_proba = model.predict_proba(X_train)[:, 1]
        test_proba = model.predict_proba(X_test)[:, 1]
        train_pred = (train_proba >= 0.5).astype(int)
        test_pred = (test_proba >= 0.5).astype(int)

        train_m = compute_evaluation_metrics(y_train, train_pred, train_proba, trw)
        test_m = compute_evaluation_metrics(y_test, test_pred, test_proba, tw)
        op = report_operating_points(y_train.values, train_proba, y_test.values, test_proba, trw, tw)

        rows.append({
            "model": name,
            "train_roc_auc_weighted": train_m.get("roc_auc_weighted", train_m["roc_auc_unweighted"]),
            "test_roc_auc_weighted": test_m.get("roc_auc_weighted", test_m["roc_auc_unweighted"]),
            "test_pr_auc_weighted": op["discrimination"]["pr_auc_weighted"],
            "test_roc_auc_unweighted": test_m["roc_auc_unweighted"],
            "test_brier_weighted": test_m.get("brier_weighted", test_m["brier_unweighted"]),
            "test_brier_unweighted": test_m["brier_unweighted"],
            "brier_drift": test_m.get("brier_weighted", test_m["brier_unweighted"])
            - train_m.get("brier_weighted", train_m["brier_unweighted"]),
            "proba_shift": float(test_proba.mean() - train_proba.mean()),
        })
        threshold_rows.append({
            "model": name,
            "youden_threshold_train": op["thresholds"]["youden_train"],
            "prevalence_matched_threshold_train": op["thresholds"]["prevalence_matched_train"],
            "weighted_prevalence_train": op["thresholds"]["weighted_prevalence_train"],
        })
        op_df = op["classification"].copy()
        op_df.insert(0, "model", name)
        operating_point_rows.append(op_df)

    drift_rows = []
    for f in features:
        if f in X_train.columns and f in X_test.columns:
            drift_rows.append({
                "feature": f,
                "domain": next((d for d, cs in DOMAIN_MAP.items() if f in cs), "other"),
                "wasserstein_drift": wasserstein_distance(X_train[f], X_test[f]),
                "psi": population_stability_index(X_train[f].values, X_test[f].values, n_bins=10),
            })
    drift_df = pd.DataFrame(drift_rows).sort_values("wasserstein_drift", ascending=False)

    domain_kl = []
    for domain, cols in DOMAIN_MAP.items():
        present = [c for c in cols if c in X_train.columns]
        if not present:
            continue
        tr_mean = X_train[present].mean(axis=1).values
        te_mean = X_test[present].mean(axis=1).values
        kl = jensenshannon(
            np.histogram(tr_mean, bins=15, density=True)[0] + 1e-9,
            np.histogram(te_mean, bins=15, density=True)[0] + 1e-9,
        )
        domain_kl.append({"domain": domain, "kl_divergence": float(kl ** 2) if not np.isnan(kl) else np.nan})

    report = pd.DataFrame(rows)
    report.attrs["feature_drift"] = drift_df
    report.attrs["domain_kl"] = pd.DataFrame(domain_kl)
    report.attrs["threshold_stability"] = pd.DataFrame(threshold_rows)
    report.attrs["operating_points"] = pd.concat(operating_point_rows, ignore_index=True)
    return report


# =============================================================================
# PHASE 10 — CALIBRATION (+ ECE)
# =============================================================================
def expected_calibration_error(
    y_true: np.ndarray,
    proba: np.ndarray,
    n_bins: int = 10,
    sample_weight: np.ndarray | None = None,
) -> float:
    """ECE with optional survey weights: sum_b w(B_b) * |acc(b) - conf(b)|."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    if sample_weight is None:
        w = np.ones(len(y_true), dtype=float) / len(y_true)
    else:
        w = np.asarray(sample_weight, dtype=float)
        w = w / w.sum()
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (proba >= bins[i]) & (proba < bins[i + 1])
        else:
            mask = (proba >= bins[i]) & (proba <= bins[i + 1])
        if not mask.any():
            continue
        bin_w = w[mask].sum()
        acc = float(np.average(y_true[mask], weights=w[mask]))
        conf = float(np.average(proba[mask], weights=w[mask]))
        ece += bin_w * abs(acc - conf)
    return float(ece)


def weighted_calibration_curve(
    y_true: np.ndarray,
    proba: np.ndarray,
    sample_weight: np.ndarray | None = None,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Survey-weighted reliability diagram coordinates."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    if sample_weight is None:
        w = np.ones(len(y_true), dtype=float) / len(y_true)
    else:
        w = np.asarray(sample_weight, dtype=float)
        w = w / w.sum()
    bins = np.linspace(0, 1, n_bins + 1)
    prob_true, prob_pred = [], []
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (proba >= bins[i]) & (proba < bins[i + 1])
        else:
            mask = (proba >= bins[i]) & (proba <= bins[i + 1])
        if not mask.any() or w[mask].sum() == 0:
            continue
        prob_pred.append(float(np.average(proba[mask], weights=w[mask])))
        prob_true.append(float(np.average(y_true[mask], weights=w[mask])))
    return np.asarray(prob_true), np.asarray(prob_pred)


def calibrate_model(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    sample_weight: pd.Series | None = None,
    test_weight: pd.Series | None = None,
    plot_curve: bool = True,
) -> dict[str, Any]:
    sw = sample_weight.values if sample_weight is not None else None
    tw = test_weight.values if test_weight is not None else None
    results = {}
    for method in ["sigmoid", "isotonic"]:
        cal = CalibratedClassifierCV(model, method=method, cv=2)
        cal.fit(X_train, y_train, sample_weight=sw)
        proba = cal.predict_proba(X_test)[:, 1]
        train_proba = cal.predict_proba(X_train)[:, 1]
        brier = (
            float(np.average((y_test.values - proba) ** 2, weights=tw / tw.sum()))
            if tw is not None
            else float(brier_score_loss(y_test, proba))
        )
        ece_test = expected_calibration_error(y_test.values, proba, sample_weight=tw)
        ece_train = expected_calibration_error(y_train.values, train_proba, sample_weight=sw)
        results[method] = {
            "model": cal,
            "brier": brier,
            "ece_test": ece_test,
            "ece_train": ece_train,
            "ece_gap": ece_test - ece_train,
            "proba": proba,
        }

    best = min(results, key=lambda k: results[k]["brier"])
    path = OUTPUT_DIR / "phase10_calibration_curve.png"
    if plot_curve:
        prob_true, prob_pred = weighted_calibration_curve(y_test.values, results[best]["proba"], tw)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        ax.plot(prob_pred, prob_true, marker="o", label=f"Best: {best} (v005-weighted)")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of U5 deaths")
        ax.set_title("Weighted calibration curve (v005)")
        ax.legend()
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
    else:
        path = None

    return {"best_method": best, "results": results, "curve_path": path}


def select_best_calibrated_model(
    fitted_models: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    w_train: pd.Series | None,
    w_test: pd.Series | None,
    candidates: list[str] | None = None,
    ece_mu: float = 0.10,
    auc_lambda: float = 0.15,
) -> tuple[str, dict[str, Any], pd.DataFrame]:
    """Calibrate candidates; select best composite on validation split (not final test)."""
    candidates = candidates or ["logistic_regression", "xgboost", "lightgbm"]
    tw = w_test.values if w_test is not None else None
    rows: list[dict[str, Any]] = []
    best_name = candidates[0]
    best_cal: dict[str, Any] | None = None
    best_score = -np.inf

    for name in candidates:
        if name not in fitted_models:
            continue
        cal_out = calibrate_model(
            fitted_models[name], X_train, y_train, X_test, y_test, w_train, w_test, plot_curve=False
        )
        for method, res in cal_out["results"].items():
            proba = res["proba"]
            train_proba = res["model"].predict_proba(X_train)[:, 1]
            m = compute_evaluation_metrics(y_test, (proba >= 0.5).astype(int), proba, w_test)
            proba_shift = abs(float(proba.mean() - train_proba.mean()))
            auc_primary = m.get("roc_auc_weighted", m["roc_auc_unweighted"])
            composite = auc_primary - ece_mu * res["ece_test"] - auc_lambda * proba_shift
            rows.append({
                "model": name,
                "calibration": method,
                "roc_auc_weighted": auc_primary,
                "pr_auc_weighted": m.get("pr_auc_weighted", np.nan),
                "brier_weighted": m.get("brier_weighted", np.nan),
                "ece_test": res["ece_test"],
                "composite_score": composite,
            })
            if composite > best_score:
                best_score = composite
                best_name = name
                best_cal = {
                    "best_method": method,
                    "results": {method: res},
                    "curve_path": cal_out["curve_path"],
                    "all_results": cal_out["results"],
                }

    if best_cal is None:
        raise RuntimeError("No calibrated model candidates available.")
    return best_name, best_cal, pd.DataFrame(rows).sort_values("composite_score", ascending=False)


# =============================================================================
# PUBLICATION FIGURES — ROC/PR, DCA, SHAP policy table
# =============================================================================
def _net_benefit_model(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float,
    sample_weight: np.ndarray | None = None,
) -> float:
    """Net benefit of model at threshold probability p_t (Vickers & Elkin, 2006)."""
    if threshold <= 0.0 or threshold >= 1.0:
        return 0.0
    y_pred = (proba >= threshold).astype(int)
    odds = threshold / (1.0 - threshold)
    if sample_weight is None:
        n = len(y_true)
        tp = float(((y_true == 1) & (y_pred == 1)).sum()) / n
        fp = float(((y_true == 0) & (y_pred == 1)).sum()) / n
    else:
        w = np.asarray(sample_weight, dtype=float)
        w = w / w.sum()
        tp = float(np.sum(w * ((y_true == 1) & (y_pred == 1))))
        fp = float(np.sum(w * ((y_true == 0) & (y_pred == 1))))
    return tp - fp * odds


def _net_benefit_treat_all(
    y_true: np.ndarray,
    threshold: float,
    sample_weight: np.ndarray | None = None,
) -> float:
    if threshold <= 0.0 or threshold >= 1.0:
        return 0.0
    odds = threshold / (1.0 - threshold)
    if sample_weight is None:
        prevalence = float(y_true.mean())
    else:
        w = np.asarray(sample_weight, dtype=float)
        w = w / w.sum()
        prevalence = float(np.average(y_true, weights=w))
    return prevalence - (1.0 - prevalence) * odds


def decision_curve_analysis(
    y_true: np.ndarray | pd.Series,
    proba: np.ndarray | pd.Series,
    sample_weight: np.ndarray | pd.Series | None = None,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Net-benefit curves for model, treat-all, and treat-none strategies."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    w = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.50, 50)
    rows = []
    for pt in thresholds:
        rows.append({
            "threshold_probability": float(pt),
            "net_benefit_model": _net_benefit_model(y_true, proba, pt, w),
            "net_benefit_treat_all": _net_benefit_treat_all(y_true, pt, w),
            "net_benefit_treat_none": 0.0,
        })
    return pd.DataFrame(rows)


def plot_decision_curve(
    y_true: np.ndarray | pd.Series,
    proba: np.ndarray | pd.Series,
    sample_weight: np.ndarray | pd.Series | None = None,
    output_path: Path | None = None,
    title: str = "Decision curve analysis (U5M risk model)",
) -> tuple[Path, pd.DataFrame]:
    dca = decision_curve_analysis(y_true, proba, sample_weight)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(dca["threshold_probability"], dca["net_benefit_model"], label="Model", linewidth=2)
    ax.plot(dca["threshold_probability"], dca["net_benefit_treat_all"], "--", label="Treat all", linewidth=1.5)
    ax.plot(dca["threshold_probability"], dca["net_benefit_treat_none"], ":", label="Treat none", linewidth=1.5)
    ax.set_xlim(0.0, 0.50)
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.axhline(0.0, color="grey", linewidth=0.5)
    path = output_path or OUTPUT_DIR / "decision_curve_analysis.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path, dca


def plot_roc_pr_curves(
    y_true: np.ndarray | pd.Series,
    proba: np.ndarray | pd.Series,
    sample_weight: np.ndarray | pd.Series | None = None,
    output_path: Path | None = None,
    title: str = "Discrimination: ROC and Precision-Recall",
) -> tuple[Path, dict[str, float]]:
    """Side-by-side ROC and PR curves (v005-weighted when weights provided)."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    kwargs: dict[str, Any] = {}
    if sample_weight is not None:
        kwargs["sample_weight"] = np.asarray(sample_weight, dtype=float)

    fpr, tpr, _ = roc_curve(y_true, proba, **kwargs)
    precision, recall, _ = precision_recall_curve(y_true, proba, **kwargs)
    roc_auc = float(roc_auc_score(y_true, proba, **kwargs)) if kwargs else float(roc_auc_score(y_true, proba))
    pr_auc = float(average_precision_score(y_true, proba, **kwargs)) if kwargs else float(average_precision_score(y_true, proba))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, linewidth=2, label=f"ROC-AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curve")
    axes[0].legend(loc="lower right")

    axes[1].plot(recall, precision, linewidth=2, label=f"PR-AUC = {pr_auc:.3f}")
    prev = float(np.average(y_true, weights=kwargs["sample_weight"] / kwargs["sample_weight"].sum())) if kwargs else float(y_true.mean())
    axes[1].axhline(prev, linestyle="--", color="grey", linewidth=1, label=f"Prevalence = {prev:.3f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall curve")
    axes[1].legend(loc="upper right")

    fig.suptitle(title)
    fig.tight_layout()
    path = output_path or OUTPUT_DIR / "roc_pr_curves.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path, {"roc_auc": roc_auc, "pr_auc": pr_auc}


def build_shap_policy_table(
    shap_values: np.ndarray,
    feature_names: list[str],
    top_n: int = 10,
) -> pd.DataFrame:
    """Top features by mean |SHAP| with policy implications."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    table = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False).head(top_n)
    table["policy_implication"] = table["feature"].map(policy_for_feature)
    table["mean_abs_shap"] = table["mean_abs_shap"].round(5)
    table = table.reset_index(drop=True)
    table.index = table.index + 1
    table.index.name = "rank"
    return table


# =============================================================================
# PHASE 11 — SHAP (interpretation only; XGBoost explainer always)
# =============================================================================
def _shap_values_positive_class(explainer, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Version-robust SHAP extraction for binary positive class (died=1)."""
    explanation = explainer(X)
    values = np.asarray(explanation.values)
    if values.ndim == 3:
        values = values[:, :, 1]
    base = explanation.base_values
    base_arr = np.asarray(base)
    if base_arr.ndim == 0:
        base_val = float(base_arr)
    elif base_arr.ndim == 1:
        base_val = float(base_arr[0]) if len(base_arr) == 1 else float(base_arr[1])
    else:
        base_val = float(base_arr[0, 1] if base_arr.shape[-1] > 1 else base_arr[0, 0])
    return values, base_val


def generate_shap_report(
    xgb_model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    n_local: int = 2,
) -> dict[str, Any]:
    """SHAP post-hoc via unified Explainer API (XGBoost only)."""
    paths: dict[str, Any] = {}
    sample_train = X_train.sample(min(500, len(X_train)), random_state=42)
    sample_test = X_test.sample(min(300, len(X_test)), random_state=42)
    explainer = shap.Explainer(xgb_model, sample_train)
    sv_train, _ = _shap_values_positive_class(explainer, sample_train)
    sv_test, base_val = _shap_values_positive_class(explainer, sample_test)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv_train, sample_train, show=False, max_display=15)
    p1 = OUTPUT_DIR / "phase11_shap_summary_global.png"
    plt.tight_layout()
    plt.savefig(p1, dpi=120, bbox_inches="tight")
    plt.close()
    paths["global_summary"] = p1

    for i in range(min(n_local, len(sample_test))):
        try:
            plt.figure()
            shap.waterfall_plot(
                shap.Explanation(
                    values=sv_test[i],
                    base_values=base_val,
                    data=sample_test.iloc[i].values,
                    feature_names=sample_test.columns.tolist(),
                ),
                show=False,
            )
            p = OUTPUT_DIR / f"phase11_waterfall_{i}.png"
            plt.savefig(p, dpi=120, bbox_inches="tight")
            plt.close()
            paths[f"waterfall_{i}"] = p
        except Exception as exc:
            paths[f"waterfall_{i}_error"] = str(exc)

    mean_train = pd.Series(np.abs(sv_train).mean(0), index=sample_train.columns)
    mean_test = pd.Series(np.abs(sv_test).mean(0), index=sample_test.columns)
    comp = pd.DataFrame({"shap_2014": mean_train, "shap_2017_18": mean_test}).fillna(0)
    comp["diff"] = comp["shap_2017_18"] - comp["shap_2014"]
    comp = comp.sort_values("shap_2014", ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(10, 5))
    comp[["shap_2014", "shap_2017_18"]].plot(kind="bar", ax=ax)
    ax.set_title("Temporal SHAP comparison (interpretation only)")
    ax.set_ylabel("Mean |SHAP|")
    p2 = OUTPUT_DIR / "phase11_temporal_shap_comparison.png"
    fig.savefig(p2, dpi=120, bbox_inches="tight")
    plt.close(fig)
    paths["temporal_comparison"] = p2
    paths["comparison_table"] = comp

    policy_table = build_shap_policy_table(sv_test, sample_test.columns.tolist(), top_n=10)
    policy_path = OUTPUT_DIR / "phase11_shap_policy_table.csv"
    policy_table.to_csv(policy_path)
    paths["policy_table"] = policy_table
    paths["policy_table_path"] = policy_path
    return paths


# =============================================================================
# PHASE 12 — CRSS (Composite Risk Stratification Score)
# =============================================================================
def _weights_dict(wp: float, ws: float, wh: float) -> dict[str, float]:
    return {"P": float(wp), "SVI": float(ws), "HDS": float(wh)}


def _weights_tuple(weights: dict[str, float]) -> tuple[float, float, float]:
    return weights["P"], weights["SVI"], weights["HDS"]


def _zscore_array(
    values: np.ndarray | pd.Series,
    ref_mean: float | None = None,
    ref_std: float | None = None,
) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    mu = float(np.nanmean(x)) if ref_mean is None else ref_mean
    sd = float(np.nanstd(x)) if ref_std is None else ref_std
    return (x - mu) / (sd + 1e-9)


def crss_component_zscores(
    proba: np.ndarray,
    svi: pd.Series | np.ndarray,
    hds: pd.Series | np.ndarray,
    ref_stats: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize CRSS inputs; optional ref_stats from validation for locked-test scoring."""
    svi_arr = svi.values if isinstance(svi, pd.Series) else np.asarray(svi, dtype=float)
    hds_arr = hds.values if isinstance(hds, pd.Series) else np.asarray(hds, dtype=float)
    if ref_stats is None:
        z_p = _zscore_array(proba)
        z_svi = _zscore_array(svi_arr)
        z_hds = _zscore_array(hds_arr)
    else:
        z_p = _zscore_array(proba, ref_stats["p_mean"], ref_stats["p_std"])
        z_svi = _zscore_array(svi_arr, ref_stats["svi_mean"], ref_stats["svi_std"])
        z_hds = _zscore_array(hds_arr, ref_stats["hds_mean"], ref_stats["hds_std"])
    return z_p, z_svi, z_hds


def crss_reference_stats(
    proba: np.ndarray,
    svi: pd.Series | np.ndarray,
    hds: pd.Series | np.ndarray,
) -> dict[str, float]:
    svi_arr = svi.values if isinstance(svi, pd.Series) else np.asarray(svi, dtype=float)
    hds_arr = hds.values if isinstance(hds, pd.Series) else np.asarray(hds, dtype=float)
    return {
        "p_mean": float(np.nanmean(proba)),
        "p_std": float(np.nanstd(proba)),
        "svi_mean": float(np.nanmean(svi_arr)),
        "svi_std": float(np.nanstd(svi_arr)),
        "hds_mean": float(np.nanmean(hds_arr)),
        "hds_std": float(np.nanstd(hds_arr)),
    }


def crss_raw_score(
    z_p: np.ndarray,
    z_svi: np.ndarray,
    z_hds: np.ndarray,
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    weights = weights or CRSS_DEFAULT_WEIGHTS
    return (
        weights["P"] * z_p
        + weights["SVI"] * z_svi
        + weights["HDS"] * z_hds
    )


def scale_crss_raw(
    raw: np.ndarray,
    scale_bounds: dict[str, float] | None = None,
) -> np.ndarray:
    if scale_bounds is None:
        lo, hi = float(raw.min()), float(raw.max())
    else:
        lo, hi = scale_bounds["raw_min"], scale_bounds["raw_max"]
    return (raw - lo) / (hi - lo + 1e-9) * 100


def compute_crss(
    proba: np.ndarray,
    svi: pd.Series,
    hds: pd.Series,
    weights: dict[str, float] | None = None,
    ref_stats: dict[str, float] | None = None,
    scale_bounds: dict[str, float] | None = None,
) -> pd.Series:
    """
    Composite Risk Stratification Score — weighted z-score fusion, scaled 0–100.
    When ref_stats / scale_bounds come from validation, test scoring uses externally
    validated standardization without re-tuning weights on the test split.
    """
    weights = weights or CRSS_DEFAULT_WEIGHTS
    z_p, z_svi, z_hds = crss_component_zscores(proba, svi, hds, ref_stats)
    raw = crss_raw_score(z_p, z_svi, z_hds, weights)
    scaled = scale_crss_raw(raw, scale_bounds)
    return pd.Series(scaled, name="CRSS")


def crss_tier_summary(
    crss: pd.Series,
    y: pd.Series | np.ndarray,
    sample_weight: pd.Series | np.ndarray | None = None,
) -> pd.DataFrame:
    """Observed U5M rate and count by CRSS tier."""
    y_arr = np.asarray(y)
    risk_cat = categorize_risk(crss)
    if sample_weight is not None:
        w_arr = np.asarray(
            sample_weight.loc[risk_cat.index] if isinstance(sample_weight, pd.Series) else sample_weight,
            dtype=float,
        )
    else:
        w_arr = None
    rows = []
    for tier in ["Low", "Moderate", "High", "Very High"]:
        mask = (risk_cat == tier).values
        if mask.sum() == 0:
            rows.append({"tier": tier, "rate_pct": np.nan, "n": 0})
            continue
        if w_arr is not None:
            rate = float(np.average(y_arr[mask], weights=w_arr[mask]))
        else:
            rate = float(y_arr[mask].mean())
        rows.append({"tier": tier, "rate_pct": rate * 100, "n": int(mask.sum())})
    return pd.DataFrame(rows)


def wilson_score_interval(
    successes: int | float,
    n: int | float,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial proportion (unweighted counts)."""
    if n <= 0:
        return np.nan, np.nan
    z = float(norm.ppf(1 - alpha / 2))
    p = float(successes) / float(n)
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def cluster_bootstrap_tier_rates(
    crss: pd.Series,
    y: pd.Series | np.ndarray,
    clusters: pd.Series,
    sample_weight: pd.Series | np.ndarray | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """PSU cluster-bootstrap 95% CIs for survey-weighted U5M rate within each CRSS tier."""
    y_arr = np.asarray(y, dtype=float)
    risk_cat = categorize_risk(crss)
    w_arr = None if sample_weight is None else np.asarray(
        sample_weight.loc[risk_cat.index] if isinstance(sample_weight, pd.Series) else sample_weight,
        dtype=float,
    )
    cl = clusters.loc[risk_cat.index] if isinstance(clusters, pd.Series) else pd.Series(clusters)
    unique_clusters = cl.unique()
    rng = np.random.default_rng(random_state)
    tier_boot_rates: dict[str, list[float]] = {t: [] for t in ["Low", "Moderate", "High", "Very High"]}

    for _ in range(n_boot):
        sampled = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
        idx = cl.isin(sampled).values
        if idx.sum() == 0:
            continue
        boot_tiers = risk_cat.iloc[idx] if hasattr(risk_cat, "iloc") else risk_cat[idx]
        boot_y = y_arr[idx]
        boot_w = None if w_arr is None else w_arr[idx]
        for tier in tier_boot_rates:
            mask = (boot_tiers == tier).values if hasattr(boot_tiers, "values") else (boot_tiers == tier)
            if int(mask.sum()) == 0:
                continue
            if boot_w is not None:
                rate = float(np.average(boot_y[mask], weights=boot_w[mask]))
            else:
                rate = float(boot_y[mask].mean())
            tier_boot_rates[tier].append(rate * 100)

    out: dict[str, dict[str, float]] = {}
    for tier, rates in tier_boot_rates.items():
        if not rates:
            out[tier] = {"ci_low": np.nan, "ci_high": np.nan, "mean": np.nan}
            continue
        out[tier] = {
            "ci_low": float(np.quantile(rates, alpha / 2)),
            "ci_high": float(np.quantile(rates, 1 - alpha / 2)),
            "mean": float(np.mean(rates)),
        }
    return out


def crss_tier_summary_with_ci(
    crss: pd.Series,
    y: pd.Series | np.ndarray,
    clusters: pd.Series | None = None,
    sample_weight: pd.Series | np.ndarray | None = None,
    n_boot: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """CRSS tier counts, weighted rates, Wilson intervals, and optional cluster-bootstrap CIs."""
    base = crss_tier_summary(crss, y, sample_weight)
    y_arr = np.asarray(y)
    risk_cat = categorize_risk(crss)
    boot_ci: dict[str, dict[str, float]] = {}
    if clusters is not None:
        boot_ci = cluster_bootstrap_tier_rates(
            crss, y, clusters, sample_weight, n_boot=n_boot, random_state=random_state
        )

    wilson_lo: list[float] = []
    wilson_hi: list[float] = []
    boot_lo: list[float] = []
    boot_hi: list[float] = []
    for _, row in base.iterrows():
        tier = row["tier"]
        mask = (risk_cat == tier).values
        n = int(mask.sum())
        if n == 0:
            wilson_lo.append(np.nan)
            wilson_hi.append(np.nan)
            boot_lo.append(np.nan)
            boot_hi.append(np.nan)
            continue
        successes = int(y_arr[mask].sum())
        lo, hi = wilson_score_interval(successes, n)
        wilson_lo.append(round(lo * 100, 2))
        wilson_hi.append(round(hi * 100, 2))
        if tier in boot_ci:
            boot_lo.append(round(boot_ci[tier]["ci_low"], 2))
            boot_hi.append(round(boot_ci[tier]["ci_high"], 2))
        else:
            boot_lo.append(np.nan)
            boot_hi.append(np.nan)

    base["wilson_ci_low_pct"] = wilson_lo
    base["wilson_ci_high_pct"] = wilson_hi
    base["cluster_boot_ci_low_pct"] = boot_lo
    base["cluster_boot_ci_high_pct"] = boot_hi
    return base


def _tier_monotonicity_score(tier_df: pd.DataFrame) -> float:
    """Higher is better: penalize non-monotonic observed mortality across tiers."""
    rates = tier_df["rate_pct"].dropna().tolist()
    if len(rates) < 2:
        return 0.0
    violations = sum(max(0.0, rates[i - 1] - rates[i]) for i in range(1, len(rates)))
    return -violations


def derive_crss_weights_external(
    proba: np.ndarray,
    svi: pd.Series,
    hds: pd.Series,
    y: pd.Series | np.ndarray,
    sample_weight: pd.Series | None = None,
    wp_bounds: tuple[float, float] = (0.35, 0.85),
    step: float = 0.05,
    min_component: float = 0.05,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Derive CRSS weights on an external validation split by maximizing survey-weighted
    ROC-AUC of the raw composite (z-scored within validation). Ties break toward
    monotonic tier mortality and toward probability-heavy weights.
    """
    y_arr = np.asarray(y)
    sw = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    z_p, z_svi, z_hds = crss_component_zscores(proba, svi, hds)

    search_rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    wp_vals = np.arange(wp_bounds[0], wp_bounds[1] + step / 2, step)
    for wp in wp_vals:
        ws_max = 1.0 - wp - min_component
        if ws_max < min_component:
            continue
        for ws in np.arange(min_component, ws_max + step / 2, step):
            wh = 1.0 - wp - ws
            if wh < min_component - 1e-9:
                continue
            weights = _weights_dict(wp, ws, wh)
            raw = crss_raw_score(z_p, z_svi, z_hds, weights)
            try:
                auc = float(roc_auc_score(y_arr, raw, sample_weight=sw))
            except ValueError:
                continue
            crss_val = pd.Series(scale_crss_raw(raw), name="CRSS")
            tier_df = crss_tier_summary(crss_val, y, sample_weight)
            mono = _tier_monotonicity_score(tier_df)
            row = {
                "wp": round(wp, 4),
                "ws": round(ws, 4),
                "wh": round(wh, 4),
                "roc_auc_weighted": auc,
                "monotonicity_penalty": mono,
            }
            search_rows.append(row)
            score = (auc, mono, weights["P"])
            if best is None or score > (best["roc_auc_weighted"], best["monotonicity_penalty"], best["weights"]["P"]):
                best = {
                    "weights": weights,
                    "roc_auc_weighted": auc,
                    "monotonicity_penalty": mono,
                    "validation_tiers": tier_df,
                }

    if best is None:
        best = {
            "weights": CRSS_DEFAULT_WEIGHTS.copy(),
            "roc_auc_weighted": np.nan,
            "monotonicity_penalty": 0.0,
            "validation_tiers": pd.DataFrame(),
        }

    default_raw = crss_raw_score(z_p, z_svi, z_hds, CRSS_DEFAULT_WEIGHTS)
    try:
        default_auc = float(roc_auc_score(y_arr, default_raw, sample_weight=sw))
    except ValueError:
        default_auc = np.nan

    best["default_weights"] = CRSS_DEFAULT_WEIGHTS.copy()
    best["default_roc_auc_weighted"] = default_auc
    best["derivation_split"] = VAL_WAVE
    best["objective"] = "maximize survey-weighted ROC-AUC of raw CRSS on validation"
    return best, pd.DataFrame(search_rows).sort_values(
        ["roc_auc_weighted", "monotonicity_penalty", "wp"], ascending=[False, False, False]
    )


def crss_weight_sensitivity_analysis(
    proba: np.ndarray,
    svi: pd.Series,
    hds: pd.Series,
    y: pd.Series | np.ndarray,
    sample_weight: pd.Series | None = None,
    derived_weights: dict[str, float] | None = None,
    ref_stats: dict[str, float] | None = None,
    scale_bounds: dict[str, float] | None = None,
    prior_specs: dict[str, tuple[float, float, float]] | None = None,
) -> pd.DataFrame:
    """Tier mortality under derived + prior weight specifications (locked evaluation split)."""
    prior_specs = prior_specs or CRSS_PRIOR_SPECS
    specs: dict[str, tuple[float, float, float]] = dict(prior_specs)
    if derived_weights is not None:
        specs["validation_derived"] = _weights_tuple(derived_weights)

    rows: list[dict[str, Any]] = []
    for label, (wp, ws, wh) in specs.items():
        weights = _weights_dict(wp, ws, wh)
        crss = compute_crss(proba, svi, hds, weights=weights, ref_stats=ref_stats, scale_bounds=scale_bounds)
        tier_df = crss_tier_summary(crss, y, sample_weight)
        for _, tr in tier_df.iterrows():
            rows.append({
                "weights": label,
                "wp": wp,
                "ws": ws,
                "wh": wh,
                "tier": tr["tier"],
                "rate_pct": tr["rate_pct"],
                "n": tr["n"],
            })
    return pd.DataFrame(rows)


def format_crss_formula(weights: dict[str, float]) -> str:
    return (
        f"z({weights['P']:.2f}*P + {weights['SVI']:.2f}*SVI_exploratory + "
        f"{weights['HDS']:.2f}*HDS_exploratory) -> 0-100"
    )


def compute_cmrs(proba: np.ndarray, svi: pd.Series, hds: pd.Series) -> pd.Series:
    """Deprecated alias — use compute_crss."""
    return compute_crss(proba, svi, hds)


def categorize_risk(crss: pd.Series) -> pd.Series:
    return pd.cut(crss, bins=[-0.1, 25, 50, 75, 100.1], labels=["Low", "Moderate", "High", "Very High"])


def plot_crss_figure(
    crss: pd.Series,
    risk_cat: pd.Series,
    y_true: pd.Series | None = None,
    output_path: Path | None = None,
) -> Path:
    """CRSS distribution and risk-category bar chart for publication."""
    path = output_path or OUTPUT_DIR / "phase12_crss_distribution.png"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].hist(crss, bins=30, color="steelblue", edgecolor="white", alpha=0.85)
    axes[0].axvline(25, color="grey", linestyle="--", linewidth=1)
    axes[0].axvline(50, color="grey", linestyle="--", linewidth=1)
    axes[0].axvline(75, color="grey", linestyle="--", linewidth=1)
    axes[0].set_xlabel("CRSS (0--100)")
    axes[0].set_ylabel("Count")
    axes[0].set_title(f"CRSS distribution (BDHS {TEST_WAVE} test)")

    counts = risk_cat.value_counts().reindex(["Low", "Moderate", "High", "Very High"]).fillna(0)
    colors = ["#2ecc71", "#f1c40f", "#e67e22", "#c0392b"]
    axes[1].bar(counts.index.astype(str), counts.values, color=colors, edgecolor="white")
    axes[1].set_xlabel("Risk category")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Population risk stratification")

    if y_true is not None:
        u5m_rate = (
            pd.DataFrame({"crss": crss, "y": y_true, "cat": risk_cat})
            .groupby("cat", observed=False)["y"]
            .mean()
            .reindex(["Low", "Moderate", "High", "Very High"])
        )
        for i, (cat, rate) in enumerate(u5m_rate.items()):
            if pd.notna(rate):
                axes[1].text(i, counts.iloc[i] * 0.02, f"U5M={rate:.1%}", ha="center", fontsize=8)

    fig.suptitle("Composite Risk Stratification Score (CRSS)")
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


# =============================================================================
# PHASE 13 — ROBUSTNESS + THEORY CONSISTENCY (DAG-informed, not causal discovery)
# =============================================================================
def _feature_dag_key(feat: str) -> str | None:
    for key in CAUSAL_DAG:
        if feat == key or feat.startswith(f"{key}_"):
            return key
    return None


def _partial_association(
    x: pd.Series,
    y: pd.Series,
    adjust_cols: list[str],
    frame: pd.DataFrame,
) -> tuple[float, float]:
    """Pearson r on OLS residuals (conditional association given adjust_cols)."""
    cols = [x.name, y.name] + [c for c in adjust_cols if c in frame.columns and c != x.name]
    sub = frame[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < 30:
        return np.nan, np.nan
    y_arr = sub[y.name].values
    x_arr = sub[x.name].values
    if not adjust_cols:
        r, p = pearsonr(x_arr, y_arr)
        return float(r), float(p)
    Z = sub[[c for c in adjust_cols if c in sub.columns]].values
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    x_res = x_arr - LinearRegression().fit(Z, x_arr).predict(Z)
    y_res = y_arr - LinearRegression().fit(Z, y_arr).predict(Z)
    if np.std(x_res) < 1e-12 or np.std(y_res) < 1e-12:
        return 0.0, 1.0
    r, p = pearsonr(x_res, y_res)
    return float(r), float(p)


def theory_consistency_check(df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """
    DAG-informed theory consistency: marginal vs partial association with target.
    Uses residual-based conditional independence tests (not causal discovery).
    """
    rows = []
    dag_vars = sorted(CAUSAL_DAG.keys())
    if features:
        dag_vars = sorted({k for f in features if (k := _feature_dag_key(f)) is not None} | set(dag_vars))
    work = df.copy()
    work["target"] = pd.to_numeric(work["target"], errors="coerce")
    for var in dag_vars:
        if var not in work.columns:
            continue
        x = pd.to_numeric(work[var], errors="coerce")
        y = work["target"]
        sub_mask = x.notna() & y.notna()
        if sub_mask.sum() < 30:
            continue
        frame = work.loc[sub_mask].copy()
        frame[var] = pd.to_numeric(frame[var], errors="coerce")
        marg_r, marg_p = _partial_association(frame[var], frame["target"], [], frame)
        adjust = [c for c in DAG_ADJUSTMENT_SETS.get(var, []) if c in frame.columns]
        partial_r, partial_p = _partial_association(frame[var], frame["target"], adjust, frame)
        rows.append({
            "variable": var,
            "dag_children": ", ".join(CAUSAL_DAG[var]),
            "adjustment_set": ", ".join(adjust) if adjust else "(none)",
            "marginal_r": round(marg_r, 4) if pd.notna(marg_r) else np.nan,
            "marginal_p": round(marg_p, 4) if pd.notna(marg_p) else np.nan,
            "partial_r": round(partial_r, 4) if pd.notna(partial_r) else np.nan,
            "partial_p": round(partial_p, 4) if pd.notna(partial_p) else np.nan,
            "conditional_independence_at_alpha_0.05": bool(partial_p >= 0.05) if pd.notna(partial_p) else None,
            "theory_note": (
                "Expected association with U5M" if var != "v025"
                else "Test v025 independent of target | mediators (v190, m14)"
            ),
        })
    return pd.DataFrame(rows)


def validate_causal_dag(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Deprecated alias — use theory_consistency_check()."""
    return theory_consistency_check(df, features)


def _subgroup_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    proba: np.ndarray,
    weights: pd.Series | None,
) -> dict[str, float]:
    w = weights.values if weights is not None else None
    m = compute_evaluation_metrics(y_true, y_pred, proba, w)
    out = {
        "roc_auc": m.get("roc_auc_weighted", m["roc_auc_unweighted"]),
        "pr_auc": m.get("pr_auc_weighted", m["pr_auc_unweighted"]),
        "sensitivity": m.get("sensitivity_weighted", m["sensitivity_unweighted"]),
        "specificity": m.get("specificity_weighted", m["specificity_unweighted"]),
        "ppv": m.get("precision_weighted", m["precision_unweighted"]),
        "npv": m.get("npv_weighted", m["npv_unweighted"]),
        "f1": m.get("f1_weighted", m["f1_unweighted"]),
    }
    return {k: round(float(v), 4) for k, v in out.items()}


def _weighted_positive_rate(y_pred: np.ndarray, sample_weight: np.ndarray | None) -> float:
    y_pred = np.asarray(y_pred, dtype=float)
    if sample_weight is None:
        return float(y_pred.mean())
    w = np.asarray(sample_weight, dtype=float)
    w = w / w.sum()
    return float(np.sum(w * y_pred))


def formal_fairness_evaluation(
    test_raw: pd.DataFrame,
    y_true: pd.Series,
    proba: np.ndarray,
    sample_weight: pd.Series | None,
    threshold: float,
    min_n: int = 30,
    group_specs: list[tuple[str, str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Formal fairness diagnostics at a fixed threshold:
    demographic parity, equalized odds (TPR/FPR gaps), calibration parity (ECE gaps).
    """
    group_specs = group_specs or [("v025", "residence"), ("v190", "wealth"), ("v106", "education")]
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tw = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    detail_rows: list[dict[str, Any]] = []
    gap_rows: list[dict[str, Any]] = []

    for group_col, label in group_specs:
        if group_col not in test_raw.columns:
            continue
        group_metrics: list[dict[str, float]] = []
        for grp in sorted(test_raw[group_col].dropna().unique()):
            mask = (test_raw[group_col] == grp).values
            if int(mask.sum()) < min_n or y_true[mask].nunique() < 2:
                continue
            w_g = tw[mask] if tw is not None else None
            rates = _binary_classification_rates(y_true[mask].values, y_pred[mask], w_g)
            sg = _subgroup_metrics(y_true[mask], y_pred[mask], proba[mask], pd.Series(w_g) if w_g is not None else None)
            ece = expected_calibration_error(y_true[mask].values, proba[mask], sample_weight=w_g)
            row = {
                "attribute": label,
                "group": grp,
                "n": int(mask.sum()),
                "demographic_parity_rate": round(_weighted_positive_rate(y_pred[mask], w_g), 4),
                "tpr": round(float(rates["sensitivity"]), 4),
                "fpr": round(1.0 - float(rates["specificity"]), 4),
                "ece": round(float(ece), 4),
                "roc_auc": sg["roc_auc"],
            }
            detail_rows.append(row)
            group_metrics.append(row)

        if len(group_metrics) < 2:
            continue
        dp_vals = [g["demographic_parity_rate"] for g in group_metrics]
        tpr_vals = [g["tpr"] for g in group_metrics]
        fpr_vals = [g["fpr"] for g in group_metrics]
        ece_vals = [g["ece"] for g in group_metrics]
        gap_rows.append({
            "attribute": label,
            "demographic_parity_gap": round(max(dp_vals) - min(dp_vals), 4),
            "equalized_odds_tpr_gap": round(max(tpr_vals) - min(tpr_vals), 4),
            "equalized_odds_fpr_gap": round(max(fpr_vals) - min(fpr_vals), 4),
            "calibration_parity_ece_gap": round(max(ece_vals) - min(ece_vals), 4),
            "n_groups": len(group_metrics),
        })

    return pd.DataFrame(detail_rows), pd.DataFrame(gap_rows)


def verify_no_household_id_leakage(features: list[str]) -> dict[str, Any]:
    """Confirm household/cluster identifiers are not model inputs."""
    forbidden = {"caseid", "v021", "v022", "v005", "hhid", "cluster", "stratum"}
    leaked = [f for f in features if f in forbidden or any(f.startswith(f"{x}_") for x in forbidden)]
    return {"leaked_features": leaked, "passed": len(leaked) == 0}


def run_predictor_ablation_fixed_features(
    final_features: list[str],
    excluded_raw: list[str],
    train_enc: pd.DataFrame,
    val_enc: pd.DataFrame,
    test_enc: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
    w_train: pd.Series,
    w_val: pd.Series,
    w_test: pd.Series,
    specification: str = "",
    primary_test_roc_auc: float | None = None,
    primary_test_pr_auc: float | None = None,
) -> dict[str, Any]:
    """
    Retrain ablated XGBoost on the primary feature set minus excluded raw predictors
    (no re-selection), preserving comparability across sensitivity specifications.
    """
    ablation_features = _columns_excluding_raw(final_features, excluded_raw)
    if len(ablation_features) < 8:
        raise ValueError(f"Too few features after excluding {excluded_raw}: {len(ablation_features)}")
    X_train = train_enc[ablation_features]
    X_val = val_enc[ablation_features]
    X_test = test_enc[ablation_features]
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
    test_proba = cal_model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= 0.5).astype(int)
    metrics = compute_evaluation_metrics(y_test, test_pred, test_proba, w_test)
    roc = float(metrics.get("roc_auc_weighted", metrics["roc_auc_unweighted"]))
    pr = float(metrics.get("pr_auc_weighted", metrics["pr_auc_unweighted"]))
    return {
        "specification": specification,
        "excluded_raw": excluded_raw,
        "n_features": len(ablation_features),
        "features": ablation_features,
        "calibration_method": cal_results["best_method"],
        "test_roc_auc_weighted": roc,
        "test_pr_auc_weighted": pr,
        "delta_roc_auc_vs_primary": None if primary_test_roc_auc is None else roc - primary_test_roc_auc,
        "delta_pr_auc_vs_primary": None if primary_test_pr_auc is None else pr - primary_test_pr_auc,
    }


def run_sensitivity_ablation_battery(
    final_features: list[str],
    train_enc: pd.DataFrame,
    val_enc: pd.DataFrame,
    test_enc: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
    w_train: pd.Series,
    w_val: pd.Series,
    w_test: pd.Series,
    primary_test_roc_auc: float,
    primary_test_pr_auc: float,
) -> pd.DataFrame:
    """Locked-test sensitivity ablations using fixed primary features minus excluded groups."""
    specs: list[tuple[str, list[str]]] = [
        ("primary (full model)", []),
        ("exclude m4", ["m4"]),
        ("exclude prior_u5_sibling", ["prior_u5_sibling"]),
        ("exclude m4 and prior_u5_sibling", ["m4", "prior_u5_sibling"]),
        ("exclude health-service (m14,m15,m17)", ["m14", "m15", "m17"]),
        ("birth-time surveillance (exclude m4,m14,m15,m17)", ["m4", "m14", "m15", "m17"]),
    ]
    rows: list[dict[str, Any]] = []
    for label, excluded in specs:
        if not excluded:
            rows.append({
                "specification": label,
                "excluded": "",
                "n_features": len(final_features),
                "test_roc_auc_weighted": primary_test_roc_auc,
                "test_pr_auc_weighted": primary_test_pr_auc,
                "delta_roc_auc": 0.0,
                "delta_pr_auc": 0.0,
            })
            continue
        result = run_predictor_ablation_fixed_features(
            final_features,
            excluded,
            train_enc,
            val_enc,
            test_enc,
            y_train,
            y_val,
            y_test,
            w_train,
            w_val,
            w_test,
            specification=label,
            primary_test_roc_auc=primary_test_roc_auc,
            primary_test_pr_auc=primary_test_pr_auc,
        )
        rows.append({
            "specification": result["specification"],
            "excluded": ",".join(excluded),
            "n_features": result["n_features"],
            "test_roc_auc_weighted": result["test_roc_auc_weighted"],
            "test_pr_auc_weighted": result["test_pr_auc_weighted"],
            "delta_roc_auc": result["delta_roc_auc_vs_primary"],
            "delta_pr_auc": result["delta_pr_auc_vs_primary"],
        })
    return pd.DataFrame(rows)


def _fairness_gaps_from_predictions(
    test_raw: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    proba: np.ndarray,
    sample_weight: pd.Series | None,
    group_specs: list[tuple[str, str]],
    min_n: int = 30,
) -> pd.DataFrame:
    """Fairness gaps from fixed binary predictions (not re-thresholded from proba)."""
    y_pred = np.asarray(y_pred, dtype=int)
    proba = np.asarray(proba)
    tw = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    gap_rows: list[dict[str, Any]] = []

    for group_col, label in group_specs:
        if group_col not in test_raw.columns:
            continue
        group_metrics: list[dict[str, float]] = []
        for grp in sorted(test_raw[group_col].dropna().unique()):
            mask = (test_raw[group_col] == grp).values
            if int(mask.sum()) < min_n or y_true[mask].nunique() < 2:
                continue
            w_g = tw[mask] if tw is not None else None
            rates = _binary_classification_rates(y_true[mask].values, y_pred[mask], w_g)
            ece = expected_calibration_error(y_true[mask].values, proba[mask], sample_weight=w_g)
            group_metrics.append({
                "demographic_parity_rate": round(_weighted_positive_rate(y_pred[mask], w_g), 4),
                "tpr": round(float(rates["sensitivity"]), 4),
                "fpr": round(1.0 - float(rates["specificity"]), 4),
                "ece": round(float(ece), 4),
            })
        if len(group_metrics) < 2:
            continue
        dp_vals = [g["demographic_parity_rate"] for g in group_metrics]
        tpr_vals = [g["tpr"] for g in group_metrics]
        fpr_vals = [g["fpr"] for g in group_metrics]
        ece_vals = [g["ece"] for g in group_metrics]
        gap_rows.append({
            "attribute": label,
            "demographic_parity_gap": round(max(dp_vals) - min(dp_vals), 4),
            "equalized_odds_tpr_gap": round(max(tpr_vals) - min(tpr_vals), 4),
            "equalized_odds_fpr_gap": round(max(fpr_vals) - min(fpr_vals), 4),
            "calibration_parity_ece_gap": round(max(ece_vals) - min(ece_vals), 4),
        })
    return pd.DataFrame(gap_rows)


def fairness_mitigation_analysis(
    val_raw: pd.DataFrame,
    y_val: pd.Series,
    val_proba: np.ndarray,
    w_val: pd.Series,
    test_raw: pd.DataFrame,
    y_test: pd.Series,
    test_proba: np.ndarray,
    w_test: pd.Series,
    pooled_youden: float,
    group_specs: list[tuple[str, str]] | None = None,
    min_n: int = 30,
) -> pd.DataFrame:
    """
    Compare pooled Youden threshold vs validation-fitted group-specific Youden thresholds
    applied on the locked test set (mitigation via post-hoc threshold adjustment).
    """
    group_specs = group_specs or [("v190", "wealth"), ("v106", "education")]
    val_proba = np.asarray(val_proba)
    test_proba = np.asarray(test_proba)
    pooled_pred = (test_proba >= pooled_youden).astype(int)
    pooled_gaps = _fairness_gaps_from_predictions(
        test_raw, y_test, pooled_pred, test_proba, w_test, group_specs, min_n
    )
    rows: list[dict[str, Any]] = []
    for _, prow in pooled_gaps.iterrows():
        rows.append({
            "attribute": prow["attribute"],
            "strategy": "pooled_youden",
            "demographic_parity_gap": prow["demographic_parity_gap"],
            "equalized_odds_tpr_gap": prow["equalized_odds_tpr_gap"],
            "equalized_odds_fpr_gap": prow["equalized_odds_fpr_gap"],
            "calibration_parity_ece_gap": prow["calibration_parity_ece_gap"],
        })

    for group_col, label in group_specs:
        if group_col not in val_raw.columns or group_col not in test_raw.columns:
            continue
        group_thresholds: dict[Any, float] = {}
        for grp in sorted(val_raw[group_col].dropna().unique()):
            mask = (val_raw[group_col] == grp).values
            if int(mask.sum()) < min_n or y_val[mask].nunique() < 2:
                continue
            w_g = w_val.values[mask] if w_val is not None else None
            group_thresholds[grp] = optimal_threshold_youden(
                y_val.values[mask], val_proba[mask], w_g
            )
        if len(group_thresholds) < 2:
            continue
        mitigated_pred = np.zeros(len(test_proba), dtype=int)
        for i, grp in enumerate(test_raw[group_col].values):
            thr = group_thresholds.get(grp, pooled_youden)
            mitigated_pred[i] = int(test_proba[i] >= thr)
        mitigated_gaps = _fairness_gaps_from_predictions(
            test_raw,
            y_test,
            mitigated_pred,
            test_proba,
            w_test,
            [(group_col, label)],
            min_n,
        )
        if mitigated_gaps.empty:
            continue
        mg = mitigated_gaps.iloc[0]
        rows.append({
            "attribute": label,
            "strategy": "group_youden_on_validation",
            "demographic_parity_gap": mg["demographic_parity_gap"],
            "equalized_odds_tpr_gap": mg["equalized_odds_tpr_gap"],
            "equalized_odds_fpr_gap": mg["equalized_odds_fpr_gap"],
            "calibration_parity_ece_gap": mg["calibration_parity_ece_gap"],
        })

        prev_thresholds: dict[Any, float] = {}
        for grp in sorted(val_raw[group_col].dropna().unique()):
            mask = (val_raw[group_col] == grp).values
            if int(mask.sum()) < min_n or y_val[mask].nunique() < 2:
                continue
            w_g = w_val.values[mask] if w_val is not None else None
            prev_thresholds[grp] = prevalence_matched_threshold(
                y_val.values[mask], val_proba[mask], w_g
            )
        if len(prev_thresholds) >= 2:
            prev_pred = np.zeros(len(test_proba), dtype=int)
            for i, grp in enumerate(test_raw[group_col].values):
                thr = prev_thresholds.get(grp, pooled_youden)
                prev_pred[i] = int(test_proba[i] >= thr)
            prev_gaps = _fairness_gaps_from_predictions(
                test_raw, y_test, prev_pred, test_proba, w_test, [(group_col, label)], min_n
            )
            if not prev_gaps.empty:
                pg = prev_gaps.iloc[0]
                rows.append({
                    "attribute": label,
                    "strategy": "group_prevalence_matched_on_validation",
                    "demographic_parity_gap": pg["demographic_parity_gap"],
                    "equalized_odds_tpr_gap": pg["equalized_odds_tpr_gap"],
                    "equalized_odds_fpr_gap": pg["equalized_odds_fpr_gap"],
                    "calibration_parity_ece_gap": pg["calibration_parity_ece_gap"],
                })
    return pd.DataFrame(rows)


def compare_probability_vs_crss(
    proba: pd.Series | np.ndarray,
    crss: pd.Series,
    y_true: pd.Series,
    sample_weight: pd.Series | None = None,
) -> pd.DataFrame:
    """Contrast calibrated-probability deciles with CRSS tiers on locked-test observed mortality."""
    proba = np.asarray(proba)
    y = np.asarray(y_true)
    w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if w is not None:
        w = w / w.sum()

    def _weighted_rate(mask: np.ndarray) -> float:
        if w is None:
            return float(y[mask].mean())
        return float(np.average(y[mask], weights=w[mask]))

    rows: list[dict[str, Any]] = []
    if w is None:
        prob_bins = pd.qcut(proba, 5, duplicates="drop")
    else:
        order = np.argsort(proba)
        cum = np.cumsum(w[order])
        quintile = np.searchsorted(cum, np.linspace(0, 1, 6)[1:-1])
        prob_bins = pd.Series(index=range(len(proba)), dtype="object")
        prob_bins.iloc[order[: quintile[0] + 1]] = "Q1"
        for qi in range(1, 4):
            prob_bins.iloc[order[quintile[qi - 1] + 1 : quintile[qi] + 1]] = f"Q{qi + 1}"
        prob_bins.iloc[order[quintile[3] + 1 :]] = "Q5"
    for tier in sorted(prob_bins.unique()):
        mask = (prob_bins == tier).values
        rows.append({
            "stratifier": "calibrated_probability_quintile",
            "tier": str(tier),
            "n": int(mask.sum()),
            "observed_u5m_rate": round(_weighted_rate(mask), 4),
        })

    risk_cat = categorize_risk(crss)
    for tier in ["Low", "Moderate", "High", "Very High"]:
        mask = (risk_cat == tier).values
        if int(mask.sum()) == 0:
            continue
        rows.append({
            "stratifier": "CRSS",
            "tier": tier,
            "n": int(mask.sum()),
            "observed_u5m_rate": round(_weighted_rate(mask), 4),
        })

    disc_kwargs: dict[str, Any] = {}
    if w is not None:
        disc_kwargs["sample_weight"] = w
    rows.append({
        "stratifier": "discrimination_summary",
        "tier": "roc_auc_probability",
        "n": len(y),
        "observed_u5m_rate": round(float(roc_auc_score(y, proba, **disc_kwargs)), 4),
    })
    rows.append({
        "stratifier": "discrimination_summary",
        "tier": "roc_auc_crss",
        "n": len(y),
        "observed_u5m_rate": round(float(roc_auc_score(y, crss.values, **disc_kwargs)), 4),
    })
    return pd.DataFrame(rows)


def run_predictor_ablation(
    excluded_raw: list[str],
    train_enc: pd.DataFrame,
    val_enc: pd.DataFrame,
    test_enc: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
    w_train: pd.Series,
    w_val: pd.Series,
    w_test: pd.Series,
    primary_test_roc_auc: float | None = None,
    primary_test_pr_auc: float | None = None,
) -> dict[str, Any]:
    """
    Retrain ablated XGBoost without excluded raw predictors; select calibration on validation;
    evaluate once on locked test (same protocol as primary model).
    """
    ablation_features, fs_log = run_feature_selection(
        train_enc, y_train, w_train, excluded_raw=excluded_raw
    )
    X_train = train_enc[ablation_features]
    X_val = val_enc[ablation_features]
    X_test = test_enc[ablation_features]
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
    test_proba = cal_model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= 0.5).astype(int)
    metrics = compute_evaluation_metrics(y_test, test_pred, test_proba, w_test)
    roc = float(metrics.get("roc_auc_weighted", metrics["roc_auc_unweighted"]))
    pr = float(metrics.get("pr_auc_weighted", metrics["pr_auc_unweighted"]))
    return {
        "excluded_raw": excluded_raw,
        "n_features": len(ablation_features),
        "features": ablation_features,
        "calibration_method": cal_results["best_method"],
        "test_roc_auc_weighted": roc,
        "test_pr_auc_weighted": pr,
        "delta_roc_auc_vs_primary": None if primary_test_roc_auc is None else roc - primary_test_roc_auc,
        "delta_pr_auc_vs_primary": None if primary_test_pr_auc is None else pr - primary_test_pr_auc,
        "selection_log": fs_log,
    }


def robustness_tests(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_raw: pd.DataFrame,
    features: list[str],
    test_weight: pd.Series | None = None,
    clusters: pd.Series | None = None,
    strata: pd.Series | None = None,
    X_train: pd.DataFrame | None = None,
    y_train: pd.Series | None = None,
    train_weight: pd.Series | None = None,
) -> dict[str, Any]:
    base_proba = model.predict_proba(X_test)[:, 1]
    tw = test_weight.loc[y_test.index] if test_weight is not None else None

    operating_points = None
    if X_train is not None and y_train is not None:
        train_proba = model.predict_proba(X_train)[:, 1]
        trw = train_weight.loc[y_train.index] if train_weight is not None else None
        operating_points = report_operating_points(
            y_train.values, train_proba, y_test.values, base_proba, trw, tw
        )

    youden_thr = (
        operating_points["thresholds"]["youden_train"]
        if operating_points is not None
        else 0.5
    )
    base_pred_default = (base_proba >= 0.5).astype(int)
    base_pred_youden = (base_proba >= youden_thr).astype(int)
    base_auc = (
        operating_points["discrimination"]["roc_auc_weighted"]
        if operating_points is not None
        else roc_auc_score(y_test, base_proba)
    )

    perturb_aucs = []
    rng = np.random.default_rng(42)
    for col in features[:5]:
        X_pert = X_test.copy()
        X_pert[col] = X_pert[col] + rng.normal(0, 0.1, len(X_pert))
        auc = roc_auc_score(y_test, model.predict_proba(X_pert)[:, 1])
        perturb_aucs.append({"feature": col, "auc_after_perturbation": auc, "delta": auc - base_auc})

    half = len(y_test) // 2
    stress_auc = roc_auc_score(y_test.iloc[:half], base_proba[:half])

    fairness = []
    for group_col, label in [("v025", "residence"), ("v190", "wealth"), ("v106", "education")]:
        if group_col not in test_raw.columns:
            continue
        for grp in test_raw[group_col].dropna().unique():
            mask = (test_raw[group_col] == grp).values
            if mask.sum() <= 30 or y_test[mask].nunique() < 2:
                continue
            sg_w = tw[mask] if tw is not None else None
            for op_label, pred in [
                ("default_0.50", base_pred_default[mask]),
                ("youden_train_optimized", base_pred_youden[mask]),
            ]:
                sg = _subgroup_metrics(y_test[mask], pred, base_proba[mask], sg_w)
                fairness.append({
                    "subgroup": label,
                    "group": grp,
                    "operating_point": op_label,
                    "n": int(mask.sum()),
                    **sg,
                })

    cluster_ci = {}
    design_ci = {}
    if clusters is not None and clusters.nunique() >= 2:
        cl = clusters.loc[y_test.index]
        cluster_ci["roc_auc"] = cluster_bootstrap_ci(
            y_test.values, base_proba, cl, "roc_auc", sample_weight=tw.values if tw is not None else None
        )
        cluster_ci["pr_auc"] = cluster_bootstrap_ci(
            y_test.values, base_proba, cl, "pr_auc", sample_weight=tw.values if tw is not None else None
        )
        if strata is not None and strata.nunique() >= 2:
            st = strata.loc[y_test.index]
            design_ci["roc_auc"] = stratum_cluster_bootstrap_ci(
                y_test.values, base_proba, cl, st, "roc_auc", sample_weight=tw.values if tw is not None else None
            )
            design_ci["pr_auc"] = stratum_cluster_bootstrap_ci(
                y_test.values, base_proba, cl, st, "pr_auc", sample_weight=tw.values if tw is not None else None
            )
            if tw is not None:
                design_ci["weighted_u5m_prevalence"] = taylor_linearized_weighted_proportion_se(
                    y_test.values, tw.values, cl
                )

    fairness_detail, fairness_gaps = formal_fairness_evaluation(
        test_raw, y_test, base_proba, tw, threshold=youden_thr
    )

    return {
        "discrimination": operating_points["discrimination"] if operating_points else {},
        "operating_points": operating_points,
        "base_auc": base_auc,
        "perturbation": pd.DataFrame(perturb_aucs),
        "temporal_stress_auc_half": stress_auc,
        "fairness": pd.DataFrame(fairness),
        "formal_fairness_detail": fairness_detail,
        "formal_fairness_gaps": fairness_gaps,
        "theory_consistency": theory_consistency_check(test_raw, features),
        "cluster_bootstrap_ci": cluster_ci,
        "design_bootstrap_ci": design_ci,
        "survey_design_note": survey_design_inference_note(),
    }


# =============================================================================
# PHASE 14 — POLICY MAPPING
# =============================================================================
POLICY_MAP = {
    "m14": "ANC visits → expand maternal health / antenatal care programs",
    "m3a": "Delivery assistance → skilled birth attendance initiatives",
    "m15": "Postnatal care → PNC follow-up and newborn care services",
    "v106": "Education → female education and literacy policy",
    "v190": "Wealth → poverty reduction and social protection",
    "v025": "Residence → rural health infrastructure investment",
    "bord": "Birth order → family planning counseling",
    "v201": "Parity → reproductive health services",
    "birth_interval": "Birth interval → birth spacing programs",
    "v212": "Age at first birth → adolescent health policy",
    "v012": "Maternal age → targeted maternal care for high-risk ages",
    "h11": "Water source → safe drinking water and WASH programs",
    "h31": "Toilet facility → sanitation and hygiene infrastructure",
    "h21": "Cooking fuel → indoor air pollution / clean energy policy",
    "v157": "Tetanus vaccination → immunization outreach",
    "v159": "Child vaccination → EPI / routine immunization strengthening",
    "v161": "Bednet use → malaria prevention programs",
    "edu_x_wealth": "Education–wealth interaction → equity-focused social protection",
    "bord_x_parity": "Birth order–parity interaction → reproductive health counseling",
    "res_x_region": "Residence–region interaction → geographically targeted outreach",
    "m4": "Breastfeeding duration → infant nutrition and lactation support",
    "m17": "Tetanus protection → maternal immunization programs",
    "h22": "Water on premises → household WASH access",
    "prior_u5_sibling": "Prior sibling U5M → high-risk household case management",
    "v023": "Admin zone → subnational program targeting",
    "v024": "Division/region → regional health planning",
}


def policy_for_feature(feature: str) -> str:
    """Map one-hot or engineered feature names to policy implications."""
    if feature in POLICY_MAP:
        return POLICY_MAP[feature]
    for key, policy in POLICY_MAP.items():
        if feature.startswith(f"{key}_"):
            return policy
    return "Review domain-specific program alignment"


def policy_translation_table(features: list[str]) -> pd.DataFrame:
    return pd.DataFrame([
        {"feature": f, "intervention": policy_for_feature(f)}
        for f in features
    ])


# =============================================================================
# MASTER RUNNER
# =============================================================================
def run_full_pipeline() -> dict[str, Any]:
    results: dict[str, Any] = {}
    log = print

    log("PHASE 1: Loading data...")
    train_raw, val_raw, test_raw = load_datasets()
    train_raw = add_derived_columns(create_target(train_raw))
    val_raw = add_derived_columns(create_target(val_raw))
    test_raw = add_derived_columns(create_target(test_raw))
    train_design = extract_survey_design(train_raw, train_raw.index)
    val_design = extract_survey_design(val_raw, val_raw.index)
    test_design = extract_survey_design(test_raw, test_raw.index)
    results["phase1"] = {
        "train_shape": train_raw.shape,
        "val_shape": val_raw.shape,
        "test_shape": test_raw.shape,
        "train_wave": TRAIN_WAVE,
        "val_wave": VAL_WAVE,
        "test_wave": TEST_WAVE,
        "train_waves": [TRAIN_WAVE],
        "target_definition": "under-5 mortality: (b5==0) & (b7<60 months)",
        "excluded_post_u5_deaths_train": int(train_raw["excluded_post_u5_death"].sum()),
        "excluded_post_u5_deaths_val": int(val_raw["excluded_post_u5_death"].sum()),
        "excluded_post_u5_deaths_test": int(test_raw["excluded_post_u5_death"].sum()),
        "train_mortality": mortality_rate(train_raw, train_design["sample_weight"]),
        "val_mortality": mortality_rate(val_raw, val_design["sample_weight"]),
        "test_mortality": mortality_rate(test_raw, test_design["sample_weight"]),
        "target_plot": plot_target_distribution(train_raw, val_raw, test_raw),
        "survey_design_note": survey_design_inference_note(),
        "split_policy": "2014 train; 2017-18 validation (model/calibration selection); 2022 locked test",
    }

    log("PHASE 2: Cleaning & preprocessing...")
    features = select_model_features(train_raw)
    train_num = coerce_numeric_features(train_raw, features)
    val_num = coerce_numeric_features(val_raw, features)
    test_num = coerce_numeric_features(test_raw, features)
    cat_discrete = [c for c in features if c in STRICT_CATEGORICAL or c in CATEGORICAL_COLS]
    train_num = _discretize_categorical_columns(train_num, cat_discrete)
    val_num = _discretize_categorical_columns(val_num, cat_discrete)
    test_num = _discretize_categorical_columns(test_num, cat_discrete)
    train_imp, val_imp, dropped = hierarchical_impute(train_num, val_num, features)
    _, test_imp, _ = hierarchical_impute(train_num, test_num, features)
    outlier_plot = plot_outlier_boxplots(train_imp, features)
    train_eng, val_eng, test_eng = engineer_features_splits(train_imp, val_imp, test_imp)
    train_enc, val_enc, test_enc, enc_artifacts = encode_and_scale_splits(train_eng, val_eng, test_eng)
    results["phase2"] = {
        "dropped_high_missing": dropped,
        "outlier_plot": outlier_plot,
        "n_features": len(train_enc.columns),
        "encoding": {k: v.get("n_unknown_test", 0) for k, v in enc_artifacts.get("encoders", {}).items()},
        "encoding_method": enc_artifacts.get("encoding_method", "one_hot_train_only"),
    }

    log("PHASE 3: Domain structuring...")
    results["phase3"] = {"domains": build_domain_structure()}

    log("PHASE 4: Feature engineering...")
    y_train = train_raw.loc[train_enc.index, "target"]
    y_val = val_raw.loc[val_enc.index, "target"]
    y_test = test_raw.loc[test_enc.index, "target"]
    w_train = train_design["sample_weight"]
    w_val = val_design["sample_weight"]
    w_test = test_design["sample_weight"]
    clusters_train = wave_cluster_ids(train_raw, train_enc.index)
    if clusters_train is None:
        clusters_train = train_design.get("cluster")
    baseline = train_baseline_rf(train_enc, y_train, test_enc, y_test, w_train, w_test)
    results["phase4"] = {"baseline_rf": {k: v for k, v in baseline.items() if k != "model"}}

    log("PHASE 5: Exploratory PCA indices (not in ML model)...")
    train_latent, val_latent, pca_meta = build_pca_exploratory_indices(
        train_imp, val_imp, y_train, w_train
    )
    _, test_latent, _ = build_pca_exploratory_indices(train_imp, test_imp, y_train, w_train)
    results["phase5"] = {
        "pca_loadings": pca_meta,
        "note": "Exploratory PCA only — feeds CRSS, not predictive modeling",
    }

    log("PHASE 6: Feature selection (no SHAP loop)...")
    if train_enc.isna().any().any() or val_enc.isna().any().any() or test_enc.isna().any().any():
        train_enc, val_enc, test_enc = fillna_train_median(train_enc, val_enc, test_enc)
    final_features, fs_log = run_feature_selection(train_enc, y_train, w_train)
    X_train = train_enc[final_features].copy()
    X_val = val_enc[final_features].copy()
    X_test = test_enc[final_features].copy()
    results["phase6"] = {"final_features": final_features, "selection_log": fs_log}

    log("PHASE 7: Cost-sensitive learning (SMOTE removed)...")
    cost_strategy = document_cost_sensitive_strategy(y_train)
    results["phase7"] = {"strategy": cost_strategy, "sampling": "none — survey structure preserved"}

    log("PHASE 8: Survey-weighted model training (selection metrics on validation)...")
    model_comparison, fitted_models, best_model_name, cluster_cv = train_and_compare_models(
        X_train, y_train, X_val, y_val, w_train, w_val, clusters_train
    )
    best_model = fitted_models[best_model_name]
    xgb_model = fitted_models["xgboost"]
    results["phase8"] = {
        "comparison": model_comparison,
        "comparison_eval_split": VAL_WAVE,
        "best_model": best_model_name,
        "cluster_cv": cluster_cv,
        "evaluation_note": EVALUATION_NOTE,
    }

    log("PHASE 9: Temporal validation (train vs validation)...")
    temporal_report = temporal_validation_report(
        fitted_models, X_train, y_train, X_val, y_val, final_features, w_val, w_train
    )
    test_drift = temporal_validation_report(
        fitted_models, X_train, y_train, X_test, y_test, final_features, w_test, w_train
    )
    results["phase9"] = {
        "report": temporal_report,
        "feature_drift": temporal_report.attrs.get("feature_drift"),
        "domain_kl": temporal_report.attrs.get("domain_kl"),
        "threshold_stability": temporal_report.attrs.get("threshold_stability"),
        "operating_points": temporal_report.attrs.get("operating_points"),
        "test_drift": test_drift.attrs.get("feature_drift"),
    }

    log("PHASE 10: Calibration & model selection on validation; final metrics on test...")
    best_model_name, cal_results, cal_comparison = select_best_calibrated_model(
        fitted_models, X_train, y_train, X_val, y_val, w_train, w_val
    )
    cal_plot = calibrate_model(
        fitted_models[best_model_name], X_train, y_train, X_test, y_test, w_train, w_test, plot_curve=True
    )
    selected_method = cal_results["best_method"]
    cal_model = cal_results["results"][selected_method]["model"]
    cal_proba = cal_model.predict_proba(X_test)[:, 1]
    prob_true, prob_pred = weighted_calibration_curve(y_test.values, cal_proba, w_test.values)
    cal_path = OUTPUT_DIR / "phase10_calibration_curve.png"
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.plot(prob_pred, prob_true, marker="o", label=f"{selected_method} (v005-weighted; locked test)")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of U5 deaths")
    ax.set_title(f"Weighted calibration curve — BDHS {TEST_WAVE} test")
    ax.legend()
    fig.savefig(cal_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    cal_results["curve_path"] = cal_path
    train_cal_proba = cal_model.predict_proba(X_train)[:, 1]
    operating_points = report_operating_points(
        y_train.values, train_cal_proba, y_test.values, cal_proba, w_train.values, w_test.values
    )
    op_path = OUTPUT_DIR / "operating_points.csv"
    operating_points["classification"].to_csv(op_path, index=False)

    roc_pr_path, curve_metrics = plot_roc_pr_curves(
        y_test.values, cal_proba, w_test.values,
        OUTPUT_DIR / "roc_pr_curves.png",
        title=f"Calibrated U5M model — BDHS {TEST_WAVE} locked test",
    )
    dca_path, dca_table = plot_decision_curve(
        y_test.values, cal_proba, w_test.values,
        OUTPUT_DIR / "decision_curve_analysis.png",
    )
    dca_table.to_csv(OUTPUT_DIR / "decision_curve_analysis.csv", index=False)

    cluster_ci = {}
    design_ci = {}
    test_clusters = test_design.get("cluster")
    test_strata = test_design.get("stratum")
    if test_clusters is not None and test_clusters.nunique() >= 2:
        cl = test_clusters.loc[y_test.index]
        cluster_ci["roc_auc"] = cluster_bootstrap_ci(
            y_test.values, cal_proba, cl, "roc_auc", sample_weight=w_test.values
        )
        cluster_ci["pr_auc"] = cluster_bootstrap_ci(
            y_test.values, cal_proba, cl, "pr_auc", sample_weight=w_test.values
        )
        if test_strata is not None and test_strata.nunique() >= 2:
            st = test_strata.loc[y_test.index]
            design_ci["roc_auc"] = stratum_cluster_bootstrap_ci(
                y_test.values, cal_proba, cl, st, "roc_auc", sample_weight=w_test.values
            )
            design_ci["pr_auc"] = stratum_cluster_bootstrap_ci(
                y_test.values, cal_proba, cl, st, "pr_auc", sample_weight=w_test.values
            )
            design_ci["weighted_u5m_prevalence"] = taylor_linearized_weighted_proportion_se(
                y_test.values, w_test.values, cl
            )

    results["phase10"] = {
        "best_model": best_model_name,
        "model_selection_split": VAL_WAVE,
        "final_eval_split": TEST_WAVE,
        "selection_note": "Classifier and calibration chosen on validation; 2022 test evaluated once",
        "calibration_comparison": cal_comparison,
        "best_calibration": cal_results["best_method"],
        "brier_scores": {k: v["brier"] for k, v in cal_results["results"].items()},
        "ece": {k: {"test": v["ece_test"], "train": v["ece_train"], "gap": v["ece_gap"]} for k, v in cal_results["results"].items()},
        "operating_points": operating_points,
        "operating_points_path": op_path,
        "roc_pr_curves_path": roc_pr_path,
        "roc_pr_metrics": curve_metrics,
        "decision_curve_path": dca_path,
        "cluster_bootstrap_ci": cluster_ci,
        "design_bootstrap_ci": design_ci,
    }

    log("PHASE 11: SHAP explainability (XGBoost only, post-hoc)...")
    shap_paths = generate_shap_report(xgb_model, X_train, X_test)
    results["phase11"] = {
        "paths": {k: str(v) for k, v in shap_paths.items() if isinstance(v, Path)},
        "policy_table": shap_paths.get("policy_table"),
        "policy_table_path": str(shap_paths.get("policy_table_path", "")),
    }

    log("PHASE 12: CRSS risk scoring (validation-derived weights)...")
    val_cal_proba = cal_model.predict_proba(X_val)[:, 1]
    crss_derivation, crss_weight_search = derive_crss_weights_external(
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
    val_z = crss_component_zscores(
        val_cal_proba,
        val_latent["SVI_PCA_exploratory"],
        val_latent["HDS_PCA_exploratory"],
    )
    val_raw_derived = crss_raw_score(val_z[0], val_z[1], val_z[2], derived_weights)
    crss_scale_bounds = {"raw_min": float(val_raw_derived.min()), "raw_max": float(val_raw_derived.max())}

    crss = compute_crss(
        cal_proba,
        test_latent["SVI_PCA_exploratory"],
        test_latent["HDS_PCA_exploratory"],
        weights=derived_weights,
        ref_stats=crss_ref_stats,
        scale_bounds=crss_scale_bounds,
    )
    risk_cat = categorize_risk(crss)
    crss_plot = plot_crss_figure(crss, risk_cat, y_test)
    test_clusters = test_design.get("cluster")
    if test_clusters is not None:
        test_clusters = test_clusters.loc[crss.index]
    tier_df = crss_tier_summary_with_ci(crss, y_test, test_clusters, w_test)
    tier_ci_path = OUTPUT_DIR / "crss_tier_summary_with_ci.csv"
    tier_df.to_csv(tier_ci_path, index=False)
    tier_records = [
        {"cat": row["tier"], "observed_rate": row["rate_pct"] / 100, "n": int(row["n"])}
        for _, row in tier_df.iterrows()
    ]

    sensitivity_df = crss_weight_sensitivity_analysis(
        cal_proba,
        test_latent["SVI_PCA_exploratory"],
        test_latent["HDS_PCA_exploratory"],
        y_test,
        w_test,
        derived_weights=derived_weights,
        ref_stats=crss_ref_stats,
        scale_bounds=crss_scale_bounds,
    )
    sensitivity_path = OUTPUT_DIR / "crss_weight_sensitivity.csv"
    sensitivity_df.to_csv(sensitivity_path, index=False)
    weight_search_path = OUTPUT_DIR / "crss_weight_search_validation.csv"
    crss_weight_search.to_csv(weight_search_path, index=False)

    crss_formula = format_crss_formula(derived_weights)
    results["phase12"] = {
        "crss_mean": float(crss.mean()),
        "crss_std": float(crss.std()),
        "risk_distribution": risk_cat.value_counts().to_dict(),
        "tier_mortality": tier_records,
        "derived_weights": derived_weights,
        "derived_weights_validation_auc": crss_derivation["roc_auc_weighted"],
        "default_weights_validation_auc": crss_derivation["default_roc_auc_weighted"],
        "weight_derivation": {
            "split": VAL_WAVE,
            "objective": crss_derivation["objective"],
            "default_weights": CRSS_DEFAULT_WEIGHTS,
            "derived_weights": derived_weights,
            "validation_auc_derived": crss_derivation["roc_auc_weighted"],
            "validation_auc_default": crss_derivation["default_roc_auc_weighted"],
            "validation_tiers_derived": crss_derivation.get("validation_tiers", pd.DataFrame()).to_dict(orient="records"),
        },
        "weight_sensitivity_path": sensitivity_path,
        "weight_search_path": weight_search_path,
        "tier_summary_path": tier_ci_path,
        "crss_plot": crss_plot,
        "formula": crss_formula,
    }

    log("PHASE 13: Robustness testing...")
    primary_roc = float(operating_points["discrimination"].get("roc_auc_weighted", np.nan))
    primary_pr = float(operating_points["discrimination"].get("pr_auc_weighted", np.nan))
    leakage_check = verify_no_household_id_leakage(final_features)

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
    m4_ablation_path = OUTPUT_DIR / "m4_ablation_sensitivity.csv"
    sensitivity_df[sensitivity_df["specification"].str.contains("m4", case=False, na=False) | (sensitivity_df["excluded"] == "")].to_csv(m4_ablation_path, index=False)

    val_cal_proba = cal_model.predict_proba(X_val)[:, 1]
    youden_thr = float(operating_points["thresholds"]["youden_train"])
    fairness_mitigation = fairness_mitigation_analysis(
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
    fairness_mitigation_path = OUTPUT_DIR / "fairness_mitigation_comparison.csv"
    fairness_mitigation.to_csv(fairness_mitigation_path, index=False)

    crss_vs_p = compare_probability_vs_crss(cal_proba, crss, y_test, w_test)
    crss_vs_p_path = OUTPUT_DIR / "crss_vs_probability_stratification.csv"
    crss_vs_p.to_csv(crss_vs_p_path, index=False)

    m4_ablation = run_predictor_ablation(
        excluded_raw=["m4"],
        train_enc=train_enc,
        val_enc=val_enc,
        test_enc=test_enc,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        w_train=w_train,
        w_val=w_val,
        w_test=w_test,
        primary_test_roc_auc=primary_roc,
        primary_test_pr_auc=primary_pr,
    )

    phase13 = robustness_tests(
        cal_model,
        X_test,
        y_test,
        test_raw.loc[test_enc.index],
        final_features,
        w_test,
        test_design.get("cluster"),
        test_design.get("stratum"),
        X_train,
        y_train,
        w_train,
    )
    fairness_detail_path = OUTPUT_DIR / "formal_fairness_detail.csv"
    fairness_gaps_path = OUTPUT_DIR / "formal_fairness_gaps.csv"
    phase13["formal_fairness_detail"].to_csv(fairness_detail_path, index=False)
    phase13["formal_fairness_gaps"].to_csv(fairness_gaps_path, index=False)
    phase13["m4_ablation"] = m4_ablation
    phase13["m4_ablation_path"] = m4_ablation_path
    phase13["sensitivity_ablation"] = sensitivity_df
    phase13["sensitivity_ablation_path"] = sensitivity_path
    phase13["leakage_check"] = leakage_check
    phase13["fairness_mitigation"] = fairness_mitigation
    phase13["fairness_mitigation_path"] = fairness_mitigation_path
    phase13["crss_vs_probability"] = crss_vs_p
    phase13["crss_vs_probability_path"] = crss_vs_p_path
    phase13["formal_fairness_detail_path"] = fairness_detail_path
    phase13["formal_fairness_gaps_path"] = fairness_gaps_path
    results["phase13"] = phase13

    log("PHASE 14: Policy mapping...")
    policy_df = policy_translation_table(final_features)
    policy_df.to_csv(OUTPUT_DIR / "phase14_policy_mapping.csv", index=False)
    results["phase14"] = {"policy_table": policy_df}

    best_row = cal_comparison.iloc[0]
    results["final_summary"] = {
        "best_model": best_model_name,
        "calibration_method": cal_results["best_method"],
        "target_definition": "under-5 mortality: (b5==0) & (b7<60 months)",
        "imbalance_strategy": "v005 sample_weight (LR/RF/LGBM); scale_pos_weight + v005 (XGBoost)",
        "encoding": "one-hot (train-only) for ML; weighted target encoding for exploratory PCA",
        "latent_indices": "Exploratory PCA only — feeds CRSS, not predictive modeling",
        "evaluation": EVALUATION_NOTE,
        "final_features": final_features,
        "discrimination": operating_points["discrimination"],
        "thresholds": operating_points["thresholds"],
        "classification_operating_points": operating_points["classification"].to_dict(orient="records"),
        "operating_points_note": operating_points["interpretation_note"],
        "temporal_test_roc_auc_weighted": float(best_row.get("roc_auc_weighted", np.nan)),
        "temporal_test_pr_auc_weighted": float(best_row.get("pr_auc_weighted", np.nan)),
        "cluster_bootstrap_roc_auc_ci": results["phase10"].get("cluster_bootstrap_ci", {}).get("roc_auc"),
        "cluster_bootstrap_pr_auc_ci": results["phase10"].get("cluster_bootstrap_ci", {}).get("pr_auc"),
        "design_bootstrap_roc_auc_ci": results["phase10"].get("design_bootstrap_ci", {}).get("roc_auc"),
        "design_bootstrap_pr_auc_ci": results["phase10"].get("design_bootstrap_ci", {}).get("pr_auc"),
        "m4_ablation": results["phase13"].get("m4_ablation"),
        "formal_fairness_gaps": results["phase13"].get("formal_fairness_gaps"),
        "roc_pr_curves_path": str(results["phase10"].get("roc_pr_curves_path", "")),
        "decision_curve_path": str(results["phase10"].get("decision_curve_path", "")),
        "shap_policy_table_path": results["phase11"].get("policy_table_path", ""),
        "crss_formula": results["phase12"]["formula"],
        "crss_weights": results["phase12"]["derived_weights"],
    }
    return results


if __name__ == "__main__":
    out = run_full_pipeline()
    fs = out["final_summary"]
    print("Pipeline complete.")
    print("Best model:", fs["best_model"])
    print("Final features:", fs["final_features"])
    print("\n--- Discrimination (threshold-independent, v005-weighted) ---")
    for k, v in fs["discrimination"].items():
        if "weighted" in k:
            print(f"  {k}: {v:.4f}")
    print("\n--- Classification operating points (calibrated, test set) ---")
    print(out["phase10"]["operating_points_path"])
    op_df = out["phase10"]["operating_points"]["classification"]
    print(op_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    ci = fs.get("cluster_bootstrap_roc_auc_ci") or {}
    pr_ci = fs.get("cluster_bootstrap_pr_auc_ci") or {}
    if ci:
        print(f"\nCluster-bootstrap ROC-AUC 95% CI: [{ci.get('ci_low', float('nan')):.4f}, {ci.get('ci_high', float('nan')):.4f}]")
    if pr_ci:
        print(f"Cluster-bootstrap PR-AUC 95% CI:  [{pr_ci.get('ci_low', float('nan')):.4f}, {pr_ci.get('ci_high', float('nan')):.4f}]")
    print("\nPublication figures:")
    print("  ROC + PR:", fs.get("roc_pr_curves_path"))
    print("  DCA:     ", fs.get("decision_curve_path"))
    print("  SHAP policy table:", fs.get("shap_policy_table_path"))
    print("\nOutputs saved to:", OUTPUT_DIR)
