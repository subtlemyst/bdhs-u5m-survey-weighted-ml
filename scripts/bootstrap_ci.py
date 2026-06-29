"""Compute survey-weighted cluster-bootstrap CIs (1000 PSU resamples)."""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cmrs_pipeline as p
from sklearn.impute import SimpleImputer
from sklearn.calibration import CalibratedClassifierCV
import pandas as pd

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

from sklearn.linear_model import LogisticRegression
lr = LogisticRegression(max_iter=3000, random_state=42)
lr.fit(X_train, y_train, sample_weight=w_train.values)
cal = CalibratedClassifierCV(lr, method="sigmoid", cv=2)
cal.fit(X_train, y_train, sample_weight=w_train.values)
cal_proba = cal.predict_proba(X_test)[:, 1]
cl = test_design["cluster"].loc[y_test.index]
roc = p.cluster_bootstrap_ci(y_test.values, cal_proba, cl, "roc_auc", w_test.values, n_boot=1000)
pr = p.cluster_bootstrap_ci(y_test.values, cal_proba, cl, "pr_auc", w_test.values, n_boot=1000)
print("ROC-AUC CI:", roc)
print("PR-AUC CI:", pr)
