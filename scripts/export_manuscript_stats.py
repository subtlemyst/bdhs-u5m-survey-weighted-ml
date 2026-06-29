"""Export manuscript statistics after full pipeline run."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cmrs_pipeline as p  # noqa: E402

OUT = ROOT / "outputs" / "manuscript_stats.json"


def main() -> None:
    print("Running pipeline for manuscript stats...")
    res = p.run_full_pipeline()
    fs = res["final_summary"]
    phase1 = res["phase1"]
    phase6 = res["phase6"]
    phase8 = res["phase8"]["comparison"]
    phase9 = res["phase9"]["report"]
    phase10 = res["phase10"]
    phase12 = res["phase12"]

    stats = {
        "train_n": phase1["train_shape"][0],
        "val_n": phase1["val_shape"][0],
        "test_n": phase1["test_shape"][0],
        "train_wave": phase1["train_wave"],
        "val_wave": phase1["val_wave"],
        "test_wave": phase1["test_wave"],
        "train_mortality_pct": round(phase1["train_mortality"] * 100, 2),
        "test_mortality_pct": round(phase1["test_mortality"] * 100, 2),
        "final_features": phase6["final_features"],
        "best_model": fs["best_model"],
        "calibration_method": fs["calibration_method"],
        "roc_auc": round(fs["discrimination"]["roc_auc_weighted"], 4),
        "pr_auc": round(fs["discrimination"]["pr_auc_weighted"], 4),
        "roc_ci": phase10.get("cluster_bootstrap_ci", {}).get("roc_auc", {}),
        "pr_ci": phase10.get("cluster_bootstrap_ci", {}).get("pr_auc", {}),
        "model_comparison": phase8.to_dict(orient="records"),
        "calibration_comparison": phase10["calibration_comparison"].to_dict(orient="records"),
        "temporal_report": phase9.to_dict(orient="records") if hasattr(phase9, "to_dict") else str(phase9),
        "operating_points": fs["classification_operating_points"],
        "crss_mean": phase12["crss_mean"],
        "crss_std": phase12["crss_std"],
        "crss_risk_distribution": phase12["risk_distribution"],
        "crss_weights": phase12["derived_weights"],
        "crss_weights_validation_auc": phase12["derived_weights_validation_auc"],
        "crss_default_validation_auc": phase12["default_weights_validation_auc"],
        "crss_formula": phase12["formula"],
        "tier_mortality": phase12.get("tier_mortality", []),
    }
    OUT.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
