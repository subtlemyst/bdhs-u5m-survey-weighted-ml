"""Dump manuscript table stats from one pipeline run (no full re-export)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cmrs_pipeline as p  # noqa: E402

OUT = ROOT / "outputs" / "table_stats.json"


def main() -> None:
    res = p.run_full_pipeline()
    fair = res["phase13"]["fairness"]
    sg = fair[fair["operating_point"] == "youden_train_optimized"].copy()
    stats = {
        "tier_mortality": res["phase12"].get("tier_mortality", []),
        "crss_mean": res["phase12"]["crss_mean"],
        "crss_std": res["phase12"]["crss_std"],
        "subgroup_youden": sg.to_dict(orient="records"),
        "perturbation": res["phase13"]["perturbation"].to_dict(orient="records"),
        "stress_auc_half": res["phase13"]["temporal_stress_auc_half"],
        "test_drift_top": res["phase9"].get("test_drift"),
    }
    if stats["test_drift_top"] is not None:
        stats["test_drift_top"] = stats["test_drift_top"].head(6).to_dict(orient="records")
    OUT.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
