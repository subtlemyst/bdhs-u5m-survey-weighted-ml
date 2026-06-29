"""Generate an easy-to-read PDF summary of the U5M project and paper."""
import json
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "outputs" / "manuscript_stats.json"
OUT = ROOT / "paper" / "U5M_Project_Summary.pdf"
FONT = Path(r"C:\Windows\Fonts\arial.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\arialbd.ttf")


def load_stats() -> dict:
    if STATS.exists():
        return json.loads(STATS.read_text(encoding="utf-8"))
    return {}


class SummaryPDF(FPDF):
    def __init__(self) -> None:
        super().__init__()
        self.add_font("Arial", "", str(FONT))
        self.add_font("Arial", "B", str(FONT_BOLD))
        self.set_auto_page_break(auto=True, margin=18)

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Arial", "B", 9)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, "Survey-Weighted U5M Risk Modeling - Project Summary", align="R")
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("Arial", "", 9)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    def title_block(self, title: str, subtitle: str) -> None:
        self.set_font("Arial", "B", 18)
        self.set_text_color(20, 60, 100)
        self.multi_cell(0, 9, title)
        self.ln(2)
        self.set_font("Arial", "", 11)
        self.set_text_color(60, 60, 60)
        self.multi_cell(0, 6, subtitle)
        self.ln(4)
        self.set_draw_color(20, 60, 100)
        self.set_line_width(0.4)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(6)

    def section(self, text: str) -> None:
        self.ln(3)
        self.set_font("Arial", "B", 13)
        self.set_text_color(20, 60, 100)
        self.multi_cell(0, 7, text)
        self.ln(2)

    def body(self, text: str) -> None:
        self.set_font("Arial", "", 10.5)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 5.5, text)
        self.ln(1)

    def bullet(self, text: str) -> None:
        self.set_font("Arial", "", 10.5)
        self.set_text_color(30, 30, 30)
        x = self.get_x()
        self.cell(6, 5.5, "-")
        self.set_x(x + 6)
        self.multi_cell(0, 5.5, text)
        self.ln(0.5)

    def table_row(self, cols: list[str], widths: list[int], header: bool = False) -> None:
        if header:
            self.set_font("Arial", "B", 9.5)
            self.set_fill_color(230, 238, 248)
        else:
            self.set_font("Arial", "", 9.5)
            self.set_fill_color(255, 255, 255)
        self.set_text_color(30, 30, 30)
        h = 7
        for col, w in zip(cols, widths):
            self.cell(w, h, col, border=1, fill=header)
        self.ln(h)


def build_pdf() -> Path:
    s = load_stats()
    roc = s.get("roc_auc", 0.8344)
    pr = s.get("pr_auc", 0.2526)
    roc_ci = s.get("roc_ci", {})
    pr_ci = s.get("pr_ci", {})
    roc_ci_str = f"[{roc_ci.get('ci_low', 0.814):.3f}, {roc_ci.get('ci_high', 0.856):.3f}]"
    pr_ci_str = f"[{pr_ci.get('ci_low', 0.207):.3f}, {pr_ci.get('ci_high', 0.301):.3f}]"
    train_n = s.get("train_n", 7886)
    val_n = s.get("val_n", 8759)
    test_n = s.get("test_n", 8784)
    cal_method = s.get("calibration_method", "isotonic")
    tier = s.get("tier_mortality") or []
    tier_map = {t["cat"]: t for t in tier} if tier else {}
    low_r = tier_map.get("Low", {}).get("observed_rate", 0.019) * 100
    mod_r = tier_map.get("Moderate", {}).get("observed_rate", 0.231) * 100
    hi_r = tier_map.get("High", {}).get("observed_rate", 0.426) * 100
    vhi_r = tier_map.get("Very High", {}).get("observed_rate", 0.607) * 100

    pdf = SummaryPDF()
    pdf.add_page()

    pdf.title_block(
        "Survey-Weighted U5M Risk Modeling",
        "Easy-to-understand summary of the project, approach, outcomes, and purpose\n"
        "Authors: Md. Rafiul Azam Chowdhury et al. | United International University, Dhaka\n"
        "Updated: BDHS 2014 train | BDHS 2017-18 validation | BDHS 2022 locked test",
    )

    pdf.section("What problem are we solving?")
    pdf.body(
        "Under-five mortality (U5M) measures how many children die before age 5. It is a key "
        "indicator of national child health. Bangladesh has improved over time, but risk is not "
        "equal everywhere: poverty, poor sanitation, low education, and weak health services "
        "still matter."
    )
    pdf.body(
        "Demographic and Health Survey (DHS) data provides nationally representative household "
        "information. Our goal is to use this data responsibly with machine learning to identify "
        "higher-risk children and support better targeting of limited public health resources."
    )

    pdf.section("What data did we use?")
    pdf.table_row(["Split", "Survey", "Role", "Size"], [28, 38, 52, 72], header=True)
    pdf.table_row(["Train", "BDHS 2014", "Fit / feature selection", f"~{train_n:,} children"], [28, 38, 52, 72])
    pdf.table_row(["Validation", "BDHS 2017-18", "Model + calibration selection", f"~{val_n:,} children"], [28, 38, 52, 72])
    pdf.table_row(["Test", "BDHS 2022", "Locked final evaluation", f"~{test_n:,} children"], [28, 38, 52, 72])
    pdf.ln(3)
    pdf.bullet("Outcome: child died before 60 months (true under-five mortality).")
    pdf.bullet("Prevalence: ~4% train/validation, ~3% test (rare event).")
    pdf.bullet("2022 test never used for model or calibration selection.")

    pdf.section("Full process (pipeline) in simple steps")
    steps = [
        "1. Clean and prepare DHS child records; strict categorical imputation (no fractional codes).",
        "2. Respect survey design: DHS weights; cluster cross-validation on 2014 training PSUs.",
        "3. Select features + enforce mandatory core (maternal age, birth interval, sibling death, WASH).",
        "4. Train without SMOTE: logistic, random forest, XGBoost, LightGBM.",
        "5. Select classifier + calibration on 2017-18 validation only (no test peeking).",
        "6. Evaluate once on 2022 test: AUC, PR-AUC, calibration, thresholds, DCA, bootstrap CIs.",
        "7. Explain with XGBoost SHAP + policy mapping.",
        "8. Derive CRSS weights on 2017-18 validation (max weighted AUC); apply to 2022 test.",
        "9. Stratify with validation-derived CRSS composite (Low / Moderate / High / Very High).",
    ]
    for step in steps:
        pdf.bullet(step)

    pdf.section("Main outcomes (BDHS 2022 test set)")
    pdf.table_row(["Metric", "Result", "Plain meaning"], [40, 50, 100], header=True)
    pdf.table_row(
        ["ROC-AUC", f"{roc:.2f} {roc_ci_str}", "Strong ranking after strict train-val-test split"],
        [40, 50, 100],
    )
    pdf.table_row(
        ["PR-AUC", f"{pr:.2f} {pr_ci_str}", f"~8x better than 3% prevalence baseline"],
        [40, 50, 100],
    )
    pdf.table_row(
        ["Best model", f"Calibrated XGBoost ({cal_method})", "Selected on validation; evaluated on test"],
        [40, 50, 100],
    )
    pdf.table_row(
        ["Youden threshold", "~0.047 (not 0.50)", "Low threshold needed for rare outcomes"],
        [40, 50, 100],
    )
    pdf.ln(3)
    pdf.body("Top predictive markers (associations, not proven causes):")
    pdf.bullet("Water on premises (h22) and toilet facility (h31)")
    pdf.bullet("Birth order, parity, birth interval, maternal age")
    pdf.bullet("Prior sibling under-five death in household")
    pdf.bullet("Breastfeeding duration, WASH, education x wealth, geography")

    pdf.section("CRSS stratification (validation-derived weights 0.85/0.10/0.05; locked 2022 test)")
    pdf.table_row(["Tier", "Observed U5M rate", "Use"], [45, 50, 95], header=True)
    pdf.table_row(["Low", f"{low_r:.2f}%", "Routine prevention"], [45, 50, 95])
    pdf.table_row(["Moderate", f"{mod_r:.2f}%", "Strengthened outreach"], [45, 50, 95])
    pdf.table_row(["High", f"{hi_r:.2f}%", "Multisectoral packages"], [45, 50, 95])
    pdf.table_row(["Very High", f"{vhi_r:.2f}%", "Highest observed risk tier"], [45, 50, 95])

    pdf.section("What this is good for (and what it is NOT)")
    pdf.body("Good for:")
    pdf.bullet("Population risk stratification and program prioritization.")
    pdf.bullet("Linking DHS evidence to WASH, maternal health, immunization, and social protection.")
    pdf.bullet("Reproducible multi-wave DHS template.")
    pdf.body("Not good for:")
    pdf.bullet("High-confidence individual diagnosis of a single child.")
    pdf.bullet("Causal claims without intervention studies.")

    pdf.section("One-sentence summary")
    pdf.body(
        "We built and validated a survey-correct train-validation-test pipeline for "
        "under-five mortality risk in Bangladesh, achieving locked-test ROC-AUC ~0.83 "
        f"(calibrated XGBoost, {cal_method}) while documenting deployment-time predictors "
        "and survey-appropriate evaluation."
    )

    pdf.section("Where to find files")
    pdf.bullet("Full paper: paper/manuscript.tex (compile on Overleaf)")
    pdf.bullet("This summary: paper/U5M_Project_Summary.pdf")
    pdf.bullet("Results explainer: paper/U5M_Results_Explainer.pdf")
    pdf.bullet("Figures: paper/figures/ and outputs/")
    pdf.bullet("Stats JSON: outputs/manuscript_stats.json")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT))
    return OUT


if __name__ == "__main__":
    path = build_pdf()
    print(f"Wrote {path}")
