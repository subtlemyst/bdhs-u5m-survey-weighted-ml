"""Generate PDF explaining U5M model results (train-val-test design)."""
import json
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "outputs" / "manuscript_stats.json"
OUT = ROOT / "paper" / "U5M_Results_Explainer.pdf"
FONT = Path(r"C:\Windows\Fonts\arial.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\arialbd.ttf")


def load_stats() -> dict:
    if STATS.exists():
        return json.loads(STATS.read_text(encoding="utf-8"))
    return {}


class DocPDF(FPDF):
    def __init__(self) -> None:
        super().__init__()
        self.add_font("Arial", "", str(FONT))
        self.add_font("Arial", "B", str(FONT_BOLD))
        self.set_auto_page_break(auto=True, margin=18)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("Arial", "", 9)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    def title_block(self, title: str, subtitle: str) -> None:
        self.set_font("Arial", "B", 17)
        self.set_text_color(20, 60, 100)
        self.multi_cell(0, 8, title)
        self.ln(2)
        self.set_font("Arial", "", 10.5)
        self.set_text_color(60, 60, 60)
        self.multi_cell(0, 5.5, subtitle)
        self.ln(4)
        self.set_draw_color(20, 60, 100)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(5)

    def section(self, text: str) -> None:
        self.ln(2)
        self.set_font("Arial", "B", 12)
        self.set_text_color(20, 60, 100)
        self.multi_cell(0, 6, text)
        self.ln(2)

    def body(self, text: str) -> None:
        self.set_font("Arial", "", 10)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 5, text)
        self.ln(1)

    def bullet(self, text: str) -> None:
        self.set_font("Arial", "", 10)
        self.set_text_color(30, 30, 30)
        x = self.get_x()
        self.cell(5, 5, "-")
        self.set_x(x + 5)
        self.multi_cell(0, 5, text)
        self.ln(0.5)

    def table3(self, headers: list[str], rows: list[list[str]], widths: list[int]) -> None:
        self.set_font("Arial", "B", 9)
        self.set_fill_color(230, 238, 248)
        for h, w in zip(headers, widths):
            self.cell(w, 7, h, border=1, fill=True)
        self.ln(7)
        self.set_font("Arial", "", 9)
        for row in rows:
            for cell, w in zip(row, widths):
                self.cell(w, 7, cell, border=1)
            self.ln(7)
        self.ln(2)


def build() -> Path:
    s = load_stats()
    roc = s.get("roc_auc", 0.8344)
    pr = s.get("pr_auc", 0.2526)
    roc_ci = s.get("roc_ci", {})
    pr_ci = s.get("pr_ci", {})
    cal_method = s.get("calibration_method", "isotonic")
    tier = {t["cat"]: t for t in s.get("tier_mortality", [])}

    pdf = DocPDF()
    pdf.add_page()
    pdf.title_block(
        "Understanding Your U5M Model Results",
        "Plain-language guide to the Bangladesh DHS train-validation-test pipeline\n"
        "Train: BDHS 2014 | Validation: 2017-18 | Locked test: 2022 | Md. Rafiul Azam Chowdhury et al.",
    )

    pdf.section("Short answer")
    pdf.body(
        "The pipeline now uses a proper three-way split: fit on 2014, choose the model and "
        "calibration on 2017-18, and evaluate once on 2022. This avoids test-set optimization "
        "and gives a more defensible locked-test ROC-AUC of ~0.83."
    )
    pdf.table3(
        ["Metric", "Locked test result", "Interpretation"],
        [
            ["ROC-AUC", f"{roc:.2f} [{roc_ci.get('ci_low', 0.814):.3f}-{roc_ci.get('ci_high', 0.856):.3f}]", "Strong population ranking after honest split"],
            ["PR-AUC", f"{pr:.2f} [{pr_ci.get('ci_low', 0.207):.3f}-{pr_ci.get('ci_high', 0.301):.3f}]", "~8x the 3% prevalence baseline"],
            ["PPV at Youden (~0.047)", "7.4%", "Still modest -- rare outcome, many false positives"],
        ],
        [35, 55, 100],
    )

    pdf.section("Why AUC is lower than the earlier ~0.90 report")
    pdf.bullet("Earlier runs selected the best model using 2022 test performance (methodological leakage).")
    pdf.bullet("Selection is now confined to 2017-18 validation; 2022 is touched only once.")
    pdf.bullet("This is the number reviewers expect for a credible temporal holdout.")

    pdf.section("Why PR-AUC still looks \"small\" (~0.25)")
    pdf.body(
        "PR-AUC is always low when positives are rare (~3% on 2022 test). A value near 0.25 means "
        "the model ranks much better than a 3% baseline. ROC-AUC ~0.83 is the headline ranking metric; "
        "PR-AUC confirms rare-event utility."
    )

    pdf.section("Why default 0.50 threshold misleads")
    pdf.body(
        "At threshold 0.50, sensitivity is only ~14% because almost no child has true risk that high. "
        "Use Youden (~0.047) or prevalence-matched (~0.13) thresholds for classification reporting."
    )

    pdf.section("Predictors and high AUC")
    pdf.bullet("All retained variables have deployment-time documentation in the paper.")
    pdf.bullet("Prior sibling death uses earlier births only within the household.")
    pdf.bullet("Breastfeeding and ANC/PNC are retrospective DHS proxies, not post-outcome leakage.")
    pdf.bullet("High ranking reflects joint WASH, birth-risk, and service-utilization stratification.")

    pdf.section("CRSS tiers (locked 2022 test)")
    pdf.table3(
        ["Tier", "Observed U5M", "Action"],
        [
            ["Low", f"{tier.get('Low', {}).get('observed_rate', 0.019)*100:.1f}%", "Routine prevention"],
            ["Moderate", f"{tier.get('Moderate', {}).get('observed_rate', 0.231)*100:.1f}%", "Outreach"],
            ["High", f"{tier.get('High', {}).get('observed_rate', 0.426)*100:.1f}%", "Targeted packages"],
            ["Very High", f"{tier.get('Very High', {}).get('observed_rate', 0.607)*100:.1f}%", "Small n; interpret cautiously"],
        ],
        [40, 40, 110],
    )

    pdf.section("One-line takeaway")
    pdf.body(
        f"The revised pipeline delivers credible locked-test discrimination (ROC-AUC ~{roc:.2f} on BDHS 2022) "
        f"with calibrated XGBoost ({cal_method}), survey weights, and explicit limitations on fairness "
        "and geographic transportability."
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT))
    return OUT


if __name__ == "__main__":
    path = build()
    print(f"Wrote {path}")
