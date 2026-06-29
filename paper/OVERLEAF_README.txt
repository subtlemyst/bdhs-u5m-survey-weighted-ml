Overleaf compile checklist
==========================

1. DELETE output.pdf if it exists in the project root (Overleaf blocks PDF output).

2. Set the main document:
   - Upload only paper/ folder  -> Main document: main.tex
   - Upload full repository     -> Main document: main.tex (root) OR paper/main.tex

3. Required files in paper/:
   manuscript.tex, main.tex, cas-sc.cls, cas-common.sty,
   model1-num-names.bst, cas-refs.bib, supplementary_material.tex,
   figures/*.png (10 files)

4. Compile sequence:
   pdfLaTeX -> BibTeX -> pdfLaTeX -> pdfLaTeX

5. If bibliography is empty on first pass, run BibTeX again.

6. figures/ must contain:
   workflow_diagram.png
   graphical_abstract.png
   phase1_target_distribution.png
   phase10_calibration_curve.png
   roc_pr_curves.png
   decision_curve_analysis.png
   phase11_shap_summary_global.png
   phase11_temporal_shap_comparison.png
   phase11_waterfall_0.png
   phase12_crss_distribution.png

7. GitHub: do not commit compiled PDFs (manuscript.pdf, output.pdf,
   U5M_Project_Summary.pdf, U5M_Results_Explainer.pdf). They are in
   .gitignore; compile on Overleaf or locally as needed.
