"""Build the Phase 2 technical document (.docx). Numbers come from results/external/baselines.md (2026-12-02)."""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FIG = Path(sys.argv[1]); OUT = Path(sys.argv[2])
NAVY, INK, GREY = RGBColor(0x12, 0x3A, 0x6B), RGBColor(0x19, 0x19, 0x19), RGBColor(0x66, 0x66, 0x66)

doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
sec.left_margin = sec.right_margin = Cm(2.2); sec.top_margin = sec.bottom_margin = Cm(2.0)

st = doc.styles["Normal"]; st.font.name = "Noto Sans"; st.font.size = Pt(10); st.font.color.rgb = INK
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Noto Sans")
st.paragraph_format.space_after = Pt(5); st.paragraph_format.line_spacing = 1.12
for lvl, size in ((1, 16), (2, 12.5), (3, 11)):
    h = doc.styles[f"Heading {lvl}"]; h.font.name = "Noto Sans"; h.font.size = Pt(size); h.font.bold = True
    h.font.color.rgb = NAVY; h.element.rPr.rFonts.set(qn("w:eastAsia"), "Noto Sans")
    h.paragraph_format.space_before = Pt(14 if lvl == 1 else 10); h.paragraph_format.space_after = Pt(5)
    h.paragraph_format.keep_with_next = True

# footer page numbers
fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run("Phase 2 Technical Document – NAFLD   |   page "); r.font.size = Pt(8); r.font.color.rgb = GREY
for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
    run = fp.add_run(); run.font.size = Pt(8); run.font.color.rgb = GREY
    if kind:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), kind); run._r.append(e)
    else:
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = text; run._r.append(e)


def rich(p, text, size=None, color=None):
    """**bold** and *italic* inline markup."""
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if not part: continue
        if part.startswith("**"): run = p.add_run(part[2:-2]); run.bold = True
        elif part.startswith("*"): run = p.add_run(part[1:-1]); run.italic = True
        else: run = p.add_run(part)
        if size: run.font.size = Pt(size)
        if color: run.font.color.rgb = color
    return p


def P(text, style=None, align=None):
    p = doc.add_paragraph(style=style); rich(p, text)
    if align: p.alignment = align
    return p


def B(items, numbered=False):
    for it in items:
        p = doc.add_paragraph(style="List Number" if numbered else "List Bullet"); rich(p, it)
        p.paragraph_format.space_after = Pt(2)


def H(text, lvl=1): doc.add_heading(text, lvl)


def shade(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), hexcol); tcPr.append(s)


def T(header, rows, widths=None, size=8.5):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; rich(c.paragraphs[0], f"**{h}**", size, RGBColor(255, 255, 255))
        shade(c, "123A6B")
    for k, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; rich(cells[i].paragraphs[0], str(v), size)
            if k % 2: shade(cells[i], "F2F5FA")
    if widths and len(widths) == len(header):
        t.autofit = False
        tot = sum(widths); widths = [w * 16.6 / tot for w in widths]
        grid = t._tbl.tblGrid
        for i, gc in enumerate(grid.findall(qn("w:gridCol"))): gc.set(qn("w:w"), str(int(Cm(widths[i]).twips)))
        for i, col in enumerate(t.columns): col.width = Cm(widths[i])
        for row in t.rows:
            for i, w in enumerate(widths): row.cells[i].width = Cm(w)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs: p.paragraph_format.space_after = Pt(1); p.paragraph_format.line_spacing = 1.0
    trPr = t.rows[0]._tr.get_or_add_trPr(); hdr = OxmlElement("w:tblHeader"); hdr.set(qn("w:val"), "true"); trPr.append(hdr)
    for row in t.rows[:-1] if len(t.rows) <= 12 else t.rows[:2]:
        for c in row.cells:
            for p in c.paragraphs: p.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


FIGN = [0]; FIGNUM = {}


def F(name, caption, width=16.5):
    FIGN[0] += 1; FIGNUM[name] = FIGN[0]
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / name), width=Cm(width))
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rich(c, f"**Figure {FIGN[0]}.** {caption}", 9, GREY)


def NOTE(text, fill="EEF4FD"):
    t = doc.add_table(rows=1, cols=1); t.style = "Table Grid"; c = t.rows[0].cells[0]; shade(c, fill)
    c.text = ""; rich(c.paragraphs[0], text, 9.5); doc.add_paragraph().paragraph_format.space_after = Pt(2)


def pagebreak(): doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# =============================================================== title page
for _ in range(5): doc.add_paragraph()
p = P("PHASE 2 TECHNICAL DOCUMENT", align=WD_ALIGN_PARAGRAPH.CENTER); p.runs[0].font.size = Pt(12); p.runs[0].font.color.rgb = GREY
p = P("A Hybrid Multi-Modal Framework for Effective Prediction of Liver Disease (NAFLD)", align=WD_ALIGN_PARAGRAPH.CENTER)
p.runs[0].font.size = Pt(22); p.runs[0].bold = True; p.runs[0].font.color.rgb = NAVY
p = P("Explainable, externally validated NAFLD detection and fibrosis triage from routine blood markers and ultrasound",
      align=WD_ALIGN_PARAGRAPH.CENTER); p.runs[0].font.size = Pt(12.5); p.runs[0].italic = True
for _ in range(3): doc.add_paragraph()
T(["Item", "Details"], [
    ["Student", "Mugesh Kumar M – B.Tech Artificial Intelligence & Data Science"],
    ["Institution", "Sri Krishna College of Technology, Coimbatore"],
    ["Semester / phase", "Semester 8 – Phase 2 (Dec 2026 – Apr 2027)"],
    ["Document version", "v1.0 – 2 December 2026 (based on Plan v3)"],
    ["Status", "Data layer built and verified; baselines run; Phase 2 experiments ready to start"],
], widths=[4, 12], size=10)
pagebreak()

# =============================================================== 0 summary
H("Executive summary")
P("Phase 1 built a multimodal model on an 87-patient public dataset. A provenance audit in Phase 2 showed that **all 87 "
  "ultrasound images are byte-identical copies of a public focal-liver-mass dataset (AUL)**, so they are not NAFLD images "
  "and are not linked to the clinical rows. Phase 2 therefore rebuilds the project on **verified, NAFLD-specific, "
  "same-person data** and makes the objective testable.")
P("**What Phase 2 delivers:** a decision-support system that, from routine blood and body markers (and optionally an "
  "ultrasound image), (1) detects NAFLD, (2) triages NAFLD patients for significant/advanced liver fibrosis, (3) abstains "
  "when unsure, (4) explains each prediction, and (5) gives long-term risk context – each part validated on real data that "
  "the model never saw during development.")
T(["Result so far (baselines, 2 Dec 2026)", "Value", "Comparator"], [
    ["NAFLD detection, temporal external test (NHANES 2021–23, n = 5,089)", "AUROC 0.850 [0.837, 0.861]", "FLI 0.849, HSI 0.815"],
    ["**Advanced fibrosis F≥3 within NAFLD** (n = 1,315) – headline", "**AUROC 0.776 [0.743, 0.809]**", "**FIB-4 0.591**, NFS 0.699"],
    ["Guideline rule FIB-4 ≥ 1.3 for F≥3", "catches only 39.8 % of F≥3", "–"],
    ["Second country (Wuhan, China, n = 1,072 strict)", "AUROC 0.764 [0.735, 0.792]", "HSI 0.768"],
    ["Ultrasound image → biopsy steatosis (Byra, 55 patients)", "AUROC 0.934 (CV range 0.906–0.958)", "–"],
    ["NAFLD → incident type 2 diabetes (Olmsted, 20 y)", "HR 2.05 [1.76, 2.40]", "–"],
], widths=[8.2, 4.6, 3.6])
NOTE("**Honest position on 'multi-modal'.** No public dataset currently provides ultrasound images *and* blood tests from the "
     "same NAFLD patients (the only candidate, BEHSOF, was removed by Figshare on terms-of-use grounds; checked 2 Dec 2026). "
     "Each modality is therefore validated on its own real cohort, and image + marker fusion is shown as a demonstration, "
     "not claimed as validated. Paired data is being requested (PGIMER) and can be added if it arrives by week 3.", "FFF3EC")

# =============================================================== 1 background
H("1. Why Phase 2 changed: the Phase 1 data audit")
P("Phase 1 (Gen-1 *CMCHT-XAI* and Gen-2 *HepatoFusion*) trained on the Mendeley 'NAFLD' set: 87 patients, one ultrasound "
  "image + 13 clinical columns each. Two audits in Phase 2 changed the direction of the project:")
B(["**Image provenance:** every one of the 87 images (all four Mendeley versions) has an exact MD5 match in AUL "
   "(*Annotated Ultrasound Liver images*, Zenodo 7272660, 735 images), with the same Normal / Benign-mass / Malignant-mass "
   "classes. AUL is a focal liver lesion dataset – not fatty liver.",
   "**Consequence:** the image and the clinical row of a 'patient' do not come from the same person, so no fusion result on "
   "this set can be evidence. Results such as QWK 0.512 are kept only as a provenance case study.",
   "**Reproducible:** `python scripts/prepare_external_datasets.py --audit` re-downloads AUL and reproduces the 87/87 match "
   "(`results/external/provenance_audit_mendeley_vs_aul.csv`)."])
P("**Decision:** the project stays on its title – NAFLD – and moves to datasets verified from their original sources, with "
  "checksums, licences and documented label definitions.")


# =============================================================== 2 Phase 1 vs Phase 2
pagebreak()
H("2. Phase 1 → Phase 2: architecture review and update")
P("This section places the Phase 1 architecture, exactly as presented at the Phase 1 Final Review (B1 Third Review, "
  "26-09-2026, slides 16–19), next to the Phase 2 architecture, and explains every change component by component.")
H("2.1 Phase 1 architecture (as presented at the Third Review)", 2)
F("f11_phase1_block.png", "Phase 1 block diagram (Third Review, slide 16): Swin-CNN image encoder + FT-Transformer tabular "
  "encoder → CSG-Fusion (uncertainty-gated cross-attention + counterfactual probe) → fused embedding → CGCT cascaded heads "
  "(detection → staging → severity).", 11.5)
F("f12_phase1_flow.png", "Phase 1 flow diagram (Third Review, slide 17): NAFLD + ILPD + Cirrhosis ingestion → split-then-augment "
  "→ SMOTE → dual-branch encoding → CSG-Fusion → CUSP-Cascade with CGCT → Quad-XAI → ablation → reporting.", 16)
T(["Phase 1 component", "What it did"], [
    ["Data", "Mendeley NAFLD (86 'paired'), ILPD (583), Mayo Cirrhosis/PBC (418); SimCLR pre-training on CirrMRI600+"],
    ["Image encoder", "Swin-Tiny + ResNet-34 hybrid, 224 × 224, 256-D embedding"],
    ["Tabular encoder", "FT-Transformer on 11 biomarkers, 256-D embedding"],
    ["CSG-Fusion", "counterfactual sensitivity + MC-Dropout uncertainty → sigmoid gate on bidirectional cross-attention → 512-D"],
    ["CUSP-Cascade + CGCT", "heads in clinical order Detection → Staging (1–4) → Severity (MELD); scheduled teacher forcing on uncertain samples"],
    ["Balancing", "SMOTETomek (tabular) + Albumentations (images), training partition only"],
    ["XAI", "SHAP, Grad-CAM++, DiCE counterfactuals, MC-Dropout"],
    ["Evaluation", "held-out test n = 13; 5-fold CV n = 60; 5-row ablation"],
    ["Reported", "detection 92.3 % / AUC 0.917 (slide 4) and 94.4 % / 0.969 (slide 19); staging macro-F1 0.478, κ 0.100; MELD MAE 0.285; ECE 0.074–0.201"],
], widths=[3.6, 12.8], size=8)

H("2.2 Senior review of Phase 1 – what had to change and why", 2)
P("The Phase 1 *ideas* (clinically ordered cascade, uncertainty-aware fusion, built-in explanation) are sound. The problems are "
  "in the **data underneath them and in how results were measured**. Each point below is checked against the review slides "
  "or the data itself.")
T(["#", "Finding", "Evidence", "Consequence"], [
    ["1", "Images are not NAFLD and not from the same patients", "87/87 Mendeley images byte-identical to AUL (focal liver masses); target column is 'Normal / Benign / Malignant' (slide 3)", "the 'paired NAFLD cohort … biopsy-verified' (slide 13) does not exist; fusion results cannot be evidence"],
    ["2", "Block diagram input says 'Liver CT'", "slide 16 vs. ultrasound everywhere else (slides 12–13, 18)", "diagram inconsistent with the system"],
    ["3", "Three datasets, three diseases, different people", "NAFLD (86), ILPD (583, mixed liver patients), Mayo PBC cirrhosis (418)", "no person has all inputs; staging 1–4 comes from PBC, not NAFLD"],
    ["4", "MELD 'severity' not computable for NAFLD", "MELD needs bilirubin, INR, creatinine (± sodium); the NAFLD set has none of them", "severity head trained on another disease's data"],
    ["5", "Evaluation too small to support the claims", "test n = 13; ablation values 0.111 / 0.889 / 0.944 are multiples of 1/18 → ~18 cases; one case = 5.6 points", "'+83.3-point gain' has a CI spanning most of 0–1; baseline 11.1 % is below chance (points to an inverted output or bug)"],
    ["6", "Inconsistent headline numbers", "92.3 % / 0.917 (slide 4) vs 94.4 % / 0.969 (slide 19)", "examiners will ask which is real"],
    ["7", "Staging did not work", "κ = 0.100, later 0.000 → staging suppressed in the API", "the staging head is not usable"],
    ["8", "SMOTE + tiny n distorts calibration", "synthetic minority samples shift predicted probabilities; ECE on 13–18 cases is unstable", "calibration claims (ECE 0.074) not reliable"],
    ["9", "Review-panel comment 4 ('check with two datasets, feature fusion not shown') only partly answered", "slide 15", "Phase 2 must show independent external datasets"],
    ["10", "Presentation hygiene", "slide 13 contains a pasted chatbot sentence ('Absolutely. For a single presentation slide…')", "remove before the next review"],
], widths=[0.7, 4.2, 6.0, 5.5], size=7.5)

H("2.3 Phase 2 architecture (same 5-layer structure, for direct comparison)", 2)
F("f13_phase2_block.png", "Phase 2 block diagram drawn in the same five-layer layout as Phase 1. The cascade survives (NAFLD "
  "detection → fibrosis triage); CT, staging 1–4 and MELD are replaced by targets that real NAFLD data can verify; uncertainty "
  "becomes calibrated abstention; CSG-Fusion is kept as code and becomes testable only with paired data.", 13)
F("f14_phase2_flow.png", "Phase 2 flow diagram (compare with Phase 1 flow, Figure {}). Augmentation/SMOTE steps are replaced by "
  "verification, leak-proof labels, a locked temporal test set and pre-registration.".format(FIGNUM["f12_phase1_flow.png"]), 16)

H("2.4 Component-by-component mapping", 2)
T(["Phase 1 component", "Phase 2", "Status", "Reason"], [
    ["Liver CT / Mendeley ultrasound input", "B-mode ultrasound from Byra (biopsy); CT dropped", "Changed", "CT not used for NAFLD; Mendeley images are AUL copies"],
    ["Clinical inputs: ALT, AST, bilirubin, INR, albumin", "16 routine NAFLD markers (metabolic + liver panel)", "Changed", "NAFLD/fibrosis depend on metabolic markers; same panel as FIB-4/NFS/FLI"],
    ["Swin-CNN hybrid + SimCLR (CirrMRI)", "Frozen DINOv2 + linear probe vs fine-tuned CNN", "Changed", "55-patient image set: a frozen foundation model avoids over-fitting; CirrMRI is not NAFLD"],
    ["FT-Transformer tabular encoder", "Candidate learner beside LR, CatBoost, TabPFN, ResMLP", "Kept", "chosen only if it beats LR and stays calibrated"],
    ["CSG-Fusion", "Implemented, demo only; validated in N16 if paired data arrives", "Kept (on hold)", "no same-patient image + blood NAFLD data exists publicly"],
    ["CUSP-Cascade Detection → Staging → Severity", "Head A NAFLD → Head B fibrosis F≥2 / F≥3", "Changed", "fibrosis is the clinically decisive stage in NAFLD and has real labels (LSM)"],
    ["Staging 1–4 (PBC data)", "– (F≥2 / F≥3 binary triage instead)", "Removed", "κ ≈ 0; labels from another disease"],
    ["Severity = MELD", "Risk context from Cox models (Olmsted, NHANES III)", "Replaced", "MELD inputs absent; outcomes data answer 'what happens next' honestly"],
    ["CGCT scheduled sampling", "Not needed: heads trained on their own labelled populations", "Removed", "no error propagation when Head B is trained on NAFLD-positive people directly"],
    ["MC-Dropout uncertainty", "Platt/isotonic calibration + abstention with τ fixed on dev", "Changed", "abstention is measurable (risk–coverage, subgroup coverage)"],
    ["SMOTETomek, Albumentations", "Removed for tabular (n = 4,443); light augmentation only for images", "Removed", "large real cohorts; SMOTE harms calibration"],
    ["SHAP, Grad-CAM++, DiCE", "SHAP, Grad-CAM (sanity-checked), constrained counterfactuals, concept bottleneck", "Kept + extended", "counterfactuals limited to modifiable markers; concepts from NHANES III ultrasound features"],
    ["5-fold CV (n = 60), test n = 13", "Temporal external test n = 5,089 + Wuhan n = 1,592, bootstrap CIs, pre-registered", "Changed", "answers review comment 4 with independent datasets"],
    ["Outputs: disease, stage 1–4, severity", "p(NAFLD), p(F≥2), p(F≥3), abstain, explanation, FIB-4/NFS/FLI, risk context", "Changed", "each output has a verifiable reference standard"],
    ["FastAPI + Next.js 3-D dashboard", "Same stack, API v3, unsupported strings removed", "Kept", "UI reads numbers from result files"],
], widths=[3.8, 4.8, 1.9, 5.9], size=7.5)

H("2.5 Phase 1 vs Phase 2 at a glance", 2)
T(["Aspect", "Phase 1 (Sep 2026)", "Phase 2 (Dec 2026 →)"], [
    ["Disease focus", "liver disease in general (NAFLD + ILPD + PBC cirrhosis)", "NAFLD/MASLD only (matches the title)"],
    ["Training data", "86 + 583 + 418 rows, different people", "NHANES 2017–18: 4,443 adults (1,234 NAFLD)"],
    ["Labels", "Normal/Benign/Malignant (focal masses), PBC stage, MELD", "FibroScan CAP/LSM (Eddowes), biopsy (images), outcomes (Cox)"],
    ["Test", "n = 13 held-out; 5-fold CV n = 60", "NHANES 2021–23 n = 5,089 (temporal) + Wuhan n = 1,592 (other country)"],
    ["Headline", "94.4 % detection accuracy on ~18 cases", "F≥3 AUROC 0.776 [0.743, 0.809] vs FIB-4 0.591 on 1,315 people"],
    ["Uncertainty", "MC-Dropout, ECE on ~18 cases", "calibration slope/ECE on thousands + abstention with subgroup checks"],
    ["Fusion claim", "validated (on invalid pairing)", "demonstrated; validated only if paired data with permission is obtained"],
    ["Reproducibility", "fixed seed", "SHA-256 registry, one-command rebuild, 34 tests, frozen-bundle hash"],
], widths=[3.0, 6.4, 7.0], size=8)
NOTE("**What remains the project's contribution.** (1) A clinically ordered cascade – detect NAFLD, then triage fibrosis – that "
     "beats the guideline FIB-4 on a temporal external test; (2) calibrated abstention with subgroup coverage checks; "
     "(3) explanation built into the system (constrained counterfactuals, ultrasound concepts); (4) a ready fusion module "
     "(CSG-Fusion) waiting for valid paired data; and (5) a documented data-provenance audit that other researchers using the "
     "Mendeley set need to know about.")

H("3. Clinical background (what the model must respect)")
H("3.1 Definitions", 2)
B(["**NAFLD** = fat in ≥ 5 % of liver cells *without* excess alcohol (> 30 g/day men, > 20 g/day women) and *without* "
   "viral hepatitis (HBsAg or HCV positive). The 2023 name **MASLD** additionally requires ≥ 1 cardiometabolic risk factor; "
   "both definitions are computed and MASLD is a sensitivity analysis.",
   "**Why fibrosis matters:** in NAFLD, liver-related and overall mortality is driven by fibrosis stage, not by fat alone. "
   "Primary care uses FIB-4 to decide who goes to a liver clinic – this is where a better triage model has real value.",
   "**Imaging:** B-mode ultrasound shows fat as a brighter liver (vs kidney), deep beam attenuation and blurred vessels. "
   "It is insensitive below ~20 % fat. FibroScan gives CAP (fat, dB/m) and LSM (stiffness, kPa). X-ray cannot show liver fat."])
H("3.2 Reference standards and cut-offs", 2)
T(["Label", "Measurement", "Cut-off", "Source"], [
    ["Steatosis S≥1 (NAFLD)", "FibroScan CAP", "≥ 302 dB/m", "Eddowes et al., Gastroenterology 2019"],
    ["S≥2 / S3", "CAP", "≥ 331 / ≥ 337 dB/m", "same"],
    ["Fibrosis F≥2 (significant)", "FibroScan LSM", "≥ 8.2 kPa", "same"],
    ["F≥3 (advanced) / F4", "LSM", "≥ 9.7 / ≥ 13.6 kPa", "same"],
    ["Steatosis (image branch)", "Liver biopsy", "> 5 % hepatocytes with fat", "Byra et al., 2018"],
    ["NAFLD (Wuhan, NHANES III)", "Conventional ultrasound reading", "radiologist grade", "dataset documentation"],
], widths=[3.8, 3.6, 3.4, 5.6])
H("3.3 Guideline comparator scores (fit-free – never trained)", 2)
T(["Score", "Formula", "Used for"], [
    ["FIB-4", "age × AST / (platelets × √ALT); cut-offs 1.3 / 2.67", "fibrosis triage (main comparator)"],
    ["NFS", "−1.675 + 0.037·age + 0.094·BMI + 1.13·IFG/diabetes + 0.99·AST/ALT − 0.013·platelets − 0.66·albumin", "fibrosis"],
    ["FLI", "logistic of 0.953·ln(TG) + 0.139·BMI + 0.718·ln(GGT) + 0.053·waist − 15.745", "steatosis"],
    ["HSI", "8·ALT/AST + BMI (+2 if female, +2 if diabetes)", "steatosis"],
], widths=[2, 10.4, 4])

# =============================================================== 3 data
pagebreak()
H("4. Data available for Phase 2")
P("Every dataset below was opened, checksum-verified (SHA-256) and audited. The source of truth is "
  "`src/external_data/registry.py`; raw files sit unchanged in `data/raw/<dataset>/`, and analysis tables are rebuilt by "
  "`scripts/prepare_external_datasets.py` into `data/processed/nafld_cohorts/`.")
F("f2_datasets.png", "Size of each verified NAFLD dataset after applying the NAFLD exclusions (alcohol, viral hepatitis).", 15.5)
T(["Dataset (licence)", "People", "Inputs", "Label (reference)", "Role"], [
    ["NHANES 2017–18 (US public use)", "4,443 (1,234 NAFLD)", "demographics, body measures, 16 blood markers, alcohol, hepatitis tests", "FibroScan CAP / LSM", "Development, Tracks A + B"],
    ["NHANES 2021–23 (US public use)", "5,089 (1,315 NAFLD)", "same schema; 0 participants shared with 2017–18", "CAP / LSM", "Temporal external test (once)"],
    ["Wuhan Union Hospital, China (Dryad, CC0)", "1,592; strict non-drinkers 1,072 (616 NAFLD)", "age band, sex, BMI, BP, ALT, AST, platelets, glucose, lipids, uric acid", "ultrasound NAFLD", "2nd external test (other country)"],
    ["Byra et al. (Zenodo, CC BY 4.0)", "55 patients, 550 frames", "B-mode ultrasound images", "liver biopsy fat %", "Image branch, Track C"],
    ["NHANES III 1988–94 + 2019 mortality linkage", "12,587; median follow-up 26.7 y", "labs, body measures, alcohol", "ultrasound grade; death, CVD death", "Track D + concept labels"],
    ["Olmsted County NAFLD cohort (R survival pkg)", "17,549", "age, sex, BMI, repeated labs", "diagnosed NAFLD; dated diabetes, CVD, death", "Track D risk"],
], widths=[3.6, 2.9, 4.4, 2.8, 2.7], size=8)

H("4.1 What is paired (same person) – and what is not", 2)
T(["Dataset", "Linked by", "Paired for each person", "Images?"], [
    ["NHANES 2017–18 / 2021–23", "SEQN across 13 files", "markers + FibroScan labels", "No"],
    ["NHANES III", "SEQN", "markers + ultrasound reading + death", "No (reading only)"],
    ["Olmsted", "id", "markers over time + dated outcomes", "No"],
    ["Wuhan", "I.D. number", "markers + ultrasound NAFLD diagnosis", "No"],
    ["Byra", "patient_id", "10 frames + biopsy fat %", "Yes – but no blood tests"],
    ["Mendeley 87 (legacy)", "claimed id", "**not paired** – images are AUL copies", "–"],
], widths=[3.8, 3.2, 6.2, 3.2])
P("No dataset is pooled or joined with another – they contain different people and different reference standards.")

H("4.2 Datasets checked and rejected (so the search is not repeated)", 2)
T(["Dataset", "Decision", "Reason"], [
    ["Mendeley NAFLD v1–v4 (87)", "excluded / demo only", "87/87 images are byte-identical AUL focal-mass images"],
    ["AUL (Zenodo 7272660)", "excluded", "focal liver masses, not NAFLD; source of the Mendeley images"],
    ["AD-MAGNet 'NAFLD' set", "excluded", "re-packaged AUL copies"],
    ["BEHSOF (Figshare 26389069)", "excluded", "was the only paired set; **removed by Figshare (HTTP 410, terms violation)**. Kaggle mirror = images only"],
    ["Saudi NAFLD (Data in Brief 2024)", "optional, access by agreement", "ultrasound + biopsy only; no blood tests, no patient IDs → held-out image test only"],
    ["PGIMER RXL-FLFib (Abdom Radiol 2025)", "requested via form", "images + FibroScan; blood tests not described"],
    ["STEDIB (Zenodo 22097482)", "excluded", "40 T2D patients, US numbers (no images), restricted"],
    ["ILPD, Mayo PBC, CirrMRI600+, TCIA CEUS, SMC-LUD", "excluded", "not NAFLD (mixed liver disease, PBC, cirrhosis MRI, focal lesions)"],
    ["NAGALA", "excluded", "source article retracted"],
], widths=[4.4, 3.4, 8.6], size=8)

H("4.3 Data engineering techniques used", 2)
B(["**Registry + integrity:** every file has a URL, SHA-256, licence and decision; downloads refuse to proceed on a hash mismatch.",
   "**NHANES parsing:** SAS transport (.xpt) and NHANES III fixed-width files parsed with their SAS layout; reserve codes "
   "(7/9, 77/99, 888…) turned into missing; elastography kept only when the exam was complete (LUAXSTAT = 1).",
   "**Alcohol in grams/day:** derived from frequency × drinks per occasion × 14 g, separately for both NHANES generations, "
   "so the NAFLD exclusion uses the clinical thresholds rather than a yes/no question.",
   "**Unit harmonisation:** Wuhan SI units converted to US units (cholesterol × 38.67, triglycerides × 88.57, glucose × 18.016).",
   "**Hidden imputation detection:** the Wuhan authors mean-filled missing values; such cells carry > 2 decimals, so 59 cells "
   "in 28 rows were reset to missing instead of being trusted.",
   "**Label-leak detection:** Wuhan's `FIB-4 score` column is 0 for every non-NAFLD person → it reveals the label and is dropped. "
   "Exact age could be back-solved from it only for NAFLD rows, so age-band midpoints are used for everyone.",
   "**Leakage checks:** 0 shared SEQN between the NHANES cycles; Byra frames grouped by patient; label-defining measurements "
   "(CAP, LSM) never enter as inputs.",
   "**Tests:** 34 automated tests (`pytest tests`) cover parsing, units, cut-offs, alcohol grams, registry scope, checksum "
   "refusal and the provenance audit."])

# =============================================================== 4 objectives
pagebreak()
H("5. Objective, research questions and hypotheses")
NOTE("**Objective.** Build and externally validate an explainable decision-support system that, from routine clinical markers "
     "and (optionally) a B-mode ultrasound image, (1) detects NAFLD, (2) triages people with NAFLD for significant/advanced "
     "fibrosis, (3) abstains when it is unsure, and (4) reports future-risk context only where longitudinal data support it.")
P("The hypotheses are written into `configs/phase2/hypotheses.yaml` and committed **before** any model selection run, with "
  "Holm correction across H1–H4 (pre-registration prevents tuning to the test set).")
T(["ID", "Hypothesis", "Test", "Supported if"], [
    ["**H1** (headline)", "A marker model triages F≥3 within NAFLD better than FIB-4", "paired bootstrap ΔAUROC; sensitivity at FIB-4's specificity; net benefit", "ΔAUROC lower 95 % CI > 0 and net benefit ≥ FIB-4 and refer-all at thresholds 0.1–0.3"],
    ["**H2**", "Calibrated abstention improves answered-case accuracy without abandoning subgroups", "risk–coverage curve, ECE, per-subgroup coverage", "gain CI > 0 at 80 % coverage; ECE ≤ 0.05; every subgroup coverage ≥ 60 %"],
    ["**H3**", "NAFLD detection is at least as good as FLI and transfers to another country", "ΔAUROC vs FLI; AUROC + calibration on Wuhan", "non-inferior to FLI (margin −0.02); Wuhan lower CI > 0.75"],
    ["**H4**", "Ultrasound images detect biopsy steatosis", "Byra patient-grouped CV, 5 × 5", "patient-level AUROC lower bound > 0.80"],
    ["Q5", "How strongly do NAFLD and FIB-4 relate to future events?", "Cox models (Olmsted, NHANES III)", "descriptive"],
], widths=[2.2, 4.8, 4.6, 4.8], size=8)

# =============================================================== 5 architecture
H("6. System architecture")
F("f1_architecture.png", "Phase 2 system. Tracks A and B share the marker inputs; calibration and the abstention threshold are "
  "fitted only on development data. The image result is shown beside the marker result, not merged, because no validated "
  "paired data exists.")
T(["Track", "Question", "Data", "Technique"], [
    ["A – NAFLD detection", "Does this person have NAFLD?", "NHANES dev → NHANES 2021–23, Wuhan", "logistic regression (reference), splines, CatBoost, TabPFN, FT-Transformer / ResMLP"],
    ["B – Fibrosis triage", "Among NAFLD, who has F≥2 / F≥3?", "NHANES NAFLD subset", "same learner family; compared with FIB-4, NFS, refer-all"],
    ["C – Image branch", "Does the ultrasound show steatosis?", "Byra (biopsy)", "frozen DINOv2 / ultrasound foundation-model features + linear probe vs fine-tuned CNN; Grad-CAM"],
    ["D – Risk context", "What happens to similar people over years?", "Olmsted, NHANES III", "Cox / penalised Cox; C-index; Kaplan–Meier calibration at 5 y"],
    ["Cross-cutting", "Can we trust and explain it?", "all", "Platt / isotonic calibration; abstention; SHAP; counterfactuals; concept bottleneck"],
], widths=[3.2, 3.8, 3.6, 5.8], size=8)
P("**Model-choice rule:** logistic regression is the reference. A complex model replaces it only if it wins on development "
  "cross-validation *and* is well calibrated on development data – complexity must earn its place.")

# =============================================================== 6 techniques
H("7. Techniques in detail")
H("7.1 Learning and feature selection", 2)
B(["Feature sets: 11 original markers (age, sex, BMI, waist, ALT, AST, glucose, total/LDL/HDL cholesterol, triglycerides) "
   "and 16 extended (+ GGT, ALP, albumin, platelets, HbA1c). The smallest set within 0.01 AUROC of the best is kept.",
   "Missing values: imputation fitted inside each training fold, compared with missing-indicator features.",
   "Nested 5 × 5 cross-validation on NHANES 2017–18 for model and hyper-parameter choice.",
   "Optional S0–S3 steatosis grade with ordinal CORAL loss, kept only if it adds information to the binary chain."])
H("7.2 Calibration and abstention", 2)
B(["Calibration: Platt scaling vs isotonic regression fitted on out-of-fold development predictions; assessed with Brier score, "
   "calibration slope/intercept and expected calibration error (ECE).",
   "Abstention scores: maximum probability, margin, evidential uncertainty (HepatoFusion evidential head) and ensemble "
   "disagreement. The threshold τ is fixed on development data and reported as a risk–coverage curve.",
   "Fairness of abstention: coverage is checked per subgroup (sex, age band, BMI band, diabetes, race/ethnicity) so the "
   "model does not 'abstain away' a group."])
H("7.3 Explainability", 2)
B(["Global: SHAP values and permutation importance, with stability checked across folds.",
   "Local counterfactuals: 'what would need to change for a lower-risk result' – only modifiable markers (BMI, ALT, "
   "triglycerides, HbA1c…), plausible ranges, immutable features (age, sex) fixed; validity target ≥ 0.9.",
   "Concept explanations: NHANES III records graded ultrasound features (liver–kidney contrast, parenchymal brightness, deep "
   "attenuation, vessel blurring, gallbladder wall). Predicting these from markers gives clinician-readable concepts "
   "(concept bottleneck model).",
   "Images: Grad-CAM on Byra with a model-randomisation sanity check."])
H("7.4 Image branch", 2)
P("Byra images are cropped to the liver sector and cleaned of on-screen text, then encoded with a frozen DINOv2 ViT-S/14. "
  "A linear probe is trained with patient-grouped cross-validation (all 10 frames of a patient stay in one fold). Baseline: "
  "patient-level AUROC 0.934. With only 55 patients the uncertainty is wide; no generalisation claim is made beyond internal "
  "validation unless the Saudi set becomes available.")
F("f6_byra.png", "Real Byra B-mode frames ordered by biopsy fat percentage. The liver becomes brighter and the deep part "
  "darker (beam attenuation) as fat increases – the signal the image branch learns.")
H("7.5 Time-to-event risk", 2)
P("Cox proportional-hazards models adjusted for age, sex, BMI, HDL and blood pressure (Olmsted) or age and sex (NHANES III). "
  "Olmsted is split by matched set; NHANES III 70/30 with an exam-phase sensitivity check. Reported: hazard ratios, C-index "
  "and Kaplan–Meier observed vs predicted risk at 5 years.")

# =============================================================== 7 validation
pagebreak()
H("8. Validation design and evaluation protocol")
F("f10_validation.png", "Validation design. Everything is chosen on 2017–18 data; the bundle is frozen and hashed before the "
  "external sets are opened once.")
T(["Element", "Rule"], [
    ["Splits", "NHANES: develop 2017–18, test 2021–23 once. Byra: by patient. Olmsted: by matched set. NHANES III: 70/30 + exam-phase check."],
    ["Discrimination", "AUROC with 1,000× bootstrap 95 % CI; paired bootstrap ΔAUROC; DeLong as cross-check"],
    ["Cut-off accuracy", "sensitivity, specificity, PPV, NPV at a threshold fixed on development data"],
    ["Calibration", "Brier, slope, intercept, ECE, calibration plot"],
    ["Clinical value", "decision-curve net benefit over thresholds 0.05–0.4 vs FIB-4 and refer-all"],
    ["Leakage rules", "all preprocessing inside training folds; CAP/LSM never inputs; fit-free scores are comparators only"],
    ["Reporting", "TRIPOD+AI for prediction models; STARD-style tables; every exclusion count listed"],
    ["Survey weights", "unweighted results describe model performance; prevalence statements use NHANES weights"],
], widths=[3.4, 13])

# =============================================================== 8 results
H("9. Baseline results (already obtained)")
P("These are baselines from `scripts/run_external_baselines.py` (`results/external/baselines.md`), run before any Phase 2 "
  "tuning. They show the direction; the final claims come from the frozen run N7.")
H("9.1 Track A – NAFLD detection", 2)
F("f3_trackA.png", "NAFLD detection. On the NHANES temporal test a simple 11-marker logistic model equals FLI. On Wuhan "
  "(another country and a different reference standard) discrimination transfers close to the Wuhan-internal ceiling.")
P("**Interpretation:** NAFLD detection from routine markers is already near what existing scores achieve; the value of Phase 2 "
  "here is calibration, abstention and transfer, not a higher AUROC. On Wuhan the model needs recalibration-in-the-large "
  "(+0.32) because prevalence and reference standard differ – expected and reported.")
H("9.2 Track B – fibrosis triage (headline)", 2)
F("f4_trackB.png", "Fibrosis triage within NAFLD on the temporal test. The 16-marker model is clearly better than FIB-4; the "
  "confidence intervals do not overlap.")
T(["F≥3 within NAFLD (n = 1,315, prevalence 17.2 %)", "AUROC", "Sensitivity", "Specificity"], [
    ["16-marker logistic (threshold fixed on development)", "0.776 [0.743, 0.809]", "0.668", "0.747"],
    ["FIB-4 ≥ 1.3 (guideline 'rule-out' cut-off)", "0.591 (continuous)", "0.398", "0.731"],
    ["FIB-4 ≥ 2.67 (guideline 'rule-in' cut-off)", "–", "0.070", "0.975"],
], widths=[7.6, 3.4, 2.6, 2.6])
P("At almost the same specificity as FIB-4 ≥ 1.3, the model finds **two-thirds** of advanced-fibrosis cases instead of "
  "**two-fifths**. This is the clinically important gap H1 tests.")
F("f5_netbenefit.png", "Decision-curve net benefit for F≥3 referral. The model is above 'refer everyone' at every threshold; "
  "the full curve against FIB-4 is part of N7.", 13)
H("9.3 Track C – ultrasound image branch", 2)
P("Frozen DINOv2 + linear probe, patient-grouped: **AUROC 0.934** (range over repeated CV 0.906–0.958; 55 patients, so wide "
  "uncertainty). This supports H4 as an internal result.")
H("9.4 Track D – long-term risk context", 2)
F("f7_risk.png", "Hazard ratios from adjusted Cox models. NAFLD doubles the rate of new type 2 diabetes. In NHANES III, after "
  "excluding heavy drinkers and viral hepatitis, fat alone barely changes cardiovascular death, but FIB-4 ≥ 2.67 does – "
  "consistent with fibrosis, not fat, driving outcomes.")
F("f8_calibration.png", "Olmsted 5-year risk of a new NAFLD diagnosis: predicted vs observed by risk quintile (C-index 0.731).", 8.5)

# =============================================================== 9 experiments
pagebreak()
H("10. Experiment plan (N0–N16)")
T(["ID", "Experiment", "Output / gate"], [
    ["N0", "Reproduce all baselines from a clean clone", "identical to 3 decimals → G0"],
    ["N1", "Survey-weighted prevalence of NAFLD, F≥2, F≥3", "sanity check vs published NHANES"],
    ["N2", "Learners for A and B: LR, LR + splines, CatBoost, TabPFN, FT-Transformer, ResMLP (nested 5×5 CV)", "one model per track"],
    ["N3", "Feature sets 11 / 16 / + interactions; missing-indicator vs imputation", "smallest set within 0.01 AUROC"],
    ["N4", "Optional S0–S3 grade with CORAL", "QWK; keep only if informative"],
    ["N5", "Calibration: Platt vs isotonic", "ECE, slope, intercept"],
    ["N6", "Abstention: max-prob, margin, evidential, ensemble; τ on dev", "H2"],
    ["**N7**", "**Frozen external test – one scripted run, bundle hash committed first**", "**H1, H3**"],
    ["N8", "Sensitivity: unknown alcohol, MASLD definition, complete-case, survey weights, subgroups", "conclusions must hold"],
    ["N9", "Concept explanations from NHANES III graded ultrasound features", "concept AUROCs, faithfulness"],
    ["N10", "SHAP, permutation, counterfactuals", "stability; CF validity ≥ 0.9"],
    ["N11", "Image branch: foundation-model probes vs fine-tuned CNN; Grad-CAM sanity", "H4"],
    ["N12", "Wuhan external test (HSI comparator; Wuhan-internal ceiling)", "H3 transfer"],
    ["N13", "Risk module: Cox / penalised Cox, 5-year calibration, decision curve", "risk tables"],
    ["N14", "Mortality by NAFLD × FIB-4 category (NHANES III)", "HR table, KM curves"],
    ["N15", "API latency on CPU", "p95 < 1 s markers, < 3 s with image"],
    ["N16", "Paired fusion – only if paired data with written permission arrives by week 3", "fusion must beat the best single modality"],
], widths=[1.4, 10.4, 4.6], size=8)

H("11. Roadmap and decision gates")
F("f9_roadmap.png", "16-week Phase 2 roadmap. Orange bars are milestones/gates.")
T(["Gate", "When", "Condition", "If yes", "If no"], [
    ["G0", "end wk 1", "N0 reproduces", "continue", "fix pipeline first"],
    ["G-data", "wk 3", "paired US-image + blood data in hand with permission, passes audit", "add N16", "drop N16; fusion = demonstration"],
    ["G1", "wk 5", "H1 supported on the frozen test", "headline = triage beats FIB-4", "headline = calibrated detection + abstention; H1 reported as negative"],
    ["G1b", "wk 5", "calibration slope 0.8–1.2", "deploy", "recalibrate + warn"],
    ["G2", "wk 10", "subgroup coverage ≥ 60 %", "ship abstaining model", "per-subgroup τ / deferral"],
], widths=[1.6, 1.8, 5.2, 3.6, 4.2], size=8)

H("12. Integration (software)")
B(["`src/nafld/` package: features, train, calibrate, abstain, explain + saved bundle (model, calibrator, τ, feature schema, "
   "training-data hash).",
   "API v3 `POST /api/v3/assess`: markers (+ optional image) → p(NAFLD), p(F≥2), p(F≥3), abstain flag + reason, top "
   "contributions, FIB-4 / NFS / FLI, risk-context text.",
   "Dashboard: unsupported strings ('Cirrhosis Stage 3', '98.4 % Cirrhosis Activation') removed; the 87-patient demo labelled "
   "as a provenance case study; all numbers read from result files.",
   "Gen-1 code moved to `legacy/`; Docker Compose; CI with unit, golden-file, API-contract and end-to-end tests; model card "
   "and data card."])

H("13. Risks, limitations and mitigations")
T(["Risk / limitation", "Mitigation"], [
    ["FibroScan LSM is not biopsy", "Eddowes cut-offs; report PPV/NPV; biopsy-labelled image branch; outputs phrased as 'FibroScan would likely show…'"],
    ["No paired image + blood NAFLD data", "each modality validated separately; fusion shown as demo; PGIMER requested; local data only with ethics approval"],
    ["Unknown alcohol in ~26 % of NHANES participants", "sensitivity analysis; MASLD/MetALD framing"],
    ["External test reused by accident", "one scripted run; bundle hash committed beforehand; run log kept"],
    ["Model may not beat FIB-4 after freezing", "pre-registered negative result is still publishable (calibration, abstention, temporal validation)"],
    ["Small image cohort (55 patients)", "patient-grouped repeated CV; no generalisation claim; Saudi set if access granted"],
    ["Wuhan age only in 10-year bands", "band midpoints; leak-free; stated in the paper"],
], widths=[5.6, 10.8])

H("14. Deliverables and decisions needed from the guide")
B(["**Thesis chapters:** background · data provenance audit · verified data and labels · methods · results A–D · explainability · "
   "system · limitations.",
   "**Paper:** 'Temporal external validation of a calibrated, abstaining marker model for fibrosis triage in NAFLD (NHANES 2017–2023)'.",
   "**Code:** `src/external_data/`, `src/nafld/`, `src/risk/`, API v3, tests, model card, data card."])
P("**Decisions requested:**")
B(["Approve the NAFLD-only restructured scope (recommended).",
   "Include the Mendeley/AUL provenance audit as a thesis chapter?",
   "Support a request to a local hospital for retrospective same-visit ultrasound + blood data (ethics committee approval)?"],
  numbered=True)

H("15. Reproducibility")
T(["Step", "Command"], [
    ["Download, verify, build all tables", "python scripts/prepare_external_datasets.py"],
    ["Provenance audit (Mendeley vs AUL)", "python scripts/prepare_external_datasets.py --audit"],
    ["Run all baselines", "python scripts/run_external_baselines.py"],
    ["Tests", "python -m pytest tests -q   (34 passed, 2 Dec 2026)"],
], widths=[6, 10.4])


# =============================================================== Appendix A: full plan v3
pagebreak()
H("Appendix A. Full Phase 2 plan (Plan v3, detailed)")
P("This appendix reproduces the complete Phase 2 plan (`docs/Semester8_Phase2_Plan_v3.md`, v3 of 2 Dec 2026) so that every "
  f"decision, experiment, week and gate is in one document. The Phase 2 architecture is shown in Figures {FIGNUM['f13_phase2_block.png']} and {FIGNUM['f1_architecture.png']}.")
PLAN = Path("/mnt/d/Hybrid-Multi-Modal-Framework-for-Effective-Prediction-of-Liver-Diseases/docs/Semester8_Phase2_Plan_v3.md")
lines = PLAN.read_text().split("\n")
def clean(x): return x.replace("~~", "").replace("<br>", " ").strip()
i, first_h1 = 0, True
while i < len(lines):
    ln = lines[i]
    if ln.startswith("```"):
        i += 1
        while i < len(lines) and not lines[i].startswith("```"): i += 1
        P(f"*[Architecture diagram – see Figure {FIGNUM['f1_architecture.png']}.]*"); i += 1; continue
    if ln.startswith("|"):
        block = []
        while i < len(lines) and lines[i].startswith("|"): block.append(lines[i]); i += 1
        rows = [[clean(c) for c in r.strip().strip("|").split("|")] for r in block if not set(r.replace("|", "").strip()) <= set("-: ")]
        hdr, body = rows[0], rows[1:]
        body = [(r + [""] * len(hdr))[:len(hdr)] for r in body]
        T(hdr, body, widths=[1] * len(hdr) if len(hdr) < 3 else None, size=7.5 if len(hdr) >= 4 else 8)
        continue
    if ln.startswith("#"):
        lvl = len(ln) - len(ln.lstrip("#")); txt = clean(ln.lstrip("#"))
        if lvl == 1: i += 1; continue                 # plan title already given above
        if lvl == 2 and first_h1: first_h1 = False; P(f"*{txt}*"); i += 1; continue
        H("A." + txt if txt[:1].isdigit() else txt, 2 if lvl == 2 else 3); i += 1; continue
    st_ = ln.lstrip()
    if st_.startswith(("- ", "* ")):
        indent = len(ln) - len(st_)
        p_ = doc.add_paragraph(style="List Bullet 2" if indent >= 2 else "List Bullet"); rich(p_, clean(st_[2:]))
        p_.paragraph_format.space_after = Pt(1); i += 1; continue
    if st_[:3].rstrip(".").isdigit() and ". " in st_[:4]:
        p_ = doc.add_paragraph(style="List Number 2" if ln.startswith(" ") else "List Bullet"); rich(p_, clean(st_))
        p_.paragraph_format.space_after = Pt(1); i += 1; continue
    if st_.startswith(">"): NOTE(clean(st_.lstrip("> "))); i += 1; continue
    if st_ in ("", "---"): i += 1; continue
    P(clean(st_)); i += 1

H("References")
for ref in [
    "Eddowes PJ et al. Accuracy of FibroScan controlled attenuation parameter and liver stiffness measurement in assessing "
    "steatosis and fibrosis in patients with NAFLD. Gastroenterology 2019;156:1717-30.",
    "Rinella ME et al. A multisociety Delphi consensus statement on new fatty liver disease nomenclature (MASLD). J Hepatol 2023.",
    "Sterling RK et al. Development of a simple noninvasive index to predict significant fibrosis (FIB-4). Hepatology 2006.",
    "Angulo P et al. The NAFLD fibrosis score. Hepatology 2007.",
    "Bedogni G et al. The Fatty Liver Index. BMC Gastroenterology 2006.",
    "Lee JH et al. Hepatic steatosis index. Digestive and Liver Disease 2010.",
    "Byra M et al. Transfer learning with deep convolutional neural network for liver steatosis assessment in ultrasound images. "
    "Int J CARS 2018; data: Zenodo 1009146.",
    "Allen AM et al. Nonalcoholic fatty liver disease incidence and impact on metabolic burden and death: a 20 year-community "
    "study. Hepatology 2018 (Olmsted cohort, R survival package).",
    "Wuhan NAFLD dataset: Dryad doi:10.5061/dryad.7d7wm3809 (CC0).",
    "CDC/NCHS. National Health and Nutrition Examination Survey 2017–2018, 2021–2023, NHANES III and Linked Mortality Files 2019.",
    "Oquab M et al. DINOv2: Learning robust visual features without supervision. 2023.",
    "Vickers AJ, Elkin EB. Decision curve analysis. Medical Decision Making 2006.",
    "Collins GS et al. TRIPOD+AI statement. BMJ 2024.",
    "Bose et al. Deep learning for non-invasive detection of steatosis and fibrosis in MASLD (RXL-FLFib). Abdominal Radiology 2025.",
]:
    REFN = globals().setdefault("REFN", [0]); REFN[0] += 1
    p = doc.add_paragraph(); rich(p, f"[{REFN[0]}] " + ref, 9); p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.left_indent = Cm(0.7); p.paragraph_format.first_line_indent = Cm(-0.7)

doc.core_properties.title = "Phase 2 Technical Document – NAFLD"
doc.core_properties.author = "Mugesh Kumar M"
doc.save(OUT)
print("saved", OUT)
