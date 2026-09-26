"use client";

import { FilePdf } from "@phosphor-icons/react";
import type { AnalyzeResponse } from "@/lib/types";

interface PdfReportButtonProps {
  analysis: AnalyzeResponse;
}

export function PdfReportButton({ analysis }: PdfReportButtonProps) {
  const handleDownload = async () => {
    const { jsPDF } = await import("jspdf");
    const autoTable = (await import("jspdf-autotable")).default;

    const doc = new jsPDF();
    const pageWidth = doc.internal.pageSize.getWidth();

    // ── Header ─────────────────────────────────
    doc.setFillColor(9, 11, 15);
    doc.rect(0, 0, pageWidth, 40, "F");
    doc.setTextColor(20, 184, 166);
    doc.setFontSize(20);
    doc.setFont("helvetica", "bold");
    doc.text("CMCHT-XAI Clinical Report", 14, 20);
    doc.setFontSize(10);
    doc.setTextColor(139, 149, 165);
    doc.text("Cross-Modal Contrastive Hybrid Transformer with Explainable AI", 14, 28);
    doc.text(`Generated: ${new Date().toLocaleString()}`, 14, 35);

    // ── Patient Info ───────────────────────────
    doc.setTextColor(40, 40, 40);
    doc.setFontSize(14);
    doc.setFont("helvetica", "bold");
    doc.text(`Patient #${analysis.patient_id + 1} — Analysis Report`, 14, 52);

    // ── Predictions ────────────────────────────
    doc.setFontSize(12);
    doc.text("Prediction Results", 14, 64);

    autoTable(doc, {
      startY: 68,
      head: [["Metric", "Value"]],
      body: [
        ["Detection Probability", `${(analysis.predictions.detection_probability * 100).toFixed(1)}%`],
        [
          "Disease Stage",
          analysis.predictions.staging_suppressed || analysis.predictions.staging.includes("Suppressed")
            ? "Suppressed (Low Empirical Validation)"
            : analysis.predictions.staging,
        ],
        [
          "Stage Index",
          analysis.predictions.staging_suppressed || analysis.predictions.staging.includes("Suppressed")
            ? "N/A (Suppressed)"
            : String(analysis.predictions.staging_index),
        ],
        ["Severity Score", (analysis.predictions.severity_score ?? 0).toFixed(3)],
        ["Severity Type", analysis.predictions.severity_name ?? "MELD"],
      ],
      theme: "grid",
      headStyles: { fillColor: [20, 184, 166], textColor: [255, 255, 255], fontStyle: "bold" },
      styles: { fontSize: 10 },
    });

    // ── Uncertainty ────────────────────────────
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const afterPred = (doc as any).lastAutoTable?.finalY ?? 120;
    doc.setFontSize(12);
    doc.setFont("helvetica", "bold");
    doc.text("Uncertainty Assessment", 14, afterPred + 12);

    autoTable(doc, {
      startY: afterPred + 16,
      head: [["Metric", "Value"]],
      body: [
        ["MC-Dropout Variance", analysis.uncertainty.detection_variance.toFixed(5)],
        ["Threshold", analysis.uncertainty.threshold.toFixed(3)],
        ["Confidence", analysis.uncertainty.confidence.toUpperCase()],
        ["Needs Review", analysis.uncertainty.needs_review ? "YES — Flag for clinician" : "NO — Within bounds"],
      ],
      theme: "grid",
      headStyles: { fillColor: analysis.uncertainty.needs_review ? [251, 191, 36] : [52, 211, 153], textColor: [255, 255, 255] },
      styles: { fontSize: 10 },
    });

    // ── Clinical Features ──────────────────────
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const afterUnc = (doc as any).lastAutoTable?.finalY ?? 170;
    doc.setFontSize(12);
    doc.text("Clinical Features", 14, afterUnc + 12);

    const featureRows = Object.entries(analysis.features).map(([k, v]) => [
      k.replace(/_/g, " "),
      v.toFixed(4),
    ]);
    autoTable(doc, {
      startY: afterUnc + 16,
      head: [["Feature", "Value"]],
      body: featureRows,
      theme: "grid",
      headStyles: { fillColor: [96, 165, 250], textColor: [255, 255, 255] },
      styles: { fontSize: 9 },
    });

    // ── SHAP Values ────────────────────────────
    if (analysis.shap.length > 0) {
      doc.addPage();
      doc.setFontSize(14);
      doc.setFont("helvetica", "bold");
      doc.text("SHAP Feature Attribution", 14, 20);
      doc.setFontSize(9);
      doc.setTextColor(139, 149, 165);
      doc.text("Impact of each feature on the detection prediction", 14, 27);
      doc.setTextColor(40, 40, 40);

      const shapRows = analysis.shap.map((s) => [
        s.feature.replace(/_/g, " "),
        s.value >= 0 ? `+${s.value.toFixed(4)}` : s.value.toFixed(4),
        s.value >= 0 ? "↑ Disease" : "↓ Healthy",
      ]);
      autoTable(doc, {
        startY: 32,
        head: [["Feature", "SHAP Value", "Direction"]],
        body: shapRows,
        theme: "grid",
        headStyles: { fillColor: [20, 184, 166], textColor: [255, 255, 255] },
        styles: { fontSize: 10 },
      });
    }

    // ── Counterfactuals ────────────────────────
    if (analysis.counterfactuals.length > 0) {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const afterShap = (doc as any).lastAutoTable?.finalY ?? 80;
      doc.setFontSize(12);
      doc.setFont("helvetica", "bold");
      doc.text("Counterfactual Explanations", 14, afterShap + 14);
      doc.setFontSize(9);
      doc.setTextColor(139, 149, 165);
      doc.text("Changes that could shift the prediction toward healthy", 14, afterShap + 21);
      doc.setTextColor(40, 40, 40);

      analysis.counterfactuals.forEach((cf, i) => {
        const y = afterShap + 28 + i * 16;
        doc.setFontSize(10);
        doc.setFont("helvetica", "bold");
        doc.text(`Scenario ${i + 1}:`, 14, y);
        doc.setFont("helvetica", "normal");
        const lines = doc.splitTextToSize(cf, pageWidth - 28);
        doc.text(lines, 14, y + 5);
      });
    }

    // ── Footer ─────────────────────────────────
    const pageCount = doc.getNumberOfPages();
    for (let i = 1; i <= pageCount; i++) {
      doc.setPage(i);
      doc.setFontSize(8);
      doc.setTextColor(160, 160, 160);
      doc.text(
        "CMCHT-XAI | For research use only. Not intended for clinical decision-making.",
        14,
        doc.internal.pageSize.getHeight() - 10,
      );
      doc.text(
        `Page ${i} of ${pageCount}`,
        pageWidth - 30,
        doc.internal.pageSize.getHeight() - 10,
      );
    }

    doc.save(`CMCHT-XAI_Patient_${analysis.patient_id + 1}_Report.pdf`);
  };

  return (
    <button
      type="button"
      onClick={handleDownload}
      className="group flex items-center gap-2 rounded-xl border border-border bg-surface-elevated px-4 py-2.5 text-[13px] font-medium text-foreground transition-all hover:border-accent/30 hover:bg-accent-muted hover:text-accent"
    >
      <FilePdf size={16} weight="duotone" className="text-accent transition-transform group-hover:scale-110" />
      Download PDF Report
    </button>
  );
}
