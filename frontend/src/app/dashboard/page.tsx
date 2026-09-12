"use client";

import { useCallback, useEffect, useState } from "react";
import { CircleNotch, Sparkle, TreeStructure } from "@phosphor-icons/react";
import { motion, useReducedMotion } from "motion/react";
import { analyzePatient, getPatients } from "@/lib/api";
import type { AnalyzeResponse, PatientMeta } from "@/lib/types";
import { CounterfactualList } from "@/components/counterfactual-list";
import { DashboardHeader } from "@/components/dashboard-header";
import { GradCamPanel } from "@/components/gradcam-panel";
import { MetricCard } from "@/components/metric-card";
import { PatientSidebar } from "@/components/patient-sidebar";
import { ShapChart } from "@/components/shap-chart";
import { UncertaintyBanner } from "@/components/uncertainty-banner";
import { PdfReportButton } from "@/components/pdf-report-button";

export default function DashboardPage() {
  const reduce = useReducedMotion();
  const [patients, setPatients] = useState<PatientMeta[]>([]);
  const [selectedId, setSelectedId] = useState(0);
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadAnalysis = useCallback(async (id: number) => {
    setLoading(true);
    setError(null);
    try {
      const data = await analyzePatient(id);
      setAnalysis(data);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Failed to connect to the CMCHT-XAI API.",
      );
      setAnalysis(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    getPatients()
      .then((res) => {
        setPatients(res.patients);
        return loadAnalysis(0);
      })
      .catch(() => {
        setError(
          "Cannot reach the backend. Start it with: uvicorn api.server:app --reload --port 8000",
        );
        setLoading(false);
      });
  }, [loadAnalysis]);

  const handleSelect = (id: number) => {
    setSelectedId(id);
    loadAnalysis(id);
  };

  const detProb = analysis?.predictions.detection_probability ?? 0;
  const detTone =
    detProb >= 0.5 ? ("danger" as const) : ("success" as const);
  const stageIndex = analysis?.predictions.staging_index ?? 0;
  const stageTone =
    stageIndex <= 1
      ? ("success" as const)
      : stageIndex === 2
        ? ("warning" as const)
        : ("danger" as const);

  return (
    <div className="flex min-h-[100dvh] flex-col bg-background">
      <DashboardHeader />

      <div className="mx-auto grid w-full max-w-[1680px] flex-1 grid-cols-1 gap-6 px-5 py-6 md:px-8 lg:grid-cols-[300px_1fr] lg:py-8">
        {/* Sidebar */}
        <PatientSidebar
          patients={patients}
          selectedId={selectedId}
          features={analysis?.features ?? {}}
          onSelect={handleSelect}
          loading={loading}
        />

        {/* Main content */}
        <main className="min-w-0 space-y-7">
          {/* Page title */}
          <motion.div
            initial={reduce ? false : { opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5 }}
          >
            <div className="flex items-center justify-between gap-4">
              <div className="flex items-center gap-3">
                <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-accent-muted text-accent">
                  <TreeStructure size={16} weight="duotone" />
                </div>
                <div>
                  <h1 className="text-xl font-semibold tracking-tight md:text-2xl">
                    Multi-Task Clinical Analysis
                  </h1>
                  <p className="mt-0.5 max-w-xl text-[13px] leading-relaxed text-muted">
                    Cross-modal fusion of liver imaging & tabular labs with
                    explainable AI for detection, staging, and severity.
                  </p>
                </div>
              </div>
              {analysis && <PdfReportButton analysis={analysis} />}
            </div>
          </motion.div>

          {/* Error state */}
          {error && (
            <motion.div
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              className="panel border-danger/20 bg-danger/[0.04] p-5"
            >
              <p className="text-sm font-medium text-danger">
                Connection Error
              </p>
              <p className="mt-1 text-[13px] text-danger/80">{error}</p>
            </motion.div>
          )}

          {/* Loading state */}
          {loading && !analysis && !error && (
            <div className="panel flex flex-col items-center justify-center gap-4 p-16">
              <CircleNotch
                size={28}
                className="animate-spin text-accent"
              />
              <div className="text-center">
                <p className="text-sm font-medium text-foreground">
                  Running inference pipeline...
                </p>
                <p className="mt-1 text-[12px] text-muted">
                  Executing model prediction, SHAP, Grad-CAM &amp; MC-Dropout
                </p>
              </div>
            </div>
          )}

          {/* Results */}
          {analysis && (
            <>
              {/* ── Metric Cards ────────────────────────────── */}
              <div className="grid gap-5 sm:grid-cols-2 xl:grid-cols-3">
                <MetricCard
                  label="Detection Probability"
                  value={`${(detProb * 100).toFixed(1)}%`}
                  sublabel={analysis.predictions.detection_label}
                  tone={detTone}
                  icon="chart"
                  delay={0}
                  progress={detProb}
                />
                <MetricCard
                  label="Disease Staging"
                  value={analysis.predictions.staging}
                  sublabel={`Class ${analysis.predictions.staging_index}`}
                  tone={stageTone}
                  icon="brain"
                  delay={0.07}
                  progress={(stageIndex + 1) / 4}
                />
                <MetricCard
                  label={`Severity (${analysis.predictions.severity_name ?? "MELD"})`}
                  value={(analysis.predictions.severity_score ?? 0).toFixed(2)}
                  sublabel="Model regression output"
                  icon="pulse"
                  delay={0.14}
                  progress={Math.min(
                    analysis.predictions.severity_score ?? 0,
                    1,
                  )}
                />
              </div>

              {/* ── Uncertainty ─────────────────────────────── */}
              <UncertaintyBanner
                variance={analysis.uncertainty.detection_variance}
                threshold={analysis.uncertainty.threshold}
                needsReview={analysis.uncertainty.needs_review}
              />

              {/* ── Grad-CAM + SHAP ────────────────────────── */}
              <div className="grid gap-6 xl:grid-cols-2">
                <GradCamPanel imageB64={analysis.gradcam_b64} />
                <div className="space-y-4">
                  <div className="flex items-center gap-3">
                    <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-accent-muted text-accent">
                      <Sparkle size={16} weight="duotone" />
                    </div>
                    <div>
                      <h2 className="text-sm font-semibold">
                        SHAP Feature Impact
                      </h2>
                      <p className="text-[11px] text-muted">
                        Clinical variables influencing detection
                      </p>
                    </div>
                  </div>
                  <ShapChart data={analysis.shap} />
                </div>
              </div>

              {/* ── Counterfactuals ─────────────────────────── */}
              <section className="space-y-4">
                <div className="flex items-center gap-3">
                  <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-accent-muted text-accent">
                    <Sparkle size={16} weight="duotone" />
                  </div>
                  <div>
                    <h2 className="text-sm font-semibold">
                      Counterfactual Explanations
                    </h2>
                    <p className="text-[11px] text-muted">
                      Actionable changes that could shift the prediction toward
                      healthy
                    </p>
                  </div>
                </div>
                <CounterfactualList items={analysis.counterfactuals} />
              </section>
            </>
          )}

          {/* Footer */}
          <footer className="border-t border-border pb-4 pt-6">
            <p className="text-[11px] leading-relaxed text-muted/70">
              CMCHT-XAI is for research use only. Not intended for clinical
              decision-making without validation on real patient data. ·{" "}
              <span className="text-muted/50">
                Cross-Modal Contrastive Hybrid Transformer © 2026
              </span>
            </p>
          </footer>
        </main>
      </div>
    </div>
  );
}
