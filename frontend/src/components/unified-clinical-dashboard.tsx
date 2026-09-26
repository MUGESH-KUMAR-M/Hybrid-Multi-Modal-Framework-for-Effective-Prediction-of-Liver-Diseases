"use client";

import React, { useState, useRef, useEffect, useId } from "react";
import Image from "next/image";
import {
  UploadSimple,
  Heartbeat,
  WarningCircle,
  Warning,
  CheckCircle,
  FileImage,
  ArrowClockwise,
  Sparkle,
  Sliders,
  CaretRight,
  ShieldWarning,
  Brain,
  ChartBar,
  Eye,
  Check,
  X,
  CircleNotch,
} from "@phosphor-icons/react";
import { DashboardShell } from "@/components/dashboard-shell";
import { uploadAndAnalyzeScan } from "@/lib/api";
import type { AnalyzeResponse } from "@/lib/types";
import defaultEvaluationMetrics from "@/data/evaluation_metrics.json";

// Standard clinical presets for quick validation
const CLINICAL_PRESETS = [
  {
    id: "cirrhosis_unseen",
    label: "Severe Cirrhosis (High Risk)",
    tag: "Pathology: Stage 3/4 Cirrhosis",
    badgeColor: "border-red-500/40 bg-red-950/40 text-red-300",
    imagePreview: "/unseen_scans/unseen_cirrhosis.png",
    biomarkers: {
      Age: 58,
      "Gender(Female=1,Male=2)": 2,
      BMI: 34.2,
      Waist_cm: 114.0,
      ALT: 88.0,
      AST: 74.0,
      Glucose: 135.0,
      Cholesterol: 245.0,
      LDL: 165.0,
      HDL: 36.0,
      Triglycerides: 290.0,
    },
  },
  {
    id: "steatosis_unseen",
    label: "Steatohepatitis (Moderate Risk)",
    tag: "Pathology: Moderate Steatosis",
    badgeColor: "border-amber-500/40 bg-amber-950/40 text-amber-300",
    imagePreview: "/unseen_scans/unseen_steatosis.png",
    biomarkers: {
      Age: 46,
      "Gender(Female=1,Male=2)": 1,
      BMI: 29.8,
      Waist_cm: 98.0,
      ALT: 56.0,
      AST: 42.0,
      Glucose: 110.0,
      Cholesterol: 215.0,
      LDL: 138.0,
      HDL: 44.0,
      Triglycerides: 185.0,
    },
  },
  {
    id: "normal_unseen",
    label: "Healthy Control (Baseline)",
    tag: "Pathology: Normal Hepatic Tissue",
    badgeColor: "border-teal-500/40 bg-teal-950/40 text-teal-300",
    imagePreview: "/unseen_scans/unseen_normal.png",
    biomarkers: {
      Age: 32,
      "Gender(Female=1,Male=2)": 1,
      BMI: 22.4,
      Waist_cm: 78.0,
      ALT: 22.0,
      AST: 20.0,
      Glucose: 88.0,
      Cholesterol: 172.0,
      LDL: 95.0,
      HDL: 62.0,
      Triglycerides: 90.0,
    },
  },
];

const DEFAULT_BIOMARKERS: Record<string, number> = {
  Age: 48,
  "Gender(Female=1,Male=2)": 1,
  BMI: 28.5,
  Waist_cm: 95.0,
  ALT: 52.0,
  AST: 41.0,
  Glucose: 105.0,
  Cholesterol: 210.0,
  LDL: 130.0,
  HDL: 45.0,
  Triglycerides: 175.0,
};

export function UnifiedClinicalDashboard() {
  const fileInputId = useId();
  // Image & Preset state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [activePresetId, setActivePresetId] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);

  // Clinical biomarkers
  const [biomarkers, setBiomarkers] = useState<Record<string, number>>(DEFAULT_BIOMARKERS);

  // Analysis telemetry
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [analysisResult, setAnalysisResult] = useState<AnalyzeResponse | null>(null);

  // Visualization view modes: "overlay" (Grad-CAM), "original", "dual"
  const [imageViewMode, setImageViewMode] = useState<"overlay" | "original" | "dual">("overlay");

  // Dynamic validation metrics pulled from evaluation_metrics.json (build + runtime)
  const [metricsData, setMetricsData] = useState<typeof defaultEvaluationMetrics>(defaultEvaluationMetrics);

  useEffect(() => {
    const apiBase = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
    fetch(`${apiBase}/api/evaluation_metrics`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data && !data.error) setMetricsData(data);
      })
      .catch(() => {});
  }, []);

  // Dynamic caveat numbers
  const stagingF1 = metricsData?.staging?.f1_macro !== undefined
    ? Number(metricsData.staging.f1_macro).toFixed(3)
    : "0.048";
  const stagingCiLow = metricsData?.confidence_intervals_95?.staging_f1?.ci_95?.[0] !== undefined
    ? Number(metricsData.confidence_intervals_95.staging_f1.ci_95[0]).toFixed(3)
    : "0.000";
  const stagingCiHigh = metricsData?.confidence_intervals_95?.staging_f1?.ci_95?.[1] !== undefined
    ? Number(metricsData.confidence_intervals_95.staging_f1.ci_95[1]).toFixed(3)
    : "0.125";

  const severityMae = metricsData?.severity?.mae !== undefined
    ? Number(metricsData.severity.mae).toFixed(3)
    : "0.222";
  const severityCiLow = metricsData?.confidence_intervals_95?.severity_mae?.ci_95?.[0] !== undefined
    ? Number(metricsData.confidence_intervals_95.severity_mae.ci_95[0]).toFixed(3)
    : "0.102";
  const severityCiHigh = metricsData?.confidence_intervals_95?.severity_mae?.ci_95?.[1] !== undefined
    ? Number(metricsData.confidence_intervals_95.severity_mae.ci_95[1]).toFixed(3)
    : "0.359";

  const detectionAuc = metricsData?.detection?.auc_roc !== undefined
    ? Number(metricsData.detection.auc_roc).toFixed(3)
    : "0.667";
  const detectionCiLow = metricsData?.confidence_intervals_95?.detection_auc?.ci_95?.[0] !== undefined
    ? Number(metricsData.confidence_intervals_95.detection_auc.ci_95[0]).toFixed(3)
    : "0.417";
  const detectionCiHigh = metricsData?.confidence_intervals_95?.detection_auc?.ci_95?.[1] !== undefined
    ? Number(metricsData.confidence_intervals_95.detection_auc.ci_95[1]).toFixed(3)
    : "0.917";

  const fileInputRef = useRef<HTMLInputElement>(null);

  // Handle local file selection
  const handleFileSelect = (file: File) => {
    setSelectedFile(file);
    setActivePresetId(null);
    setErrorMessage(null);

    const objectUrl = URL.createObjectURL(file);
    setPreviewUrl(objectUrl);
  };

  // Clean up object URL on unmount
  useEffect(() => {
    return () => {
      if (previewUrl && previewUrl.startsWith("blob:")) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  // Handle preset selection
  const handleSelectPreset = (preset: typeof CLINICAL_PRESETS[0]) => {
    setActivePresetId(preset.id);
    setSelectedFile(null);
    setPreviewUrl(preset.imagePreview);
    setBiomarkers({ ...preset.biomarkers });
    setErrorMessage(null);
  };

  // Update individual biomarker
  const handleBiomarkerChange = (key: string, value: number) => {
    setBiomarkers((prev) => ({
      ...prev,
      [key]: value,
    }));
  };

  // Submit Unified Analysis
  const handleRunAnalysis = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!selectedFile && !activePresetId) {
      setErrorMessage("Please upload an ultrasound scan image or select a sample clinical preset.");
      return;
    }

    setIsAnalyzing(true);
    setErrorMessage(null);

    try {
      const response = await uploadAndAnalyzeScan(
        selectedFile,
        biomarkers,
        activePresetId || undefined
      );
      setAnalysisResult(response);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Failed to execute inference on backend.";
      setErrorMessage(msg);
      setAnalysisResult(null);
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <DashboardShell
      pageTitle="Unified Multimodal Diagnostic Studio"
      subtitle="End-to-End Ultrasound Imaging & Clinical Biomarker Inference"
    >
      <div className="space-y-6 max-w-7xl mx-auto pb-12">
        {/* ═══════════════════════════════════════════════════════════════
            TOP PRESET ACTION BAR: 1-Click Clinical Scenarios
            ═══════════════════════════════════════════════════════════════ */}
        <div className="rounded-2xl border border-slate-800/80 bg-[#0B1120]/80 p-4 backdrop-blur-md">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <Sparkle size={18} className="text-teal-400" weight="fill" />
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Instant Clinical Presets:
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              {CLINICAL_PRESETS.map((p) => {
                const isActive = activePresetId === p.id;
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => handleSelectPreset(p)}
                    className={`flex items-center gap-2 px-3.5 py-1.5 rounded-xl text-xs font-medium border transition-all ${
                      isActive
                        ? `${p.badgeColor} shadow-[0_0_12px_rgba(20,184,166,0.3)] ring-1 ring-teal-400/40`
                        : "bg-slate-900/60 border-slate-800 text-slate-300 hover:border-slate-700 hover:text-white"
                    }`}
                  >
                    <span className="font-semibold">{p.label}</span>
                    {isActive && <Check size={13} weight="bold" className="text-teal-400" />}
                  </button>
                );
              })}
              <button
                type="button"
                onClick={() => {
                  setSelectedFile(null);
                  setPreviewUrl(null);
                  setActivePresetId(null);
                  setBiomarkers(DEFAULT_BIOMARKERS);
                  setAnalysisResult(null);
                  setErrorMessage(null);
                }}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs text-slate-400 bg-slate-900/40 border border-slate-800 hover:text-white hover:border-slate-700 transition"
              >
                <ArrowClockwise size={13} />
                <span>Reset All</span>
              </button>
            </div>
          </div>
        </div>

        {/* ═══════════════════════════════════════════════════════════════
            INLINE ERROR BANNER (Explicit & Never Silently Cached)
            ═══════════════════════════════════════════════════════════════ */}
        {errorMessage && (
          <div className="rounded-2xl border border-red-500/40 bg-red-950/30 p-4 backdrop-blur-md flex items-start gap-3 text-red-200 animate-in fade-in duration-200">
            <WarningCircle size={22} weight="fill" className="text-red-400 shrink-0 mt-0.5" />
            <div className="flex-1 text-sm">
              <div className="font-semibold text-red-300">Inference Request Failed</div>
              <div className="mt-0.5 text-xs text-red-200/90 font-mono">{errorMessage}</div>
              <div className="mt-2 text-[11px] text-red-300/70">
                Please verify that the FastAPI backend is running (`uvicorn api.server:app --port 8000`) and the uploaded scan matches PNG/JPEG format.
              </div>
            </div>
            <button
              onClick={() => setErrorMessage(null)}
              className="text-red-400 hover:text-red-200 p-1"
            >
              <X size={16} />
            </button>
          </div>
        )}

        {/* ═══════════════════════════════════════════════════════════════
            MAIN TWO-COLUMN WORKSPACE: FORM ON LEFT, TELEMETRY ON RIGHT
            ═══════════════════════════════════════════════════════════════ */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* ─────────────────────────────────────────────────────────────
              LEFT COLUMN: MULTI-MODAL INPUT FORM (5 COLUMNS)
              ───────────────────────────────────────────────────────────── */}
          <div className="lg:col-span-5 space-y-6">
            <form onSubmit={handleRunAnalysis} className="space-y-6">
              {/* SECTION A: SCAN UPLOAD ZONE */}
              <div className="rounded-2xl border border-slate-800/80 bg-[#0B1120] p-5 shadow-xl">
                <div className="flex items-center justify-between pb-3 mb-4 border-b border-slate-800/70">
                  <div className="flex items-center gap-2">
                    <FileImage size={18} className="text-teal-400" />
                    <h3 className="text-sm font-semibold text-white">1. Hepatic Ultrasound Scan</h3>
                  </div>
                  <span className="text-[11px] font-mono text-slate-400">PNG / JPEG / TIFF</span>
                </div>

                {/* Drag and Drop Box */}
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setIsDragOver(true);
                  }}
                  onDragLeave={() => setIsDragOver(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setIsDragOver(false);
                    const file = e.dataTransfer.files?.[0];
                    if (file) handleFileSelect(file);
                  }}
                  onClick={() => fileInputRef.current?.click()}
                  className={`relative flex flex-col items-center justify-center rounded-2xl border-2 border-dashed p-6 text-center transition-all cursor-pointer overflow-hidden ${
                    isDragOver
                      ? "border-teal-400 bg-teal-950/30 scale-[1.01]"
                      : previewUrl
                      ? "border-teal-500/40 bg-slate-900/60 hover:border-teal-400/80"
                      : "border-slate-700/80 bg-[#080D1A] hover:border-slate-600 hover:bg-[#0D1424]"
                  }`}
                >
                  <input
                    type="file"
                    id={fileInputId}
                    name="scan_file"
                    ref={fileInputRef}
                    accept="image/png, image/jpeg, image/jpg, image/bmp, image/tiff"
                    className="hidden"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (file) handleFileSelect(file);
                    }}
                  />

                  {previewUrl ? (
                    <div className="w-full space-y-3">
                      <div className="relative mx-auto h-48 w-full max-w-sm rounded-xl overflow-hidden border border-slate-700 bg-black/60 shadow-inner">
                        <Image
                          src={previewUrl}
                          alt="Ultrasound Preview"
                          fill
                          className="object-contain"
                          unoptimized
                        />
                        <div className="absolute top-2 right-2 flex items-center gap-1.5 bg-black/75 px-2.5 py-1 rounded-md text-[10px] font-mono text-teal-300 border border-teal-500/30">
                          <CheckCircle size={12} weight="fill" className="text-teal-400" />
                          <span>Ready for Analysis</span>
                        </div>
                      </div>
                      <div className="flex items-center justify-between text-xs text-slate-300 px-1">
                        <span className="truncate max-w-[200px] font-mono">
                          {selectedFile ? selectedFile.name : activePresetId ? `Preset: ${activePresetId}` : "Ultrasound Scan"}
                        </span>
                        <span className="text-teal-400 text-[11px] hover:underline">
                          Click to Replace
                        </span>
                      </div>
                    </div>
                  ) : (
                    <div className="space-y-2 py-4">
                      <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-teal-950/50 border border-teal-500/30 text-teal-400 shadow-[0_0_15px_rgba(20,184,166,0.2)]">
                        <UploadSimple size={22} weight="bold" />
                      </div>
                      <div>
                        <p className="text-xs font-semibold text-slate-200">
                          Drag & drop ultrasound scan here, or <span className="text-teal-400 underline">browse</span>
                        </p>
                        <p className="text-[11px] text-slate-400 mt-1">
                          Accepts raw DICOM-derived slices, PNG, or JPEG (Max 15MB)
                        </p>
                      </div>
                    </div>
                  )}
                </div>
              </div>

              {/* SECTION B: CLINICAL BIOMARKERS PANEL */}
              <div className="rounded-2xl border border-slate-800/80 bg-[#0B1120] p-5 shadow-xl">
                <div className="flex items-center justify-between pb-3 mb-4 border-b border-slate-800/70">
                  <div className="flex items-center gap-2">
                    <Sliders size={18} className="text-teal-400" />
                    <h3 className="text-sm font-semibold text-white">2. Patient Clinical Biomarkers</h3>
                  </div>
                  <span className="text-[11px] font-mono text-slate-400">11 NAFLD Markers</span>
                </div>

                <div className="space-y-4">
                  {/* Demographics Row */}
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <label className="text-[11px] font-semibold text-slate-300 block mb-1">
                        Age (Years)
                      </label>
                      <input
                        type="number"
                        min="1"
                        max="120"
                        value={biomarkers["Age"] ?? 45}
                        onChange={(e) => handleBiomarkerChange("Age", parseFloat(e.target.value) || 0)}
                        className="w-full rounded-xl bg-slate-900/90 border border-slate-800 px-3 py-1.5 text-xs text-white focus:border-teal-400 focus:outline-none focus:ring-1 focus:ring-teal-400/40"
                      />
                    </div>
                    <div>
                      <label className="text-[11px] font-semibold text-slate-300 block mb-1">
                        Biological Sex
                      </label>
                      <select
                        value={biomarkers["Gender(Female=1,Male=2)"] ?? 1}
                        onChange={(e) => handleBiomarkerChange("Gender(Female=1,Male=2)", parseFloat(e.target.value))}
                        className="w-full rounded-xl bg-slate-900/90 border border-slate-800 px-3 py-1.5 text-xs text-white focus:border-teal-400 focus:outline-none focus:ring-1 focus:ring-teal-400/40"
                      >
                        <option value={1}>Female (1)</option>
                        <option value={2}>Male (2)</option>
                      </select>
                    </div>
                  </div>

                  {/* Anthropometrics */}
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <label className="text-[11px] font-semibold text-slate-300 block mb-1">
                        BMI (kg/m²)
                      </label>
                      <input
                        type="number"
                        step="0.1"
                        value={biomarkers["BMI"] ?? 28.5}
                        onChange={(e) => handleBiomarkerChange("BMI", parseFloat(e.target.value) || 0)}
                        className="w-full rounded-xl bg-slate-900/90 border border-slate-800 px-3 py-1.5 text-xs text-white focus:border-teal-400 focus:outline-none focus:ring-1 focus:ring-teal-400/40"
                      />
                    </div>
                    <div>
                      <label className="text-[11px] font-semibold text-slate-300 block mb-1">
                        Waist (cm)
                      </label>
                      <input
                        type="number"
                        step="0.5"
                        value={biomarkers["Waist_cm"] ?? 95}
                        onChange={(e) => handleBiomarkerChange("Waist_cm", parseFloat(e.target.value) || 0)}
                        className="w-full rounded-xl bg-slate-900/90 border border-slate-800 px-3 py-1.5 text-xs text-white focus:border-teal-400 focus:outline-none focus:ring-1 focus:ring-teal-400/40"
                      />
                    </div>
                  </div>

                  {/* Liver Enzymes */}
                  <div className="grid grid-cols-2 gap-3 pt-1 border-t border-slate-800/40">
                    <div>
                      <div className="flex items-center justify-between mb-1">
                        <label className="text-[11px] font-semibold text-slate-300">ALT (U/L)</label>
                        <span className="text-[10px] text-slate-500">Ref: &lt;45</span>
                      </div>
                      <input
                        type="number"
                        step="1"
                        value={biomarkers["ALT"] ?? 45}
                        onChange={(e) => handleBiomarkerChange("ALT", parseFloat(e.target.value) || 0)}
                        className="w-full rounded-xl bg-slate-900/90 border border-slate-800 px-3 py-1.5 text-xs text-white focus:border-teal-400 focus:outline-none focus:ring-1 focus:ring-teal-400/40"
                      />
                    </div>
                    <div>
                      <div className="flex items-center justify-between mb-1">
                        <label className="text-[11px] font-semibold text-slate-300">AST (U/L)</label>
                        <span className="text-[10px] text-slate-500">Ref: &lt;35</span>
                      </div>
                      <input
                        type="number"
                        step="1"
                        value={biomarkers["AST"] ?? 35}
                        onChange={(e) => handleBiomarkerChange("AST", parseFloat(e.target.value) || 0)}
                        className="w-full rounded-xl bg-slate-900/90 border border-slate-800 px-3 py-1.5 text-xs text-white focus:border-teal-400 focus:outline-none focus:ring-1 focus:ring-teal-400/40"
                      />
                    </div>
                  </div>

                  {/* Metabolic / Lipids */}
                  <div className="grid grid-cols-3 gap-2.5 pt-1 border-t border-slate-800/40">
                    <div>
                      <label className="text-[10.5px] font-semibold text-slate-300 block mb-1">Glucose</label>
                      <input
                        type="number"
                        step="1"
                        value={biomarkers["Glucose"] ?? 100}
                        onChange={(e) => handleBiomarkerChange("Glucose", parseFloat(e.target.value) || 0)}
                        className="w-full rounded-xl bg-slate-900/90 border border-slate-800 px-2.5 py-1.5 text-xs text-white focus:border-teal-400 focus:outline-none"
                      />
                    </div>
                    <div>
                      <label className="text-[10.5px] font-semibold text-slate-300 block mb-1">Cholesterol</label>
                      <input
                        type="number"
                        step="1"
                        value={biomarkers["Cholesterol"] ?? 200}
                        onChange={(e) => handleBiomarkerChange("Cholesterol", parseFloat(e.target.value) || 0)}
                        className="w-full rounded-xl bg-slate-900/90 border border-slate-800 px-2.5 py-1.5 text-xs text-white focus:border-teal-400 focus:outline-none"
                      />
                    </div>
                    <div>
                      <label className="text-[10.5px] font-semibold text-slate-300 block mb-1">Triglycerides</label>
                      <input
                        type="number"
                        step="1"
                        value={biomarkers["Triglycerides"] ?? 160}
                        onChange={(e) => handleBiomarkerChange("Triglycerides", parseFloat(e.target.value) || 0)}
                        className="w-full rounded-xl bg-slate-900/90 border border-slate-800 px-2.5 py-1.5 text-xs text-white focus:border-teal-400 focus:outline-none"
                      />
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <label className="text-[10.5px] font-semibold text-slate-300 block mb-1">LDL (mg/dL)</label>
                      <input
                        type="number"
                        step="1"
                        value={biomarkers["LDL"] ?? 125}
                        onChange={(e) => handleBiomarkerChange("LDL", parseFloat(e.target.value) || 0)}
                        className="w-full rounded-xl bg-slate-900/90 border border-slate-800 px-3 py-1.5 text-xs text-white focus:border-teal-400 focus:outline-none"
                      />
                    </div>
                    <div>
                      <label className="text-[10.5px] font-semibold text-slate-300 block mb-1">HDL (mg/dL)</label>
                      <input
                        type="number"
                        step="1"
                        value={biomarkers["HDL"] ?? 48}
                        onChange={(e) => handleBiomarkerChange("HDL", parseFloat(e.target.value) || 0)}
                        className="w-full rounded-xl bg-slate-900/90 border border-slate-800 px-3 py-1.5 text-xs text-white focus:border-teal-400 focus:outline-none"
                      />
                    </div>
                  </div>
                </div>
              </div>

              {/* ACTION BUTTON */}
              <button
                type="submit"
                disabled={isAnalyzing}
                className="w-full flex items-center justify-center gap-2.5 rounded-2xl bg-gradient-to-r from-teal-500 to-emerald-600 hover:from-teal-400 hover:to-emerald-500 text-slate-950 font-bold px-6 py-3.5 text-sm shadow-[0_0_20px_rgba(20,184,166,0.35)] transition-all disabled:opacity-50 disabled:cursor-not-allowed group active:scale-[0.99]"
              >
                {isAnalyzing ? (
                  <>
                    <CircleNotch size={18} className="animate-spin text-slate-950" />
                    <span>Executing Cross-Modal Transformer Inference...</span>
                  </>
                ) : (
                  <>
                    <Heartbeat size={18} weight="bold" />
                    <span>Analyze Multimodal Case</span>
                    <CaretRight size={16} weight="bold" className="group-hover:translate-x-1 transition-transform" />
                  </>
                )}
              </button>
            </form>
          </div>

          {/* ─────────────────────────────────────────────────────────────
              RIGHT COLUMN: LIVE DIAGNOSTIC & EXPLAINABILITY RESULTS (7 COLUMNS)
              ───────────────────────────────────────────────────────────── */}
          <div className="lg:col-span-7 space-y-6">
            {/* ═══════════════════════════════════════════════════════════════
                PERSISTENT SMALL-COHORT RESEARCH BANNER (Always Visible)
                ═══════════════════════════════════════════════════════════════ */}
            <div className="rounded-2xl border border-amber-500/30 bg-amber-950/20 p-3.5 backdrop-blur-md flex items-center justify-between gap-3 text-xs text-amber-200/90 shadow-sm">
              <div className="flex items-center gap-2.5">
                <Warning size={20} weight="fill" className="text-amber-400 shrink-0" />
                <div>
                  <span className="font-bold text-amber-300 mr-2">
                    Pilot research prototype — Evaluated via Stratified 5-Fold Cross-Validation on N=86 patients.
                  </span>
                  <span className="text-amber-200/70 text-[11px] block sm:inline">
                    75 Diseased, 11 Normal Controls. Not for standalone clinical decision-making.
                  </span>
                </div>
              </div>
              <span className="hidden sm:inline-block font-mono text-[10px] uppercase font-semibold px-2 py-0.5 rounded bg-amber-500/10 border border-amber-500/30 text-amber-400 shrink-0">
                N = 86 Cohort
              </span>
            </div>

            {isAnalyzing ? (
              /* LOADING SKELETON STATE */
              <div className="rounded-2xl border border-slate-800 bg-[#0B1120] p-8 shadow-xl text-center space-y-6 animate-pulse">
                <div className="mx-auto flex h-16 w-16 items-center justify-center rounded-3xl bg-teal-950/60 border border-teal-500/40 text-teal-400 shadow-[0_0_25px_rgba(20,184,166,0.25)]">
                  <Brain size={32} className="animate-spin" />
                </div>
                <div className="space-y-2">
                  <h3 className="text-base font-semibold text-white">Synthesizing Multimodal Representations</h3>
                  <p className="text-xs text-slate-400 max-w-md mx-auto">
                    Executing Swin-T patch extraction, tabular self-attention, Cross-Scale Gated Fusion, and 8-pass Monte Carlo Dropout epistemic sampling...
                  </p>
                </div>
                <div className="grid grid-cols-3 gap-3 max-w-sm mx-auto pt-2">
                  <div className="h-2 bg-teal-500/30 rounded-full" />
                  <div className="h-2 bg-teal-500/50 rounded-full" />
                  <div className="h-2 bg-teal-500/20 rounded-full" />
                </div>
              </div>
            ) : analysisResult ? (
              /* ACTIVE RESULTS VIEW */
              <div className="space-y-6 animate-in fade-in duration-300">
                {/* 1. EPISTEMIC UNCERTAINTY & PHYSICIAN REVIEW BANNER */}
                {analysisResult.uncertainty.needs_review ? (
                  <div className="rounded-2xl border border-amber-500/50 bg-amber-950/30 p-4 backdrop-blur-md flex items-start gap-3 shadow-[0_0_20px_rgba(245,158,11,0.2)]">
                    <ShieldWarning size={26} weight="fill" className="text-amber-400 shrink-0 mt-0.5" />
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-bold text-amber-300 uppercase tracking-wide">
                          Physician Review Required
                        </span>
                        <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-amber-500/20 text-amber-300 border border-amber-500/30">
                          Uncertainty Variance: {analysisResult.uncertainty.detection_variance.toFixed(4)}
                        </span>
                      </div>
                      <p className="text-xs text-amber-200/90 mt-1">
                        Predictive epistemic variance exceeds the clinical safety threshold (τ = {analysisResult.uncertainty.threshold}). Downstream staging should be validated against histological biopsy or elastography.
                      </p>
                    </div>
                  </div>
                ) : (
                  <div className="rounded-2xl border border-teal-500/40 bg-teal-950/20 p-3.5 backdrop-blur-md flex items-center justify-between">
                    <div className="flex items-center gap-2.5">
                      <CheckCircle size={20} weight="fill" className="text-teal-400" />
                      <span className="text-xs font-semibold text-teal-300">
                        High-Confidence AI Inference (Uncertainty Variance: {analysisResult.uncertainty.detection_variance.toFixed(4)})
                      </span>
                    </div>
                    <span className="text-[10px] font-mono uppercase px-2 py-0.5 rounded-md bg-teal-500/10 text-teal-400 border border-teal-500/20">
                      Standard Review Tier
                    </span>
                  </div>
                )}

                {/* 2. MULTI-TASK DIAGNOSTIC PREDICTIONS */}
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                  {/* Task 1: Detection (Normal Confidence Styling - Validated Head) */}
                  <div className="rounded-2xl border border-slate-800 bg-[#0B1120] p-4 shadow-lg space-y-2 flex flex-col justify-between">
                    <div>
                      <div className="flex items-center justify-between gap-1 pb-1">
                        <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
                          Task 1: Detection
                        </span>
                        <span
                          className={`text-[10px] font-mono px-1.5 py-0.5 rounded border ${
                            Number(detectionAuc) >= 0.85
                              ? "bg-teal-500/10 text-teal-400 border-teal-500/20"
                              : "bg-teal-500/10 text-teal-300 border-teal-500/20"
                          }`}
                        >
                          {Number(detectionAuc) >= 0.85 ? "Validated Multimodal Head" : "Multimodal Triage (Pilot N=86)"}
                        </span>
                      </div>
                      <div className="flex items-baseline gap-2 mt-1">
                        <span className="text-2xl font-bold font-mono text-white">
                          {Math.round(analysisResult.predictions.detection_probability * 100)}%
                        </span>
                        <span
                          className={`text-[11px] font-bold px-2 py-0.5 rounded-md border ${
                            analysisResult.predictions.detection_label === "Diseased"
                              ? "bg-red-950/50 border-red-500/50 text-red-300"
                              : "bg-teal-950/50 border-teal-500/50 text-teal-300"
                          }`}
                        >
                          {analysisResult.predictions.detection_label}
                        </span>
                      </div>
                      <div className="w-full bg-slate-900 rounded-full h-1.5 overflow-hidden my-2">
                        <div
                          className={`h-full rounded-full ${
                            analysisResult.predictions.detection_label === "Diseased" ? "bg-red-500" : "bg-teal-400"
                          }`}
                          style={{ width: `${Math.round(analysisResult.predictions.detection_probability * 100)}%` }}
                        />
                      </div>
                    </div>
                    <div className="text-[10px] text-slate-400 font-mono pt-1.5 border-t border-slate-800/60">
                      Multimodal OOF AUC: <strong className="text-teal-400">{detectionAuc}</strong> [95% CI: {detectionCiLow}–{detectionCiHigh}]
                    </div>
                  </div>

                  {/* Task 2: Staging (Caveat / Low Accuracy Warning) */}
                  <div className="rounded-2xl border border-rose-500/30 bg-[#0B1120] p-4 shadow-lg space-y-2 flex flex-col justify-between">
                    <div>
                      <div className="flex items-center justify-between gap-1 pb-1">
                        <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
                          Task 2: Fibrosis Staging
                        </span>
                        <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 border border-rose-500/30">
                          Low Accuracy
                        </span>
                      </div>
                      <div className="mt-1.5 space-y-1">
                        <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-rose-500/20 border border-rose-500/40 text-rose-300 text-xs font-bold">
                          <Warning size={14} className="text-rose-400" />
                          <span>Output Suppressed</span>
                        </div>
                        <p className="text-[11px] text-slate-400">
                          Classification hidden for clinical safety.
                        </p>
                      </div>
                      <div className="mt-2.5 rounded-xl bg-rose-950/30 border border-rose-500/20 p-2 text-[10.5px] text-rose-200/90 leading-tight space-y-1">
                        <div className="flex items-center gap-1 font-semibold text-rose-300">
                          <Warning size={13} className="text-rose-400 shrink-0" />
                          <span>Statistically Unreliable</span>
                        </div>
                        <p>
                          Validated Macro-F1: <strong className="font-mono text-white">{stagingF1}</strong> (95% CI: [{stagingCiLow}, {stagingCiHigh}]). Specific stage predictions are statistically indistinguishable from random chance on this cohort and are suppressed to prevent misleading clinical guidance.
                        </p>
                      </div>
                    </div>
                  </div>

                  {/* Task 3: Severity Score (Caveat / Experimental Head) */}
                  <div className="rounded-2xl border border-amber-500/30 bg-[#0B1120] p-4 shadow-lg space-y-2 flex flex-col justify-between">
                    <div>
                      <div className="flex items-center justify-between gap-1 pb-1">
                        <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
                          Task 3: Severity Score
                        </span>
                        <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/30">
                          Experimental Head
                        </span>
                      </div>
                      <div className="flex items-baseline gap-2 mt-1">
                        <span className="text-2xl font-bold font-mono text-white">
                          {typeof analysisResult.predictions.severity_score === "number"
                            ? analysisResult.predictions.severity_score.toFixed(1)
                            : analysisResult.predictions.severity_meld.toFixed(1)}
                        </span>
                        <span className="text-xs text-slate-400 font-mono">MELD Eq.</span>
                      </div>
                      <div className="mt-2 rounded-xl bg-amber-950/30 border border-amber-500/20 p-2 text-[10.5px] text-amber-200/90 leading-tight space-y-1">
                        <div className="flex items-center gap-1 font-semibold text-amber-300">
                          <Warning size={13} className="text-amber-400 shrink-0" />
                          <span>Validation Caveat</span>
                        </div>
                        <p>
                          Severity MAE: <strong className="font-mono text-white">{severityMae}</strong> (95% CI: [{severityCiLow}, {severityCiHigh}]). Do not substitute for clinical lab MELD calculations.
                        </p>
                      </div>
                    </div>
                  </div>
                </div>

                {/* 3. IMAGING & GRAD-CAM HEATMAP VISUALIZATION */}
                <div className="rounded-2xl border border-slate-800 bg-[#0B1120] p-5 shadow-xl space-y-4">
                  <div className="flex items-center justify-between flex-wrap gap-2 pb-3 border-b border-slate-800/80">
                    <div className="flex items-center gap-2">
                      <Eye size={18} className="text-teal-400" />
                      <h4 className="text-sm font-semibold text-white">
                        Explainable AI: Swin-CNN Grad-CAM++ Attribution
                      </h4>
                    </div>

                    {/* View Switcher */}
                    <div className="flex items-center bg-slate-900/90 p-1 rounded-xl border border-slate-800 text-xs">
                      <button
                        type="button"
                        onClick={() => setImageViewMode("overlay")}
                        className={`px-3 py-1 rounded-lg font-medium transition ${
                          imageViewMode === "overlay"
                            ? "bg-teal-500/20 text-teal-300 border border-teal-500/40"
                            : "text-slate-400 hover:text-white"
                        }`}
                      >
                        Heatmap Overlay
                      </button>
                      <button
                        type="button"
                        onClick={() => setImageViewMode("original")}
                        className={`px-3 py-1 rounded-lg font-medium transition ${
                          imageViewMode === "original"
                            ? "bg-teal-500/20 text-teal-300 border border-teal-500/40"
                            : "text-slate-400 hover:text-white"
                        }`}
                      >
                        Original Scan
                      </button>
                      <button
                        type="button"
                        onClick={() => setImageViewMode("dual")}
                        className={`px-3 py-1 rounded-lg font-medium transition ${
                          imageViewMode === "dual"
                            ? "bg-teal-500/20 text-teal-300 border border-teal-500/40"
                            : "text-slate-400 hover:text-white"
                        }`}
                      >
                        Dual View
                      </button>
                    </div>
                  </div>

                  {/* Render Visual Scan Container */}
                  <div className="w-full">
                    {imageViewMode === "dual" ? (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        <div className="space-y-1.5 text-center">
                          <span className="text-[11px] font-mono text-slate-400">Raw Input Scan</span>
                          <div className="relative h-64 w-full rounded-xl overflow-hidden border border-slate-700 bg-black/80">
                            {analysisResult.original_b64 ? (
                              <img
                                src={`data:image/png;base64,${analysisResult.original_b64}`}
                                alt="Raw Scan"
                                className="h-full w-full object-contain"
                              />
                            ) : previewUrl ? (
                              <Image
                                src={previewUrl}
                                alt="Input Preview"
                                fill
                                className="object-contain"
                                unoptimized
                              />
                            ) : (
                              <div className="flex h-full items-center justify-center text-xs text-slate-500">
                                Original Unavailable
                              </div>
                            )}
                          </div>
                        </div>

                        <div className="space-y-1.5 text-center">
                          <span className="text-[11px] font-mono text-teal-400">Aligned Grad-CAM++</span>
                          <div className="relative h-64 w-full rounded-xl overflow-hidden border border-teal-500/30 bg-black/80 shadow-[0_0_15px_rgba(20,184,166,0.15)]">
                            {analysisResult.gradcam_b64 ? (
                              <img
                                src={`data:image/png;base64,${analysisResult.gradcam_b64}`}
                                alt="Grad-CAM Overlay"
                                className="h-full w-full object-contain"
                              />
                            ) : (
                              <div className="flex h-full items-center justify-center text-xs text-slate-500">
                                Heatmap Unavailable
                              </div>
                            )}
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="relative h-80 w-full rounded-xl overflow-hidden border border-slate-700 bg-black/80 flex items-center justify-center">
                        {imageViewMode === "overlay" && analysisResult.gradcam_b64 ? (
                          <img
                            src={`data:image/png;base64,${analysisResult.gradcam_b64}`}
                            alt="Grad-CAM Heatmap"
                            className="h-full w-full object-contain"
                          />
                        ) : analysisResult.original_b64 ? (
                          <img
                            src={`data:image/png;base64,${analysisResult.original_b64}`}
                            alt="Original Scan"
                            className="h-full w-full object-contain"
                          />
                        ) : previewUrl ? (
                          <Image
                            src={previewUrl}
                            alt="Scan Preview"
                            fill
                            className="object-contain"
                            unoptimized
                          />
                        ) : (
                          <span className="text-xs text-slate-500">Scan visualization unavailable</span>
                        )}
                      </div>
                    )}
                  </div>
                </div>

                {/* 4. SHAP BIOMARKER ATTRIBUTIONS & CLINICAL COUNTERFACTUALS */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {/* SHAP Chart */}
                  <div className="rounded-2xl border border-slate-800 bg-[#0B1120] p-4 shadow-lg space-y-3">
                    <div className="flex items-center gap-2 pb-2 border-b border-slate-800/80">
                      <ChartBar size={16} className="text-teal-400" />
                      <h4 className="text-xs font-semibold text-white">Biomarker Feature Impact (SHAP)</h4>
                    </div>
                    {analysisResult.shap && analysisResult.shap.length > 0 ? (
                      <div className="space-y-2 pt-1">
                        {analysisResult.shap.slice(0, 5).map((item, idx) => (
                          <div key={idx} className="space-y-1">
                            <div className="flex items-center justify-between text-xs">
                              <span className="text-slate-300 font-medium">{item.feature}</span>
                              <span className="text-slate-400 font-mono text-[11px]">{item.value.toFixed(1)}% impact</span>
                            </div>
                            <div className="w-full bg-slate-900 rounded-full h-1.5 overflow-hidden">
                              <div
                                className="h-full bg-teal-400 rounded-full"
                                style={{ width: `${Math.min(100, Math.max(5, Math.abs(item.value)))}%` }}
                              />
                            </div>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="text-xs text-slate-500 py-4 text-center">
                        Feature attributions calculated on input gradients.
                      </div>
                    )}
                  </div>

                  {/* Counterfactual Guidance */}
                  <div className="rounded-2xl border border-slate-800 bg-[#0B1120] p-4 shadow-lg space-y-3">
                    <div className="flex items-center gap-2 pb-2 border-b border-slate-800/80">
                      <Sparkle size={16} className="text-teal-400" />
                      <h4 className="text-xs font-semibold text-white">Actionable Clinical Counterfactuals</h4>
                    </div>
                    {analysisResult.counterfactuals && analysisResult.counterfactuals.length > 0 ? (
                      <div className="space-y-2 pt-1">
                        {analysisResult.counterfactuals.map((cf, idx) => (
                          <div
                            key={idx}
                            className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800/80 text-xs text-slate-300 leading-relaxed"
                          >
                            <span className="text-teal-400 font-semibold mr-1.5">[{idx + 1}]</span>
                            {cf}
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="text-xs text-slate-400 py-4 text-center">
                        Hepatic biomarkers remain within optimal tolerance limits.
                      </div>
                    )}
                  </div>
                </div>
              </div>
            ) : (
              /* EMPTY PROMPT STATE */
              <div className="rounded-2xl border border-slate-800 bg-[#0B1120] p-10 shadow-xl text-center space-y-4">
                <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-teal-950/40 border border-teal-500/20 text-teal-400 shadow-[0_0_15px_rgba(20,184,166,0.15)]">
                  <Heartbeat size={28} />
                </div>
                <div className="space-y-1.5">
                  <h3 className="text-base font-semibold text-white">Unified Telemetry Awaiting Input</h3>
                  <p className="text-xs text-slate-400 max-w-sm mx-auto leading-relaxed">
                    Upload a clinical ultrasound scan on the left and enter patient laboratory values, then click <strong className="text-teal-400 font-semibold">Analyze Multimodal Case</strong> to generate complete cross-modal diagnostic predictions on this page.
                  </p>
                </div>
                <div className="pt-2">
                  <span className="text-[11px] text-slate-400 bg-slate-900 px-3 py-1.5 rounded-lg border border-slate-800">
                    💡 Tip: Try clicking one of the sample presets at the top for instant testing.
                  </span>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </DashboardShell>
  );
}
