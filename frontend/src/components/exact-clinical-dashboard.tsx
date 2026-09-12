"use client";

import React, { useState, useEffect, useId } from "react";
import Link from "next/link";
import Image from "next/image";
import {
  SquaresFour,
  Users,
  TreeStructure,
  ChartPieSlice,
  TerminalWindow,
  Gear,
  Bell,
  CaretDown,
  CaretUp,
  DotsThreeVertical,
  Sliders,
  Sparkle,
  CheckCircle,
} from "@phosphor-icons/react";

interface PatientPreset {
  id: string;
  name: string;
  stage: string;
  task1Title: string;
  task1Conf: string;
  task1Progress: number;
  task2Title: string;
  task2Sub: string;
  task2Progress: number;
  task3Title: string;
  task3Sub: string;
  task3Progress: number;
  bilirubin: number;
  albumin: number;
  ast: number;
  shapData: { name: string; value: number; label: string }[];
  advice1: string;
  advice2: string;
}

const PATIENTS: PatientPreset[] = [
  {
    id: "P-104",
    name: "Patient 104 (Primary Case)",
    stage: "Cirrhosis Stage 3",
    task1Title: "Disease Positive",
    task1Conf: "(98.4% conf)",
    task1Progress: 98.4,
    task2Title: "Cirrhosis Stage 3",
    task2Sub: "(F3)",
    task2Progress: 75,
    task3Title: "MELD Score: 18.2",
    task3Sub: "(Low Risk)",
    task3Progress: 42,
    bilirubin: 2.4,
    albumin: 3.1,
    ast: 65,
    shapData: [
      { name: "Feature Bars", value: 92, label: "Total Bilirubin" },
      { name: "Feature Bars2", value: 68, label: "Albumin Level" },
      { name: "Feature Biis", value: 56, label: "AST / ALT Ratio" },
      { name: "Feature 9", value: 44, label: "Platelet Count" },
      { name: "ASINR", value: 36, label: "INR Prothrombin" },
      { name: "Practerfactual", value: 28, label: "Age & Alkaline Phos" },
    ],
    advice1:
      "Positive: Disease ynoconinal advice: to the diseasis I is diagnostic concern.",
    advice2:
      "Counterfactual advice: it is counterfactual ento: the AI's diagnostic reasoning.",
  },
  {
    id: "P-082",
    name: "Patient 082 (Early Fibrosis)",
    stage: "Fibrosis Stage 1",
    task1Title: "Disease Negative",
    task1Conf: "(91.2% conf)",
    task1Progress: 18.5,
    task2Title: "Fibrosis Stage 1",
    task2Sub: "(F1)",
    task2Progress: 25,
    task3Title: "MELD Score: 8.5",
    task3Sub: "(Minimal Risk)",
    task3Progress: 18,
    bilirubin: 0.9,
    albumin: 4.2,
    ast: 28,
    shapData: [
      { name: "Feature Bars", value: 35, label: "Total Bilirubin" },
      { name: "Feature Bars2", value: 85, label: "Albumin Level" },
      { name: "Feature Biis", value: 24, label: "AST / ALT Ratio" },
      { name: "Feature 9", value: 72, label: "Platelet Count" },
      { name: "ASINR", value: 15, label: "INR Prothrombin" },
      { name: "Practerfactual", value: 20, label: "Age & Alkaline Phos" },
    ],
    advice1:
      "Negative: Biomarkers within normative ambulatory boundaries.",
    advice2:
      "Maintain active metabolic surveillance every 6 months.",
  },
];

export function ExactClinicalDashboard() {
  const [selectedPatient, setSelectedPatient] = useState<PatientPreset>(PATIENTS[0]);
  const [riskSliderVal, setRiskSliderVal] = useState<number>(45); // 0 (Low) to 100 (Risk)
  const [drawerOpen, setDrawerOpen] = useState<boolean>(true);
  const [statusDropdownOpen, setStatusDropdownOpen] = useState<boolean>(false);
  const [activeNav, setActiveNav] = useState<string>("Dashboard");
  const [wavePhase, setWavePhase] = useState<number>(0);

  // Animate wave
  useEffect(() => {
    const interval = setInterval(() => {
      setWavePhase((p) => (p + 0.05) % (Math.PI * 2));
    }, 50);
    return () => clearInterval(interval);
  }, []);

  // Compute smooth wavy path for the ECG/Vital trace
  const generateWavePath = () => {
    const points: [number, number][] = [];
    const width = 360;
    const height = 48;
    const baseLine = 24;
    const numPoints = 50;

    for (let i = 0; i <= numPoints; i++) {
      const x = (i / numPoints) * width;
      // Multi-sine harmonic wave with heartbeat hump
      const t = (i / numPoints) * 4 * Math.PI + wavePhase;
      const pulseHump = Math.exp(-Math.pow((i - 38) / 3, 2)) * -18;
      const y = baseLine + Math.sin(t) * 6 + Math.cos(t * 0.5) * 3 + pulseHump;
      points.push([x, Math.max(4, Math.min(height - 4, y))]);
    }

    const d = points.reduce(
      (acc, [x, y], idx) => (idx === 0 ? `M ${x},${y}` : `${acc} L ${x},${y}`),
      ""
    );
    return { d, points };
  };

  const { d: waveD, points: wavePoints } = generateWavePath();
  const lastPoint = wavePoints[wavePoints.length - 1] || [360, 24];

  return (
    <div className="flex min-h-screen w-full bg-[#070A13] text-[#E2E8F0] font-sans antialiased selection:bg-teal-500/30">
      {/* ═══════════════════════════════════════════════════════════════
          LEFT SIDEBAR (EXACT MATCH TO SCREENSHOT)
          ═══════════════════════════════════════════════════════════════ */}
      <aside className="w-64 shrink-0 flex flex-col justify-between border-r border-[#1E293B]/60 bg-[#080C16] px-5 py-6 select-none">
        <div>
          {/* Brand Logo & Title */}
          <Link href="/" className="flex items-center gap-3.5 group mb-8">
            <div className="relative flex h-10 w-10 items-center justify-center rounded-xl bg-teal-950/40 border border-teal-500/30 shadow-[0_0_15px_rgba(20,184,166,0.2)]">
              {/* Hepatic organ stylized polygon icon */}
              <svg
                viewBox="0 0 32 32"
                fill="none"
                xmlns="http://www.w3.org/2000/svg"
                className="h-6 w-6 text-teal-400 group-hover:scale-105 transition-transform"
              >
                <path
                  d="M6 14C6 8 12 6 18 6C24 6 27 10 27 15C27 20 22 25 15 25C9 25 6 20 6 14Z"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <path
                  d="M14 8C14 14 18 18 24 19"
                  stroke="currentColor"
                  strokeWidth="1.4"
                  strokeLinecap="round"
                  strokeDasharray="2 2"
                />
                <circle cx="12" cy="14" r="2" fill="#2DD4BF" />
                <circle cx="19" cy="12" r="1.5" fill="#38BDF8" />
              </svg>
            </div>
            <div>
              <div className="text-[17px] font-bold tracking-wide text-white font-mono">
                CMCHT-XAI
              </div>
              <div className="text-[10.5px] leading-tight text-slate-400 font-medium">
                Liver Disease Diagnostic Platform
              </div>
            </div>
          </Link>

          {/* Navigation Items */}
          <nav className="space-y-1.5">
            {/* 1. Dashboard (Active) */}
            <Link
              href="/dashboard"
              onClick={() => setActiveNav("Dashboard")}
              className={`flex items-center gap-3.5 px-4 py-2.5 rounded-xl text-sm font-medium transition-all ${
                activeNav === "Dashboard"
                  ? "bg-teal-950/40 border border-teal-500/40 text-teal-300 shadow-[0_0_18px_rgba(20,184,166,0.18)]"
                  : "text-slate-400 hover:text-slate-200 hover:bg-slate-900/40"
              }`}
            >
              <SquaresFour
                size={20}
                weight={activeNav === "Dashboard" ? "fill" : "regular"}
                className={activeNav === "Dashboard" ? "text-teal-400" : "text-slate-400"}
              />
              <span>Dashboard</span>
            </Link>

            {/* 2. 3D Liver Model */}
            <Link
              href="/liver3d"
              onClick={() => setActiveNav("3D Liver Model")}
              className={`flex items-center gap-3.5 px-4 py-2.5 rounded-xl text-sm font-medium transition-all ${
                activeNav === "3D Liver Model"
                  ? "bg-teal-950/40 border border-teal-500/40 text-teal-300 shadow-[0_0_18px_rgba(20,184,166,0.18)]"
                  : "text-slate-400 hover:text-slate-200 hover:bg-slate-900/40"
              }`}
            >
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                className="h-5 w-5 text-slate-400"
              >
                <path d="M4 11C4 7 8 5 13 5C18 5 20 8 20 12C20 16 16 19 11 19C7 19 4 15 4 11Z" />
                <path d="M10 7C10 11 13 14 17 15" strokeDasharray="1.5 1.5" />
              </svg>
              <span>3D Liver Model</span>
            </Link>

            {/* 3. Patient Batch */}
            <Link
              href="/batch"
              onClick={() => setActiveNav("Patient Batch")}
              className={`flex items-center gap-3.5 px-4 py-2.5 rounded-xl text-sm font-medium transition-all ${
                activeNav === "Patient Batch"
                  ? "bg-teal-950/40 border border-teal-500/40 text-teal-300"
                  : "text-slate-400 hover:text-slate-200 hover:bg-slate-900/40"
              }`}
            >
              <Users size={20} className="text-slate-400" />
              <span>Patient Batch</span>
            </Link>

            {/* 4. Architecture */}
            <Link
              href="/architecture"
              onClick={() => setActiveNav("Architecture")}
              className={`flex items-center gap-3.5 px-4 py-2.5 rounded-xl text-sm font-medium transition-all ${
                activeNav === "Architecture"
                  ? "bg-teal-950/40 border border-teal-500/40 text-teal-300"
                  : "text-slate-400 hover:text-slate-200 hover:bg-slate-900/40"
              }`}
            >
              <TreeStructure size={20} className="text-slate-400" />
              <span>Architecture</span>
            </Link>

            {/* 5. Performance */}
            <Link
              href="/performance"
              onClick={() => setActiveNav("Performance")}
              className={`flex items-center gap-3.5 px-4 py-2.5 rounded-xl text-sm font-medium transition-all ${
                activeNav === "Performance"
                  ? "bg-teal-950/40 border border-teal-500/40 text-teal-300"
                  : "text-slate-400 hover:text-slate-200 hover:bg-slate-900/40"
              }`}
            >
              <ChartPieSlice size={20} className="text-slate-400" />
              <span>Performance</span>
            </Link>

            {/* 6. Playground */}
            <Link
              href="/playground"
              onClick={() => setActiveNav("Playground")}
              className={`flex items-center gap-3.5 px-4 py-2.5 rounded-xl text-sm font-medium transition-all ${
                activeNav === "Playground"
                  ? "bg-teal-950/40 border border-teal-500/40 text-teal-300"
                  : "text-slate-400 hover:text-slate-200 hover:bg-slate-900/40"
              }`}
            >
              <TerminalWindow size={20} className="text-slate-400" />
              <span>Playground</span>
            </Link>
          </nav>
        </div>

        {/* Bottom Settings Link */}
        <div className="pt-6 border-t border-[#1E293B]/60">
          <button
            onClick={() => alert("CMCHT-XAI Settings: Model v2.4, FP16 Inference, GPU Accelerated.")}
            className="flex items-center gap-3.5 px-3 py-2 rounded-xl text-sm font-medium text-slate-400 hover:text-slate-200 transition-colors w-full text-left hover:bg-slate-900/40"
          >
            <Gear size={20} className="text-slate-400" />
            <span>Settings</span>
          </button>
        </div>
      </aside>

      {/* ═══════════════════════════════════════════════════════════════
          MAIN CONTENT AREA (HEADER + 2-COLUMN GRID)
          ═══════════════════════════════════════════════════════════════ */}
      <main className="flex-1 flex flex-col min-w-0 bg-[#070A13] px-7 py-6 overflow-y-auto">
        {/* TOP BAR */}
        <div className="flex items-center justify-between pb-6">
          <h1 className="text-2xl md:text-3xl font-semibold tracking-tight text-white">
            Dashboard
          </h1>

          <div className="flex items-center gap-3.5 relative">
            {/* Notification Bell */}
            <button
              title="Notifications"
              className="relative flex h-10 w-10 items-center justify-center rounded-xl bg-[#0D1424] border border-[#1E293B] text-slate-300 hover:border-slate-600 transition"
            >
              <Bell size={18} />
              <span className="absolute top-2 right-2 h-2 w-2 rounded-full bg-amber-400 shadow-[0_0_6px_rgba(251,191,36,0.8)]" />
            </button>

            {/* Patient Status Dropdown Button */}
            <div className="relative">
              <button
                onClick={() => setStatusDropdownOpen(!statusDropdownOpen)}
                className="flex items-center gap-2 rounded-xl bg-[#0D1424] border border-[#1E293B] px-4 py-2 text-sm text-slate-200 hover:border-slate-600 transition"
              >
                <span>Patient Status</span>
                <CaretDown size={14} className="text-slate-400" />
              </button>

              {/* Patient Dropdown Menu */}
              {statusDropdownOpen && (
                <div className="absolute right-0 mt-2 w-64 rounded-xl border border-slate-800 bg-[#0F172A] p-2 shadow-2xl z-50">
                  <div className="px-3 py-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                    Switch Patient Profile
                  </div>
                  {PATIENTS.map((p) => (
                    <button
                      key={p.id}
                      onClick={() => {
                        setSelectedPatient(p);
                        setStatusDropdownOpen(false);
                      }}
                      className={`flex w-full items-center justify-between px-3 py-2 text-xs rounded-lg transition ${
                        selectedPatient.id === p.id
                          ? "bg-teal-950/60 text-teal-300 font-medium border border-teal-500/30"
                          : "text-slate-300 hover:bg-slate-800/60"
                      }`}
                    >
                      <div>
                        <div>{p.name}</div>
                        <div className="text-[10px] text-slate-400">{p.stage}</div>
                      </div>
                      {selectedPatient.id === p.id && (
                        <CheckCircle size={14} weight="fill" className="text-teal-400" />
                      )}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* 2-COLUMN MAIN DASHBOARD GRID */}
        <div className="grid grid-cols-1 lg:grid-cols-[1.55fr_1fr] gap-6 flex-1 items-start">
          {/* ─────────────────────────────────────────────────────────
              LEFT COLUMN: INTERACTIVE VISUALIZATION + PREDICTIONS
              ───────────────────────────────────────────────────────── */}
          <div className="space-y-6">
            {/* 1. INTERACTIVE VISUALIZATION CARD */}
            <div className="relative rounded-2xl border border-[#1E293B] bg-[#0C1220]/90 backdrop-blur-md p-6 shadow-2xl overflow-hidden min-h-[440px] flex flex-col justify-between">
              {/* Card Header */}
              <div className="flex items-center justify-between z-10">
                <h2 className="text-base font-medium text-white tracking-tight">
                  Interactive Visualization
                </h2>
                <button
                  onClick={() => alert("Model View: 3D Multi-modal Grad-CAM Volume is active.")}
                  className="rounded-xl border border-[#1E293B] bg-[#10182A] px-3.5 py-1.5 text-xs text-slate-300 hover:border-slate-600 transition"
                >
                  Interactive visuiaotion
                </button>
              </div>

              {/* 3D Liver Model Centerpiece with Heatmap */}
              <div className="relative flex-1 flex items-center justify-center my-2 group">
                <div className="relative w-full max-w-[480px] h-[300px] flex items-center justify-center">
                  <Image
                    src="/liver_3d_model.jpg"
                    alt="3D Liver Anatomical Model with Grad-CAM Heatmap"
                    width={480}
                    height={300}
                    className="object-contain filter drop-shadow-[0_0_35px_rgba(20,184,166,0.35)] transition-transform duration-500 group-hover:scale-105"
                    priority
                  />

                  {/* Interactive Hotspot 1: High Risk Lobe */}
                  <div className="absolute top-[28%] left-[34%] group/hotspot cursor-pointer">
                    <div className="relative flex h-6 w-6 items-center justify-center">
                      <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-red-400 opacity-60" />
                      <span className="relative inline-flex rounded-full h-3 w-3 bg-red-500 shadow-[0_0_10px_#EF4444]" />
                    </div>
                    {/* Tooltip */}
                    <div className="absolute left-1/2 -translate-x-1/2 bottom-full mb-2 hidden group-hover/hotspot:block w-48 p-2 rounded-lg bg-slate-900/95 border border-red-500/40 text-[11px] text-slate-200 shadow-xl z-20 pointer-events-none">
                      <span className="font-semibold text-red-400">Right Lobe Hotspot</span>
                      <p className="text-[10px] text-slate-300 mt-0.5">
                        Grad-CAM Peak: 98.4% Cirrhosis Activation
                      </p>
                    </div>
                  </div>

                  {/* Interactive Hotspot 2: Lower Hotspot */}
                  <div className="absolute bottom-[35%] left-[42%] group/hotspot cursor-pointer">
                    <div className="relative flex h-6 w-6 items-center justify-center">
                      <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-amber-400 opacity-50" />
                      <span className="relative inline-flex rounded-full h-3 w-3 bg-amber-400 shadow-[0_0_10px_#F59E0B]" />
                    </div>
                    <div className="absolute left-1/2 -translate-x-1/2 bottom-full mb-2 hidden group-hover/hotspot:block w-48 p-2 rounded-lg bg-slate-900/95 border border-amber-500/40 text-[11px] text-slate-200 shadow-xl z-20 pointer-events-none">
                      <span className="font-semibold text-amber-400">Intermediate Focal</span>
                      <p className="text-[10px] text-slate-300 mt-0.5">
                        Grad-CAM Weight: 64.7% Tissue Degeneration
                      </p>
                    </div>
                  </div>
                </div>

                {/* Left Side: Vertical Risk Slider Bar */}
                <div className="absolute left-4 top-1/2 -translate-y-1/2 flex flex-col items-center gap-1.5 z-10 select-none">
                  <span className="text-[11.5px] font-medium text-slate-300">Risk</span>
                  <div
                    className="relative w-2 h-32 rounded-full cursor-pointer"
                    style={{
                      background: "linear-gradient(180deg, #EF4444 0%, #F59E0B 50%, #10B981 100%)",
                    }}
                    onClick={(e) => {
                      const rect = e.currentTarget.getBoundingClientRect();
                      const clickY = e.clientY - rect.top;
                      const pct = 100 - Math.round((clickY / rect.height) * 100);
                      setRiskSliderVal(Math.max(0, Math.min(100, pct)));
                    }}
                  >
                    {/* Draggable/Interactive Knob */}
                    <div
                      className="absolute left-1/2 -translate-x-1/2 w-4 h-4 rounded-full bg-white shadow-[0_0_8px_rgba(255,255,255,0.8)] border border-slate-300 transition-all cursor-grab active:cursor-grabbing"
                      style={{
                        bottom: `${riskSliderVal}%`,
                        transform: "translate(-50%, 50%)",
                      }}
                      title={`Risk Threshold: ${riskSliderVal}%`}
                    />
                  </div>
                  <span className="text-[11.5px] font-medium text-slate-300">Low</span>
                </div>

                {/* Bottom Right: Horizontal Spectrum Bar */}
                <div className="absolute right-6 bottom-4 flex items-center gap-2 z-10 select-none">
                  <span className="text-[11.5px] font-medium text-slate-300">Low</span>
                  <div
                    className="w-28 h-2 rounded-full shadow-inner"
                    style={{
                      background:
                        "linear-gradient(90deg, #2563EB 0%, #06B6D4 25%, #10B981 50%, #F59E0B 75%, #EF4444 100%)",
                    }}
                  />
                  <span className="text-[11.5px] font-medium text-slate-300">High</span>
                </div>
              </div>
            </div>

            {/* 2. MULTI-TASK CLINICAL PREDICTION SECTION */}
            <div>
              <h3 className="text-base font-semibold text-white tracking-tight mb-3.5">
                Multi-task Clinical Prediction
              </h3>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                {/* Task 1 Card */}
                <div className="rounded-2xl border border-[#1E293B] bg-[#0C1220]/90 backdrop-blur-md p-4 flex flex-col justify-between shadow-lg">
                  <div className="flex items-center justify-between text-slate-400">
                    <span className="text-xs font-mono font-medium">Task 1:</span>
                    <button className="text-slate-400 hover:text-slate-200">
                      <DotsThreeVertical size={16} weight="bold" />
                    </button>
                  </div>
                  <div className="my-2.5">
                    <div className="text-[15px] font-semibold text-white">
                      {selectedPatient.task1Title}
                    </div>
                    <div className="text-xs text-teal-400 font-medium mt-0.5">
                      {selectedPatient.task1Conf}
                    </div>
                  </div>
                  {/* Glowing Progress Bar */}
                  <div className="w-full h-1.5 rounded-full bg-[#172033] overflow-hidden">
                    <div
                      className="h-full rounded-full bg-teal-400 shadow-[0_0_8px_rgba(45,212,191,0.7)] transition-all duration-700"
                      style={{ width: `${selectedPatient.task1Progress}%` }}
                    />
                  </div>
                </div>

                {/* Task 2 Card */}
                <div className="rounded-2xl border border-[#1E293B] bg-[#0C1220]/90 backdrop-blur-md p-4 flex flex-col justify-between shadow-lg">
                  <div className="flex items-center justify-between text-slate-400">
                    <span className="text-xs font-mono font-medium">Task 2:</span>
                    <button className="text-slate-400 hover:text-slate-200">
                      <DotsThreeVertical size={16} weight="bold" />
                    </button>
                  </div>
                  <div className="my-2.5">
                    <div className="text-[15px] font-semibold text-white">
                      {selectedPatient.task2Title}
                    </div>
                    <div className="text-xs text-slate-400 font-medium mt-0.5">
                      {selectedPatient.task2Sub}
                    </div>
                  </div>
                  {/* Progress Bar */}
                  <div className="w-full h-1.5 rounded-full bg-[#172033] overflow-hidden">
                    <div
                      className="h-full rounded-full bg-teal-500/80 shadow-[0_0_6px_rgba(20,184,166,0.5)] transition-all duration-700"
                      style={{ width: `${selectedPatient.task2Progress}%` }}
                    />
                  </div>
                </div>

                {/* Task 3 Card */}
                <div className="rounded-2xl border border-[#1E293B] bg-[#0C1220]/90 backdrop-blur-md p-4 flex flex-col justify-between shadow-lg">
                  <div className="flex items-center justify-between text-slate-400">
                    <span className="text-xs font-mono font-medium">Task 3:</span>
                    <button className="text-slate-400 hover:text-slate-200">
                      <DotsThreeVertical size={16} weight="bold" />
                    </button>
                  </div>
                  <div className="my-2.5">
                    <div className="text-[15px] font-semibold text-white">
                      {selectedPatient.task3Title}
                    </div>
                    <div className="text-xs text-teal-400/80 font-medium mt-0.5">
                      {selectedPatient.task3Sub}
                    </div>
                  </div>
                  {/* Progress Bar */}
                  <div className="w-full h-1.5 rounded-full bg-[#172033] overflow-hidden">
                    <div
                      className="h-full rounded-full bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.7)] transition-all duration-700"
                      style={{ width: `${selectedPatient.task3Progress}%` }}
                    />
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* ─────────────────────────────────────────────────────────
              RIGHT COLUMN: VITALS & WAVEFORM + XAI EXPLAINABILITY DRAWER
              ───────────────────────────────────────────────────────── */}
          <div className="space-y-6">
            {/* 1. VITALS & LIVE DYNAMIC WAVEFORM CARD */}
            <div className="rounded-2xl border border-[#1E293B] bg-[#0C1220]/90 backdrop-blur-md p-5 shadow-2xl">
              {/* Vitals Top Metric Row */}
              <div className="grid grid-cols-3 gap-2 pb-4">
                {/* Bilirubin */}
                <div>
                  <div className="text-xs text-slate-400 font-medium">Bilirubin:</div>
                  <div className="flex items-baseline gap-1 mt-0.5">
                    <span className="text-2xl font-bold font-mono text-emerald-400 tracking-tight drop-shadow-[0_0_10px_rgba(52,211,153,0.4)]">
                      {selectedPatient.bilirubin.toFixed(1)}
                    </span>
                    <span className="text-xs text-slate-400 font-normal">mg/dL</span>
                  </div>
                </div>

                {/* Albumin */}
                <div>
                  <div className="text-xs text-slate-400 font-medium">Albumin:</div>
                  <div className="flex items-baseline gap-1 mt-0.5">
                    <span className="text-2xl font-bold font-mono text-emerald-400 tracking-tight drop-shadow-[0_0_10px_rgba(52,211,153,0.4)]">
                      {selectedPatient.albumin.toFixed(1)}
                    </span>
                    <span className="text-xs text-slate-400 font-normal">g/dL</span>
                  </div>
                </div>

                {/* AST */}
                <div>
                  <div className="text-xs text-slate-400 font-medium">AST:</div>
                  <div className="flex items-baseline gap-1 mt-0.5">
                    <span className="text-2xl font-bold font-mono text-amber-500 tracking-tight drop-shadow-[0_0_10px_rgba(245,158,11,0.4)]">
                      {selectedPatient.ast}
                    </span>
                    <span className="text-xs text-slate-400 font-normal">U/L</span>
                  </div>
                </div>
              </div>

              {/* Glowing Undulating Waveform Trace */}
              <div className="relative pt-2">
                <svg
                  viewBox="0 0 360 48"
                  className="w-full h-14 overflow-visible"
                  preserveAspectRatio="none"
                >
                  <defs>
                    <linearGradient id="waveGradient" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#10B981" stopOpacity="0.25" />
                      <stop offset="100%" stopColor="#10B981" stopOpacity="0.0" />
                    </linearGradient>
                  </defs>
                  {/* Wave area fill */}
                  <path
                    d={`${waveD} L 360,48 L 0,48 Z`}
                    fill="url(#waveGradient)"
                  />
                  {/* Wave stroke */}
                  <path
                    d={waveD}
                    fill="none"
                    stroke="#10B981"
                    strokeWidth="2.2"
                    strokeLinecap="round"
                    className="filter drop-shadow-[0_0_6px_#10B981]"
                  />
                  {/* Realtime Cursor Tracker and Dot */}
                  <line
                    x1={lastPoint[0] - 12}
                    y1="4"
                    x2={lastPoint[0] - 12}
                    y2="44"
                    stroke="#2DD4BF"
                    strokeWidth="1.5"
                    strokeOpacity="0.8"
                  />
                  <circle
                    cx={lastPoint[0] - 12}
                    cy={lastPoint[1]}
                    r="3.5"
                    fill="#2DD4BF"
                    className="filter drop-shadow-[0_0_8px_#2DD4BF]"
                  />
                </svg>
              </div>
            </div>

            {/* 2. XAI EXPLAINABILITY DRAWER */}
            <div className="rounded-2xl border border-[#1E293B] bg-[#0C1220]/90 backdrop-blur-md p-5 shadow-2xl">
              {/* Drawer Header with Collapse Chevron */}
              <div
                onClick={() => setDrawerOpen(!drawerOpen)}
                className="flex items-center justify-between cursor-pointer select-none"
              >
                <h3 className="text-base font-semibold text-white tracking-tight">
                  XAI Explainability Drawer
                </h3>
                <button className="text-slate-400 hover:text-slate-200">
                  {drawerOpen ? <CaretUp size={16} /> : <CaretDown size={16} />}
                </button>
              </div>

              {drawerOpen && (
                <div className="mt-4 space-y-4">
                  {/* SHAP Feature Bars Title */}
                  <div className="text-xs text-slate-400 font-medium">
                    SHAP (SHapley Additive exPlanations) feature bars
                  </div>

                  {/* Horizontal Bar Chart matching the image */}
                  <div className="space-y-2 pt-1">
                    {selectedPatient.shapData.map((item) => (
                      <div
                        key={item.name}
                        className="grid grid-cols-[100px_1fr] items-center gap-3 text-xs"
                      >
                        <span
                          className="text-right text-slate-300 font-mono text-[11px] truncate"
                          title={item.label}
                        >
                          {item.name}
                        </span>
                        <div className="relative w-full h-4 bg-transparent flex items-center">
                          <div
                            className="h-3.5 rounded-sm bg-teal-400/90 shadow-[0_0_10px_rgba(45,212,191,0.5)] transition-all duration-500 hover:brightness-110"
                            style={{ width: `${item.value}%` }}
                            title={`${item.label}: Impact index ${item.value}`}
                          />
                        </div>
                      </div>
                    ))}

                    {/* Scale ticks at bottom: 0 10 20 30 100 */}
                    <div className="grid grid-cols-[100px_1fr] items-center gap-3 pt-1 text-[10px] text-slate-400 font-mono">
                      <span />
                      <div className="flex justify-between px-1">
                        <span>0</span>
                        <span>10</span>
                        <span>20</span>
                        <span>30</span>
                        <span>100</span>
                      </div>
                    </div>
                  </div>

                  {/* Counterfactual Advice Section */}
                  <div className="pt-3 border-t border-[#1E293B]/80">
                    <h4 className="text-sm font-semibold text-white tracking-tight mb-2">
                      Counterfactual advice
                    </h4>
                    <ul className="space-y-2 text-[11.5px] leading-relaxed text-slate-300">
                      <li className="flex items-start gap-2">
                        <span className="text-teal-400 mt-1">•</span>
                        <span>{selectedPatient.advice1}</span>
                      </li>
                      <li className="flex items-start gap-2">
                        <span className="text-teal-400 mt-1">•</span>
                        <span>{selectedPatient.advice2}</span>
                      </li>
                    </ul>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
