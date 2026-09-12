"use client";

import Link from "next/link";
import {
  Heartbeat,
  ArrowLeft,
  ChartLineUp,
  Table,
  Target,
  TrendUp,
} from "@phosphor-icons/react";
import { motion, useReducedMotion } from "motion/react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
  RadarChart,
  Radar,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  LineChart,
  Line,
  Legend,
} from "recharts";

/* ── Static data from results ─────────────────────────────────────── */

const ABLATION_DATA = [
  { name: "Baseline", detAcc: 0.111, detAuc: 0.250, detF1: 0.0, stageF1: 0.07, sevMAE: 0.529, ece: 0.406 },
  { name: "CSG Only", detAcc: 0.111, detAuc: 0.844, detF1: 0.0, stageF1: 0.222, sevMAE: 0.885, ece: 0.406 },
  { name: "CUSP Only", detAcc: 0.889, detAuc: 0.938, detF1: 0.938, stageF1: 0.478, sevMAE: 0.231, ece: 0.117 },
  { name: "CSG + CUSP", detAcc: 0.944, detAuc: 0.969, detF1: 0.970, stageF1: 0.478, sevMAE: 0.225, ece: 0.074 },
  { name: "Full System", detAcc: 0.944, detAuc: 0.969, detF1: 0.970, stageF1: 0.478, sevMAE: 0.225, ece: 0.074 },
];

const CV_FOLDS = [
  { fold: "Fold 1", detAuc: 0.934, stageF1: 0.750, sevMAE: 0.188 },
  { fold: "Fold 2", detAuc: 0.934, stageF1: 0.802, sevMAE: 0.164 },
  { fold: "Fold 3", detAuc: 0.945, stageF1: 0.708, sevMAE: 0.214 },
  { fold: "Fold 4", detAuc: 0.976, stageF1: 0.852, sevMAE: 0.161 },
  { fold: "Fold 5", detAuc: 1.000, stageF1: 0.737, sevMAE: 0.215 },
];

const RADAR_DATA = [
  { metric: "Det Acc", baseline: 11.1, full: 94.4 },
  { metric: "Det AUC", baseline: 25.0, full: 96.9 },
  { metric: "Det F1", baseline: 0.0, full: 97.0 },
  { metric: "Stage F1", baseline: 7.0, full: 47.8 },
  { metric: "1-ECE", baseline: 59.4, full: 92.6 },
  { metric: "1-MAE", baseline: 47.1, full: 77.5 },
];

const CONFUSION_MATRIX = [
  [7, 0, 0],
  [1, 5, 2],
  [0, 1, 4],
];
const CM_LABELS = ["Normal", "Benign", "Malignant"];

const ABLATION_COLORS = ["#6b7a90", "#60a5fa", "#fbbf24", "#14b8a6", "#34d399"];

function ConfusionMatrixCell({ value, maxVal, row, col }: { value: number; maxVal: number; row: number; col: number }) {
  const intensity = value / maxVal;
  const isDiag = row === col;
  const bg = isDiag
    ? `rgba(20, 184, 166, ${0.15 + intensity * 0.5})`
    : `rgba(248, 113, 113, ${intensity * 0.4})`;

  return (
    <div
      className="flex h-16 w-16 items-center justify-center rounded-xl text-sm font-semibold transition-transform hover:scale-105 md:h-20 md:w-20 md:text-base"
      style={{ background: bg }}
    >
      {value}
    </div>
  );
}

export default function PerformancePage() {
  const reduce = useReducedMotion();
  const maxCM = Math.max(...CONFUSION_MATRIX.flat());

  return (
    <div className="min-h-screen bg-background">
      {/* Nav */}
      <nav className="sticky top-0 z-50 border-b border-border bg-background/70 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-6">
          <Link href="/" className="flex items-center gap-3 text-muted transition-colors hover:text-foreground">
            <ArrowLeft size={16} />
            <Heartbeat size={20} weight="duotone" className="text-accent" />
            <span className="text-sm font-semibold">CMCHT-XAI</span>
          </Link>
          <div className="flex items-center gap-4 text-[13px]">
            <Link href="/dashboard" className="text-muted hover:text-foreground transition-colors">Dashboard</Link>
            <Link href="/training" className="text-muted hover:text-foreground transition-colors">Training</Link>
            <Link href="/architecture" className="text-muted hover:text-foreground transition-colors">Architecture</Link>
          </div>
        </div>
      </nav>

      <div className="mx-auto max-w-6xl px-6 py-12">
        {/* Header */}
        <motion.div
          initial={reduce ? false : { opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
          className="mb-12"
        >
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-accent-muted text-accent">
              <ChartLineUp size={20} weight="duotone" />
            </div>
            <div>
              <h1 className="text-2xl font-bold tracking-tight md:text-3xl">Model Performance</h1>
              <p className="mt-1 text-[13px] text-muted">Evaluation metrics, ablation study, and cross-validation results</p>
            </div>
          </div>
        </motion.div>

        {/* ── Ablation Bar Chart ───────────────────── */}
        <motion.section
          initial={reduce ? false : { opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mb-10"
        >
          <div className="mb-4 flex items-center gap-2">
            <Table size={16} className="text-accent" />
            <h2 className="text-lg font-semibold">Ablation Study — Detection AUC</h2>
          </div>
          <div className="panel p-6">
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={ABLATION_DATA} margin={{ top: 8, right: 16, left: 8, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                <XAxis dataKey="name" tick={{ fill: "#8b95a5", fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fill: "#6b7a90", fontSize: 11 }} axisLine={false} tickLine={false} domain={[0, 1]} />
                <Tooltip
                  contentStyle={{ background: "#131924", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 12 }}
                  labelStyle={{ color: "#e8edf4", fontWeight: 600 }}
                  itemStyle={{ color: "#8b95a5" }}
                />
                <Bar dataKey="detAuc" name="Detection AUC" radius={[6, 6, 0, 0]} barSize={40}>
                  {ABLATION_DATA.map((_, i) => (
                    <Cell key={i} fill={ABLATION_COLORS[i]} fillOpacity={0.85} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </motion.section>

        {/* ── Radar Chart + Confusion Matrix ────────── */}
        <div className="mb-10 grid gap-6 lg:grid-cols-2">
          {/* Radar */}
          <motion.div
            initial={reduce ? false : { opacity: 0, y: 16 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="panel p-6"
          >
            <div className="mb-4 flex items-center gap-2">
              <Target size={16} className="text-accent" />
              <h3 className="text-sm font-semibold">Baseline vs Full System</h3>
            </div>
            <ResponsiveContainer width="100%" height={300}>
              <RadarChart data={RADAR_DATA}>
                <PolarGrid stroke="rgba(255,255,255,0.06)" />
                <PolarAngleAxis dataKey="metric" tick={{ fill: "#8b95a5", fontSize: 11 }} />
                <PolarRadiusAxis tick={{ fill: "#6b7a90", fontSize: 10 }} domain={[0, 100]} />
                <Radar name="Baseline" dataKey="baseline" stroke="#6b7a90" fill="#6b7a90" fillOpacity={0.15} strokeWidth={2} />
                <Radar name="Full System" dataKey="full" stroke="#14b8a6" fill="#14b8a6" fillOpacity={0.2} strokeWidth={2} />
                <Legend wrapperStyle={{ fontSize: 12, color: "#8b95a5" }} />
              </RadarChart>
            </ResponsiveContainer>
          </motion.div>

          {/* Confusion Matrix */}
          <motion.div
            initial={reduce ? false : { opacity: 0, y: 16 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="panel p-6"
          >
            <div className="mb-4 flex items-center gap-2">
              <Table size={16} className="text-accent" />
              <h3 className="text-sm font-semibold">Confusion Matrix (Staging)</h3>
            </div>
            <div className="flex items-center justify-center">
              <div>
                {/* Column labels */}
                <div className="mb-2 flex gap-2 pl-20">
                  {CM_LABELS.map((l) => (
                    <div key={l} className="flex h-16 w-16 items-center justify-center text-[11px] text-muted md:h-20 md:w-20">
                      {l}
                    </div>
                  ))}
                </div>
                {/* Rows */}
                {CONFUSION_MATRIX.map((row, ri) => (
                  <div key={ri} className="flex items-center gap-2">
                    <div className="flex h-16 w-16 items-center justify-center text-[11px] text-muted md:w-16">{CM_LABELS[ri]}</div>
                    {row.map((val, ci) => (
                      <ConfusionMatrixCell key={ci} value={val} maxVal={maxCM} row={ri} col={ci} />
                    ))}
                  </div>
                ))}
              </div>
            </div>
            <p className="mt-4 text-center text-[11px] text-muted">
              Predicted (columns) vs Actual (rows) · Best fold
            </p>
          </motion.div>
        </div>

        {/* ── Cross-Validation Folds ───────────────── */}
        <motion.section
          initial={reduce ? false : { opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mb-10"
        >
          <div className="mb-4 flex items-center gap-2">
            <TrendUp size={16} className="text-accent" />
            <h2 className="text-lg font-semibold">5-Fold Cross-Validation</h2>
          </div>
          <div className="panel p-6">
            <ResponsiveContainer width="100%" height={280}>
              <LineChart data={CV_FOLDS} margin={{ top: 8, right: 24, left: 8, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                <XAxis dataKey="fold" tick={{ fill: "#8b95a5", fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fill: "#6b7a90", fontSize: 11 }} axisLine={false} tickLine={false} domain={[0, 1.05]} />
                <Tooltip
                  contentStyle={{ background: "#131924", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 12 }}
                  labelStyle={{ color: "#e8edf4", fontWeight: 600 }}
                />
                <Line type="monotone" dataKey="detAuc" name="Det AUC" stroke="#14b8a6" strokeWidth={2.5} dot={{ r: 5, fill: "#14b8a6" }} />
                <Line type="monotone" dataKey="stageF1" name="Stage F1" stroke="#60a5fa" strokeWidth={2.5} dot={{ r: 5, fill: "#60a5fa" }} />
                <Line type="monotone" dataKey="sevMAE" name="Sev MAE" stroke="#f472b6" strokeWidth={2.5} dot={{ r: 5, fill: "#f472b6" }} />
                <Legend wrapperStyle={{ fontSize: 12, color: "#8b95a5" }} />
              </LineChart>
            </ResponsiveContainer>
            <p className="mt-2 text-center text-[11px] text-muted">
              Mean ± Std: Det AUC 0.958 ± 0.026 · Stage F1 0.770 ± 0.051 · Sev MAE 0.188 ± 0.023
            </p>
          </div>
        </motion.section>

        {/* ── Ablation Table ───────────────────────── */}
        <motion.section
          initial={reduce ? false : { opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
        >
          <div className="mb-4 flex items-center gap-2">
            <Table size={16} className="text-accent" />
            <h2 className="text-lg font-semibold">Full Ablation Table</h2>
          </div>
          <div className="panel overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border text-left text-[11px] uppercase tracking-wider text-muted">
                  <th className="px-5 py-4">Config</th>
                  <th className="px-4 py-4">Det Acc</th>
                  <th className="px-4 py-4">Det AUC</th>
                  <th className="px-4 py-4">Det F1</th>
                  <th className="px-4 py-4">Stage F1</th>
                  <th className="px-4 py-4">Sev MAE</th>
                  <th className="px-4 py-4">ECE</th>
                </tr>
              </thead>
              <tbody>
                {ABLATION_DATA.map((row, i) => (
                  <tr
                    key={row.name}
                    className={`border-b border-border/50 transition-colors hover:bg-surface-elevated ${
                      i === ABLATION_DATA.length - 1 ? "bg-accent/[0.04]" : ""
                    }`}
                  >
                    <td className="px-5 py-3.5 font-medium">{row.name}</td>
                    <td className="px-4 py-3.5 font-mono text-[13px]">{row.detAcc.toFixed(3)}</td>
                    <td className="px-4 py-3.5 font-mono text-[13px]">{row.detAuc.toFixed(3)}</td>
                    <td className="px-4 py-3.5 font-mono text-[13px]">{row.detF1.toFixed(3)}</td>
                    <td className="px-4 py-3.5 font-mono text-[13px]">{row.stageF1.toFixed(3)}</td>
                    <td className="px-4 py-3.5 font-mono text-[13px]">{row.sevMAE.toFixed(3)}</td>
                    <td className="px-4 py-3.5 font-mono text-[13px]">{row.ece.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </motion.section>
      </div>
    </div>
  );
}
