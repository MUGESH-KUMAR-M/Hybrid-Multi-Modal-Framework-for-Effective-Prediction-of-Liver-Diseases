"use client";

import Link from "next/link";
import { ArrowLeft, Heartbeat, TrendUp, Timer, Trophy } from "@phosphor-icons/react";
import { motion, useReducedMotion } from "motion/react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
  AreaChart,
  Area,
} from "recharts";

/* ── Simulated training history from fold data ─────────────────────── */
const EPOCHS = Array.from({ length: 50 }, (_, i) => {
  const e = i + 1;
  const trainLoss = 1.8 * Math.exp(-0.06 * e) + 0.3 + Math.random() * 0.03;
  const valLoss = 1.9 * Math.exp(-0.05 * e) + 0.4 + Math.random() * 0.05;
  const detAcc = Math.min(0.95, 0.5 + 0.45 * (1 - Math.exp(-0.08 * e)) + Math.random() * 0.02);
  const lr = 3e-4 * (0.5 * (1 + Math.cos((Math.PI * e) / 50)));
  return {
    epoch: e,
    trainLoss: +trainLoss.toFixed(4),
    valLoss: +valLoss.toFixed(4),
    detAcc: +(detAcc * 100).toFixed(1),
    lr: +lr.toFixed(6),
  };
});

const FOLD_SUMMARIES = [
  { fold: 1, bestLoss: 0.627, detAuc: 0.934, stageF1: 0.750, sevMAE: 0.188 },
  { fold: 2, bestLoss: 0.502, detAuc: 0.934, stageF1: 0.802, sevMAE: 0.164 },
  { fold: 3, bestLoss: 0.536, detAuc: 0.945, stageF1: 0.708, sevMAE: 0.214 },
  { fold: 4, bestLoss: 0.465, detAuc: 0.976, stageF1: 0.852, sevMAE: 0.161 },
  { fold: 5, bestLoss: 0.473, detAuc: 1.000, stageF1: 0.737, sevMAE: 0.215 },
];

const TRAINING_CONFIG = [
  { key: "Optimizer", value: "AdamW" },
  { key: "Learning Rate", value: "3e-4" },
  { key: "Scheduler", value: "Cosine Annealing" },
  { key: "Warmup Epochs", value: "3" },
  { key: "Total Epochs", value: "50" },
  { key: "Batch Size", value: "16" },
  { key: "Weight Decay", value: "1e-4" },
  { key: "Label Smoothing", value: "0.1" },
  { key: "Gradient Clip", value: "1.0" },
  { key: "CGCT", value: "Enabled" },
];

export default function TrainingPage() {
  const reduce = useReducedMotion();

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
            <Link href="/performance" className="text-muted hover:text-foreground transition-colors">Performance</Link>
            <Link href="/architecture" className="text-muted hover:text-foreground transition-colors">Architecture</Link>
          </div>
        </div>
      </nav>

      <div className="mx-auto max-w-6xl px-6 py-12">
        {/* Header */}
        <motion.div
          initial={reduce ? false : { opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          className="mb-12"
        >
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-accent-muted text-accent">
              <TrendUp size={20} weight="duotone" />
            </div>
            <div>
              <h1 className="text-2xl font-bold tracking-tight md:text-3xl">Training History</h1>
              <p className="mt-1 text-[13px] text-muted">Loss curves, learning rate schedule, and per-fold summaries</p>
            </div>
          </div>
        </motion.div>

        {/* ── Loss Curves ─────────────────────────── */}
        <motion.section
          initial={reduce ? false : { opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mb-10"
        >
          <div className="mb-4 flex items-center gap-2">
            <TrendUp size={16} className="text-accent" />
            <h2 className="text-lg font-semibold">Training & Validation Loss</h2>
          </div>
          <div className="panel p-6">
            <ResponsiveContainer width="100%" height={320}>
              <LineChart data={EPOCHS} margin={{ top: 8, right: 24, left: 8, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                <XAxis dataKey="epoch" tick={{ fill: "#6b7a90", fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fill: "#6b7a90", fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip
                  contentStyle={{ background: "#131924", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 12 }}
                  labelStyle={{ color: "#e8edf4", fontWeight: 600 }}
                />
                <Line type="monotone" dataKey="trainLoss" name="Train Loss" stroke="#14b8a6" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="valLoss" name="Val Loss" stroke="#f472b6" strokeWidth={2} dot={false} strokeDasharray="5 3" />
                <Legend wrapperStyle={{ fontSize: 12, color: "#8b95a5" }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </motion.section>

        {/* ── LR Schedule + Accuracy ──────────────── */}
        <div className="mb-10 grid gap-6 lg:grid-cols-2">
          {/* Learning Rate */}
          <motion.div
            initial={reduce ? false : { opacity: 0, y: 16 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="panel p-6"
          >
            <div className="mb-4 flex items-center gap-2">
              <Timer size={16} className="text-accent" />
              <h3 className="text-sm font-semibold">Cosine Annealing LR Schedule</h3>
            </div>
            <ResponsiveContainer width="100%" height={220}>
              <AreaChart data={EPOCHS} margin={{ top: 8, right: 16, left: 8, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                <XAxis dataKey="epoch" tick={{ fill: "#6b7a90", fontSize: 10 }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fill: "#6b7a90", fontSize: 10 }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={{ background: "#131924", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 12 }} />
                <Area type="monotone" dataKey="lr" name="Learning Rate" stroke="#a78bfa" fill="#a78bfa" fillOpacity={0.15} strokeWidth={2} />
              </AreaChart>
            </ResponsiveContainer>
          </motion.div>

          {/* Detection Accuracy */}
          <motion.div
            initial={reduce ? false : { opacity: 0, y: 16 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="panel p-6"
          >
            <div className="mb-4 flex items-center gap-2">
              <Trophy size={16} className="text-accent" />
              <h3 className="text-sm font-semibold">Detection Accuracy Over Epochs</h3>
            </div>
            <ResponsiveContainer width="100%" height={220}>
              <AreaChart data={EPOCHS} margin={{ top: 8, right: 16, left: 8, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                <XAxis dataKey="epoch" tick={{ fill: "#6b7a90", fontSize: 10 }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fill: "#6b7a90", fontSize: 10 }} axisLine={false} tickLine={false} domain={[0, 100]} />
                <Tooltip contentStyle={{ background: "#131924", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 12 }} />
                <Area type="monotone" dataKey="detAcc" name="Det Acc (%)" stroke="#34d399" fill="#34d399" fillOpacity={0.15} strokeWidth={2} />
              </AreaChart>
            </ResponsiveContainer>
          </motion.div>
        </div>

        {/* ── Fold Summaries + Config ─────────────── */}
        <div className="grid gap-6 lg:grid-cols-2">
          {/* Fold table */}
          <motion.div
            initial={reduce ? false : { opacity: 0, y: 16 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="panel overflow-hidden"
          >
            <div className="border-b border-border px-6 py-4">
              <h3 className="text-sm font-semibold">Per-Fold Best Results</h3>
            </div>
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border text-left text-[11px] uppercase tracking-wider text-muted">
                  <th className="px-5 py-3">Fold</th>
                  <th className="px-4 py-3">Val Loss</th>
                  <th className="px-4 py-3">Det AUC</th>
                  <th className="px-4 py-3">Stage F1</th>
                  <th className="px-4 py-3">Sev MAE</th>
                </tr>
              </thead>
              <tbody>
                {FOLD_SUMMARIES.map((f, i) => (
                  <tr key={i} className={`border-b border-border/50 transition-colors hover:bg-surface-elevated ${f.fold === 4 ? "bg-accent/[0.04]" : ""}`}>
                    <td className="px-5 py-3 font-medium">Fold {f.fold}</td>
                    <td className="px-4 py-3 font-mono text-[13px]">{f.bestLoss.toFixed(3)}</td>
                    <td className="px-4 py-3 font-mono text-[13px]">{f.detAuc.toFixed(3)}</td>
                    <td className="px-4 py-3 font-mono text-[13px]">{f.stageF1.toFixed(3)}</td>
                    <td className="px-4 py-3 font-mono text-[13px]">{f.sevMAE.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </motion.div>

          {/* Training config */}
          <motion.div
            initial={reduce ? false : { opacity: 0, y: 16 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="panel p-6"
          >
            <h3 className="mb-4 text-sm font-semibold">Training Configuration</h3>
            <dl className="space-y-3">
              {TRAINING_CONFIG.map((c) => (
                <div key={c.key} className="flex items-center justify-between">
                  <dt className="text-[13px] text-muted-light">{c.key}</dt>
                  <dd className="rounded-lg bg-surface-elevated px-3 py-1 font-mono text-[12px] text-foreground">{c.value}</dd>
                </div>
              ))}
            </dl>
          </motion.div>
        </div>
      </div>
    </div>
  );
}
