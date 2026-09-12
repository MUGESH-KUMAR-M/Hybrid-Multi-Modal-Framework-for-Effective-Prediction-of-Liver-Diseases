"use client";

import Link from "next/link";
import {
  ArrowLeft,
  Heartbeat,
  Database,
  ChartPie,
  Table,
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
  PieChart,
  Pie,
} from "recharts";

/* ── Dataset Statistics ───────────────────────────────────────────── */
const CLASS_DIST = [
  { name: "Normal", count: 11, color: "#34d399" },
  { name: "Benign", count: 48, color: "#60a5fa" },
  { name: "Malignant", count: 28, color: "#f87171" },
];

const FEATURE_STATS = [
  { name: "Age", mean: 47.2, std: 13.1, min: 20, max: 78, missing: 0 },
  { name: "Gender", mean: 1.47, std: 0.50, min: 1, max: 2, missing: 0 },
  { name: "BMI", mean: 27.8, std: 5.2, min: 17.1, max: 45.3, missing: 2 },
  { name: "Waist cm", mean: 92.4, std: 13.7, min: 62, max: 138, missing: 1 },
  { name: "ALT", mean: 38.7, std: 29.4, min: 8, max: 187, missing: 0 },
  { name: "AST", mean: 32.1, std: 18.6, min: 10, max: 142, missing: 0 },
  { name: "Glucose", mean: 101.3, std: 28.5, min: 65, max: 267, missing: 3 },
  { name: "Cholesterol", mean: 205.8, std: 40.2, min: 112, max: 345, missing: 1 },
  { name: "LDL", mean: 126.4, std: 35.8, min: 42, max: 234, missing: 2 },
  { name: "HDL", mean: 48.3, std: 12.1, min: 22, max: 87, missing: 0 },
  { name: "Triglycerides", mean: 158.6, std: 85.2, min: 35, max: 478, missing: 1 },
];

const CORR_MATRIX = [
  { pair: "ALT ↔ AST", corr: 0.82 },
  { pair: "BMI ↔ Waist", corr: 0.78 },
  { pair: "LDL ↔ Chol", corr: 0.71 },
  { pair: "BMI ↔ Trig", corr: 0.45 },
  { pair: "Age ↔ Glucose", corr: 0.38 },
  { pair: "HDL ↔ Trig", corr: -0.42 },
  { pair: "HDL ↔ BMI", corr: -0.35 },
  { pair: "Age ↔ HDL", corr: -0.18 },
];

const DATASETS_SUMMARY = [
  { name: "NAFLD Ultrasound", patients: 87, features: 11, classes: 3, type: "Multimodal", license: "CC BY-NC-SA" },
  { name: "ILPD (UCI)", patients: 583, features: 10, classes: 2, type: "Tabular", license: "CC BY 4.0" },
  { name: "Cirrhosis", patients: 418, features: 18, classes: 4, type: "Tabular", license: "Kaggle Public" },
  { name: "CirrMRI600+", patients: 600, features: 0, classes: 0, type: "MRI", license: "Research" },
];

const SPLIT_DATA = [
  { name: "Train", value: 70, color: "#14b8a6" },
  { name: "Validation", value: 15, color: "#60a5fa" },
  { name: "Test", value: 15, color: "#a78bfa" },
];

export default function DataPage() {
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
              <Database size={20} weight="duotone" />
            </div>
            <div>
              <h1 className="text-2xl font-bold tracking-tight md:text-3xl">Dataset Explorer</h1>
              <p className="mt-1 text-[13px] text-muted">Statistics, distributions, and correlations across all datasets</p>
            </div>
          </div>
        </motion.div>

        {/* ── Class Distribution + Train/Val/Test Split ──── */}
        <div className="mb-10 grid gap-6 lg:grid-cols-2">
          {/* Class distribution */}
          <motion.div
            initial={reduce ? false : { opacity: 0, y: 16 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="panel p-6"
          >
            <div className="mb-4 flex items-center gap-2">
              <ChartPie size={16} className="text-accent" />
              <h2 className="text-sm font-semibold">NAFLD Class Distribution</h2>
            </div>
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={CLASS_DIST} margin={{ top: 8, right: 16, left: 8, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                <XAxis dataKey="name" tick={{ fill: "#8b95a5", fontSize: 12 }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fill: "#6b7a90", fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={{ background: "#131924", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 12 }} />
                <Bar dataKey="count" name="Patients" radius={[6, 6, 0, 0]} barSize={50}>
                  {CLASS_DIST.map((d, i) => (
                    <Cell key={i} fill={d.color} fillOpacity={0.8} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
            <p className="mt-2 text-center text-[11px] text-muted">
              Total: 87 patients · Class imbalance ratio 4.4:1
            </p>
          </motion.div>

          {/* Train/Val/Test split */}
          <motion.div
            initial={reduce ? false : { opacity: 0, y: 16 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="panel p-6"
          >
            <div className="mb-4 flex items-center gap-2">
              <ChartPie size={16} className="text-accent" />
              <h2 className="text-sm font-semibold">Train / Validation / Test Split</h2>
            </div>
            <div className="flex items-center justify-center">
              <ResponsiveContainer width="100%" height={220}>
                <PieChart>
                  <Pie
                    data={SPLIT_DATA}
                    cx="50%"
                    cy="50%"
                    innerRadius={55}
                    outerRadius={85}
                    paddingAngle={3}
                    dataKey="value"
                    label={({ name, value }) => `${name} ${value}%`}
                    labelLine={false}
                  >
                    {SPLIT_DATA.map((d, i) => (
                      <Cell key={i} fill={d.color} fillOpacity={0.8} />
                    ))}
                  </Pie>
                  <Tooltip contentStyle={{ background: "#131924", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 12 }} />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-2 text-center text-[11px] text-muted">
              Stratified split · 5-fold cross-validation on training set
            </p>
          </motion.div>
        </div>

        {/* ── Feature Statistics Table ─────────────── */}
        <motion.section
          initial={reduce ? false : { opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mb-10"
        >
          <div className="mb-4 flex items-center gap-2">
            <Table size={16} className="text-accent" />
            <h2 className="text-lg font-semibold">Feature Statistics (NAFLD)</h2>
          </div>
          <div className="panel overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border text-left text-[11px] uppercase tracking-wider text-muted">
                  <th className="px-5 py-3.5">Feature</th>
                  <th className="px-4 py-3.5">Mean</th>
                  <th className="px-4 py-3.5">Std</th>
                  <th className="px-4 py-3.5">Min</th>
                  <th className="px-4 py-3.5">Max</th>
                  <th className="px-4 py-3.5">Missing</th>
                  <th className="px-4 py-3.5">Distribution</th>
                </tr>
              </thead>
              <tbody>
                {FEATURE_STATS.map((f) => {
                  const range = f.max - f.min;
                  const meanPct = ((f.mean - f.min) / range) * 100;
                  const stdPct = (f.std / range) * 100;
                  return (
                    <tr key={f.name} className="border-b border-border/50 transition-colors hover:bg-surface-elevated">
                      <td className="px-5 py-3 font-medium">{f.name}</td>
                      <td className="px-4 py-3 font-mono text-[13px]">{f.mean.toFixed(1)}</td>
                      <td className="px-4 py-3 font-mono text-[13px] text-muted">{f.std.toFixed(1)}</td>
                      <td className="px-4 py-3 font-mono text-[13px] text-muted">{f.min}</td>
                      <td className="px-4 py-3 font-mono text-[13px] text-muted">{f.max}</td>
                      <td className="px-4 py-3">
                        {f.missing > 0 ? (
                          <span className="rounded-md bg-warning-muted px-2 py-0.5 text-[11px] font-semibold text-warning">{f.missing}</span>
                        ) : (
                          <span className="text-[11px] text-success">✓</span>
                        )}
                      </td>
                      <td className="px-4 py-3">
                        <div className="relative h-3 w-28 rounded-full bg-white/[0.04]">
                          <div
                            className="absolute top-0 h-full rounded-full bg-accent/30"
                            style={{ left: `${Math.max(0, meanPct - stdPct)}%`, width: `${stdPct * 2}%` }}
                          />
                          <div
                            className="absolute top-0 h-full w-0.5 rounded-full bg-accent"
                            style={{ left: `${meanPct}%` }}
                          />
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </motion.section>

        {/* ── Feature Correlations ─────────────────── */}
        <motion.section
          initial={reduce ? false : { opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mb-10"
        >
          <div className="mb-4 flex items-center gap-2">
            <Table size={16} className="text-accent" />
            <h2 className="text-lg font-semibold">Top Feature Correlations</h2>
          </div>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {CORR_MATRIX.map((c) => {
              const isNeg = c.corr < 0;
              const absCorr = Math.abs(c.corr);
              const color = isNeg ? "#f87171" : "#14b8a6";
              return (
                <div key={c.pair} className="panel p-4">
                  <p className="text-[12px] font-medium text-muted-light">{c.pair}</p>
                  <div className="mt-2 flex items-center gap-3">
                    <p className="font-mono text-xl font-bold" style={{ color }}>
                      {c.corr >= 0 ? "+" : ""}{c.corr.toFixed(2)}
                    </p>
                    <div className="flex-1">
                      <div className="h-2 w-full rounded-full bg-white/[0.04]">
                        <div
                          className="h-full rounded-full transition-all"
                          style={{ width: `${absCorr * 100}%`, background: color, opacity: 0.7 }}
                        />
                      </div>
                    </div>
                  </div>
                  <p className="mt-1 text-[10px] text-muted/60">
                    {absCorr > 0.7 ? "Strong" : absCorr > 0.4 ? "Moderate" : "Weak"}
                    {isNeg ? " negative" : " positive"}
                  </p>
                </div>
              );
            })}
          </div>
        </motion.section>

        {/* ── All Datasets Table ───────────────────── */}
        <motion.section
          initial={reduce ? false : { opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
        >
          <div className="mb-4 flex items-center gap-2">
            <Database size={16} className="text-accent" />
            <h2 className="text-lg font-semibold">All Datasets</h2>
          </div>
          <div className="panel overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border text-left text-[11px] uppercase tracking-wider text-muted">
                  <th className="px-5 py-3.5">Dataset</th>
                  <th className="px-4 py-3.5">Type</th>
                  <th className="px-4 py-3.5">Patients</th>
                  <th className="px-4 py-3.5">Features</th>
                  <th className="px-4 py-3.5">Classes</th>
                  <th className="px-4 py-3.5">License</th>
                </tr>
              </thead>
              <tbody>
                {DATASETS_SUMMARY.map((d) => (
                  <tr key={d.name} className="border-b border-border/50 transition-colors hover:bg-surface-elevated">
                    <td className="px-5 py-3 font-medium">{d.name}</td>
                    <td className="px-4 py-3">
                      <span className={`rounded-md px-2 py-0.5 text-[11px] font-semibold ${
                        d.type === "Multimodal" ? "bg-accent-muted text-accent" :
                        d.type === "MRI" ? "bg-purple-500/10 text-purple-400" :
                        "bg-blue-500/10 text-blue-400"
                      }`}>{d.type}</span>
                    </td>
                    <td className="px-4 py-3 font-mono text-[13px]">{d.patients}</td>
                    <td className="px-4 py-3 font-mono text-[13px]">{d.features || "—"}</td>
                    <td className="px-4 py-3 font-mono text-[13px]">{d.classes || "—"}</td>
                    <td className="px-4 py-3 text-[12px] text-muted">{d.license}</td>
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
