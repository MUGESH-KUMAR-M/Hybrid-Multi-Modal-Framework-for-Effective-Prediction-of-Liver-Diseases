"use client";

import Link from "next/link";
import { useState, useMemo } from "react";
import {
  ArrowLeft,
  Heartbeat,
  SlidersHorizontal,
  Lightning,
  ArrowRight,
} from "@phosphor-icons/react";
import { motion, useReducedMotion } from "motion/react";

/* ── Feature definitions with realistic ranges ────────────────────── */
const FEATURES = [
  { name: "Age", min: 18, max: 85, default: 45, step: 1, unit: "years" },
  { name: "BMI", min: 15, max: 50, default: 26.5, step: 0.1, unit: "kg/m²" },
  { name: "ALT", min: 5, max: 200, default: 35, step: 1, unit: "U/L" },
  { name: "AST", min: 5, max: 200, default: 30, step: 1, unit: "U/L" },
  { name: "Glucose", min: 50, max: 300, default: 95, step: 1, unit: "mg/dL" },
  { name: "Cholesterol", min: 100, max: 400, default: 200, step: 1, unit: "mg/dL" },
  { name: "LDL", min: 30, max: 250, default: 120, step: 1, unit: "mg/dL" },
  { name: "HDL", min: 20, max: 100, default: 50, step: 1, unit: "mg/dL" },
  { name: "Triglycerides", min: 30, max: 500, default: 150, step: 1, unit: "mg/dL" },
  { name: "Waist_cm", min: 60, max: 150, default: 90, step: 0.5, unit: "cm" },
];

/* ── Simple sigmoid prediction model (demo) ───────────────────────── */
function simulatePrediction(values: Record<string, number>) {
  const weights: Record<string, number> = {
    Age: 0.015, BMI: 0.06, ALT: 0.025, AST: 0.02,
    Glucose: 0.008, Cholesterol: 0.003, LDL: 0.005,
    HDL: -0.02, Triglycerides: 0.004, Waist_cm: 0.025,
  };
  const intercept = -5.5;
  let z = intercept;
  for (const [key, val] of Object.entries(values)) {
    z += (weights[key] ?? 0) * val;
  }
  const prob = 1 / (1 + Math.exp(-z));
  const stage = prob < 0.3 ? 0 : prob < 0.5 ? 1 : prob < 0.75 ? 2 : 3;
  const severity = prob * 0.8;
  return { prob, stage, severity };
}

const stageNames = ["Normal", "Stage 1", "Stage 2", "Stage 3"];
const stageColors = ["#34d399", "#60a5fa", "#fbbf24", "#f87171"];

export default function PlaygroundPage() {
  const reduce = useReducedMotion();
  const [values, setValues] = useState<Record<string, number>>(() => {
    const init: Record<string, number> = {};
    FEATURES.forEach((f) => (init[f.name] = f.default));
    return init;
  });

  const prediction = useMemo(() => simulatePrediction(values), [values]);

  const handleChange = (name: string, val: number) => {
    setValues((prev) => ({ ...prev, [name]: val }));
  };

  const handleReset = () => {
    const reset: Record<string, number> = {};
    FEATURES.forEach((f) => (reset[f.name] = f.default));
    setValues(reset);
  };

  const probPct = (prediction.prob * 100).toFixed(1);
  const stageColor = stageColors[prediction.stage];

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
          className="mb-10"
        >
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-accent-muted text-accent">
              <SlidersHorizontal size={20} weight="duotone" />
            </div>
            <div>
              <h1 className="text-2xl font-bold tracking-tight md:text-3xl">Feature Playground</h1>
              <p className="mt-1 text-[13px] text-muted">Adjust clinical features and see how predictions change in real-time</p>
            </div>
          </div>
        </motion.div>

        <div className="grid gap-8 lg:grid-cols-[1fr_360px]">
          {/* ── Sliders ───────────────────────────── */}
          <div className="space-y-5">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold">Clinical Features</h2>
              <button
                onClick={handleReset}
                className="rounded-lg border border-border bg-surface-elevated px-3 py-1.5 text-[12px] font-medium text-muted transition-colors hover:text-foreground"
              >
                Reset All
              </button>
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              {FEATURES.map((f, i) => {
                const val = values[f.name];
                const pct = ((val - f.min) / (f.max - f.min)) * 100;
                return (
                  <motion.div
                    key={f.name}
                    initial={reduce ? false : { opacity: 0, y: 12 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: i * 0.03 }}
                    className="panel p-4"
                  >
                    <div className="mb-3 flex items-center justify-between">
                      <label className="text-[13px] font-medium">
                        {f.name.replace(/_/g, " ")}
                      </label>
                      <span className="rounded-md bg-surface-elevated px-2 py-0.5 font-mono text-[12px] text-accent">
                        {val.toFixed(f.step < 1 ? 1 : 0)} {f.unit}
                      </span>
                    </div>
                    <div className="relative">
                      <input
                        type="range"
                        min={f.min}
                        max={f.max}
                        step={f.step}
                        value={val}
                        onChange={(e) => handleChange(f.name, parseFloat(e.target.value))}
                        className="w-full cursor-pointer appearance-none bg-transparent [&::-webkit-slider-runnable-track]:h-1.5 [&::-webkit-slider-runnable-track]:rounded-full [&::-webkit-slider-runnable-track]:bg-white/[0.06] [&::-webkit-slider-thumb]:mt-[-5px] [&::-webkit-slider-thumb]:h-4 [&::-webkit-slider-thumb]:w-4 [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-accent [&::-webkit-slider-thumb]:shadow-[0_0_8px_rgba(20,184,166,0.4)]"
                      />
                      {/* Fill track */}
                      <div
                        className="pointer-events-none absolute left-0 top-[7px] h-1.5 rounded-full bg-accent/40"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                    <div className="mt-1 flex justify-between text-[10px] text-muted/60">
                      <span>{f.min}</span>
                      <span>{f.max}</span>
                    </div>
                  </motion.div>
                );
              })}
            </div>
          </div>

          {/* ── Live Prediction ────────────────────── */}
          <div className="space-y-5 lg:sticky lg:top-24 lg:self-start">
            <h2 className="text-sm font-semibold">Live Prediction</h2>

            {/* Detection */}
            <motion.div
              className="panel overflow-hidden p-6"
              animate={{ borderColor: prediction.prob >= 0.5 ? "rgba(248,113,113,0.3)" : "rgba(52,211,153,0.3)" }}
            >
              <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-muted">Detection Probability</p>
              <p className="mt-3 font-mono text-4xl font-bold" style={{ color: prediction.prob >= 0.5 ? "#f87171" : "#34d399" }}>
                {probPct}%
              </p>
              <p className="mt-2 text-sm font-medium" style={{ color: prediction.prob >= 0.5 ? "#f87171" : "#34d399" }}>
                {prediction.prob >= 0.5 ? "⚠ Diseased" : "✓ Healthy"}
              </p>
              {/* Progress bar */}
              <div className="mt-4 h-2 w-full overflow-hidden rounded-full bg-white/[0.06]">
                <motion.div
                  className="h-full rounded-full"
                  animate={{ width: `${probPct}%` }}
                  transition={{ type: "spring", stiffness: 100 }}
                  style={{ background: prediction.prob >= 0.5 ? "linear-gradient(90deg, #fbbf24, #f87171)" : "linear-gradient(90deg, #14b8a6, #34d399)" }}
                />
              </div>
            </motion.div>

            {/* Stage */}
            <div className="panel p-6">
              <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-muted">Predicted Stage</p>
              <p className="mt-3 text-2xl font-bold" style={{ color: stageColor }}>
                {stageNames[prediction.stage]}
              </p>
              <div className="mt-3 flex gap-1.5">
                {stageNames.map((s, i) => (
                  <div
                    key={s}
                    className="h-2 flex-1 rounded-full transition-all duration-300"
                    style={{
                      background: i <= prediction.stage ? stageColors[i] : "rgba(255,255,255,0.06)",
                      opacity: i <= prediction.stage ? 1 : 0.3,
                    }}
                  />
                ))}
              </div>
              <div className="mt-2 flex justify-between text-[10px] text-muted/60">
                {stageNames.map((s) => <span key={s}>{s}</span>)}
              </div>
            </div>

            {/* Severity */}
            <div className="panel p-6">
              <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-muted">Severity Score</p>
              <p className="mt-3 font-mono text-3xl font-bold text-foreground">
                {prediction.severity.toFixed(3)}
              </p>
            </div>

            {/* Hint */}
            <div className="flex items-start gap-2 rounded-xl border border-accent/20 bg-accent-muted/50 p-4 text-[12px] text-accent">
              <Lightning size={16} weight="duotone" className="mt-0.5 shrink-0" />
              <p>Try increasing ALT and AST to see how liver enzymes affect the prediction. Increasing HDL pushes toward healthy.</p>
            </div>

            <Link
              href="/dashboard"
              className="flex items-center justify-center gap-2 rounded-xl border border-border bg-surface-elevated py-3 text-[13px] font-medium text-muted transition-all hover:text-foreground"
            >
              Open Full Dashboard
              <ArrowRight size={14} />
            </Link>
          </div>
        </div>
      </div>
    </div>
  );
}
