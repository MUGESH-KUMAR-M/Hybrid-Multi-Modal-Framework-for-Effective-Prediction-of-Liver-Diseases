"use client";

import Link from "next/link";
import { useState, useEffect, useCallback } from "react";
import {
  ArrowLeft,
  Heartbeat,
  ArrowsLeftRight,
  UserCircle,
  CaretDown,
  ArrowUp,
  ArrowDown,
  Equals,
} from "@phosphor-icons/react";
import { motion, useReducedMotion } from "motion/react";
import { analyzePatient, getPatients } from "@/lib/api";
import type { AnalyzeResponse, PatientMeta } from "@/lib/types";

function CompareColumn({
  label,
  analysis,
  loading,
}: {
  label: string;
  analysis: AnalyzeResponse | null;
  loading: boolean;
}) {
  if (loading) {
    return (
      <div className="panel flex h-64 items-center justify-center">
        <div className="h-6 w-6 animate-spin rounded-full border-2 border-accent border-t-transparent" />
      </div>
    );
  }
  if (!analysis) {
    return (
      <div className="panel flex h-64 items-center justify-center p-6 text-center text-sm text-muted">
        Select a patient to compare
      </div>
    );
  }

  const prob = analysis.predictions.detection_probability;
  const probColor = prob >= 0.5 ? "#f87171" : "#34d399";
  const severity = analysis.predictions.severity_score ?? 0;

  return (
    <div className="space-y-4">
      {/* Detection */}
      <div className="panel p-5">
        <p className="text-[10px] font-bold uppercase tracking-[0.12em] text-muted">{label} — Detection</p>
        <p className="mt-2 font-mono text-3xl font-bold" style={{ color: probColor }}>
          {(prob * 100).toFixed(1)}%
        </p>
        <p className="mt-1 text-sm" style={{ color: probColor }}>
          {analysis.predictions.detection_label}
        </p>
        <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-white/[0.06]">
          <div className="h-full rounded-full" style={{ width: `${prob * 100}%`, background: probColor }} />
        </div>
      </div>

      {/* Staging */}
      <div className="panel p-5">
        <p className="text-[10px] font-bold uppercase tracking-[0.12em] text-muted">Staging</p>
        <p className="mt-2 text-xl font-bold">{analysis.predictions.staging}</p>
        <p className="mt-1 text-[12px] text-muted">Class {analysis.predictions.staging_index}</p>
      </div>

      {/* Severity */}
      <div className="panel p-5">
        <p className="text-[10px] font-bold uppercase tracking-[0.12em] text-muted">Severity ({analysis.predictions.severity_name ?? "MELD"})</p>
        <p className="mt-2 font-mono text-xl font-bold">{severity.toFixed(3)}</p>
      </div>

      {/* Uncertainty */}
      <div className="panel p-5">
        <p className="text-[10px] font-bold uppercase tracking-[0.12em] text-muted">Uncertainty</p>
        <p className="mt-2 font-mono text-lg font-bold">
          {analysis.uncertainty.detection_variance.toFixed(5)}
        </p>
        <span className={`mt-1 inline-block rounded-full px-2 py-0.5 text-[10px] font-bold ${
          analysis.uncertainty.needs_review
            ? "bg-warning-muted text-warning"
            : "bg-success-muted text-success"
        }`}>
          {analysis.uncertainty.needs_review ? "Needs Review" : "Confident"}
        </span>
      </div>

      {/* SHAP Top 5 */}
      <div className="panel p-5">
        <p className="text-[10px] font-bold uppercase tracking-[0.12em] text-muted">Top SHAP Features</p>
        <div className="mt-3 space-y-2">
          {analysis.shap.slice(0, 5).map((s) => (
            <div key={s.feature} className="flex items-center justify-between text-[12px]">
              <span className="text-muted-light">{s.feature.replace(/_/g, " ")}</span>
              <span className="font-mono font-medium" style={{ color: s.value >= 0 ? "#14b8a6" : "#f87171" }}>
                {s.value >= 0 ? "+" : ""}{s.value.toFixed(4)}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function DiffIndicator({ valA, valB, label, unit }: { valA: number; valB: number; label: string; unit?: string }) {
  const diff = valB - valA;
  const pct = valA !== 0 ? ((diff / valA) * 100).toFixed(1) : "N/A";
  const color = diff > 0 ? "#f87171" : diff < 0 ? "#34d399" : "#6b7a90";
  const Icon = diff > 0 ? ArrowUp : diff < 0 ? ArrowDown : Equals;

  return (
    <div className="flex items-center justify-between rounded-xl border border-border/50 bg-surface/50 px-4 py-2.5">
      <span className="text-[12px] text-muted-light">{label}</span>
      <div className="flex items-center gap-2">
        <Icon size={12} style={{ color }} />
        <span className="font-mono text-[12px] font-medium" style={{ color }}>
          {diff > 0 ? "+" : ""}{diff.toFixed(3)}{unit ?? ""} ({pct}%)
        </span>
      </div>
    </div>
  );
}

export default function ComparePage() {
  const reduce = useReducedMotion();
  const [patients, setPatients] = useState<PatientMeta[]>([]);
  const [idA, setIdA] = useState(0);
  const [idB, setIdB] = useState(1);
  const [analysisA, setAnalysisA] = useState<AnalyzeResponse | null>(null);
  const [analysisB, setAnalysisB] = useState<AnalyzeResponse | null>(null);
  const [loadingA, setLoadingA] = useState(false);
  const [loadingB, setLoadingB] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadA = useCallback(async (id: number) => {
    setLoadingA(true);
    try { setAnalysisA(await analyzePatient(id)); } catch { setError("API unavailable"); }
    setLoadingA(false);
  }, []);

  const loadB = useCallback(async (id: number) => {
    setLoadingB(true);
    try { setAnalysisB(await analyzePatient(id)); } catch { setError("API unavailable"); }
    setLoadingB(false);
  }, []);

  useEffect(() => {
    getPatients().then((res) => {
      setPatients(res.patients);
      loadA(0);
      loadB(1);
    }).catch(() => setError("Cannot reach backend"));
  }, [loadA, loadB]);

  const handleSelectA = (id: number) => { setIdA(id); loadA(id); };
  const handleSelectB = (id: number) => { setIdB(id); loadB(id); };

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
        <motion.div initial={reduce ? false : { opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="mb-10">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-accent-muted text-accent">
              <ArrowsLeftRight size={20} weight="duotone" />
            </div>
            <div>
              <h1 className="text-2xl font-bold tracking-tight md:text-3xl">Patient Comparison</h1>
              <p className="mt-1 text-[13px] text-muted">Side-by-side clinical comparison of two patients</p>
            </div>
          </div>
        </motion.div>

        {error && (
          <div className="panel mb-8 border-danger/20 bg-danger/[0.04] p-5 text-sm text-danger">
            {error} — Start backend with: <code className="rounded bg-danger/10 px-1.5">uvicorn api.server:app --reload --port 8000</code>
          </div>
        )}

        {/* Patient Selectors */}
        <div className="mb-8 grid grid-cols-[1fr_auto_1fr] items-center gap-4">
          <div className="panel p-4">
            <label className="mb-2 block text-[10px] font-bold uppercase tracking-[0.12em] text-accent">Patient A</label>
            <div className="relative">
              <select
                value={idA}
                onChange={(e) => handleSelectA(Number(e.target.value))}
                className="w-full appearance-none rounded-xl border border-border bg-surface-elevated py-2.5 pl-3 pr-8 text-sm text-foreground focus:border-accent/40 focus:outline-none"
              >
                {patients.map((p) => (
                  <option key={p.id} value={p.id}>Patient {p.id + 1} — {p.stage}</option>
                ))}
              </select>
              <CaretDown size={14} className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-muted" />
            </div>
          </div>

          <div className="flex h-10 w-10 items-center justify-center rounded-full border border-border text-muted">
            <ArrowsLeftRight size={16} />
          </div>

          <div className="panel p-4">
            <label className="mb-2 block text-[10px] font-bold uppercase tracking-[0.12em] text-accent">Patient B</label>
            <div className="relative">
              <select
                value={idB}
                onChange={(e) => handleSelectB(Number(e.target.value))}
                className="w-full appearance-none rounded-xl border border-border bg-surface-elevated py-2.5 pl-3 pr-8 text-sm text-foreground focus:border-accent/40 focus:outline-none"
              >
                {patients.map((p) => (
                  <option key={p.id} value={p.id}>Patient {p.id + 1} — {p.stage}</option>
                ))}
              </select>
              <CaretDown size={14} className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-muted" />
            </div>
          </div>
        </div>

        {/* Comparison Grid */}
        <div className="grid gap-6 lg:grid-cols-2">
          <CompareColumn label="Patient A" analysis={analysisA} loading={loadingA} />
          <CompareColumn label="Patient B" analysis={analysisB} loading={loadingB} />
        </div>

        {/* Diff Summary */}
        {analysisA && analysisB && (
          <motion.div
            initial={reduce ? false : { opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            className="mt-8"
          >
            <h2 className="mb-4 text-sm font-semibold">Difference Summary</h2>
            <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              <DiffIndicator
                label="Detection Prob"
                valA={analysisA.predictions.detection_probability}
                valB={analysisB.predictions.detection_probability}
              />
              <DiffIndicator
                label="Stage Index"
                valA={analysisA.predictions.staging_index}
                valB={analysisB.predictions.staging_index}
              />
              <DiffIndicator
                label="Severity"
                valA={analysisA.predictions.severity_score ?? 0}
                valB={analysisB.predictions.severity_score ?? 0}
              />
              <DiffIndicator
                label="Uncertainty"
                valA={analysisA.uncertainty.detection_variance}
                valB={analysisB.uncertainty.detection_variance}
              />
            </div>
          </motion.div>
        )}
      </div>
    </div>
  );
}
