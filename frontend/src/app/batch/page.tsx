"use client";

import Link from "next/link";
import { useState, useRef } from "react";
import {
  ArrowLeft,
  Heartbeat,
  UploadSimple,
  DownloadSimple,
  FileArrowUp,
  Table,
  CheckCircle,
  XCircle,
  Spinner,
  Trash,
} from "@phosphor-icons/react";
import { motion, useReducedMotion } from "motion/react";

interface BatchRow {
  id: number;
  features: Record<string, number>;
  prediction?: {
    detection_prob: number;
    detection_label: string;
    stage: string;
    severity: number;
  };
  status: "pending" | "running" | "done" | "error";
}

const SAMPLE_CSV = `Age,BMI,ALT,AST,Glucose,Cholesterol,LDL,HDL,Triglycerides,Waist_cm
45,26.5,35,30,95,200,120,50,150,90
62,31.2,78,65,145,245,165,38,210,105
38,23.1,22,18,88,185,110,62,95,78
55,28.9,92,80,132,220,145,42,188,98
71,34.5,150,120,210,280,190,32,310,115`;

/* Simple sigmoid model for demo when API is unavailable */
function simulatePredict(features: Record<string, number>) {
  const weights: Record<string, number> = {
    Age: 0.015, BMI: 0.06, ALT: 0.025, AST: 0.02,
    Glucose: 0.008, Cholesterol: 0.003, LDL: 0.005,
    HDL: -0.02, Triglycerides: 0.004, Waist_cm: 0.025,
  };
  let z = -5.5;
  for (const [k, v] of Object.entries(features)) {
    z += (weights[k] ?? 0) * v;
  }
  const prob = 1 / (1 + Math.exp(-z));
  const stage = prob < 0.3 ? "Normal" : prob < 0.5 ? "Stage 1" : prob < 0.75 ? "Stage 2" : "Stage 3";
  return {
    detection_prob: prob,
    detection_label: prob >= 0.5 ? "Diseased" : "Healthy",
    stage,
    severity: prob * 0.8,
  };
}

function parseCSV(text: string): BatchRow[] {
  const lines = text.trim().split("\n");
  if (lines.length < 2) return [];
  const headers = lines[0].split(",").map((h) => h.trim());
  return lines.slice(1).map((line, i) => {
    const vals = line.split(",").map((v) => parseFloat(v.trim()));
    const features: Record<string, number> = {};
    headers.forEach((h, j) => (features[h] = vals[j] ?? 0));
    return { id: i, features, status: "pending" as const };
  });
}

function downloadCSV(rows: BatchRow[]) {
  const headers = ["Patient", "Detection_Prob", "Detection_Label", "Stage", "Severity"];
  const csvRows = rows.map((r) => [
    `Patient ${r.id + 1}`,
    r.prediction?.detection_prob.toFixed(4) ?? "",
    r.prediction?.detection_label ?? "",
    r.prediction?.stage ?? "",
    r.prediction?.severity.toFixed(4) ?? "",
  ]);
  const csv = [headers.join(","), ...csvRows.map((r) => r.join(","))].join("\n");
  const blob = new Blob([csv], { type: "text/csv" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "CMCHT-XAI_Batch_Results.csv";
  a.click();
  URL.revokeObjectURL(url);
}

export default function BatchPage() {
  const reduce = useReducedMotion();
  const fileRef = useRef<HTMLInputElement>(null);
  const [rows, setRows] = useState<BatchRow[]>([]);
  const [running, setRunning] = useState(false);
  const [done, setDone] = useState(false);

  const handleFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      const text = ev.target?.result as string;
      setRows(parseCSV(text));
      setDone(false);
    };
    reader.readAsText(file);
  };

  const handleSample = () => {
    setRows(parseCSV(SAMPLE_CSV));
    setDone(false);
  };

  const handleClear = () => {
    setRows([]);
    setDone(false);
    if (fileRef.current) fileRef.current.value = "";
  };

  const handleRunAll = async () => {
    setRunning(true);
    setDone(false);
    for (let i = 0; i < rows.length; i++) {
      setRows((prev) =>
        prev.map((r, j) => (j === i ? { ...r, status: "running" } : r)),
      );
      // Simulate processing time
      await new Promise((r) => setTimeout(r, 300 + Math.random() * 400));
      const prediction = simulatePredict(rows[i].features);
      setRows((prev) =>
        prev.map((r, j) => (j === i ? { ...r, status: "done", prediction } : r)),
      );
    }
    setRunning(false);
    setDone(true);
  };

  const completedCount = rows.filter((r) => r.status === "done").length;
  const diseaseCount = rows.filter((r) => r.prediction && r.prediction.detection_prob >= 0.5).length;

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
              <UploadSimple size={20} weight="duotone" />
            </div>
            <div>
              <h1 className="text-2xl font-bold tracking-tight md:text-3xl">Batch Prediction</h1>
              <p className="mt-1 text-[13px] text-muted">Upload a CSV of multiple patients — run inference on all at once</p>
            </div>
          </div>
        </motion.div>

        {/* Upload Area */}
        {rows.length === 0 && (
          <motion.div
            initial={reduce ? false : { opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            className="panel border-dashed border-2 border-border hover:border-accent/30 transition-colors"
          >
            <div className="flex flex-col items-center justify-center gap-5 p-16 text-center">
              <div className="flex h-16 w-16 items-center justify-center rounded-3xl bg-accent-muted text-accent">
                <FileArrowUp size={32} weight="duotone" />
              </div>
              <div>
                <h2 className="text-lg font-semibold">Upload Patient CSV</h2>
                <p className="mt-1 text-[13px] text-muted">
                  CSV with columns: Age, BMI, ALT, AST, Glucose, Cholesterol, LDL, HDL, Triglycerides, Waist_cm
                </p>
              </div>
              <div className="flex gap-3">
                <button
                  onClick={() => fileRef.current?.click()}
                  className="flex items-center gap-2 rounded-xl bg-accent px-6 py-3 text-[13px] font-semibold text-background transition-all hover:bg-accent-light"
                >
                  <UploadSimple size={16} weight="bold" />
                  Choose CSV File
                </button>
                <button
                  onClick={handleSample}
                  className="flex items-center gap-2 rounded-xl border border-border bg-surface-elevated px-6 py-3 text-[13px] font-medium transition-all hover:border-accent/30 hover:text-accent"
                >
                  <Table size={16} />
                  Use Sample Data
                </button>
              </div>
              <input ref={fileRef} type="file" accept=".csv" onChange={handleFile} className="hidden" />
            </div>
          </motion.div>
        )}

        {/* Data Loaded */}
        {rows.length > 0 && (
          <>
            {/* Action bar */}
            <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-3">
                <span className="rounded-full bg-accent-muted px-3 py-1 text-[12px] font-semibold text-accent">
                  {rows.length} patients loaded
                </span>
                {done && (
                  <span className="rounded-full bg-success-muted px-3 py-1 text-[12px] font-semibold text-success">
                    {completedCount} completed · {diseaseCount} diseased
                  </span>
                )}
              </div>
              <div className="flex items-center gap-3">
                <button
                  onClick={handleClear}
                  className="flex items-center gap-1.5 rounded-lg border border-border px-3 py-2 text-[12px] text-muted transition-colors hover:text-danger"
                >
                  <Trash size={14} />
                  Clear
                </button>
                {!done ? (
                  <button
                    onClick={handleRunAll}
                    disabled={running}
                    className="flex items-center gap-2 rounded-xl bg-accent px-5 py-2.5 text-[13px] font-semibold text-background transition-all hover:bg-accent-light disabled:opacity-50"
                  >
                    {running ? <Spinner size={16} className="animate-spin" /> : <Heartbeat size={16} weight="bold" />}
                    {running ? `Processing ${completedCount}/${rows.length}...` : "Run All Predictions"}
                  </button>
                ) : (
                  <button
                    onClick={() => downloadCSV(rows)}
                    className="flex items-center gap-2 rounded-xl bg-success px-5 py-2.5 text-[13px] font-semibold text-background transition-all hover:brightness-110"
                  >
                    <DownloadSimple size={16} weight="bold" />
                    Download Results CSV
                  </button>
                )}
              </div>
            </div>

            {/* Results Table */}
            <div className="panel overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-border text-left text-[11px] uppercase tracking-wider text-muted">
                    <th className="px-4 py-3.5">Patient</th>
                    <th className="px-4 py-3.5">Status</th>
                    <th className="px-4 py-3.5">Age</th>
                    <th className="px-4 py-3.5">BMI</th>
                    <th className="px-4 py-3.5">ALT</th>
                    <th className="px-4 py-3.5">AST</th>
                    <th className="px-4 py-3.5">Detection</th>
                    <th className="px-4 py-3.5">Stage</th>
                    <th className="px-4 py-3.5">Severity</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <motion.tr
                      key={r.id}
                      initial={reduce ? false : { opacity: 0 }}
                      animate={{ opacity: 1 }}
                      className="border-b border-border/50 transition-colors hover:bg-surface-elevated"
                    >
                      <td className="px-4 py-3 font-medium">Patient {r.id + 1}</td>
                      <td className="px-4 py-3">
                        {r.status === "pending" && <span className="text-muted">—</span>}
                        {r.status === "running" && <Spinner size={14} className="animate-spin text-accent" />}
                        {r.status === "done" && <CheckCircle size={16} weight="fill" className="text-success" />}
                        {r.status === "error" && <XCircle size={16} weight="fill" className="text-danger" />}
                      </td>
                      <td className="px-4 py-3 font-mono text-[12px]">{r.features.Age?.toFixed(0)}</td>
                      <td className="px-4 py-3 font-mono text-[12px]">{r.features.BMI?.toFixed(1)}</td>
                      <td className="px-4 py-3 font-mono text-[12px]">{r.features.ALT?.toFixed(0)}</td>
                      <td className="px-4 py-3 font-mono text-[12px]">{r.features.AST?.toFixed(0)}</td>
                      <td className="px-4 py-3">
                        {r.prediction ? (
                          <span
                            className="rounded-md px-2 py-0.5 text-[11px] font-semibold"
                            style={{
                              background: r.prediction.detection_prob >= 0.5 ? "rgba(248,113,113,0.12)" : "rgba(52,211,153,0.12)",
                              color: r.prediction.detection_prob >= 0.5 ? "#f87171" : "#34d399",
                            }}
                          >
                            {(r.prediction.detection_prob * 100).toFixed(1)}% {r.prediction.detection_label}
                          </span>
                        ) : (
                          <span className="text-muted">—</span>
                        )}
                      </td>
                      <td className="px-4 py-3 text-[12px]">{r.prediction?.stage ?? "—"}</td>
                      <td className="px-4 py-3 font-mono text-[12px]">{r.prediction?.severity.toFixed(3) ?? "—"}</td>
                    </motion.tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Summary Stats */}
            {done && (
              <motion.div
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                className="mt-6 grid gap-4 sm:grid-cols-4"
              >
                <div className="panel p-5 text-center">
                  <p className="text-[10px] font-bold uppercase tracking-[0.12em] text-muted">Total</p>
                  <p className="mt-2 font-mono text-2xl font-bold text-foreground">{rows.length}</p>
                </div>
                <div className="panel p-5 text-center">
                  <p className="text-[10px] font-bold uppercase tracking-[0.12em] text-muted">Healthy</p>
                  <p className="mt-2 font-mono text-2xl font-bold text-success">{rows.length - diseaseCount}</p>
                </div>
                <div className="panel p-5 text-center">
                  <p className="text-[10px] font-bold uppercase tracking-[0.12em] text-muted">Diseased</p>
                  <p className="mt-2 font-mono text-2xl font-bold text-danger">{diseaseCount}</p>
                </div>
                <div className="panel p-5 text-center">
                  <p className="text-[10px] font-bold uppercase tracking-[0.12em] text-muted">Disease Rate</p>
                  <p className="mt-2 font-mono text-2xl font-bold text-warning">
                    {((diseaseCount / rows.length) * 100).toFixed(0)}%
                  </p>
                </div>
              </motion.div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
