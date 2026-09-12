"use client";

import Link from "next/link";
import {
  ArrowLeft,
  Heartbeat,
  TreeStructure,
  Image as ImageIcon,
  Table,
  GitMerge,
  ArrowsDownUp,
  MagnifyingGlass,
  ArrowRight,
} from "@phosphor-icons/react";
import { motion, useReducedMotion } from "motion/react";

const PIPELINE = [
  {
    id: "img",
    icon: ImageIcon,
    title: "Imaging Encoder",
    subtitle: "Swin-CNN Hybrid",
    color: "#60a5fa",
    details: [
      "Backbone: swin_tiny_patch4_window7_224",
      "CNN Stem: ResNet-34",
      "SimCLR pre-trained (25 epochs)",
      "Output: 256-dim embedding",
      "ImageNet initialization",
    ],
    params: "~26.8M",
  },
  {
    id: "tab",
    icon: Table,
    title: "Tabular Encoder",
    subtitle: "FT-Transformer",
    color: "#a78bfa",
    details: [
      "11 NAFLD clinical features",
      "d_token = 64, 3 blocks, 4 heads",
      "Learnable [CLS] token",
      "GELU activation, norm_first",
      "Output: 256-dim embedding",
    ],
    params: "~0.3M",
  },
  {
    id: "fusion",
    icon: GitMerge,
    title: "CSG-Fusion",
    subtitle: "Contribution 1",
    color: "#14b8a6",
    details: [
      "Counterfactual sensitivity probe (ε=0.1)",
      "Probe features: Bilirubin, Albumin, SGOT",
      "MC-Dropout uncertainty gating (3 passes)",
      "8-head cross-modal attention",
      "Consistency loss (λ=0.1)",
    ],
    params: "~2.1M",
    isNovel: true,
  },
  {
    id: "cascade",
    icon: ArrowsDownUp,
    title: "CUSP-Cascade",
    subtitle: "Contribution 2",
    color: "#34d399",
    details: [
      "Detection → Staging → Severity",
      "Propagates epistemic uncertainty",
      "Propagates sensitivity vector",
      "MC passes: 3 (train) / 10 (eval)",
      "Clinically-ordered prediction",
    ],
    params: "~1.5M",
    isNovel: true,
  },
  {
    id: "xai",
    icon: MagnifyingGlass,
    title: "XAI Layer",
    subtitle: "Post-hoc Explainability",
    color: "#f472b6",
    details: [
      "SHAP GradientExplainer",
      "Grad-CAM visual attention",
      "DiCE counterfactual generation",
      "MC-Dropout uncertainty (10 passes)",
      "Calibration (ECE = 0.074)",
    ],
    params: "—",
  },
];

const DATASETS = [
  { name: "NAFLD Ultrasound", type: "Multimodal", patients: 87, features: 11, classes: 3, primary: true },
  { name: "ILPD", type: "Tabular", patients: 583, features: 10, classes: 2, primary: false },
  { name: "Cirrhosis", type: "Tabular", patients: 418, features: 18, classes: 4, primary: false },
  { name: "CirrMRI600+", type: "MRI", patients: 600, features: 0, classes: 0, primary: false },
];

const TRAINING_DETAILS = [
  { label: "CGCT", desc: "Confidence-Gated Cascade Training (Contribution 3) — scheduled sampling adapted for multi-task cascades", color: "#fbbf24", isNovel: true },
  { label: "Loss", desc: "λ_det=1.0 · λ_stage=1.0 · λ_sev=0.5 · λ_consistency=0.1", color: "#14b8a6", isNovel: false },
  { label: "Optimizer", desc: "AdamW (lr=3e-4, wd=1e-4) + Cosine Annealing + 3-epoch warmup", color: "#60a5fa", isNovel: false },
];

export default function ArchitecturePage() {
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
            <Link href="/training" className="text-muted hover:text-foreground transition-colors">Training</Link>
          </div>
        </div>
      </nav>

      <div className="mx-auto max-w-5xl px-6 py-12">
        {/* Header */}
        <motion.div
          initial={reduce ? false : { opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          className="mb-16"
        >
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-accent-muted text-accent">
              <TreeStructure size={20} weight="duotone" />
            </div>
            <div>
              <h1 className="text-2xl font-bold tracking-tight md:text-3xl">System Architecture</h1>
              <p className="mt-1 text-[13px] text-muted">
                CMCHT-XAI pipeline components, parameters, and novel contributions
              </p>
            </div>
          </div>
        </motion.div>

        {/* ── Pipeline Flow ───────────────────────── */}
        <div className="relative">
          {/* Vertical line */}
          <div className="absolute left-[27px] top-0 hidden h-full w-0.5 bg-gradient-to-b from-[#60a5fa] via-[#14b8a6] to-[#f472b6] opacity-30 lg:block" />

          <div className="space-y-8">
            {PIPELINE.map((block, i) => (
              <motion.div
                key={block.id}
                initial={reduce ? false : { opacity: 0, x: -24 }}
                whileInView={{ opacity: 1, x: 0 }}
                viewport={{ once: true }}
                transition={{ duration: 0.5, delay: i * 0.08 }}
                className="relative"
              >
                {/* Dot on line */}
                <div
                  className="absolute left-5 top-7 hidden h-4 w-4 rounded-full lg:block"
                  style={{
                    background: block.color,
                    boxShadow: `0 0 16px ${block.color}50`,
                  }}
                />

                {/* Card */}
                <div className="panel group ml-0 overflow-hidden transition-all hover:border-white/10 lg:ml-14">
                  {/* Top accent */}
                  <div className="h-1 w-full" style={{ background: `linear-gradient(90deg, ${block.color}60, transparent)` }} />

                  <div className="p-6">
                    <div className="flex flex-wrap items-start justify-between gap-4">
                      <div className="flex items-center gap-4">
                        <div
                          className="flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl"
                          style={{ background: `${block.color}18`, color: block.color }}
                        >
                          <block.icon size={22} weight="duotone" />
                        </div>
                        <div>
                          <div className="flex items-center gap-2">
                            <h3 className="text-lg font-semibold">{block.title}</h3>
                            {block.isNovel && (
                              <span className="rounded-full bg-accent-muted px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-accent">
                                Novel
                              </span>
                            )}
                          </div>
                          <p className="text-[13px] text-muted">{block.subtitle}</p>
                        </div>
                      </div>
                      <div className="rounded-lg bg-surface-elevated px-3 py-1.5 font-mono text-[12px] text-muted-light">
                        {block.params} params
                      </div>
                    </div>

                    <ul className="mt-5 grid gap-2 sm:grid-cols-2">
                      {block.details.map((d, j) => (
                        <li key={j} className="flex items-start gap-2 text-[13px] text-muted-light">
                          <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full" style={{ background: block.color, opacity: 0.6 }} />
                          {d}
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>

                {/* Arrow between blocks */}
                {i < PIPELINE.length - 1 && (
                  <div className="my-2 flex justify-center lg:ml-14">
                    <ArrowRight size={16} weight="bold" className="rotate-90 text-muted/30" />
                  </div>
                )}
              </motion.div>
            ))}
          </div>
        </div>

        {/* ── Training Strategy ───────────────────── */}
        <motion.section
          initial={reduce ? false : { opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mt-16"
        >
          <h2 className="mb-6 text-lg font-semibold">Training Strategy</h2>
          <div className="space-y-4">
            {TRAINING_DETAILS.map((t) => (
              <div key={t.label} className="panel flex items-start gap-4 p-5">
                <div className="mt-0.5 h-3 w-3 shrink-0 rounded-full" style={{ background: t.color }} />
                <div>
                  <div className="flex items-center gap-2">
                    <h4 className="text-sm font-semibold">{t.label}</h4>
                    {t.isNovel && (
                      <span className="rounded-full bg-accent-muted px-2 py-0.5 text-[10px] font-bold text-accent">
                        Contribution 3
                      </span>
                    )}
                  </div>
                  <p className="mt-1 text-[13px] text-muted-light">{t.desc}</p>
                </div>
              </div>
            ))}
          </div>
        </motion.section>

        {/* ── Datasets ────────────────────────────── */}
        <motion.section
          initial={reduce ? false : { opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mt-16"
        >
          <h2 className="mb-6 text-lg font-semibold">Datasets</h2>
          <div className="panel overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border text-left text-[11px] uppercase tracking-wider text-muted">
                  <th className="px-5 py-3.5">Dataset</th>
                  <th className="px-4 py-3.5">Type</th>
                  <th className="px-4 py-3.5">Patients</th>
                  <th className="px-4 py-3.5">Features</th>
                  <th className="px-4 py-3.5">Classes</th>
                  <th className="px-4 py-3.5">Role</th>
                </tr>
              </thead>
              <tbody>
                {DATASETS.map((d) => (
                  <tr key={d.name} className={`border-b border-border/50 transition-colors hover:bg-surface-elevated ${d.primary ? "bg-accent/[0.04]" : ""}`}>
                    <td className="px-5 py-3 font-medium">{d.name}</td>
                    <td className="px-4 py-3">
                      <span className={`rounded-md px-2 py-0.5 text-[11px] font-semibold ${d.type === "Multimodal" ? "bg-accent-muted text-accent" : d.type === "MRI" ? "bg-purple-500/10 text-purple-400" : "bg-blue-500/10 text-blue-400"}`}>
                        {d.type}
                      </span>
                    </td>
                    <td className="px-4 py-3 font-mono text-[13px]">{d.patients}</td>
                    <td className="px-4 py-3 font-mono text-[13px]">{d.features || "—"}</td>
                    <td className="px-4 py-3 font-mono text-[13px]">{d.classes || "—"}</td>
                    <td className="px-4 py-3 text-[12px]">
                      {d.primary ? (
                        <span className="font-semibold text-accent">Primary</span>
                      ) : (
                        <span className="text-muted">Benchmark</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </motion.section>

        {/* ── Total Parameters ────────────────────── */}
        <motion.div
          initial={reduce ? false : { opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mt-16 text-center"
        >
          <p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted">Total Trainable Parameters</p>
          <p className="mt-2 font-mono text-4xl font-bold text-accent">~30.7M</p>
          <p className="mt-2 text-[13px] text-muted">Swin-CNN (~26.8M) + FT-Transformer (~0.3M) + CSG-Fusion (~2.1M) + CUSP-Cascade (~1.5M)</p>
        </motion.div>
      </div>
    </div>
  );
}
