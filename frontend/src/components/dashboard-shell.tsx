"use client";

import React, { useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  SquaresFour,
  Users,
  TreeStructure,
  ChartPieSlice,
  TerminalWindow,
  Gear,
  Bell,
  CaretDown,
  CheckCircle,
  X,
} from "@phosphor-icons/react";

interface DashboardShellProps {
  children: React.ReactNode;
  pageTitle?: string;
  subtitle?: string;
}

export function DashboardShell({
  children,
  pageTitle = "Dashboard",
  subtitle,
}: DashboardShellProps) {
  const pathname = usePathname();
  const [statusDropdownOpen, setStatusDropdownOpen] = useState(false);
  const [notificationsOpen, setNotificationsOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [currentPatient, setCurrentPatient] = useState("Patient 104 (Primary Case)");

  const navItems = [
    {
      label: "Dashboard",
      href: "/dashboard",
      icon: SquaresFour,
      active: pathname === "/" || pathname === "/dashboard",
    },
    {
      label: "3D Liver Model",
      href: "/liver3d",
      icon: (props: any) => (
        <svg
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.8"
          className="h-5 w-5"
          {...props}
        >
          <path d="M4 11C4 7 8 5 13 5C18 5 20 8 20 12C20 16 16 19 11 19C7 19 4 15 4 11Z" />
          <path d="M10 7C10 11 13 14 17 15" strokeDasharray="1.5 1.5" />
        </svg>
      ),
      active: pathname.startsWith("/liver3d"),
    },
    {
      label: "Patient Batch",
      href: "/batch",
      icon: Users,
      active: pathname.startsWith("/batch"),
    },
    {
      label: "Architecture",
      href: "/architecture",
      icon: TreeStructure,
      active: pathname.startsWith("/architecture"),
    },
    {
      label: "Performance",
      href: "/performance",
      icon: ChartPieSlice,
      active: pathname.startsWith("/performance"),
    },
    {
      label: "Playground",
      href: "/playground",
      icon: TerminalWindow,
      active: pathname.startsWith("/playground"),
    },
  ];

  return (
    <div className="flex min-h-screen w-full bg-[#070A13] text-[#E2E8F0] font-sans antialiased selection:bg-teal-500/30">
      {/* ═══════════════════════════════════════════════════════════════
          LEFT SIDEBAR (PERSISTENT & EXACT MATCH TO SCREENSHOT)
          ═══════════════════════════════════════════════════════════════ */}
      <aside className="w-64 shrink-0 flex flex-col justify-between border-r border-[#1E293B]/60 bg-[#080C16] px-5 py-6 select-none sticky top-0 h-screen z-30">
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
            {navItems.map((item) => {
              const Icon = item.icon;
              return (
                <Link
                  key={item.label}
                  href={item.href}
                  className={`flex items-center gap-3.5 px-4 py-2.5 rounded-xl text-sm font-medium transition-all ${
                    item.active
                      ? "bg-teal-950/40 border border-teal-500/40 text-teal-300 shadow-[0_0_18px_rgba(20,184,166,0.18)] font-semibold"
                      : "text-slate-400 hover:text-slate-200 hover:bg-slate-900/40"
                  }`}
                >
                  <Icon
                    size={20}
                    className={item.active ? "text-teal-400" : "text-slate-400"}
                  />
                  <span>{item.label}</span>
                </Link>
              );
            })}
          </nav>
        </div>

        {/* Bottom Settings Link */}
        <div className="pt-6 border-t border-[#1E293B]/60">
          <button
            onClick={() => setSettingsOpen(true)}
            className="flex items-center gap-3.5 px-3 py-2 rounded-xl text-sm font-medium text-slate-400 hover:text-slate-200 transition-colors w-full text-left hover:bg-slate-900/40"
          >
            <Gear size={20} className="text-slate-400" />
            <span>Settings</span>
          </button>
        </div>
      </aside>

      {/* ═══════════════════════════════════════════════════════════════
          MAIN WRAPPER & TOP BAR
          ═══════════════════════════════════════════════════════════════ */}
      <div className="flex-1 flex flex-col min-w-0 bg-[#070A13]">
        {/* Top Header */}
        <header className="h-20 shrink-0 flex items-center justify-between border-b border-[#1E293B]/40 px-8 bg-[#070A13]/90 backdrop-blur-md sticky top-0 z-20">
          <div>
            <h1 className="text-2xl md:text-3xl font-semibold tracking-tight text-white">
              {pageTitle}
            </h1>
            {subtitle && (
              <p className="text-xs text-slate-400 mt-0.5">{subtitle}</p>
            )}
          </div>

          <div className="flex items-center gap-3.5 relative">
            {/* Live Model Badge */}
            <div className="hidden sm:flex items-center gap-2 rounded-full border border-teal-500/30 bg-teal-950/20 px-3 py-1 text-xs text-teal-300 font-mono">
              <span className="h-2 w-2 rounded-full bg-teal-400 animate-pulse" />
              <span>GPU FP16 · Realtime</span>
            </div>

            {/* Notification Bell */}
            <div className="relative">
              <button
                onClick={() => setNotificationsOpen(!notificationsOpen)}
                title="Notifications"
                className="relative flex h-10 w-10 items-center justify-center rounded-xl bg-[#0D1424] border border-[#1E293B] text-slate-300 hover:border-slate-600 transition"
              >
                <Bell size={18} />
                <span className="absolute top-2 right-2 h-2 w-2 rounded-full bg-amber-400 shadow-[0_0_6px_rgba(251,191,36,0.8)]" />
              </button>

              {notificationsOpen && (
                <div className="absolute right-0 mt-2 w-80 rounded-2xl border border-slate-800 bg-[#0F172A] p-4 shadow-2xl z-50">
                  <div className="flex items-center justify-between pb-3 border-b border-slate-800">
                    <span className="text-xs font-semibold text-white uppercase tracking-wider">
                      Clinical Alerts
                    </span>
                    <button
                      onClick={() => setNotificationsOpen(false)}
                      className="text-slate-400 hover:text-white"
                    >
                      <X size={14} />
                    </button>
                  </div>
                  <div className="mt-3 space-y-2.5 text-xs">
                    <div className="p-2.5 rounded-xl bg-red-950/20 border border-red-500/20">
                      <p className="font-semibold text-red-400">High Risk Alert</p>
                      <p className="text-slate-300 text-[11px] mt-0.5">
                        Patient 104: Bilirubin 2.4 mg/dL exceeds threshold. Cirrhosis Stage 3.
                      </p>
                    </div>
                    <div className="p-2.5 rounded-xl bg-teal-950/20 border border-teal-500/20">
                      <p className="font-semibold text-teal-400">CSG-Fusion Updated</p>
                      <p className="text-slate-300 text-[11px] mt-0.5">
                        Cross-modal attention weights synchronized across 5 CV folds.
                      </p>
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Patient Status Dropdown Button */}
            <div className="relative">
              <button
                onClick={() => setStatusDropdownOpen(!statusDropdownOpen)}
                className="flex items-center gap-2 rounded-xl bg-[#0D1424] border border-[#1E293B] px-4 py-2 text-sm text-slate-200 hover:border-slate-600 transition"
              >
                <span>Patient Status</span>
                <CaretDown size={14} className="text-slate-400" />
              </button>

              {statusDropdownOpen && (
                <div className="absolute right-0 mt-2 w-64 rounded-xl border border-slate-800 bg-[#0F172A] p-2 shadow-2xl z-50">
                  <div className="px-3 py-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                    Active Cohort Patient
                  </div>
                  {[
                    { id: "104", name: "Patient 104 (Primary Case)", tag: "Cirrhosis F3 · High" },
                    { id: "082", name: "Patient 082 (Early Fibrosis)", tag: "Fibrosis F1 · Low" },
                    { id: "215", name: "Patient 215 (Steatohepatitis)", tag: "Steatosis S2 · Med" },
                  ].map((p) => (
                    <button
                      key={p.id}
                      onClick={() => {
                        setCurrentPatient(p.name);
                        setStatusDropdownOpen(false);
                      }}
                      className={`flex w-full items-center justify-between px-3 py-2 text-xs rounded-lg transition ${
                        currentPatient.includes(p.id)
                          ? "bg-teal-950/60 text-teal-300 font-medium border border-teal-500/30"
                          : "text-slate-300 hover:bg-slate-800/60"
                      }`}
                    >
                      <div className="text-left">
                        <div>{p.name}</div>
                        <div className="text-[10px] text-slate-400">{p.tag}</div>
                      </div>
                      {currentPatient.includes(p.id) && (
                        <CheckCircle size={14} weight="fill" className="text-teal-400" />
                      )}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        </header>

        {/* Page Main Content */}
        <main className="flex-1 p-8 min-w-0">{children}</main>
      </div>

      {/* Settings Modal */}
      {settingsOpen && (
        <div className="fixed inset-0 bg-black/70 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-[#0F172A] p-6 shadow-2xl">
            <div className="flex items-center justify-between pb-4 border-b border-slate-800">
              <h3 className="text-base font-semibold text-white">System Settings</h3>
              <button
                onClick={() => setSettingsOpen(false)}
                className="text-slate-400 hover:text-white"
              >
                <X size={18} />
              </button>
            </div>
            <div className="mt-4 space-y-4 text-xs">
              <div className="flex items-center justify-between">
                <div>
                  <div className="font-medium text-slate-200">Model Pipeline</div>
                  <div className="text-slate-400 text-[11px]">CMCHT-XAI v2.4 (Swin + FT-Transformer)</div>
                </div>
                <span className="px-2 py-0.5 rounded bg-teal-950 border border-teal-500/40 text-teal-300">
                  Active
                </span>
              </div>
              <div className="flex items-center justify-between">
                <div>
                  <div className="font-medium text-slate-200">Inference Mode</div>
                  <div className="text-slate-400 text-[11px]">FP16 Half Precision TensorRT</div>
                </div>
                <span className="px-2 py-0.5 rounded bg-emerald-950 border border-emerald-500/40 text-emerald-300">
                  Enabled
                </span>
              </div>
              <div className="flex items-center justify-between">
                <div>
                  <div className="font-medium text-slate-200">MC-Dropout Uncertainty</div>
                  <div className="text-slate-400 text-[11px]">3 Monte Carlo passes per prediction</div>
                </div>
                <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                  T=3 Passes
                </span>
              </div>
            </div>
            <button
              onClick={() => setSettingsOpen(false)}
              className="mt-6 w-full py-2.5 rounded-xl bg-teal-500/20 border border-teal-500/40 text-teal-300 font-medium hover:bg-teal-500/30 transition"
            >
              Save &amp; Close
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
