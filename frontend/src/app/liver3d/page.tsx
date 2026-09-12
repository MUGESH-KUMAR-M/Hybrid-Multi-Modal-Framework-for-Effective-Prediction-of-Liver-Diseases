"use client";

import { useState } from "react";
import {
  Heartbeat,
  Cube,
  Eye,
  Crosshair,
  Info,
} from "@phosphor-icons/react";
import { DashboardShell } from "@/components/dashboard-shell";
import {
  InteractiveLiver3D,
  ViewMode,
  MarkerInfo,
  CLINICAL_MARKERS,
} from "@/components/interactive-liver-3d";

export default function Liver3DPage() {
  const [selectedSegment, setSelectedSegment] = useState<MarkerInfo | null>(
    CLINICAL_MARKERS[0]
  );
  const [riskSliderVal, setRiskSliderVal] = useState<number>(75);

  return (
    <DashboardShell
      pageTitle="3D Anatomical Liver Model"
      subtitle="Interactive anatomical liver reconstruction with real-time multi-modal Grad-CAM projection and zero-latency risk spectrum analysis"
    >
      <div className="grid gap-6 lg:grid-cols-[1fr_320px]">
        {/* Main 3D Canvas Area */}
        <div className="flex flex-col gap-4">
          <InteractiveLiver3D
            height={620}
            initialMode="gradcam"
            controlledHeatmap={riskSliderVal / 100}
            showControlsBar={true}
            defaultAutoRotate={false}
            onSegmentFocus={(seg) => setSelectedSegment(seg)}
          />

          {/* Anatomical Segment Quick Selector Chips */}
          <div className="flex items-center gap-2 overflow-x-auto py-1 scrollbar-none">
            <span className="text-xs font-semibold text-slate-400 whitespace-nowrap">
              Landmarks:
            </span>
            {CLINICAL_MARKERS.map((m, idx) => (
              <button
                key={m.id}
                onClick={() => setSelectedSegment(m)}
                className={`flex items-center gap-2 px-3 py-1.5 rounded-xl text-xs font-medium transition whitespace-nowrap border ${
                  selectedSegment?.id === m.id
                    ? "bg-teal-950/60 border-teal-500 text-teal-300 shadow-sm"
                    : "bg-slate-900/60 border-slate-800 text-slate-300 hover:border-slate-600 hover:text-white"
                }`}
              >
                <span
                  className="w-2 h-2 rounded-full"
                  style={{ backgroundColor: m.color }}
                />
                <span>
                  {idx + 1}. {m.name}
                </span>
              </button>
            ))}
          </div>

          {/* Quick Metrics Strip below 3D model */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="panel p-3.5 flex flex-col justify-between">
              <span className="text-[11px] text-slate-400 font-medium">Reconstruction</span>
              <div className="mt-1 flex items-baseline gap-1.5">
                <span className="text-sm font-semibold text-white">Anatomical Volume</span>
              </div>
              <span className="text-[10px] text-teal-400 mt-0.5">High-Resolution Mesh</span>
            </div>

            <div className="panel p-3.5 flex flex-col justify-between">
              <span className="text-[11px] text-slate-400 font-medium">Surface Shading</span>
              <div className="mt-1 flex items-baseline gap-1.5">
                <span className="text-sm font-semibold text-teal-400">PBR Clearcoat</span>
              </div>
              <span className="text-[10px] text-slate-400 mt-0.5">Double-sided Normals</span>
            </div>

            <div className="panel p-3.5 flex flex-col justify-between">
              <span className="text-[11px] text-slate-400 font-medium">XAI Layer</span>
              <div className="mt-1 flex items-baseline gap-1.5">
                <span className="text-sm font-semibold text-amber-400">Grad-CAM 3D</span>
              </div>
              <span className="text-[10px] text-slate-400 mt-0.5">Dynamic Heat Spectrum</span>
            </div>

            <div className="panel p-3.5 flex flex-col justify-between">
              <span className="text-[11px] text-slate-400 font-medium">Framerate</span>
              <div className="mt-1 flex items-baseline gap-1.5">
                <span className="text-sm font-semibold text-emerald-400 font-mono">60 FPS</span>
              </div>
              <span className="text-[10px] text-emerald-400/80 mt-0.5">Hardware Accelerated</span>
            </div>
          </div>
        </div>

        {/* Right Sidebar: Anatomical Probing & Clinical Telemetry */}
        <div className="space-y-4">
          {/* Selected Probe Card */}
          <div className="panel p-4 border-l-4 border-l-teal-500">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-teal-400">
                Segment Inspector
              </span>
              <Crosshair size={15} className="text-teal-400" />
            </div>

            {selectedSegment ? (
              <div className="mt-3 space-y-2.5">
                <div>
                  <h3 className="text-base font-semibold text-white tracking-tight">
                    {selectedSegment.name}
                  </h3>
                  <div className="mt-1 flex items-center gap-1.5">
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: selectedSegment.color }}
                    />
                    <span
                      className="text-xs font-semibold"
                      style={{ color: selectedSegment.color }}
                    >
                      {selectedSegment.risk}
                    </span>
                  </div>
                </div>

                <p className="text-xs text-slate-300 leading-relaxed bg-[#070B14] p-2.5 rounded-lg border border-slate-800">
                  {selectedSegment.description}
                </p>

                <div className="grid grid-cols-2 gap-2 pt-1 text-[11px]">
                  <div className="rounded-lg bg-slate-900/60 p-2 border border-slate-800">
                    <span className="text-slate-400 text-[10px]">Stiffness</span>
                    <p className="font-mono font-semibold text-white mt-0.5">14.8 kPa</p>
                  </div>
                  <div className="rounded-lg bg-slate-900/60 p-2 border border-slate-800">
                    <span className="text-slate-400 text-[10px]">Perfusion</span>
                    <p className="font-mono font-semibold text-white mt-0.5">0.82 mL/min</p>
                  </div>
                </div>
              </div>
            ) : (
              <div className="mt-3 text-center py-6 text-slate-400 text-xs">
                <Crosshair size={24} className="mx-auto mb-2 opacity-50" />
                <span>Click any probe on the 3D model to inspect regional histology</span>
              </div>
            )}
          </div>

          {/* Low to High Risk Slider Track */}
          <div className="panel p-4 border border-teal-500/20">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-white">Grad-CAM Heatmap Track</span>
              <span className="text-xs font-mono font-bold text-teal-400 bg-teal-950/60 px-2 py-0.5 rounded-md border border-teal-500/30">
                {riskSliderVal}%
              </span>
            </div>

            <div className="mt-3.5 space-y-2">
              <div className="relative flex items-center">
                <input
                  type="range"
                  min="0"
                  max="100"
                  step="1"
                  value={riskSliderVal}
                  onChange={(e) => setRiskSliderVal(parseInt(e.target.value))}
                  className="w-full h-2 rounded-full appearance-none cursor-pointer bg-slate-800 accent-teal-400"
                  style={{
                    background: `linear-gradient(90deg, #2563EB 0%, #06B6D4 25%, #10B981 50%, #F59E0B 75%, #EF4444 100%)`,
                  }}
                />
              </div>

              <div className="flex items-center justify-between text-[10px] font-semibold text-slate-400 pt-0.5">
                <span className="text-emerald-400">Low (Healthy)</span>
                <span className="text-amber-400">Moderate (50%)</span>
                <span className="text-red-400">High (Cirrhosis)</span>
              </div>
            </div>
          </div>

          {/* Clinical Segments Directory */}
          <div className="panel p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
              Couinaud Liver Segments
            </h3>
            <div className="space-y-2">
              {CLINICAL_MARKERS.map((marker) => {
                const isSelected = selectedSegment?.id === marker.id;
                return (
                  <button
                    key={marker.id}
                    onClick={() => setSelectedSegment(marker)}
                    className={`w-full text-left rounded-xl p-2.5 transition border ${
                      isSelected
                        ? "bg-slate-900 border-teal-500/50 shadow-md ring-1 ring-teal-500/20"
                        : "bg-[#090D18]/60 border-slate-800/80 hover:border-slate-700 hover:bg-slate-900/40"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-medium text-white">{marker.name}</span>
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{ backgroundColor: marker.color }}
                      />
                    </div>
                    <span
                      className="text-[10px] font-medium mt-0.5 block"
                      style={{ color: marker.color }}
                    >
                      {marker.risk}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Model Controls Cheat Sheet */}
          <div className="panel p-4">
            <h3 className="text-xs font-semibold text-slate-300 mb-2.5 flex items-center gap-1.5">
              <Info size={14} className="text-teal-400" />
              <span>3D Navigation Guide</span>
            </h3>
            <ul className="space-y-2 text-[11px] text-slate-400">
              <li className="flex items-center gap-2">
                <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                  Left Drag
                </span>
                <span>Orbit rotate 360°</span>
              </li>
              <li className="flex items-center gap-2">
                <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                  Scroll
                </span>
                <span>Smooth zoom inspection</span>
              </li>
              <li className="flex items-center gap-2">
                <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                  Top Toolbar
                </span>
                <span>Switch Anatomy, Grad-CAM, Wireframe, X-Ray</span>
              </li>
              <li className="flex items-center gap-2">
                <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                  Probes
                </span>
                <span>Click pins to inspect Couinaud segment data</span>
              </li>
            </ul>
          </div>
        </div>
      </div>
    </DashboardShell>
  );
}
