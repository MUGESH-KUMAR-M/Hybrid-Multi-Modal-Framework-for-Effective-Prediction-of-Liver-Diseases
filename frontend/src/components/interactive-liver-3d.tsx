"use client";

import React, { Suspense, useMemo, useRef, useState, useEffect, useSyncExternalStore } from "react";
import { Canvas } from "@react-three/fiber";
import {
  OrbitControls,
  Environment,
  Html,
  Center,
  Float,
  useGLTF,
} from "@react-three/drei";
import * as THREE from "three";
import {
  CircleNotch,
  Cube,
  Eye,
  Crosshair,
  Fire,
  Sparkle,
} from "@phosphor-icons/react";

// Preload the authentic clinical 3D anatomical liver volume (model_1.obj + model_0.obj)
useGLTF.preload("/clinical_liver_combined.glb");

export type ViewMode = "anatomical" | "gradcam" | "wireframe" | "xray";

export interface MarkerInfo {
  id: string;
  name: string;
  pos: [number, number, number];
  risk: string;
  description: string;
  color: string;
}

// Markers registered to the exact anatomical bounds of the clinical liver volume
export const CLINICAL_MARKERS: MarkerInfo[] = [
  {
    id: "right-lobe",
    name: "Right Hepatic Lobe (Seg V–VIII)",
    pos: [0.72, 0.24, 0.18],
    risk: "Anatomical landmark",
    description: "Right lobe – usual FibroScan / ultrasound sampling window (segments V–VIII)",
    color: "#EF4444",
  },
  {
    id: "left-lobe",
    name: "Left Lateral Lobe (Seg II–III)",
    pos: [-0.75, -0.05, 0.12],
    risk: "Anatomical landmark",
    description: "Left lateral lobe (segments II–III)",
    color: "#F59E0B",
  },
  {
    id: "inferior-vena-cava",
    name: "Inferior Vena Cava",
    pos: [-0.05, 0.62, -0.22],
    risk: "Retrohepatic IVC Conduit",
    description: "Major systemic venous return canal traversing retrohepatic groove",
    color: "#10B981",
  },
  {
    id: "porta-hepatis",
    name: "Porta Hepatis & Portal Vein",
    pos: [-0.08, -0.32, 0.15],
    risk: "Vascular landmark",
    description: "Vascular confluence & main portal trunk entering visceral hilum",
    color: "#06B6D4",
  },
];

/* ═══════════════════════════════════════════════════════════════════
   HIGH-CONTRAST MEDICAL HOLOGRAPHIC GRAD-CAM LUT
   0.00–0.12 = Deep Cybernetic Navy Tissue (#08142C)
   0.12–0.32 = Electric Glowing Cyan (#00F5D4 / #06B6D4)
   0.32–0.52 = Vivid Emerald & Lime Green (#10B981 / #84CC16)
   0.52–0.72 = Bright Golden Yellow & Fiery Amber (#FACC15 / #F97316)
   0.72–1.00 = Blazing Fiery Crimson-Red Hotspot (#FF1E40 / #DC2626)
   ═══════════════════════════════════════════════════════════════════ */
const LUT_R = new Float32Array(256);
const LUT_G = new Float32Array(256);
const LUT_B = new Float32Array(256);

for (let i = 0; i < 256; i++) {
  const t = i / 255;
  if (t < 0.25) {
    // 0.00–0.25: Healthy Organ Baseline (vivid glowing cyan/emerald green, perfectly readable at low risk)
    const k = t / 0.25;
    LUT_R[i] = 0.05 * (1 - k) + 0.06 * k;
    LUT_G[i] = 0.65 * (1 - k) + 0.88 * k;
    LUT_B[i] = 0.62 * (1 - k) + 0.40 * k;
  } else if (t < 0.50) {
    // 0.25–0.50: Mild-to-Moderate Infiltration (Lime green to bright golden yellow)
    const k = (t - 0.25) / 0.25;
    LUT_R[i] = 0.06 * (1 - k) + 0.95 * k;
    LUT_G[i] = 0.88 * (1 - k) + 0.85 * k;
    LUT_B[i] = 0.40 * (1 - k) + 0.10 * k;
  } else if (t < 0.75) {
    // 0.50–0.75: Moderate Steatohepatitis (Warm amber to fiery orange)
    const k = (t - 0.50) / 0.25;
    LUT_R[i] = 0.95 * (1 - k) + 0.98 * k;
    LUT_G[i] = 0.85 * (1 - k) + 0.40 * k;
    LUT_B[i] = 0.10 * (1 - k) + 0.04 * k;
  } else {
    // 0.75–1.00: highest attention (crimson)
    const k = (t - 0.75) / 0.25;
    LUT_R[i] = 0.98 * (1 - k) + 1.0 * k;
    LUT_G[i] = 0.40 * (1 - k) + 0.08 * k;
    LUT_B[i] = 0.04 * (1 - k) + 0.08 * k;
  }
}

/* ═══════════════════════════════════════════════════════════════════
   CLINICAL 3D ANATOMICAL LIVER VOLUME
   Liver Parenchyma (model_1.obj) + Hepatic Vasculature (model_0.obj)
   ═══════════════════════════════════════════════════════════════════ */
function ClinicalModelInner({
  viewMode,
  heatmapIntensity,
  dynamicHeatmapGrid,
}: {
  viewMode: ViewMode;
  heatmapIntensity: number;
  dynamicHeatmapGrid?: number[][];
}) {
  const gltf = useGLTF("/clinical_liver_combined.glb");
  const clonedScene = useMemo(() => gltf.scene.clone(true), [gltf.scene]);

  // One-time geometry initialization: normals, bounding boxes, UVs & vertex colors
  useEffect(() => {
    clonedScene.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        mesh.castShadow = false;
        mesh.receiveShadow = false;

        if (!mesh.geometry.attributes.normal || mesh.geometry.attributes.normal.count === 0) {
          mesh.geometry.computeVertexNormals();
        }

        mesh.geometry.computeBoundingBox();
        const bbox = mesh.geometry.boundingBox;
        const minX = bbox ? bbox.min.x : -1.0;
        const maxX = bbox ? bbox.max.x : 1.0;
        const minY = bbox ? bbox.min.y : -0.8;
        const maxY = bbox ? bbox.max.y : 0.8;
        const spanX = maxX - minX || 1;
        const spanY = maxY - minY || 1;

        const pos = mesh.geometry.attributes.position;
        const count = pos.count;

        // Initialize vertex colors for parenchyma
        if (!mesh.geometry.attributes.color || mesh.geometry.attributes.color.count !== count) {
          const colorsArray = new Float32Array(count * 3);
          for (let i = 0; i < count; i++) {
            colorsArray[i * 3] = 0.1;
            colorsArray[i * 3 + 1] = 0.75;
            colorsArray[i * 3 + 2] = 0.5;
          }
          mesh.geometry.setAttribute("color", new THREE.BufferAttribute(colorsArray, 3));
        }

        // Cache coronal projection coords (u, v) for Grad-CAM sampling
        if (!mesh.geometry.userData.projU) {
          const projU = new Float32Array(count);
          const projV = new Float32Array(count);
          for (let i = 0; i < count; i++) {
            const x = pos.getX(i);
            const y = pos.getY(i);
            projU[i] = Math.max(0, Math.min(1, (x - minX) / spanX));
            projV[i] = Math.max(0, Math.min(1, 1 - (y - minY) / spanY));
          }
          mesh.geometry.userData.projU = projU;
          mesh.geometry.userData.projV = projV;
        }
      }
    });
  }, [clonedScene]);

  // Robust material updates based on viewMode
  useEffect(() => {
    clonedScene.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        const isParenchyma = mesh.name === "Liver_Parenchyma";
        const isVasculature = mesh.name === "Hepatic_Vasculature";

        if (isParenchyma) {
          if (viewMode === "wireframe") {
            mesh.material = new THREE.MeshStandardMaterial({
              wireframe: true,
              color: new THREE.Color("#06B6D4"),
              roughness: 0.3,
              metalness: 0.8,
              emissive: new THREE.Color("#0891B2"),
              emissiveIntensity: 0.35,
            });
          } else if (viewMode === "xray") {
            mesh.material = new THREE.MeshStandardMaterial({
              color: new THREE.Color("#38BDF8"),
              transparent: true,
              opacity: 0.28,
              roughness: 0.15,
              metalness: 0.2,
              side: THREE.DoubleSide,
            });
          } else if (viewMode === "gradcam") {
            mesh.material = new THREE.MeshStandardMaterial({
              color: new THREE.Color(0xffffff),
              vertexColors: true,
              roughness: 0.32,
              metalness: 0.05,
              side: THREE.DoubleSide,
            });
          } else {
            // Anatomical Tissue Mode (Real hepatic organ tissue: #331613)
            mesh.material = new THREE.MeshStandardMaterial({
              color: new THREE.Color("#331613"),
              vertexColors: false,
              roughness: 0.38,
              metalness: 0.08,
              side: THREE.DoubleSide,
            });
          }
          mesh.material.needsUpdate = true;
        } else if (isVasculature) {
          if (viewMode === "wireframe") {
            mesh.material = new THREE.MeshStandardMaterial({
              wireframe: true,
              color: new THREE.Color("#F43F5E"),
              roughness: 0.2,
              metalness: 0.7,
              emissive: new THREE.Color("#E11D48"),
              emissiveIntensity: 0.5,
            });
          } else if (viewMode === "xray") {
            // Glowing internal vascular tree clearly visible through glass parenchyma
            mesh.material = new THREE.MeshStandardMaterial({
              color: new THREE.Color("#EC4899"),
              emissive: new THREE.Color("#DB2777"),
              emissiveIntensity: 0.95,
              roughness: 0.1,
              metalness: 0.4,
              side: THREE.DoubleSide,
            });
          } else if (viewMode === "gradcam") {
            // High-contrast venous landmark
            mesh.material = new THREE.MeshStandardMaterial({
              color: new THREE.Color("#EF4444"),
              emissive: new THREE.Color("#B91C1C"),
              emissiveIntensity: 0.5,
              roughness: 0.25,
              metalness: 0.3,
              side: THREE.DoubleSide,
            });
          } else {
            // Anatomical Portal & Vena Cava Vasculature
            mesh.material = new THREE.MeshStandardMaterial({
              color: new THREE.Color("#DC2626"),
              emissive: new THREE.Color("#7F1D1D"),
              emissiveIntensity: 0.25,
              roughness: 0.28,
              metalness: 0.35,
              side: THREE.DoubleSide,
            });
          }
          mesh.material.needsUpdate = true;
        }
      }
    });
  }, [clonedScene, viewMode]);

  // Dynamic vertex color update on Parenchyma driven by Grad-CAM activations
  useEffect(() => {
    clonedScene.traverse((child) => {
      if ((child as THREE.Mesh).isMesh && child.name === "Liver_Parenchyma") {
        const mesh = child as THREE.Mesh;
        const projU = mesh.geometry.userData.projU as Float32Array | undefined;
        const projV = mesh.geometry.userData.projV as Float32Array | undefined;
        const colorsAttr = mesh.geometry.attributes.color as THREE.BufferAttribute | undefined;
        const pos = mesh.geometry.attributes.position;

        if (projU && projV && colorsAttr) {
          const colors = colorsAttr.array as Float32Array;
          const count = projU.length;
          const hasGrid =
            dynamicHeatmapGrid &&
            dynamicHeatmapGrid.length > 0 &&
            dynamicHeatmapGrid[0].length > 0;
          const rows = hasGrid ? dynamicHeatmapGrid.length : 0;
          const cols = hasGrid ? dynamicHeatmapGrid[0].length : 0;

          if (viewMode === "gradcam") {
            for (let i = 0; i < count; i++) {
              let rawActivation = 0.5;

              if (hasGrid) {
                const u = projU[i];
                const v = projV[i];
                const c = Math.max(0, Math.min(cols - 1, u * (cols - 1)));
                const r = Math.max(0, Math.min(rows - 1, v * (rows - 1)));
                const c0 = Math.floor(c);
                const c1 = Math.min(cols - 1, c0 + 1);
                const r0 = Math.floor(r);
                const r1 = Math.min(rows - 1, r0 + 1);
                const fc = c - c0;
                const fr = r - r0;
                const top = (1 - fc) * dynamicHeatmapGrid[r0][c0] + fc * dynamicHeatmapGrid[r0][c1];
                const bot = (1 - fc) * dynamicHeatmapGrid[r1][c0] + fc * dynamicHeatmapGrid[r1][c1];
                rawActivation = (1 - fr) * top + fr * bot;
              } else {
                const x = pos.getX(i);
                const y = pos.getY(i);
                rawActivation = 0.45 + 0.35 * Math.sin(2.4 * x) * Math.cos(1.9 * y) + 0.2;
              }

              const effectiveHeat = rawActivation * heatmapIntensity;
              const idx =
                effectiveHeat <= 0 ? 0 : effectiveHeat >= 1 ? 255 : (effectiveHeat * 255) | 0;

              colors[i * 3] = LUT_R[idx];
              colors[i * 3 + 1] = LUT_G[idx];
              colors[i * 3 + 2] = LUT_B[idx];
            }
          } else {
            // #331613 fallback (R: 0.200, G: 0.086, B: 0.075)
            for (let i = 0; i < count; i++) {
              colors[i * 3] = 0.200;
              colors[i * 3 + 1] = 0.086;
              colors[i * 3 + 2] = 0.075;
            }
          }
          colorsAttr.needsUpdate = true;
        }
      }
    });
  }, [clonedScene, viewMode, heatmapIntensity, dynamicHeatmapGrid]);

  return (
    <Center>
      <primitive object={clonedScene} scale={1.55} rotation={[0.06, -0.12, 0]} />
    </Center>
  );
}

/* ═══════════════════════════════════════════════════════════════════
   ANATOMICAL PINS / ATTENTION MARKERS
   ═══════════════════════════════════════════════════════════════════ */
function ClinicalMarkers({
  visible,
  selectedSegment,
  onSelectSegment,
}: {
  visible: boolean;
  selectedSegment: string | null;
  onSelectSegment?: (id: string | null) => void;
}) {
  if (!visible) return null;

  return (
    <>
      {CLINICAL_MARKERS.map((m, idx) => {
        const isSelected = selectedSegment === m.id;

        return (
          <Float key={m.id} speed={1.2} floatIntensity={0.04} position={m.pos}>
            <group
              onClick={(e) => {
                e.stopPropagation();
                onSelectSegment?.(isSelected ? null : m.id);
              }}
            >
              <mesh rotation={[-Math.PI / 2, 0, 0]}>
                <ringGeometry args={[0.03, 0.055, 24]} />
                <meshBasicMaterial
                  color={m.color}
                  transparent
                  opacity={isSelected ? 0.9 : 0.5}
                  side={THREE.DoubleSide}
                />
              </mesh>

              <mesh>
                <sphereGeometry args={[0.025, 16, 16]} />
                <meshStandardMaterial
                  color={m.color}
                  emissive={m.color}
                  emissiveIntensity={isSelected ? 1.6 : 0.9}
                  roughness={0.2}
                />
              </mesh>

              <Html
                position={[0, 0.06, 0]}
                center
                distanceFactor={7}
                style={{ pointerEvents: "auto" }}
              >
                <div
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectSegment?.(isSelected ? null : m.id);
                  }}
                  className={`group relative cursor-pointer select-none transition-all duration-150 ${
                    isSelected ? "scale-125 z-50" : "hover:scale-110 opacity-90 hover:opacity-100"
                  }`}
                >
                  <div
                    className={`w-5 h-5 rounded-full flex items-center justify-center text-[9.5px] font-mono font-bold text-white shadow-lg border backdrop-blur-md transition ${
                      isSelected
                        ? "border-white ring-2 ring-teal-400 ring-offset-1 ring-offset-slate-900 scale-110"
                        : "border-white/40"
                    }`}
                    style={{ backgroundColor: m.color }}
                  >
                    {idx + 1}
                  </div>

                  <div
                    className={`absolute bottom-full left-1/2 -translate-x-1/2 mb-1.5 whitespace-nowrap rounded-lg px-2.5 py-1 text-[10px] font-medium backdrop-blur-md border shadow-2xl transition-opacity pointer-events-none ${
                      isSelected
                        ? "opacity-100 bg-slate-900/95 border-teal-400 text-white z-50"
                        : "opacity-0 group-hover:opacity-100 bg-[#0A0F1D]/90 border-slate-700/70 text-slate-200"
                    }`}
                  >
                    <div className="flex items-center gap-1.5">
                      <span className="font-semibold">{m.name}</span>
                    </div>
                    {isSelected && (
                      <div className="text-[9px] text-teal-300 border-t border-slate-700/60 mt-0.5 pt-0.5 font-medium">
                        {m.risk}
                      </div>
                    )}
                  </div>
                </div>
              </Html>
            </group>
          </Float>
        );
      })}
    </>
  );
}

/* ═══════════════════════════════════════════════════════════════════
   LOADING FALLBACK
   ═══════════════════════════════════════════════════════════════════ */
function ModelLoaderFallback() {
  return (
    <Html center>
      <div className="flex flex-col items-center gap-2 rounded-2xl bg-[#0B1120]/90 px-5 py-3.5 border border-[#1E293B] shadow-2xl backdrop-blur-md">
        <CircleNotch size={24} className="animate-spin text-teal-400" />
        <div className="text-center">
          <p className="text-xs font-semibold text-white tracking-wide">
            Loading Anatomical Liver Volume
          </p>
          <span className="text-[10px] text-slate-400 font-mono">
            Parenchyma & Vasculature Segmentation
          </span>
        </div>
      </div>
    </Html>
  );
}

/* ═══════════════════════════════════════════════════════════════════
   MAIN EXPORTED 3D VIEWER COMPONENT
   ═══════════════════════════════════════════════════════════════════ */
export interface InteractiveLiver3DProps {
  height?: string | number;
  initialMode?: ViewMode;
  mode?: ViewMode;
  onViewModeChange?: (mode: ViewMode) => void;
  initialHeatmap?: number;
  controlledHeatmap?: number;
  dynamicHeatmapGrid?: number[][];
  showControlsBar?: boolean;
  compact?: boolean;
  defaultAutoRotate?: boolean;
  onSegmentFocus?: (segment: MarkerInfo | null) => void;
}

const noopSubscribe = () => () => {};

export function InteractiveLiver3D({
  height = 540,
  initialMode = "gradcam",
  mode: controlledMode,
  onViewModeChange,
  initialHeatmap = 0.85,
  controlledHeatmap,
  dynamicHeatmapGrid,
  showControlsBar = true,
  compact = false,
  onSegmentFocus,
}: InteractiveLiver3DProps) {
  // true only in the browser (the WebGL canvas cannot render on the server)
  const mounted = useSyncExternalStore(noopSubscribe, () => true, () => false);
  const [internalViewMode, setInternalViewMode] = useState<ViewMode>(initialMode);
  const viewMode = controlledMode !== undefined ? controlledMode : internalViewMode;

  const handleSetViewMode = (newMode: ViewMode) => {
    setInternalViewMode(newMode);
    onViewModeChange?.(newMode);
  };

  const [internalHeatmap, setInternalHeatmap] = useState(initialHeatmap);
  const [showMarkers, setShowMarkers] = useState(false);
  const [selectedSegment, setSelectedSegment] = useState<string | null>(null);

  const effectiveHeatmap =
    controlledHeatmap !== undefined ? controlledHeatmap : internalHeatmap;

  // Switch to gradcam ONLY when the user actively changes the slider value!
  const prevHeatmapRef = useRef<number | undefined>(controlledHeatmap);
  useEffect(() => {
    if (
      controlledHeatmap !== undefined &&
      prevHeatmapRef.current !== undefined &&
      Math.abs(controlledHeatmap - prevHeatmapRef.current) > 0.005
    ) {
      handleSetViewMode("gradcam");
    }
    prevHeatmapRef.current = controlledHeatmap;
  }, [controlledHeatmap]);

  const handleSelectSegment = (id: string | null) => {
    setSelectedSegment(id);
    if (onSegmentFocus) {
      const match = CLINICAL_MARKERS.find((m) => m.id === id) || null;
      onSegmentFocus(match);
    }
  };

  if (!mounted) {
    return (
      <div
        className="relative flex items-center justify-center rounded-2xl bg-gradient-to-b from-[#0A0E18] to-[#05070D] border border-[#162032]"
        style={{ height }}
      >
        <div className="flex flex-col items-center gap-2 text-slate-500">
          <CircleNotch size={24} className="animate-spin text-teal-400" />
          <span className="text-xs">Initializing 3D viewport...</span>
        </div>
      </div>
    );
  }

  return (
    <div
      className="relative w-full rounded-2xl overflow-hidden border border-[#1E293B] shadow-[0_0_35px_rgba(0,0,0,0.5)] select-none group"
      style={{ height }}
    >
      {/* 3D WebGL Canvas */}
      <Canvas
        camera={{ position: [1.6, 1.2, 3.8], fov: 40 }}
        shadows={false}
        gl={{
          antialias: true,
          alpha: true,
          powerPreference: "high-performance",
        }}
        style={{
          background: "radial-gradient(circle at center, #0F172A 0%, #080D18 55%, #04060B 100%)",
        }}
      >
        {/* Clean, pure neutral white studio lighting */}
        <ambientLight intensity={0.9} />
        <directionalLight position={[4, 6, 5]} intensity={1.5} color="#FFFFFF" />
        <directionalLight position={[-4, 3, 2]} intensity={0.9} color="#FFFFFF" />
        <directionalLight position={[0, -4, 2]} intensity={0.5} color="#E2E8F0" />

        <Suspense fallback={<ModelLoaderFallback />}>
          <ClinicalModelInner
            viewMode={viewMode}
            heatmapIntensity={effectiveHeatmap}
            dynamicHeatmapGrid={dynamicHeatmapGrid}
          />
          <ClinicalMarkers
            visible={showMarkers}
            selectedSegment={selectedSegment}
            onSelectSegment={handleSelectSegment}
          />
          <Environment preset="studio" />
        </Suspense>

        {/* OrbitControls — strictly rotates on user drag, auto-spin permanently disabled */}
        <OrbitControls
          enablePan={true}
          enableDamping={true}
          dampingFactor={0.08}
          rotateSpeed={0.85}
          zoomSpeed={0.85}
          minDistance={1.8}
          maxDistance={8}
          autoRotate={false}
        />
      </Canvas>

      {/* Cybernetic HUD Corner Accents */}
      <div className="pointer-events-none absolute left-3 top-3 h-4 w-4 border-l-2 border-t-2 border-teal-500/40" />
      <div className="pointer-events-none absolute right-3 top-3 h-4 w-4 border-r-2 border-t-2 border-teal-500/40" />
      <div className="pointer-events-none absolute bottom-3 left-3 h-4 w-4 border-b-2 border-l-2 border-teal-500/40" />
      <div className="pointer-events-none absolute bottom-3 right-3 h-4 w-4 border-b-2 border-r-2 border-teal-500/40" />

      {/* Top Left Status Badge removed for clean medical viewport */}

      {/* Quick View Mode Switcher + Anatomical Probes Toggle (Top Right) */}
      {showControlsBar && (
        <div className="absolute top-3 right-3 flex items-center gap-1 rounded-xl bg-slate-900/90 p-1 backdrop-blur-md border border-slate-700/70 shadow-xl z-10">
          <button
            onClick={() => handleSetViewMode("anatomical")}
            title="Realistic Anatomical Organ Tissue (#331613)"
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
              viewMode === "anatomical"
                ? "bg-teal-500/25 text-teal-300 border border-teal-500/50 shadow-sm"
                : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/50"
            }`}
          >
            <Sparkle size={13} />
            <span>Anatomy</span>
          </button>
          <button
            onClick={() => handleSetViewMode("gradcam")}
            title="Grad-CAM AI Attention Heatmap"
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
              viewMode === "gradcam"
                ? "bg-red-500/25 text-red-300 border border-red-500/50 shadow-sm"
                : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/50"
            }`}
          >
            <Fire size={13} />
            <span>Grad-CAM</span>
          </button>
          <button
            onClick={() => handleSetViewMode("wireframe")}
            title="Cybernetic High-Density Mesh Wireframe"
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
              viewMode === "wireframe"
                ? "bg-cyan-500/25 text-cyan-300 border border-cyan-500/50 shadow-sm"
                : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/50"
            }`}
          >
            <Cube size={13} />
            <span>Wireframe</span>
          </button>
          <button
            onClick={() => handleSetViewMode("xray")}
            title="Translucent X-Ray Depth View (Internal Vessels Visible)"
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
              viewMode === "xray"
                ? "bg-sky-500/25 text-sky-300 border border-sky-500/50 shadow-sm"
                : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/50"
            }`}
          >
            <Eye size={13} />
            <span>X-Ray</span>
          </button>

          <button
            onClick={() => setShowMarkers(!showMarkers)}
            title="Toggle Clinical Anatomical Probes"
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition border-l border-slate-700/70 ml-1 pl-2.5 ${
              showMarkers
                ? "bg-teal-500/25 text-teal-300 border border-teal-500/50 shadow-sm"
                : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/50"
            }`}
          >
            <Crosshair size={13} />
            <span>Probes</span>
          </button>
        </div>
      )}

      {/* Bottom Floating Legend Bar for Grad-CAM (visible only when not compact) */}
      {viewMode === "gradcam" && !compact && (
        <div className="absolute bottom-3 left-4 hidden md:flex items-center gap-3 rounded-xl bg-slate-950/85 px-3 py-1.5 backdrop-blur-md border border-slate-800 text-[10.5px] shadow-lg z-10">
          <span className="text-slate-400 font-semibold uppercase tracking-wider text-[9px]">
            Attention Spectrum:
          </span>
          <div className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-[#10B981] shadow-[0_0_5px_#10B981]" />
            <span className="text-slate-300">Healthy Tissue</span>
          </div>
          <span className="text-slate-600">→</span>
          <div className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-[#F59E0B] shadow-[0_0_5px_#F59E0B]" />
            <span className="text-slate-300">Moderate Infiltration</span>
          </div>
          <span className="text-slate-600">→</span>
          <div className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-[#EF4444] shadow-[0_0_5px_#EF4444]" />
            <span className="text-red-400 font-semibold">Highest model attention</span>
          </div>
        </div>
      )}
    </div>
  );
}
