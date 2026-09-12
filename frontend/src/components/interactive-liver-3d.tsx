"use client";

import React, { Suspense, useMemo, useRef, useState, useEffect } from "react";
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

// Preload the user's exact 3D model
useGLTF.preload("/meshy-model.glb");

export type ViewMode = "anatomical" | "gradcam" | "wireframe" | "xray";

export interface MarkerInfo {
  id: string;
  name: string;
  pos: [number, number, number];
  risk: string;
  description: string;
  color: string;
}

export const CLINICAL_MARKERS: MarkerInfo[] = [
  {
    id: "right-lobe",
    name: "Right Hepatic Lobe",
    pos: [1.35, 0.2, 0.35],
    risk: "98.4% Cirrhosis Activation",
    description: "Segments V–VIII showing micro-nodular parenchymal stiffness",
    color: "#EF4444",
  },
  {
    id: "left-lobe",
    name: "Left Lateral Lobe",
    pos: [-1.3, 0.1, 0.15],
    risk: "64.7% Fatty Infiltration",
    description: "Segments II–III exhibiting moderate diffuse acoustic attenuation",
    color: "#F59E0B",
  },
  {
    id: "caudate-lobe",
    name: "Caudate Lobe (Seg I)",
    pos: [0.15, 0.85, -0.6],
    risk: "Normal Morphology",
    description: "No hypertrophy, regular vein drainage preserved",
    color: "#10B981",
  },
  {
    id: "porta-hepatis",
    name: "Porta Hepatis Bed",
    pos: [-0.05, -0.85, 0.2],
    risk: "Elevated Portal Pressure",
    description: "Main portal vein caliber 13.2mm (upper threshold)",
    color: "#06B6D4",
  },
];

/* ═══════════════════════════════════════════════════════════════════
   HIGH-CONTRAST 256-STEP LOOKUP TABLE (LUT) FOR ZERO-LAG SLIDER
   0% (Low) = Emerald Green & Cyan (Healthy Tissue)
   50% (Mid) = Amber & Golden Orange (Fatty Infiltration)
   100% (High) = Intense Crimson Red (Cirrhosis Fibrosis)
   ═══════════════════════════════════════════════════════════════════ */
const LUT_R = new Float32Array(256);
const LUT_G = new Float32Array(256);
const LUT_B = new Float32Array(256);

for (let i = 0; i < 256; i++) {
  const t = i / 255;
  if (t < 0.25) {
    const k = t / 0.25;
    // Healthy Emerald Green (#10B981) to Cyan (#06B6D4)
    LUT_R[i] = 0.06 * (1 - k) + 0.02 * k;
    LUT_G[i] = 0.72 * (1 - k) + 0.71 * k;
    LUT_B[i] = 0.51 * (1 - k) + 0.83 * k;
  } else if (t < 0.5) {
    const k = (t - 0.25) / 0.25;
    // Cyan to Vibrant Amber (#F59E0B)
    LUT_R[i] = 0.02 * (1 - k) + 0.96 * k;
    LUT_G[i] = 0.71 * (1 - k) + 0.62 * k;
    LUT_B[i] = 0.83 * (1 - k) + 0.04 * k;
  } else if (t < 0.75) {
    const k = (t - 0.5) / 0.25;
    // Amber to Deep Orange (#EA580C)
    LUT_R[i] = 0.96 * (1 - k) + 0.92 * k;
    LUT_G[i] = 0.62 * (1 - k) + 0.35 * k;
    LUT_B[i] = 0.04 * (1 - k) + 0.05 * k;
  } else {
    const k = (t - 0.75) / 0.25;
    // Deep Orange to Burning Crimson Red (#DC2626)
    LUT_R[i] = 0.92 * (1 - k) + 0.88 * k;
    LUT_G[i] = 0.35 * (1 - k) + 0.12 * k;
    LUT_B[i] = 0.05 * (1 - k) + 0.12 * k;
  }
}

/* ═══════════════════════════════════════════════════════════════════
   OPTIMIZED MODEL MESH (Zero-lag vertex coloring & materials)
   ═══════════════════════════════════════════════════════════════════ */
interface ModelMeshProps {
  viewMode: ViewMode;
  heatmapIntensity: number;
  wireframeOverlay: boolean;
  selectedSegment: string | null;
  onSelectSegment?: (segment: string | null) => void;
}

function ModelMesh({
  viewMode,
  heatmapIntensity,
  wireframeOverlay,
}: ModelMeshProps) {
  const groupRef = useRef<THREE.Group>(null);
  const gltf = useGLTF("/meshy-model.glb");

  // Clone scene once
  const clonedScene = useMemo(() => {
    return gltf.scene.clone(true);
  }, [gltf.scene]);

  // One-time geometry initialization: compute vertex normals & precompute base heat spatial field
  useEffect(() => {
    clonedScene.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        mesh.castShadow = false;
        mesh.receiveShadow = false;

        if (!mesh.geometry.attributes.normal || mesh.geometry.attributes.normal.count === 0) {
          mesh.geometry.computeVertexNormals();
        }

        const pos = mesh.geometry.attributes.position;
        const count = pos.count;

        // Initialize vertex colors buffer attribute if not present
        if (!mesh.geometry.attributes.color || mesh.geometry.attributes.color.count !== count) {
          const colorsArray = new Float32Array(count * 3);
          for (let i = 0; i < count; i++) {
            colorsArray[i * 3] = 0.06;
            colorsArray[i * 3 + 1] = 0.72;
            colorsArray[i * 3 + 2] = 0.51;
          }
          mesh.geometry.setAttribute("color", new THREE.BufferAttribute(colorsArray, 3));
        }

        // Precompute spatial heat activation once onto userData
        if (!mesh.geometry.userData.baseHeat) {
          const baseHeat = new Float32Array(count);
          for (let i = 0; i < count; i++) {
            const x = pos.getX(i);
            const y = pos.getY(i);
            const z = pos.getZ(i);

            // Hotspot 1: Right Lobe Cirrhosis (x > 0.1)
            const h1 = Math.exp(
              -(((x - 0.35) ** 2) / 0.18 + ((y - 0.05) ** 2) / 0.12 + ((z - 0.02) ** 2) / 0.15)
            );
            // Hotspot 2: Left Lobe Steatosis (x < -0.1)
            const h2 =
              0.65 *
              Math.exp(
                -(((x + 0.32) ** 2) / 0.14 + ((y + 0.08) ** 2) / 0.09 + ((z + 0.06) ** 2) / 0.12)
              );
            // Hotspot 3: Inferior Border
            const h3 =
              0.45 *
              Math.exp(
                -(((x - 0.05) ** 2) / 0.1 + ((y + 0.25) ** 2) / 0.08 + ((z - 0.12) ** 2) / 0.1)
              );

            baseHeat[i] = Math.min(1.0, h1 + h2 + h3);
          }
          mesh.geometry.userData.baseHeat = baseHeat;
        }
      }
    });
  }, [clonedScene]);

  // Material setup based on viewMode
  useEffect(() => {
    clonedScene.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;

        if (viewMode === "wireframe") {
          mesh.material = new THREE.MeshStandardMaterial({
            wireframe: true,
            color: new THREE.Color("#06B6D4"),
            roughness: 0.3,
            metalness: 0.8,
            emissive: new THREE.Color("#0891B2"),
            emissiveIntensity: 0.4,
          });
        } else if (viewMode === "xray") {
          mesh.material = new THREE.MeshStandardMaterial({
            color: new THREE.Color("#38BDF8"),
            transparent: true,
            opacity: 0.45,
            roughness: 0.15,
            metalness: 0.2,
            side: THREE.DoubleSide,
          });
        } else if (viewMode === "gradcam") {
          mesh.material = new THREE.MeshStandardMaterial({
            color: new THREE.Color(0xffffff), // Must be white so vertexColors are 100% vibrant
            vertexColors: true,
            roughness: 0.35,
            metalness: 0.05,
            side: THREE.DoubleSide,
          });
        } else {
          // Anatomical Organ Tissue Mode
          mesh.material = new THREE.MeshStandardMaterial({
            color: new THREE.Color("#8E2C24"),
            roughness: 0.35,
            metalness: 0.08,
            side: THREE.DoubleSide,
          });
        }
      }
    });
  }, [clonedScene, viewMode]);

  // Real-time instant color update when heatmapIntensity (Risk Slider) or viewMode changes
  useEffect(() => {
    clonedScene.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        const baseHeat = mesh.geometry.userData.baseHeat as Float32Array | undefined;
        const colorsAttr = mesh.geometry.attributes.color as THREE.BufferAttribute | undefined;

        if (baseHeat && colorsAttr) {
          const colors = colorsAttr.array as Float32Array;
          const count = baseHeat.length;

          if (viewMode === "gradcam") {
            for (let i = 0; i < count; i++) {
              // At 0% risk: rawHeat is 0 -> LUT[0] = healthy green
              // At 100% risk: rawHeat scales up -> LUT[255] = fiery red
              const rawHeat = baseHeat[i] * heatmapIntensity;
              const idx = rawHeat <= 0 ? 0 : rawHeat >= 1 ? 255 : (rawHeat * 255) | 0;
              colors[i * 3] = LUT_R[idx];
              colors[i * 3 + 1] = LUT_G[idx];
              colors[i * 3 + 2] = LUT_B[idx];
            }
          } else {
            // Default anatomical color
            for (let i = 0; i < count; i++) {
              colors[i * 3] = 0.58;
              colors[i * 3 + 1] = 0.21;
              colors[i * 3 + 2] = 0.18;
            }
          }
          colorsAttr.needsUpdate = true;
        }
      }
    });
  }, [clonedScene, viewMode, heatmapIntensity]);

  return (
    <group ref={groupRef} dispose={null}>
      <Center>
        <primitive object={clonedScene} scale={1.85} />
      </Center>

      {/* Wireframe Overlay when toggled */}
      {wireframeOverlay && viewMode !== "wireframe" && (
        <Center>
          <primitive object={clonedScene.clone(true)} scale={1.855}>
            <meshBasicMaterial
              attach="material"
              wireframe
              color="#14B8A6"
              transparent
              opacity={0.12}
            />
          </primitive>
        </Center>
      )}
    </group>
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
              {/* Outer pulsing ring */}
              <mesh rotation={[-Math.PI / 2, 0, 0]}>
                <ringGeometry args={[0.03, 0.055, 24]} />
                <meshBasicMaterial
                  color={m.color}
                  transparent
                  opacity={isSelected ? 0.9 : 0.5}
                  side={THREE.DoubleSide}
                />
              </mesh>

              {/* Central glowing node */}
              <mesh>
                <sphereGeometry args={[0.025, 16, 16]} />
                <meshStandardMaterial
                  color={m.color}
                  emissive={m.color}
                  emissiveIntensity={isSelected ? 1.6 : 0.9}
                  roughness={0.2}
                />
              </mesh>

              {/* Minimal numbered beacon pin — does NOT block or cover liver */}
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
                  {/* Pin Dot with Index Number */}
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

                  {/* Tooltip visible only on hover or selection */}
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
            Loading 3D Liver Model
          </p>
        </div>
      </div>
    </Html>
  );
}

/* ═══════════════════════════════════════════════════════════════════
   MAIN EXPORTED 3D VIEWER COMPONENT (Auto-spin totally removed)
   ═══════════════════════════════════════════════════════════════════ */
export interface InteractiveLiver3DProps {
  height?: string | number;
  initialMode?: ViewMode;
  initialHeatmap?: number;
  controlledHeatmap?: number; // External controlled slider (0 to 1)
  showControlsBar?: boolean;
  compact?: boolean;
  defaultAutoRotate?: boolean;
  onSegmentFocus?: (segment: MarkerInfo | null) => void;
}

export function InteractiveLiver3D({
  height = 540,
  initialMode = "gradcam",
  initialHeatmap = 0.85,
  controlledHeatmap,
  showControlsBar = true,
  compact = false,
  onSegmentFocus,
}: InteractiveLiver3DProps) {
  const [mounted, setMounted] = useState(false);
  const [viewMode, setViewMode] = useState<ViewMode>(initialMode);
  const [internalHeatmap, setInternalHeatmap] = useState(initialHeatmap);
  const [wireframeOverlay, setWireframeOverlay] = useState(false);
  // Always default to false so the 3D model is 100% clean and unobstructed
  const [showMarkers, setShowMarkers] = useState(false);
  const [selectedSegment, setSelectedSegment] = useState<string | null>(null);

  // Active heatmap value: prefers controlledHeatmap if provided, otherwise internalHeatmap
  const effectiveHeatmap =
    controlledHeatmap !== undefined ? controlledHeatmap : internalHeatmap;

  useEffect(() => {
    setMounted(true);
  }, []);

  // When risk slider changes controlledHeatmap, immediately switch to gradcam mode so colors are reactive
  useEffect(() => {
    if (controlledHeatmap !== undefined && viewMode !== "gradcam") {
      setViewMode("gradcam");
    }
  }, [controlledHeatmap, viewMode]);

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
        <div className="flex items-center gap-2.5 text-slate-400 text-xs">
          <CircleNotch size={20} className="animate-spin text-teal-400" />
          <span>Initializing 3D WebGL Canvas...</span>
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
        camera={{ position: [2.8, 1.6, 3.2], fov: 42 }}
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
        {/* Lights */}
        <ambientLight intensity={0.65} />
        <directionalLight position={[5, 6, 4]} intensity={1.5} />
        <directionalLight position={[-4, 3, -3]} intensity={0.6} color="#60A5FA" />
        <pointLight position={[0, 4, 1]} intensity={0.8} color="#14B8A6" />
        <pointLight position={[2, -2, 2]} intensity={0.4} color="#F97316" />

        {/* 3D Model with Fallback */}
        <Suspense fallback={<ModelLoaderFallback />}>
          <ModelMesh
            viewMode={viewMode}
            heatmapIntensity={effectiveHeatmap}
            wireframeOverlay={wireframeOverlay}
            selectedSegment={selectedSegment}
            onSelectSegment={handleSelectSegment}
          />
          <ClinicalMarkers
            visible={showMarkers}
            selectedSegment={selectedSegment}
            onSelectSegment={handleSelectSegment}
          />
          <Environment preset="studio" />
        </Suspense>

        {/* Interactive Controls — Rotates ONLY when user clicks and drags */}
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

      {/* Top Left: Grad-CAM Risk Spectrum Indicator */}
      {viewMode === "gradcam" && (
        <div className="absolute top-3 left-3 hidden sm:flex items-center gap-2 rounded-xl bg-slate-950/85 px-3 py-1.5 backdrop-blur-md border border-slate-800 text-[10.5px] shadow-lg">
          <div className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-[#10B981] shadow-[0_0_5px_#10B981]" />
            <span className="text-slate-300 font-medium">Healthy</span>
          </div>
          <span className="text-slate-600">→</span>
          <div className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-[#F59E0B] shadow-[0_0_5px_#F59E0B]" />
            <span className="text-slate-300 font-medium">Steatosis</span>
          </div>
          <span className="text-slate-600">→</span>
          <div className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-[#EF4444] shadow-[0_0_5px_#EF4444]" />
            <span className="text-red-400 font-semibold">Cirrhosis</span>
          </div>
        </div>
      )}

      {/* Quick View Mode Switcher (Top Right) */}
      {showControlsBar && (
        <div className="absolute top-3 right-3 flex items-center gap-1 rounded-xl bg-slate-900/80 p-1 backdrop-blur-md border border-slate-700/60 shadow-lg">
          <button
            onClick={() => setViewMode("anatomical")}
            title="Realistic Anatomical Organ Tissue"
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
              viewMode === "anatomical"
                ? "bg-teal-500/20 text-teal-300 border border-teal-500/40 shadow-sm"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Sparkle size={13} />
            <span>Anatomy</span>
          </button>
          <button
            onClick={() => setViewMode("gradcam")}
            title="Grad-CAM AI Attention Heatmap"
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
              viewMode === "gradcam"
                ? "bg-red-500/20 text-red-300 border border-red-500/40 shadow-sm"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Fire size={13} />
            <span>Grad-CAM</span>
          </button>
          <button
            onClick={() => setViewMode("wireframe")}
            title="Cybernetic High-Density Mesh Wireframe"
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
              viewMode === "wireframe"
                ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Cube size={13} />
            <span>Wireframe</span>
          </button>
          <button
            onClick={() => setViewMode("xray")}
            title="Translucent X-Ray Depth View"
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
              viewMode === "xray"
                ? "bg-sky-500/20 text-sky-300 border border-sky-500/40 shadow-sm"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Eye size={13} />
            <span>X-Ray</span>
          </button>
        </div>
      )}

      {/* Bottom Floating Interactive Tools Toolbar (Auto-Spin Totally Removed) */}
      {showControlsBar && (
        <div className="absolute bottom-3 left-1/2 -translate-x-1/2 flex items-center gap-2 rounded-2xl bg-[#090D18]/90 px-3.5 py-1.5 backdrop-blur-md border border-[#1E293B] shadow-2xl z-10">
          {/* Markers Toggle */}
          <button
            onClick={() => setShowMarkers(!showMarkers)}
            title="Toggle Clinical Anatomical Probes"
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
              showMarkers
                ? "bg-teal-500/20 text-teal-300 border border-teal-500/30"
                : "bg-slate-800/80 text-slate-400 hover:text-slate-200"
            }`}
          >
            <Crosshair size={12} />
            <span>Probes</span>
          </button>

          {/* Wireframe Overlay Toggle */}
          <button
            onClick={() => setWireframeOverlay(!wireframeOverlay)}
            title="Toggle Topographic Grid Overlay"
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
              wireframeOverlay
                ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/30"
                : "bg-slate-800/80 text-slate-400 hover:text-slate-200"
            }`}
          >
            <Cube size={12} />
            <span>Mesh Rim</span>
          </button>

          {/* Heatmap Slider (visible when in Grad-CAM mode and not externally controlled) */}
          {viewMode === "gradcam" && controlledHeatmap === undefined && (
            <div className="flex items-center gap-2 pl-2 border-l border-slate-700/60">
              <span className="text-[10px] text-slate-400 font-medium whitespace-nowrap">
                Heat: {Math.round(internalHeatmap * 100)}%
              </span>
              <input
                type="range"
                min="0.0"
                max="1.5"
                step="0.05"
                value={internalHeatmap}
                onChange={(e) => setInternalHeatmap(parseFloat(e.target.value))}
                className="w-16 h-1 cursor-pointer accent-red-500"
              />
            </div>
          )}
        </div>
      )}

      {/* Interaction Hint (Bottom Right) */}
      <div className="absolute bottom-3 right-4 hidden sm:flex items-center gap-2 text-[10px] text-slate-400 bg-slate-900/70 px-2.5 py-1 rounded-lg border border-slate-800/60 pointer-events-none">
        <span>🖱️ Drag to Rotate</span>
        <span>•</span>
        <span>🔍 Scroll to Zoom</span>
      </div>
    </div>
  );
}
