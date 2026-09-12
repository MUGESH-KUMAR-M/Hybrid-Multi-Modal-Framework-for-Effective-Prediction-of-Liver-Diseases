"use client";

import Link from "next/link";
import { Suspense, useMemo, useRef, useState } from "react";
import {
  ArrowLeft,
  Heartbeat,
  Cube,
  Eye,
  Palette,
  CircleNotch,
} from "@phosphor-icons/react";
import { motion, useReducedMotion } from "motion/react";
import { Canvas, useFrame } from "@react-three/fiber";
import { OrbitControls, Environment, Float, Html, MeshDistortMaterial } from "@react-three/drei";
import * as THREE from "three";

/* ═══════════════════════════════════════════════════════════════════
   REALISTIC LIVER GEOMETRY — Multi-lobe anatomical shape
   Uses multiple merged & deformed ellipsoids for lobes
   ═══════════════════════════════════════════════════════════════════ */

function createLiverGeometry(): THREE.BufferGeometry {
  const mergedGeo = new THREE.BufferGeometry();
  const geos: THREE.BufferGeometry[] = [];

  // ── Right lobe (largest) ─────────────────────────
  const rightLobe = new THREE.SphereGeometry(1.4, 64, 64);
  const rightPos = rightLobe.attributes.position;
  for (let i = 0; i < rightPos.count; i++) {
    let x = rightPos.getX(i);
    let y = rightPos.getY(i);
    let z = rightPos.getZ(i);
    // Flatten vertically and stretch horizontally
    x *= 1.3;
    y *= 0.45;
    z *= 1.1;
    // Dome on top, flatter on bottom
    if (y > 0) y *= 1.3;
    else y *= 0.8;
    // Slight organic noise
    const noise = Math.sin(x * 3) * 0.04 + Math.cos(z * 4) * 0.03;
    y += noise;
    rightPos.setXYZ(i, x + 0.2, y, z);
  }
  rightLobe.computeVertexNormals();
  geos.push(rightLobe);

  // ── Left lobe (smaller, triangular) ──────────────
  const leftLobe = new THREE.SphereGeometry(0.9, 48, 48);
  const leftPos = leftLobe.attributes.position;
  for (let i = 0; i < leftPos.count; i++) {
    let x = leftPos.getX(i);
    let y = leftPos.getY(i);
    let z = leftPos.getZ(i);
    // Make it flatter and more triangular
    x *= 1.1;
    y *= 0.35;
    z *= 0.8;
    // Taper toward the left edge
    const taper = 1 - Math.max(0, -x) * 0.4;
    y *= taper;
    z *= taper;
    // Position to left side
    rightPos.setXYZ(i, x, y, z);
    leftPos.setXYZ(i, x - 1.5, y + 0.05, z - 0.1);
  }
  leftLobe.computeVertexNormals();
  geos.push(leftLobe);

  // ── Caudate lobe (small bump on back) ────────────
  const caudateLobe = new THREE.SphereGeometry(0.45, 32, 32);
  const caudatePos = caudateLobe.attributes.position;
  for (let i = 0; i < caudatePos.count; i++) {
    let x = caudatePos.getX(i);
    let y = caudatePos.getY(i);
    let z = caudatePos.getZ(i);
    x *= 0.8;
    y *= 0.5;
    z *= 0.7;
    caudatePos.setXYZ(i, x + 0.3, y - 0.15, z + 1.0);
  }
  caudateLobe.computeVertexNormals();
  geos.push(caudateLobe);

  // ── Quadrate lobe (small bump on front-bottom) ───
  const quadrateLobe = new THREE.SphereGeometry(0.35, 32, 32);
  const quadPos = quadrateLobe.attributes.position;
  for (let i = 0; i < quadPos.count; i++) {
    let x = quadPos.getX(i);
    let y = quadPos.getY(i);
    let z = quadPos.getZ(i);
    x *= 0.7;
    y *= 0.4;
    z *= 0.6;
    quadPos.setXYZ(i, x - 0.5, y - 0.2, z - 0.7);
  }
  quadrateLobe.computeVertexNormals();
  geos.push(quadrateLobe);

  // Merge all geometries
  const merged = mergeGeometriesManual(geos);
  return merged || rightLobe;
}

function mergeGeometriesManual(geos: THREE.BufferGeometry[]): THREE.BufferGeometry {
  // Simple manual merge
  let totalVerts = 0;
  let totalIdx = 0;
  for (const g of geos) {
    totalVerts += g.attributes.position.count;
    totalIdx += g.index ? g.index.count : g.attributes.position.count;
  }

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const indices: number[] = [];
  let vertOffset = 0;
  let idxOffset = 0;

  for (const g of geos) {
    const pos = g.attributes.position;
    const norm = g.attributes.normal;
    for (let i = 0; i < pos.count; i++) {
      positions[(vertOffset + i) * 3] = pos.getX(i);
      positions[(vertOffset + i) * 3 + 1] = pos.getY(i);
      positions[(vertOffset + i) * 3 + 2] = pos.getZ(i);
      if (norm) {
        normals[(vertOffset + i) * 3] = norm.getX(i);
        normals[(vertOffset + i) * 3 + 1] = norm.getY(i);
        normals[(vertOffset + i) * 3 + 2] = norm.getZ(i);
      }
    }
    if (g.index) {
      for (let i = 0; i < g.index.count; i++) {
        indices.push(g.index.getX(i) + vertOffset);
      }
    }
    vertOffset += pos.count;
  }

  const merged = new THREE.BufferGeometry();
  merged.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  merged.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  if (indices.length > 0) {
    merged.setIndex(indices);
  }
  merged.computeVertexNormals();
  return merged;
}

/* ═══════════════════════════════════════════════════════════════════
   LIVER MESH with Grad-CAM heatmap vertex colors
   ═══════════════════════════════════════════════════════════════════ */

function LiverModel({ heatmapIntensity }: { heatmapIntensity: number }) {
  const meshRef = useRef<THREE.Mesh>(null);

  const geometry = useMemo(() => createLiverGeometry(), []);

  // Apply heatmap vertex colors
  useMemo(() => {
    const positions = geometry.attributes.position;
    const colorsArray = new Float32Array(positions.count * 3);

    for (let i = 0; i < positions.count; i++) {
      const x = positions.getX(i);
      const y = positions.getY(i);
      const z = positions.getZ(i);

      // Grad-CAM hotspot centered on right lobe area
      const hotspot1 = Math.exp(
        -(((x - 0.8) ** 2) / 1.2 + ((y - 0.1) ** 2) / 0.4 + ((z - 0.2) ** 2) / 0.8),
      );
      // Secondary hotspot
      const hotspot2 =
        0.5 *
        Math.exp(
          -(((x + 0.5) ** 2) / 0.6 + ((y + 0.1) ** 2) / 0.3 + ((z + 0.3) ** 2) / 0.5),
        );

      const heat = Math.min(1, (hotspot1 + hotspot2) * heatmapIntensity);

      // Liver base color: dark reddish-brown
      const baseR = 0.55;
      const baseG = 0.18;
      const baseB = 0.15;

      // Heatmap: red-brown → orange → yellow-white (hot)
      let r, g, b;
      if (heat < 0.3) {
        // Base liver color
        r = baseR + heat * 0.5;
        g = baseG + heat * 0.1;
        b = baseB - heat * 0.05;
      } else if (heat < 0.6) {
        // Orange-ish
        const t = (heat - 0.3) / 0.3;
        r = 0.7 + t * 0.25;
        g = 0.21 + t * 0.35;
        b = 0.1 - t * 0.05;
      } else {
        // Hot yellow-white
        const t = (heat - 0.6) / 0.4;
        r = 0.95 + t * 0.05;
        g = 0.56 + t * 0.35;
        b = 0.05 + t * 0.2;
      }

      colorsArray[i * 3] = r;
      colorsArray[i * 3 + 1] = g;
      colorsArray[i * 3 + 2] = b;
    }

    geometry.setAttribute("color", new THREE.BufferAttribute(colorsArray, 3));
  }, [geometry, heatmapIntensity]);

  // Slow auto-rotation
  useFrame((_, delta) => {
    if (meshRef.current) {
      meshRef.current.rotation.y += delta * 0.12;
    }
  });

  return (
    <mesh ref={meshRef} geometry={geometry} castShadow receiveShadow>
      <meshPhysicalMaterial
        vertexColors
        roughness={0.4}
        metalness={0.05}
        clearcoat={0.3}
        clearcoatRoughness={0.4}
        transparent
        opacity={0.95}
        side={THREE.DoubleSide}
      />
    </mesh>
  );
}

/* ── Blood vessel tubes ───────────────────────────────────────────── */
function BloodVessels() {
  const vessels = useMemo(() => {
    const curves: { curve: THREE.CatmullRomCurve3; color: string; radius: number }[] = [];

    // Hepatic portal vein (blue)
    const portalPoints = [
      new THREE.Vector3(0.2, -0.7, 0),
      new THREE.Vector3(0.2, -0.3, 0.1),
      new THREE.Vector3(0.1, 0.0, 0.15),
      new THREE.Vector3(0.3, 0.15, 0.05),
    ];
    curves.push({
      curve: new THREE.CatmullRomCurve3(portalPoints),
      color: "#4488cc",
      radius: 0.04,
    });

    // Hepatic artery branch (red)
    const arteryPoints = [
      new THREE.Vector3(0.1, -0.6, 0.2),
      new THREE.Vector3(0.0, -0.2, 0.3),
      new THREE.Vector3(-0.2, 0.05, 0.15),
      new THREE.Vector3(0.5, 0.1, -0.1),
    ];
    curves.push({
      curve: new THREE.CatmullRomCurve3(arteryPoints),
      color: "#cc3333",
      radius: 0.03,
    });

    // Branch 1
    const branch1 = [
      new THREE.Vector3(0.1, 0.0, 0.15),
      new THREE.Vector3(0.6, 0.1, 0.3),
      new THREE.Vector3(1.0, 0.05, 0.15),
    ];
    curves.push({
      curve: new THREE.CatmullRomCurve3(branch1),
      color: "#4488cc",
      radius: 0.025,
    });

    // Branch 2
    const branch2 = [
      new THREE.Vector3(0.1, 0.0, 0.15),
      new THREE.Vector3(-0.4, 0.05, -0.2),
      new THREE.Vector3(-1.0, 0.0, -0.3),
    ];
    curves.push({
      curve: new THREE.CatmullRomCurve3(branch2),
      color: "#cc3333",
      radius: 0.02,
    });

    return curves;
  }, []);

  return (
    <group>
      {vessels.map((v, i) => (
        <mesh key={i}>
          <tubeGeometry args={[v.curve, 24, v.radius, 8, false]} />
          <meshStandardMaterial
            color={v.color}
            roughness={0.5}
            metalness={0.2}
            emissive={v.color}
            emissiveIntensity={0.15}
          />
        </mesh>
      ))}
    </group>
  );
}

/* ── Gallbladder ──────────────────────────────────────────────────── */
function Gallbladder() {
  const geo = useMemo(() => {
    const g = new THREE.SphereGeometry(0.18, 24, 24);
    const pos = g.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      let x = pos.getX(i);
      let y = pos.getY(i);
      let z = pos.getZ(i);
      // Elongate into pear shape
      y *= 2.2;
      x *= 0.7;
      z *= 0.7;
      // Taper bottom
      if (y < 0) {
        const taper = 1 + y * 0.3;
        x *= taper;
        z *= taper;
      }
      pos.setXYZ(i, x, y, z);
    }
    g.computeVertexNormals();
    return g;
  }, []);

  return (
    <mesh geometry={geo} position={[-0.6, -0.45, -0.55]} rotation={[0, 0, 0.2]}>
      <meshPhysicalMaterial
        color="#7ab534"
        roughness={0.35}
        metalness={0.1}
        clearcoat={0.5}
        transparent
        opacity={0.85}
      />
    </mesh>
  );
}

/* ── Floating attention labels ────────────────────────────────────── */
function AttentionMarkers({ visible }: { visible: boolean }) {
  if (!visible) return null;
  const markers = [
    { pos: [0.8, 0.35, 0.3] as [number, number, number], label: "High Attention", intensity: "0.92" },
    { pos: [-0.6, 0.25, -0.2] as [number, number, number], label: "Medium", intensity: "0.54" },
    { pos: [1.2, 0.1, -0.3] as [number, number, number], label: "Focus Region", intensity: "0.78" },
  ];

  return (
    <>
      {markers.map((m, i) => (
        <Float key={i} speed={1.5} floatIntensity={0.15}>
          <mesh position={m.pos}>
            <sphereGeometry args={[0.06, 16, 16]} />
            <meshStandardMaterial
              color="#ff4444"
              emissive="#ff4444"
              emissiveIntensity={0.8}
              transparent
              opacity={0.9}
            />
          </mesh>
          {/* Pulse ring */}
          <mesh position={m.pos} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[0.08, 0.12, 32]} />
            <meshBasicMaterial color="#ff4444" transparent opacity={0.3} side={THREE.DoubleSide} />
          </mesh>
          <Html position={[m.pos[0], m.pos[1] + 0.2, m.pos[2]]} center>
            <div className="pointer-events-none whitespace-nowrap rounded-lg bg-background/90 px-2.5 py-1.5 text-[10px] font-semibold text-foreground backdrop-blur-sm border border-border shadow-lg">
              <span className="text-danger">{m.label}</span>
              <span className="ml-1.5 font-mono text-muted">{m.intensity}</span>
            </div>
          </Html>
        </Float>
      ))}
    </>
  );
}

/* ── Anatomical Labels ────────────────────────────────────────────── */
function AnatomyLabels({ visible }: { visible: boolean }) {
  if (!visible) return null;
  const labels = [
    { pos: [0.8, 0.5, 0] as [number, number, number], text: "Right Lobe" },
    { pos: [-1.2, 0.35, 0] as [number, number, number], text: "Left Lobe" },
    { pos: [0.3, 0.05, 1.1] as [number, number, number], text: "Caudate Lobe" },
    { pos: [-0.6, -0.3, -0.7] as [number, number, number], text: "Gallbladder" },
  ];

  return (
    <>
      {labels.map((l, i) => (
        <Html key={i} position={l.pos} center>
          <div className="pointer-events-none whitespace-nowrap rounded-md bg-accent/10 px-2 py-1 text-[9px] font-medium text-accent border border-accent/20 backdrop-blur-sm">
            {l.text}
          </div>
        </Html>
      ))}
    </>
  );
}

/* ── Loading fallback ─────────────────────────────────────────────── */
function LoadingFallback() {
  return (
    <Html center>
      <div className="flex items-center gap-2 text-accent">
        <CircleNotch size={20} className="animate-spin" />
        <span className="text-sm font-medium">Loading 3D Model...</span>
      </div>
    </Html>
  );
}

/* ═══════════════════════════════════════════════════════════════════ */

export default function Liver3DPage() {
  const reduce = useReducedMotion();
  const [heatmapIntensity, setHeatmapIntensity] = useState(0.7);
  const [showMarkers, setShowMarkers] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showVessels, setShowVessels] = useState(true);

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

      <div className="mx-auto max-w-6xl px-6 py-8">
        {/* Header */}
        <motion.div initial={reduce ? false : { opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="mb-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-accent-muted text-accent">
              <Cube size={20} weight="duotone" />
            </div>
            <div>
              <h1 className="text-2xl font-bold tracking-tight md:text-3xl">3D Liver Visualization</h1>
              <p className="mt-1 text-[13px] text-muted">Anatomical liver model with Grad-CAM attention heatmap overlay</p>
            </div>
          </div>
        </motion.div>

        <div className="grid gap-6 lg:grid-cols-[1fr_280px]">
          {/* 3D Canvas */}
          <motion.div
            initial={reduce ? false : { opacity: 0, scale: 0.98 }}
            animate={{ opacity: 1, scale: 1 }}
            className="panel relative overflow-hidden"
            style={{ height: "580px" }}
          >
            <Canvas
              camera={{ position: [3.5, 2, 3.5], fov: 40 }}
              shadows
              gl={{ antialias: true, alpha: true, toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: 1.2 }}
              style={{ background: "linear-gradient(180deg, #0a0e16, #06080d)" }}
            >
              <ambientLight intensity={0.3} />
              <directionalLight
                position={[5, 5, 5]}
                intensity={1.2}
                castShadow
                shadow-mapSize-width={1024}
                shadow-mapSize-height={1024}
              />
              <directionalLight position={[-3, 3, -3]} intensity={0.4} color="#6688bb" />
              <pointLight position={[0, 3, 0]} intensity={0.5} color="#14b8a6" />
              <pointLight position={[2, -1, 2]} intensity={0.3} color="#ff6644" />

              <Suspense fallback={<LoadingFallback />}>
                <group rotation={[0.1, 0, -0.05]}>
                  <LiverModel heatmapIntensity={heatmapIntensity} />
                  {showVessels && <BloodVessels />}
                  <Gallbladder />
                </group>
                <AttentionMarkers visible={showMarkers} />
                <AnatomyLabels visible={showLabels} />
                <Environment preset="studio" />
              </Suspense>

              <OrbitControls
                enablePan={false}
                enableDamping
                dampingFactor={0.05}
                minDistance={2.5}
                maxDistance={8}
              />

              {/* Ground shadow */}
              <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -1.2, 0]} receiveShadow>
                <planeGeometry args={[10, 10]} />
                <shadowMaterial transparent opacity={0.15} />
              </mesh>
            </Canvas>

            {/* Legend */}
            <div className="absolute bottom-4 left-4 flex items-center gap-3 rounded-xl bg-background/85 px-4 py-2.5 text-[11px] font-medium text-muted backdrop-blur-sm border border-border">
              <div className="flex items-center gap-1.5">
                <div className="h-3 w-3 rounded-full" style={{ background: "#8c2e26" }} />
                <span>Normal</span>
              </div>
              <div className="h-3 w-px bg-border" />
              <div className="flex items-center gap-1.5">
                <div className="h-3 w-3 rounded-full" style={{ background: "#cc6633" }} />
                <span>Medium</span>
              </div>
              <div className="h-3 w-px bg-border" />
              <div className="flex items-center gap-1.5">
                <div className="h-3 w-3 rounded-full" style={{ background: "#ffcc33" }} />
                <span>Hot</span>
              </div>
            </div>

            {/* Corner brackets */}
            <div className="pointer-events-none absolute left-3 top-3 h-5 w-5 border-l-2 border-t-2 border-accent/30 rounded-tl-sm" />
            <div className="pointer-events-none absolute right-3 top-3 h-5 w-5 border-r-2 border-t-2 border-accent/30 rounded-tr-sm" />
            <div className="pointer-events-none absolute bottom-3 left-3 h-5 w-5 border-b-2 border-l-2 border-accent/30 rounded-bl-sm" />
            <div className="pointer-events-none absolute bottom-3 right-3 h-5 w-5 border-b-2 border-r-2 border-accent/30 rounded-br-sm" />
          </motion.div>

          {/* Controls */}
          <div className="space-y-4 lg:sticky lg:top-24 lg:self-start">
            <h2 className="text-sm font-semibold">Controls</h2>

            {/* Heatmap intensity */}
            <div className="panel p-4">
              <div className="flex items-center justify-between text-[12px] font-medium">
                <span className="flex items-center gap-1.5">
                  <Palette size={13} className="text-accent" />
                  Grad-CAM Intensity
                </span>
                <span className="font-mono text-accent">{(heatmapIntensity * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={heatmapIntensity}
                onChange={(e) => setHeatmapIntensity(parseFloat(e.target.value))}
                className="mt-3 w-full cursor-pointer appearance-none bg-transparent [&::-webkit-slider-runnable-track]:h-1.5 [&::-webkit-slider-runnable-track]:rounded-full [&::-webkit-slider-runnable-track]:bg-white/[0.06] [&::-webkit-slider-thumb]:mt-[-5px] [&::-webkit-slider-thumb]:h-4 [&::-webkit-slider-thumb]:w-4 [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-accent [&::-webkit-slider-thumb]:shadow-[0_0_8px_rgba(20,184,166,0.4)]"
              />
            </div>

            {/* Toggles */}
            <div className="panel space-y-3 p-4">
              {[
                { label: "Attention Markers", icon: Eye, state: showMarkers, set: setShowMarkers },
                { label: "Anatomy Labels", icon: Cube, state: showLabels, set: setShowLabels },
                { label: "Blood Vessels", icon: Heartbeat, state: showVessels, set: setShowVessels },
              ].map((t) => (
                <label key={t.label} className="flex cursor-pointer items-center justify-between">
                  <span className="flex items-center gap-1.5 text-[12px] font-medium">
                    <t.icon size={13} className="text-accent" />
                    {t.label}
                  </span>
                  <button
                    onClick={() => t.set(!t.state)}
                    className={`h-5 w-9 rounded-full transition-colors ${t.state ? "bg-accent" : "bg-white/10"}`}
                  >
                    <div className={`h-4 w-4 rounded-full bg-white shadow-sm transition-transform ${t.state ? "translate-x-4" : "translate-x-0.5"}`} />
                  </button>
                </label>
              ))}
            </div>

            {/* Anatomy Info */}
            <div className="panel p-4">
              <h3 className="text-[12px] font-semibold">Anatomy</h3>
              <ul className="mt-2 space-y-2 text-[11px]">
                <li className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ background: "#8c2e26" }} />
                  <span className="text-muted-light">Liver parenchyma (4 lobes)</span>
                </li>
                <li className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ background: "#4488cc" }} />
                  <span className="text-muted-light">Portal vein (blue)</span>
                </li>
                <li className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ background: "#cc3333" }} />
                  <span className="text-muted-light">Hepatic artery (red)</span>
                </li>
                <li className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ background: "#7ab534" }} />
                  <span className="text-muted-light">Gallbladder (green)</span>
                </li>
              </ul>
            </div>

            {/* Controls help */}
            <div className="panel p-4">
              <h3 className="text-[12px] font-semibold">Interaction</h3>
              <ul className="mt-2 space-y-1 text-[11px] text-muted-light">
                <li>🖱️ <strong>Drag</strong> — Rotate 360°</li>
                <li>🔍 <strong>Scroll</strong> — Zoom in/out</li>
                <li>🎨 <strong>Slider</strong> — Adjust heatmap</li>
                <li>👁️ <strong>Toggles</strong> — Show/hide layers</li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
