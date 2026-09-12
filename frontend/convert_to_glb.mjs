import fs from 'fs';
import * as THREE from 'three';
import { OBJLoader } from './node_modules/three-stdlib/loaders/OBJLoader.js';
import { GLTFExporter } from './node_modules/three-stdlib/exporters/GLTFExporter.js';

const loader = new OBJLoader();

console.log('Loading model_1.obj (Liver Parenchyma)...');
const text1 = fs.readFileSync('public/model_1.obj', 'utf8');
const obj1 = loader.parse(text1);

console.log('Loading model_0.obj (Hepatic Vasculature)...');
const text0 = fs.readFileSync('public/model_0.obj', 'utf8');
const obj0 = loader.parse(text0);

// Root container
const scene = new THREE.Group();
scene.name = "ClinicalLiverModel";

// Extract meshes
let parenchymaMesh = null;
obj1.traverse(child => {
  if (child.isMesh) {
    parenchymaMesh = child;
    child.name = "Liver_Parenchyma";
  }
});

let vasculatureMesh = null;
obj0.traverse(child => {
  if (child.isMesh) {
    vasculatureMesh = child;
    child.name = "Hepatic_Vasculature";
  }
});

if (parenchymaMesh && vasculatureMesh) {
  // Compute normals
  parenchymaMesh.geometry.computeVertexNormals();
  vasculatureMesh.geometry.computeVertexNormals();
  
  // Set materials
  parenchymaMesh.material = new THREE.MeshStandardMaterial({
    name: "Material_Parenchyma",
    color: 0x9333ea,
    roughness: 0.35,
    metalness: 0.1,
    transparent: true,
    opacity: 0.88,
    side: THREE.DoubleSide
  });

  vasculatureMesh.material = new THREE.MeshStandardMaterial({
    name: "Material_Vasculature",
    color: 0xef4444,
    roughness: 0.25,
    metalness: 0.4,
    side: THREE.DoubleSide
  });

  scene.add(parenchymaMesh);
  scene.add(vasculatureMesh);

  console.log('Exporting combined GLB...');
  const exporter = new GLTFExporter();
  exporter.parse(
    scene,
    (gltf) => {
      const buffer = Buffer.from(gltf);
      fs.writeFileSync('public/clinical_liver_combined.glb', buffer);
      console.log(`Successfully exported public/clinical_liver_combined.glb (${(buffer.length / 1024).toFixed(1)} KB)`);
    },
    (error) => {
      console.error('Export error:', error);
    },
    { binary: true }
  );
} else {
  console.error('Failed to find meshes in parsed OBJs');
}
