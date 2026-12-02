import os
import json
import numpy as np
from skimage.measure import marching_cubes
from scipy.ndimage import gaussian_filter

def create_anatomical_liver(resolution=100):
    """
    Constructs a true anatomical human liver volume using implicit surface blending
    and extracts a clean, organic, multi-lobe 3D mesh via Marching Cubes.
    """
    x = np.linspace(-2.2, 2.2, resolution)
    y = np.linspace(-1.5, 1.5, resolution)
    z = np.linspace(-1.8, 1.8, resolution)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    # 1. Right Lobe (Anatomically largest ~5/6th of liver, vaulted dome)
    # Center slightly to right (x > 0), thick vertically and anteroposteriorly
    # Vaulted convex dome at top (y > 0), flatter/concave inferiorly (y < 0)
    rx = (X - 0.45) / 1.35
    ry = np.where(Y > 0, Y / 0.85, Y / 0.65)
    rz = Z / 1.15
    # Add slight anterior tilt
    rz_tilted = rz + 0.15 * ry
    right_lobe = (rx**2 + ry**2 + rz_tilted**2)

    # 2. Left Lobe (Smaller triangular wedge, tapering toward -X)
    # Flattened superior-inferiorly and tapering to a sharp edge at left
    taper_x = np.maximum(0.2, 1.0 + (X + 0.5) * 0.45)
    lx = (X + 0.85) / 0.95
    ly = Y / (0.45 * taper_x)
    lz = (Z + 0.1) / (0.75 * taper_x)
    left_lobe = (lx**2 + ly**2 + lz**2)

    # 3. Caudate Lobe (Posterior, superior between IVC and left lobe)
    cx = (X - 0.15) / 0.4
    cy = (Y - 0.1) / 0.35
    cz = (Z - 0.75) / 0.45
    caudate_lobe = (cx**2 + cy**2 + cz**2)

    # 4. Quadrate Lobe (Visceral surface, between gallbladder and ligamentum teres)
    qx = (X + 0.1) / 0.35
    qy = (Y + 0.35) / 0.3
    qz = (Z - 0.3) / 0.4
    quadrate_lobe = (qx**2 + qy**2 + qz**2)

    # Smooth union of lobes using soft minimum (metaball blend)
    def smin(a, b, k=0.35):
        h = np.maximum(k - np.abs(a - b), 0.0) / k
        return np.minimum(a, b) - h * h * k * (1.0 / 4.0)

    vol = smin(right_lobe, left_lobe, k=0.4)
    vol = smin(vol, caudate_lobe, k=0.3)
    vol = smin(vol, quadrate_lobe, k=0.25)

    # 5. Anatomical Impressions (carving out gastric & renal concavities on visceral surface)
    # Gastric impression (stomach carving into left lobe inferior surface)
    gastric_x = (X + 0.6) / 0.6
    gastric_y = (Y + 0.5) / 0.4
    gastric_z = (Z + 0.1) / 0.5
    gastric_indent = np.exp(-(gastric_x**2 + gastric_y**2 + gastric_z**2))
    vol = vol + 0.45 * gastric_indent

    # Falciform fissure (vertical notch separating left and right lobes)
    fissure = np.exp(-((X + 0.05) / 0.15)**2 - (Z + 0.6)**2) * np.maximum(0, Y + 0.5)
    vol = vol + 0.25 * fissure

    # Gallbladder fossa indentation on inferior right lobe
    gb_x = (X - 0.3) / 0.25
    gb_y = (Y + 0.45) / 0.25
    gb_z = (Z + 0.2) / 0.35
    gb_indent = np.exp(-(gb_x**2 + gb_y**2 + gb_z**2))
    vol = vol + 0.3 * gb_indent

    # Apply organic spatial smoothing
    vol = gaussian_filter(vol, sigma=1.2)

    # Extract isosurface using Marching Cubes at threshold = 1.0
    verts, faces, normals, values = marching_cubes(vol, level=1.0, spacing=(
        (x[-1] - x[0]) / (resolution - 1),
        (y[-1] - y[0]) / (resolution - 1),
        (z[-1] - z[0]) / (resolution - 1)
    ))

    # Center vertices
    verts[:, 0] += x[0]
    verts[:, 1] += y[0]
    verts[:, 2] += z[0]

    # Normalize scale: fit in a comfortable viewing box ~[-1.8, 1.8]
    max_extent = np.max(np.abs(verts))
    verts = verts / max_extent * 1.8

    # Recalculate smooth face-weighted vertex normals
    print(f"Extracted Anatomical Liver: {len(verts)} vertices, {len(faces)} faces")
    return verts, faces, normals

def export_model_files(verts, faces, normals, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Export JSON for instant zero-dependency Three.js BufferGeometry
    json_path = os.path.join(out_dir, "liver_anatomy.json")
    mesh_data = {
        "vertices": [round(float(v), 4) for v in verts.flatten()],
        "normals": [round(float(n), 4) for n in normals.flatten()],
        "indices": [int(idx) for idx in faces.flatten()],
        "vertexCount": len(verts),
        "faceCount": len(faces)
    }
    with open(json_path, "w") as f:
        json.dump(mesh_data, f)
    print(f"Saved {json_path} ({os.path.getsize(json_path) / 1024:.1f} KB)")

    # 2. Export standard Wavefront OBJ
    obj_path = os.path.join(out_dir, "liver_anatomy.obj")
    with open(obj_path, "w") as f:
        f.write("# CMCHT-XAI Anatomical Human Liver 3D Model\n")
        f.write(f"# Vertices: {len(verts)}, Faces: {len(faces)}\n")
        for v in verts:
            f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for n in normals:
            f.write(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n")
        for face in faces:
            f.write(f"f {face[0]+1}//{face[0]+1} {face[1]+1}//{face[1]+1} {face[2]+1}//{face[2]+1}\n")
    print(f"Saved {obj_path} ({os.path.getsize(obj_path) / 1024:.1f} KB)")

if __name__ == "__main__":
    out_directory = os.path.abspath("e:/Hybrid-Multi-Modal-Framework-for-Effective-Prediction-of-Liver-Diseases/frontend/public/models")
    verts, faces, normals = create_anatomical_liver(resolution=90)
    export_model_files(verts, faces, normals, out_directory)
