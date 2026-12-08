"""Prepare an object model in OBJ_MODELS_DIR/<label>/ (by default assets/object_data/models/) for simulation.

From the mesh CAD_DIR/<label>/<label>.<ext>, this script:
  1. aligns the mesh with its principal axes and centers it on its center of mass (a backup of the original is kept),
  2. scales it to millimeters if it looks like it is in meters,
  3. writes the mesh in the other formats (.ply, .obj, .stl),
  4. writes <label>_info.yaml (size, mass, symmetries; in meters),
  5. decomposes the mesh into convex parts (collision_parts/, <label>_collision.obj) and writes <label>.urdf.

Usage:
    pixi run add_object <label> [<label> ...] [--ext {ply,obj,stl}] [--no-preprocess]
"""
import argparse
import os

import coacd
import numpy as np
import trimesh
from ruamel.yaml import YAML
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from qdgrasp2.paths import OBJ_MODELS_DIR as CAD_DIR

MESH_EXTENSIONS = ["ply", "obj", "stl"]
DENSITY = 5000.0  # kg/m^3, used for mass and inertia
MM_TO_M = 0.001


def H_from_Rt(R: np.ndarray, t: np.ndarray = np.zeros(3)) -> np.ndarray:
    """4x4 transform from a rotation and a translation. Defined here: importing qdgrasp2.utils loads torch,
    which crashes (segmentation fault) when loaded after coacd."""
    H = np.eye(4)
    H[:3, :3] = R
    H[:3, 3] = t
    return H


def load_mesh(path: str) -> trimesh.Trimesh:
    return trimesh.load(path, force="mesh")


# ------------------------- Mesh preprocessing -------------------------
def preprocess_mesh(mesh_path: str):
    """Align the mesh with its principal axes and center it on its center of mass, in place.
    The original mesh is saved once as <label>_backup.<ext>."""
    root, ext = os.path.splitext(mesh_path)
    backup_path = f"{root}_backup{ext}"
    mesh = load_mesh(mesh_path)
    if not os.path.exists(backup_path):
        mesh.export(backup_path)
    mesh.apply_transform(mesh.principal_inertia_transform)
    mesh.apply_translation(-mesh.center_mass)
    mesh.export(mesh_path)


def ensure_millimeters(mesh_path: str):
    """Scale the mesh from meters to millimeters if it is smaller than 1 unit, in place."""
    mesh = load_mesh(mesh_path)
    if mesh.extents.max() < 1.0:
        print(f"Mesh extents {mesh.extents} look like meters: scaling to millimeters")
        mesh.apply_scale(1000.0)
        mesh.export(mesh_path)


def convert_mesh_format(input_path: str, output_path: str):
    load_mesh(input_path).export(output_path)


# ------------------------- Symmetries -------------------------
def is_symmetric(points: np.ndarray, tree: cKDTree, axis: str, angle: float, tol: float) -> bool:
    """True if rotating the points by `angle` about `axis` maps them onto the surface (mean distance < tol)."""
    R = Rotation.from_euler(axis, angle).as_matrix()
    distances, _ = tree.query(points @ R.T, workers=-1)
    mean_dist = distances.mean()
    print(f"  {axis} {np.rad2deg(angle):5.1f}deg: mean distance {mean_dist:.5f} m (tol {tol}) "
          f"-> {'symmetric' if mean_dist < tol else 'no'}")
    return mean_dist < tol


def get_symmetries(mesh: trimesh.Trimesh, n_points: int = 20000, tol: float = 2e-3, step_deg: int = 30) -> dict:
    """Rotational symmetries about the mesh axes (the mesh must be centered on the origin, in meters).

    An axis is continuous if every tested angle is a symmetry. The discrete symmetries are the 4x4 transforms
    of the other symmetric rotations, without the identity and without duplicates."""
    points, _ = trimesh.sample.sample_surface(mesh, n_points, seed=0)
    tree = cKDTree(points)
    angles = np.deg2rad(np.arange(step_deg, 360, step_deg))

    continuous = {}
    rotations = []
    for axis in ["x", "y", "z"]:
        sym_angles = [a for a in angles if is_symmetric(points, tree, axis, a, tol)]
        continuous[axis] = len(sym_angles) == len(angles)
        if not continuous[axis]:
            rotations += [Rotation.from_euler(axis, a).as_matrix() for a in sym_angles]

    discrete = []
    for R in rotations:
        if not any(np.allclose(R, np.array(H)[:3, :3], atol=1e-6) for H in discrete):
            discrete.append((np.round(H_from_Rt(R), 5) + 0.0).tolist())  # + 0.0 turns -0.0 into 0.0
    return {"discrete": discrete, "continuous": continuous}


# ------------------------- Model info -------------------------
def compute_obj_info(mesh_path: str) -> dict:
    """Size, mass and symmetries of the mesh (millimeters), in meters and kilograms."""
    mesh = load_mesh(mesh_path)
    mesh.apply_scale(MM_TO_M)
    mesh.density = DENSITY
    return {
        "diameter": float(mesh.extents.max()),
        "centroid": mesh.centroid.tolist(),
        "center_mass": mesh.center_mass.tolist(),
        "density": DENSITY,
        "mass": float(mesh.mass),
        "num_vertices": len(mesh.vertices),
        "num_faces": len(mesh.faces),
        "size_x": float(mesh.extents[0]),
        "size_y": float(mesh.extents[1]),
        "size_z": float(mesh.extents[2]),
        "symmetries": get_symmetries(mesh),
    }


def write_model_info(mesh_path: str) -> dict:
    info = compute_obj_info(mesh_path)
    info_path = f"{os.path.splitext(mesh_path)[0]}_info.yaml"
    yaml = YAML()
    yaml.default_flow_style = None  # lists inline, mappings in block style
    with open(info_path, "w") as f:
        yaml.dump(info, f)
    print(f"Wrote {info_path}")
    return info


# ------------------------- Collision mesh and URDF -------------------------
def convexify_mesh(mesh_path: str, output_path: str, extension: str = "obj", max_convex_hull: int = 16) -> int:
    """Decompose the mesh into convex parts with CoACD.
    Writes each part to collision_parts/part_<i>.<extension> and all of them, colored, to output_path.
    Returns the number of parts."""
    mesh = load_mesh(mesh_path)
    parts_dir = os.path.join(os.path.dirname(output_path), "collision_parts")
    os.makedirs(parts_dir, exist_ok=True)
    for old in os.listdir(parts_dir):
        if old.startswith("part_"):
            os.remove(os.path.join(parts_dir, old))

    parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), max_convex_hull=max_convex_hull)
    rng = np.random.default_rng(0)
    mesh_parts = []
    for i, (vs, fs) in enumerate(parts):
        part = trimesh.Trimesh(vs, fs)
        part.export(os.path.join(parts_dir, f"part_{i}.{extension}"))
        part.visual.vertex_colors = np.append(rng.integers(0, 256, 3), 255).astype(np.uint8)
        mesh_parts.append(part)

    trimesh.util.concatenate(mesh_parts).export(output_path)
    print(f"Wrote {len(mesh_parts)} convex parts to {parts_dir} and {output_path}")
    return len(mesh_parts)


def format_float(x: float, precision: int = 3) -> str:
    return f"{x:.{precision}f}"


def format_collision_urdf(n_parts: int, scale: float, extension: str) -> str:
    s = format_float(scale)
    return "".join(f"""
            <collision>
                <origin rpy="0 0 0" xyz="0 0 0" />
                <geometry>
                    <mesh filename="collision_parts/part_{i}.{extension}" scale="{s} {s} {s}" />
                </geometry>
            </collision>""" for i in range(n_parts))


def format_urdf(label: str, extension: str, n_parts: int, scale: float, mass: float, inertia: np.ndarray) -> str:
    s = format_float(scale)
    ixx, iyy, izz = inertia[0, 0], inertia[1, 1], inertia[2, 2]
    ixy, ixz, iyz = inertia[0, 1], inertia[0, 2], inertia[1, 2]
    return f"""<?xml version="1.0"?>
<robot name="{label}">
    <link name="object_link">
        <visual>
            <origin rpy="0 0 0" xyz="0 0 0" />
            <geometry>
                <mesh filename="{label}.{extension}" scale="{s} {s} {s}" />
            </geometry>
        </visual>{format_collision_urdf(n_parts, scale, extension)}
        <inertial>
            <origin rpy="0 0 0" xyz="0 0 0" />
            <mass value="{format_float(mass, 9)}" />
            <inertia
                ixx="{format_float(ixx, 9)}"
                ixy="{format_float(ixy, 9)}"
                ixz="{format_float(ixz, 9)}"
                iyy="{format_float(iyy, 9)}"
                iyz="{format_float(iyz, 9)}"
                izz="{format_float(izz, 9)}" />
        </inertial>
    </link>
    <link name="world"/>
    <joint name="obj_joint" type="floating">
        <parent link="world"/>
        <child link="object_link"/>
        <origin rpy="0 0 0" xyz="0 0 0"/>
    </joint>
</robot>
"""


def create_urdf(mesh_path: str, n_parts: int, extension: str = "obj"):
    """Write <label>.urdf next to the mesh (millimeters), with the visual mesh, the collision parts and the inertia."""
    mesh = load_mesh(mesh_path)
    if np.any(mesh.extents < 1.0):
        raise ValueError(f"Mesh extents {mesh.extents} are too small: the mesh must be in millimeters")
    mesh.apply_scale(MM_TO_M)
    mesh.density = DENSITY

    label = os.path.splitext(os.path.basename(mesh_path))[0]
    urdf_path = os.path.join(os.path.dirname(mesh_path), f"{label}.urdf")
    with open(urdf_path, "w") as f:
        f.write(format_urdf(label, extension, n_parts, MM_TO_M, mesh.mass, mesh.moment_inertia))
    print(f"Wrote {urdf_path}")


# ------------------------- CLI -------------------------
def find_source_mesh(label: str, ext: str | None) -> tuple[str, str]:
    """Path and extension of CAD_DIR/<label>/<label>.<ext>. Without ext, the folder must hold exactly one format."""
    folder = os.path.join(CAD_DIR, label)
    if ext is None:
        found = [e for e in MESH_EXTENSIONS if os.path.exists(os.path.join(folder, f"{label}.{e}"))]
        if len(found) != 1:
            raise ValueError(f"Found {found or 'no'} meshes {label}.{{{','.join(MESH_EXTENSIONS)}}} in {folder}: "
                             f"{'pass --ext to choose the source' if found else 'add the mesh first'}")
        ext = found[0]
    mesh_path = os.path.join(folder, f"{label}.{ext}")
    if not os.path.exists(mesh_path):
        raise FileNotFoundError(f"Mesh not found: {mesh_path}")
    return mesh_path, ext


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", nargs="+", help="object folder(s) in CAD_DIR")
    parser.add_argument("--ext", choices=MESH_EXTENSIONS,
                        help="format of the source mesh <label>.<ext>; needed only if the folder has several formats")
    parser.add_argument("--no-preprocess", action="store_true",
                        help="keep the mesh frame (no principal-axes alignment and centering)")
    args = parser.parse_args()

    for label in args.labels:
        print(f"Processing object: {label}")
        mesh_path, ext = find_source_mesh(label, args.ext)
        print(f"Source mesh: {mesh_path}")

        if not args.no_preprocess:
            preprocess_mesh(mesh_path)
        ensure_millimeters(mesh_path)

        root = os.path.splitext(mesh_path)[0]
        for other_ext in MESH_EXTENSIONS:
            if other_ext != ext:
                convert_mesh_format(mesh_path, f"{root}.{other_ext}")

        write_model_info(mesh_path)

        n_parts = convexify_mesh(mesh_path, f"{root}_collision.obj", "obj")
        create_urdf(mesh_path, n_parts, "obj")


if __name__ == "__main__":
    main()
