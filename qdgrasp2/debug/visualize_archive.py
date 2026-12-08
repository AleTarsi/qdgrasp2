"""Show every candidate of a run's archive around the object.

Draws the fingertip point (obj_t_ee, object frame) of each archive entry, coloured by grasping score,
over the object mesh, the grasp box of generate.py and its 3x3x3 regions (the bias grid of Population).
Also draws the mesh's own bounding box (red): the grasp box is that box grown by offset_around_object.

Run: pixi run python qdgrasp2/debug/visualize_archive.py [--run <folder in local_data/>] [--filtered]
"""
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import open3d as o3d
import torch
from matplotlib import colormaps

from qdgrasp2.end_effectors import create_gripper
from qdgrasp2.paths import LOCAL_DATA_DIR, OBJ_MODELS_DIR
from qdgrasp2.utils import get_obj_bounds, get_simulation_params

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from population import Population  # noqa: E402

BIAS_BINS = 3  # regions per axis used by Population.bias_random_mutations


def latest_run() -> str:
    runs = sorted(d for d in os.listdir(LOCAL_DATA_DIR) if os.path.isdir(os.path.join(LOCAL_DATA_DIR, d)))
    if not runs:
        raise FileNotFoundError(f"No runs in {LOCAL_DATA_DIR}")
    return runs[-1]


def load_archive(run_dir: str, filtered: bool) -> tuple[np.ndarray, np.ndarray]:
    """Genomes [obj_t_tool, obj_q_tool, fingers] and grasping scores of every archive entry."""
    name = "archive_filtered.jsonl" if filtered else "archive.jsonl"
    with open(os.path.join(run_dir, name), "r") as f:
        next(f)  # header line
        entries = [json.loads(line) for line in f if line.strip()]
    if not entries:
        raise ValueError(f"{run_dir}/{name} has no entries")
    genomes = np.array([e["genome"] for e in entries], dtype=np.float32)
    scores = np.array([e["grasping_score"] for e in entries], dtype=np.float64)
    return genomes, scores


def fingertips(genomes: np.ndarray, gripper) -> np.ndarray:
    g = torch.from_numpy(genomes)
    return Population.tool_to_ee_translation(g[:, Population.idx_translation()], g[:, Population.idx_quaternion()],
                                             gripper).numpy()


def inside(points: np.ndarray, lo: np.ndarray, hi: np.ndarray, tol: float = 1e-6) -> float:
    return np.all((points >= lo - tol) & (points <= hi + tol), axis=1).mean()


def cell_counts(points: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Points in each of the 3x3x3 regions (points outside go to the nearest edge region)."""
    idx = np.clip(np.floor((points - lo) / (hi - lo) * BIAS_BINS).astype(int), 0, BIAS_BINS - 1)
    flat = idx[:, 0] * BIAS_BINS**2 + idx[:, 1] * BIAS_BINS + idx[:, 2]
    return np.bincount(flat, minlength=BIAS_BINS**3)


def load_object_mesh(object_name: str) -> o3d.geometry.TriangleMesh:
    """Visual mesh in metres, scaled like the simulator does: by the mesh scale in the object's URDF
    (genesis_simulation.py loads the URDF with scale_object=1)."""
    model_dir = os.path.join(OBJ_MODELS_DIR, object_name)
    mesh_el = ET.parse(os.path.join(model_dir, f"{object_name}.urdf")).getroot().find(".//visual/geometry/mesh")
    if mesh_el is None:
        raise ValueError(f"No visual mesh in {object_name}.urdf")
    scale = np.array([float(s) for s in mesh_el.get("scale", "1 1 1").split()])
    mesh = o3d.io.read_triangle_mesh(os.path.join(model_dir, mesh_el.get("filename")))
    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices) * scale)
    return mesh


def box_lines(lo, hi, color):
    box = o3d.geometry.AxisAlignedBoundingBox(lo, hi)
    box.color = color
    return box


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="", help="folder in local_data/ (default: latest run)")
    parser.add_argument("--filtered", action="store_true", help="show archive_filtered.jsonl instead of archive.jsonl")
    args = parser.parse_args()

    run = args.run or latest_run()
    run_dir = os.path.join(LOCAL_DATA_DIR, run)
    info = json.load(open(os.path.join(run_dir, "generation_info.json"), "r"))
    object_name, ee_id = info["object_name"], info["end_effector_id"]
    gripper = create_gripper(ee_id)

    # Same box as generate.py
    mesh_min, mesh_max = get_obj_bounds(object_name)
    offset = get_simulation_params()["offset_around_object"]
    lo = mesh_min - offset
    hi = mesh_max + offset

    genomes, scores = load_archive(run_dir, args.filtered)
    tips = fingertips(genomes, gripper)
    wrists = genomes[:, Population.idx_translation()]

    mesh = load_object_mesh(object_name)
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color((0.8, 0.8, 0.8))
    m_lo, m_hi = mesh.get_min_bound(), mesh.get_max_bound()

    np.set_printoptions(precision=4, suppress=True)
    counts = cell_counts(tips, lo, hi)
    print(f"Run: {run}   object: {object_name}   gripper: {ee_id}")
    print(f"Archive{' (filtered)' if args.filtered else ''}: {len(genomes)} entries, "
          f"score min {scores.min():.3f}  mean {scores.mean():.3f}  max {scores.max():.3f}")
    print(f"  fingertips inside box {inside(tips, lo, hi):.1%}   wrists inside box {inside(wrists, lo, hi):.1%}")
    print(f"  fingertip mean {tips.mean(0)}   27 regions: empty {np.sum(counts == 0)}, max {counts.max()}")
    print(f"\nMesh bounds (m)  min {m_lo}  max {m_hi}  centre {(m_lo + m_hi) / 2}")
    print(f"Grasp box   (m)  min {lo}  max {hi}  centre {(lo + hi) / 2}")
    print(f"Box centre - mesh centre (mm) {((lo + hi) / 2 - (m_lo + m_hi) / 2) * 1000}")

    # Colour by grasping score (dark purple = low, yellow = high)
    span = max(scores.max() - scores.min(), 1e-9)
    colors = colormaps["viridis"]((scores - scores.min()) / span)[:, :3]

    geoms = [mesh]
    cell = (hi - lo) / BIAS_BINS
    for i in range(BIAS_BINS):
        for j in range(BIAS_BINS):
            for k in range(BIAS_BINS):
                c_lo = lo + cell * np.array([i, j, k])
                geoms.append(box_lines(c_lo, c_lo + cell, (0.75, 0.75, 0.75)))
    geoms.append(box_lines(lo, hi, (0.1, 0.1, 0.1)))
    geoms.append(box_lines(m_lo, m_hi, (0.9, 0.1, 0.1)))
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(tips.astype(np.float64)))
    pcd.colors = o3d.utility.Vector3dVector(colors)
    geoms.append(pcd)
    geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.02))  # object frame origin

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=f"Archive candidates: {run}", width=1600, height=900)
    for g in geoms:
        vis.add_geometry(g)
    vis.get_render_option().point_size = 6
    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    main()
