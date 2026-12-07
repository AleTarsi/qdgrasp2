#!/usr/bin/env python3
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import os 
import numpy as np
from archive import Archive
import pdb

from qdgrasp2.paths import LOCAL_DATA_DIR
from qdgrasp2.end_effectors import get_gripper_class

def save_archive_data(
    jsonl_path: str,
    output_json_path: str,
    label: str,
    end_effector_id: str):
        
    records = Archive.load_archive(run_name=os.path.basename(os.path.dirname(jsonl_path)))
    genomes = records[2]
    fitnesses = records[3]
    grasp_modes = records[5].reshape(-1)

    def record_to_grasp_pose(genome : List[float], fitness: float, grasp_mode: int) -> List[float]:

        g = genome
        # Finger joints in the archive order (Allegro: thumb first, see Gripper.finger_qpos_to_archive_order),
        # which is the order the tools reading this export expect: do not convert back to joint_names order here.
        q_fingers = g[7:].tolist()
        # pdb.set_trace()
        q_fingers = get_gripper_class(end_effector_id).export_finger_qpos(q_fingers)  # e.g. Franka: one opening value

        # genome: [t_x, t_y, t_z, q_w, q_x, q_y, q_z, ...]
        return [g[0], g[1], g[2], g[4], g[5], g[6], g[3], fitness, 0.0, int(grasp_mode)] + q_fingers  # Add the rest of the genome (finger joint angles)

    # pdb.set_trace()
    pose_data = [record_to_grasp_pose(genome, fitness, grasp_mode) for genome, fitness, grasp_mode in zip(genomes, fitnesses, grasp_modes)]
    ind_ids = list(range(len(genomes)))
    
    data = {
        "robot": f"{end_effector_id}",
        "object": f"{label}",
        "metadata": {
            "run_folder": "qdgrasp2",
        },
        "object_state": {
            "pose_xyz": [0.0, 0.0, 0.0],
            "orient_xyzw": [0.0, 0.0, 0.0, 1.0],
        },
        "mesh_properties": {
            "mass_center": [0.0, 0.0, 0.0],
        },
        "6dof_pose_labels": [
            "pose_x",
            "pose_y",
            "pose_z",
            "orient_x",
            "orient_y",
            "orient_z",
            "orient_w",
            "p_transfert",
            "p_deployment",
            "grasp_mode",
            "q_fingers"
        ],
        "6dof_pose_data": pose_data,
        "ind_ids": ind_ids,
    }

    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

    return data

def export_run(run: str = "") -> str:
    """Export the filtered archive of a run (folder name or path in local_data/; latest if empty) to
    local_data/<run>/<object>.json, next to the run's other outputs, and return that path."""
    run_name = Archive.resolve_run_name(run)
    run_dir = os.path.join(LOCAL_DATA_DIR, run_name)
    
    data = json.load(open(os.path.join(run_dir, "generation_info.json"), "r"))
    label = data["object_name"]
    end_effector_id = data["end_effector_id"]
    output_json_path = os.path.join(run_dir, f"{label}.json")

    save_archive_data(
        jsonl_path=os.path.join(run_dir, "archive_filtered.jsonl"),
        output_json_path=output_json_path,
        label=label,
        end_effector_id=end_effector_id
    )
    print(f"Exported run {run_name} to {output_json_path}")
    return output_json_path


def main():
    from argparse import ArgumentParser
    parser = ArgumentParser(description="Export a run's filtered archive to local_data/<run>/<object>.json.")
    parser.add_argument("--run", type=str, default="", help="Run folder name or path in local_data/. Default: the latest run.")
    args = parser.parse_args()
    export_run(args.run)
    
if __name__ == "__main__":
    main()