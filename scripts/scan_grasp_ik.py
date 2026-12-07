"""Check archived grasps on the full robot at one sampled object pose."""

import argparse
from itertools import cycle
import json
from pathlib import Path
from time import monotonic, sleep

import genesis as gs
from genesis.ext.pyrender.constants import TextAlign
import numpy as np
import torch

from archive import Archive
from genesis_simulation import Genesis_simulation
from qdgrasp2.device import DEVICE
from qdgrasp2.paths import LOCAL_DATA_DIR
from qdgrasp2.quaternions import quat_mult_torch, quat_rotate_torch
from qdgrasp2.utils import get_qd_params


def scan_grasp_ik(run="", seed=None, position_radius=0.05, viewer=False):
    """Scan all archive elites at one pose and rank them by grasp plus IK quality."""
    if not np.isfinite(position_radius) or position_radius < 0:
        raise ValueError("Position radius must be finite and nonnegative.")

    info, run_name = Archive.get_archive_info(run)
    _, ids, genomes, scores, modes, _, _, _, _ = Archive.load_archive(run_name, filtered=False)
    modes = modes.reshape(-1)
    params = get_qd_params()
    rng = np.random.default_rng(seed)
    sampled_position = np.asarray(info["w_t_obj"]) + rng.uniform(-position_radius, position_radius, 3)
    sampled_quaternion = rng.normal(size=4)
    sampled_quaternion /= np.linalg.norm(sampled_quaternion)
    reachable = []

    simulator = None
    try:
        if len(ids) or viewer:
            end_effector_id = info.get("end_effector_id", params["end_effector_id"])
            robot_id = info.get("robot_id", params["robot_id"])
            simulator = Genesis_simulation(end_effector_id, robot_id)
            batch_size = max(1, min(256, len(ids)))
            simulator.build_scene(
                pop_size=batch_size,
                w_t_obj=tuple(sampled_position),
                w_q_obj=tuple(sampled_quaternion),
                scale_object=1,
                render_mode=viewer,
                object_name=info["object_name"],
                end_effector_id=end_effector_id,
                obj_vis_mode=simulator.sim_params["vis_object_collision"],
                robot_vis_mode=simulator.sim_params["vis_robot_collision"],
                contact_vis=False,
                rendered_envs_idx=[0] if viewer else None,
                # Keep the one displayed environment at the camera's origin.
                center_envs_at_origin=not viewer,
            )
            arm_dofs = simulator.get_robot_joints_idx()
            lower, upper = simulator.robot.get_dofs_limit(arm_dofs)
            midpoint_qpos = simulator.robot.get_qpos().clone()
            midpoint_qpos[:, arm_dofs] = (lower + upper) / 2
            half_range = ((upper - lower) / 2).expand_as(midpoint_qpos[:, arm_dofs])
            obj_position = torch.as_tensor(sampled_position, device=DEVICE, dtype=torch.float32)
            obj_quaternion = torch.as_tensor(sampled_quaternion, device=DEVICE, dtype=torch.float32)
            for start in range(0, len(ids), batch_size):
                poses = torch.as_tensor(genomes[start:start + batch_size, :7], device=DEVICE, dtype=torch.float32)
                rotations = obj_quaternion.expand(len(poses), -1)
                positions = obj_position + quat_rotate_torch(rotations, poses[:, :3])
                quaternions = quat_mult_torch(rotations, poses[:, 3:7])
                configurations, errors = simulator.ik(
                    positions, quaternions, np.arange(len(poses)), arm_dofs,
                    init_qpos=midpoint_qpos[:len(poses)],
                )
                valid = (errors[:, :3].norm(dim=1) < 5e-4) & (errors[:, 3:6].norm(dim=1) < 5e-3)
                arm_configurations = configurations[:, arm_dofs]
                normalized_joints = (arm_configurations - midpoint_qpos[:len(poses), arm_dofs]) / half_range[:len(poses)]
                ik_quality = (1 - normalized_joints.abs().amax(dim=1)).clamp(0, 1).cpu().tolist()
                arm_configurations = arm_configurations.cpu().tolist()
                for index in valid.nonzero(as_tuple=True)[0].cpu().tolist():
                    row = start + index
                    grasp_quality = float(scores[row])
                    reachable.append({
                        "id": int(ids[row]),
                        "grasping_score": grasp_quality,
                        "ik_quality": ik_quality[index],
                        "total_quality": grasp_quality + ik_quality[index],
                        "grasp_mode": int(modes[row]),
                        "target_position": positions[index].cpu().tolist(),
                        "target_quaternion_wxyz": quaternions[index].cpu().tolist(),
                        "arm_joint_positions": arm_configurations[index],
                        "finger_joint_positions": genomes[row, 7:].tolist(),
                    })
        reachable.sort(key=lambda result: result["total_quality"], reverse=True)
        output = Path(LOCAL_DATA_DIR) / run_name / "ik_scan.json"
        output.write_text(json.dumps({
            "object_position": sampled_position.tolist(),
            "object_quaternion_wxyz": sampled_quaternion.tolist(),
            "tested": len(ids),
            "reachable": len(reachable),
            "grasps": reachable,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"IK found {len(reachable)}/{len(ids)} endpoint solutions. Results: {output}", flush=True)

        if viewer and simulator.scene.viewer.is_alive():
            scene_viewer = simulator.scene.viewer
            # Genesis exposes screen captions through its Pyrender viewer.
            viewer_flags = scene_viewer._pyrender_viewer.viewer_flags
            joint_indices = arm_dofs + simulator.get_end_effector_joints_idx()
            playback = cycle(enumerate(reachable, start=1))
            next_change = 0.0
            print("Close the viewer to exit.", flush=True)
            while scene_viewer.is_alive():
                if reachable and monotonic() >= next_change:
                    number, grasp = next(playback)
                    joint_positions = grasp["arm_joint_positions"] + grasp["finger_joint_positions"]
                    simulator.robot.set_dofs_position([joint_positions], joint_indices, envs_idx=[0])
                    caption = (
                        f"Grasp {number}/{len(reachable)}   |   ID {grasp['id']}"
                        f"   |   Total {grasp['total_quality']:.4f}"
                        f"   |   Grasp quality {grasp['grasping_score']:.4f}"
                        f"   |   IK quality {grasp['ik_quality']:.4f}"
                    )
                    with scene_viewer.lock:
                        viewer_flags["caption"] = [{
                            "text": caption,
                            "location": TextAlign.TOP_CENTER,
                            "font_name": "OpenSans-Regular",
                            "font_pt": 18,
                            "color": (1.0, 1.0, 1.0, 1.0),
                            "scale": 1.0,
                        }]
                    scene_viewer.update(force=True)
                    next_change = monotonic() + 2.0
                    print(caption, flush=True)
                scene_viewer.update()
                sleep(0.03)
    finally:
        if simulator is not None:
            gs.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="", help="Run folder. Defaults to the latest run.")
    parser.add_argument("--seed", type=int, help="Random seed for the sampled object pose.")
    parser.add_argument("--position-radius", type=float, default=0.05,
                        help="Maximum translation offset per axis in meters.")
    parser.add_argument("--viewer", action="store_true", help="Cycle through reachable grasps every two seconds.")
    args = parser.parse_args()
    scan_grasp_ik(args.run, args.seed, args.position_radius, args.viewer)
