#!/usr/bin/env python3

import pdb

import numpy as np
import torch
import json
from tqdm import tqdm
import os
from pathlib import Path
import matplotlib.pyplot as plt
from ruamel.yaml import YAML
from qdgrasp2.utils import get_end_effector_params, get_qd_params, get_simulation_params, quat_to_R, ruamel_list_format, R_to_quat
from genesis_simulation import Genesis_simulation
from population import Population
from qdgrasp2.quaternions import quat_mult_torch, rotvec_to_quat_torch
from archive import Archive, BehaviorDescriptor
from evaluation import EvaluationSimulation
from qdgrasp2.end_effectors import create_gripper
from qdgrasp2.gripper import Gripper
from qdgrasp2.device import DEVICE

from qdgrasp2.paths import LOCAL_DATA_DIR

class ReplaySimulation():
    def __init__(self, obj_name: str, n_best: int, render_mode: bool, run: str = "", max_envs: int = 50):
        
        self.render_mode = render_mode
        self.qd_params = get_qd_params()
        self.sim_params = get_simulation_params()
        
        archive_info, run_name = Archive.get_archive_info(run)
        self.run_name = run_name
        
        # The end effector comes from the run info (generation_info.json), never from qd_params.yaml:
        # the archive's joint configurations only fit the hand the run was generated with.
        self.end_effector_id = archive_info["end_effector_id"]
        self.gripper: Gripper = create_gripper(self.end_effector_id)
        print(f"End effector (from the run info): {self.end_effector_id}")
        
        if obj_name != "":
            self.obj_name = obj_name
        else: 
            self.obj_name = archive_info["object_name"]
        
        print(f"Run name: {run_name} | Original object name: {archive_info['object_name']} | Replay object name: {self.obj_name}")
        
        # Check filtered archive is not empty
        if archive_info["nbr_succes_in_archive"] == 0:
            raise ValueError(f"No successful grasps found in the archive for run: {self.run_name}")
        
        # Number of best grasps to replay: one environment per grasp, at most max_envs
        n_success = archive_info["nbr_succes_in_archive"]
        if n_best <= 0:
            n_best = n_success
        self.n_best = min(n_best, n_success, max_envs)
        if self.n_best < n_best:
            print(f"Replaying {self.n_best} grasps (requested {n_best}; {n_success} in the filtered archive, "
                  f"at most {max_envs} environments)")
        new_pop_size = self.n_best
        
        # Setup Simulation
        simulator = Genesis_simulation(end_effector_id=self.end_effector_id, robot_id=self.qd_params["robot_id"])
        simulator.build_scene(
            pop_size=new_pop_size,
            w_t_obj= self.sim_params["w_t_obj"],
            w_q_obj= self.sim_params["w_q_obj"],
            scale_object=1,
            render_mode=render_mode,
            object_name=self.obj_name,
            end_effector_id=self.end_effector_id,
            obj_vis_mode=self.sim_params["vis_object_collision"],
            robot_vis_mode=self.sim_params["vis_robot_collision"],
            contact_vis=self.sim_params["vis_contacts"]
        )
        
        self.evaluator = EvaluationSimulation(simulator)
        self.perturbation_force, self.perturbation_torque = self.evaluator.perturbation_magnitudes(
            self.sim_params["perturbation_force_factor"], self.sim_params["perturbation_torque_arm"])
        print(f"Perturbation: {self.perturbation_force:.2f} N, {self.perturbation_torque:.3f} Nm "
              f"(factor {self.sim_params['perturbation_force_factor']} x weight, mass {simulator.object_mass:.3f} kg)")
        
        self.pop_size = new_pop_size
        self.finger_dofs_idx = simulator.get_end_effector_joints_idx()

    
    def load_archive(self):
        
        device = DEVICE
        
        # Load the archive
        _, ids, genomes, grasping_score, pregrasp_configs, grasp_modes, w_t_obj, w_q_obj = Archive.load_archive(self.run_name)
        
        if len(ids) == 0:
            raise ValueError(f"No successful grasps found in the archive for run: {self.run_name}")
        
        # Sort the archive entries by grasping score in descending order and keep the n_best
        sorted_indices = np.argsort(grasping_score)[::-1][:self.n_best]
        
        ids = np.array(ids)[sorted_indices]
        genomes = np.array(genomes)[sorted_indices]
        grasp_modes = np.array(grasp_modes)[sorted_indices]
        pregrasp_configs = np.array(pregrasp_configs)[sorted_indices]
        w_t_obj = np.array(w_t_obj)[sorted_indices]
        w_q_obj = np.array(w_q_obj)[sorted_indices]

        ##### Reset the scene and prepare the robot for evaluation
        # The archive stores the pre-grasp: the closed config with the fingers already opened by
        # Gripper.pregrasp_clearance and the unactuated joints at 0 (generate.py)
        # Its fingers are stored in archive order, like the genome: back to simulator order
        pregrasp_configs = torch.from_numpy(pregrasp_configs).to(device).float()
        pregrasp_configs = self.gripper.joint_config_from_archive_order(pregrasp_configs, self.finger_dofs_idx)
        w_t_obj = torch.from_numpy(w_t_obj).to(device).float()
        w_q_obj = torch.from_numpy(w_q_obj).to(device).float()
        grasp_modes = torch.tensor(grasp_modes).to(device)

        # The grasp config is the pre-grasp with the closed fingers of the genome (archive order -> simulator order),
        # unactuated joints at 0 as during the search
        genome_fingers = torch.from_numpy(genomes[:, Population.idx_finger_qpos()]).to(device).float()
        grasp_configs = pregrasp_configs.clone()
        grasp_configs[:, self.finger_dofs_idx] = self.gripper.zero_unactuated_joints(
            self.gripper.finger_qpos_from_archive_order(genome_fingers), grasp_modes)

        return ids, genomes, grasp_configs, pregrasp_configs, grasp_modes, w_t_obj, w_q_obj
                
    def replay_grasp(self, pregrasp_configs, grasp_modes, w_t_obj, w_q_obj, render_mode=False):
        
        device = DEVICE
        
        good_grasps = 0
        failed_grasps = []
    
        self.evaluator.prepare_scene(pregrasp_configs, w_t_obj=w_t_obj, w_q_obj=w_q_obj, compliancy="stiff", simulation_step=True)
        if render_mode:
            while input("Press C then Enter to continue the grasp evaluation: ").strip().lower() != "c":
                pass
        
        grasping_score, grasping_validity = (
            self.evaluator.evaluation_process(
                pregrasp_configs,
                grasp_modes=grasp_modes,
                pop_size=self.pop_size,
                gripper=self.gripper,
                fingers_dofs_idx=self.finger_dofs_idx,
                w_t_obj=w_t_obj,
                w_q_obj=w_q_obj,
                perturbation_force=self.perturbation_force,
                perturbation_torque=self.perturbation_torque,
                num_obj_pose_randomizations=self.qd_params["num_obj_pose_randomizations"],
                obj_pose_noise_t_std=self.qd_params["obj_pose_noise_t_std"],
                obj_pose_noise_r_std=self.qd_params["obj_pose_noise_r_std"],
                compliancy="default",
                score_weights=self.qd_params["score_weights"],
                penetration_threshold=self.sim_params["penetration_threshold"],
                disable_tqdm=True,
                # nb_steps_close=100,
                # nb_steps_assess=70,
                # nb_steps_force=50,
            )[5:7]
        )
        mask = grasping_validity & (grasping_score >= self.qd_params["grasping_threshold"] ).bool()
    
        good_grasps += len(grasping_score[mask])
        
        idxs_failed_grasps = np.array(range(self.pop_size))[~mask.cpu().numpy()]
        failed_grasps= idxs_failed_grasps.tolist()
        
        print(f"Number of good grasps: {good_grasps} out of {len(pregrasp_configs)}")
        
        return good_grasps, grasping_score, failed_grasps, grasping_validity
                
                
    def compute_robustness_external_wrenches(self, pregrasp_configs, grasp_modes, w_t_obj, w_q_obj):
    
        motions = ['-x', '+x', '-y', '+y', '-z', '+z']
        force_endurance_score = torch.zeros((self.pop_size,len(motions)))
            
        # Check the grasp quality
        for m in range(len(motions)):
            
            # Force and torque on the object along/around one axis at a time
            force = torch.zeros((self.pop_size, 3))
            torque = torch.zeros((self.pop_size, 3))
            force[:, m//2] = self.perturbation_force if motions[m][0] == '+' else -self.perturbation_force
            torque[:, m//2] = self.perturbation_torque if motions[m][0] == '+' else -self.perturbation_torque
            
            _, _, _, _, _, _, grasping_validity, _, single_scores = (
                self.evaluator.evaluation_process(
                    grasp_configs=pregrasp_configs,
                    grasp_modes=grasp_modes,
                    pop_size=self.pop_size,
                    gripper=self.gripper,
                    fingers_dofs_idx=self.finger_dofs_idx,
                    w_t_obj=w_t_obj,
                    w_q_obj=w_q_obj,
                    perturbation_force=force,
                    perturbation_torque=torque,
                    num_obj_pose_randomizations=0,
                    obj_pose_noise_t_std=self.qd_params["obj_pose_noise_t_std"],
                    obj_pose_noise_r_std=self.qd_params["obj_pose_noise_r_std"],
                    compliancy="stiff",
                    score_weights=self.qd_params["score_weights"],
                    penetration_threshold=self.sim_params["penetration_threshold"],
                    randomize_force_dir=False,
                )
            )

            force_endurance_score_per_motion = single_scores.force_endurance_score
            force_endurance_score[:, m] = force_endurance_score_per_motion
            
        # force endurance score is pop_size x 6, we take the mean across the 6 directions to get a single score per grasp
        mean_force = force_endurance_score.mean(dim=1)
        grasp_score = torch.where(grasping_validity, mean_force, torch.zeros_like(mean_force))
        
        robustness_ext_wrench = grasp_score.mean().item()

        return robustness_ext_wrench, grasp_score
    
    def compute_robustness_obj_pose(self, pregrasp_configs, grasp_modes, w_t_obj, w_q_obj):
        
        device = DEVICE
    
        n_perturbations = 10
        failure_count = torch.zeros(self.pop_size, dtype=torch.int32).to(device)
        
        for _ in range(n_perturbations):
            t_noise = torch.normal(mean=0.0, std=self.qd_params["obj_pose_noise_t_std"], size=(self.pop_size, 3)).to(device)
            q_noise = rotvec_to_quat_torch(torch.normal(mean=0.0, std=self.qd_params["obj_pose_noise_r_std"], size=(self.pop_size, 3)).to(device))
            local_w_t_obj_noisy = w_t_obj + t_noise
            local_w_q_obj_noisy = quat_mult_torch(w_q_obj, q_noise)
            
            self.evaluator.prepare_scene(pregrasp_configs, w_t_obj=local_w_t_obj_noisy, w_q_obj=local_w_q_obj_noisy, compliancy="stiff", simulation_step=True)

            _, _, _, _, _, _, grasping_validity, _, _, _, _, _ = self.evaluator.evaluate_static_grasps(
                grasp_modes=grasp_modes,
                pop_size=self.pop_size,
                gripper=self.gripper,
                fingers_dofs_idx=self.finger_dofs_idx,
                original_w_t_obj=w_t_obj,
                original_w_q_obj=w_q_obj,
                penetration_threshold=self.sim_params["penetration_threshold"], 
                nb_steps_close=1, 
                nb_steps_assess=self.gripper.nb_steps_assess,
                disable_tqdm=True,
                # verbose=True,
                debug=False
            )
            failure_count += (~grasping_validity).int()
        
        total_attempts = n_perturbations * self.pop_size
        total_failures = failure_count.sum().item()
        
        valid_attempts = total_attempts - total_failures
        robustness_obj_pose = valid_attempts / total_attempts
        
        print(f"Grasp robustness: {robustness_obj_pose:.2f} | {valid_attempts} out of {total_attempts}")

        return robustness_obj_pose, valid_attempts, total_attempts, failure_count
        
    def compute_grasp_diversity(self, genomes):
        # https://arxiv.org/pdf/2508.15002
        # Define the entropy in the same way as in the paper.
        
        # https://github.com/leggedrobotics/graspqp/blob/main/scripts/fit.py
        # https://github.com/leggedrobotics/graspqp/blob/main/graspqp/src/graspqp/core/hand_model.py#L1009
        
        import roma
        
        N_BINS = 32
        
        def pose_entropy(t, q, trans_limits, n_bins=N_BINS):
            """Returns (H(chi_p), H(chi_theta))."""
            H_t = 0
            for d in range(3):
                counts = torch.histc(t[:, d].float(), bins=n_bins, min=trans_limits[0], max=trans_limits[1])
                dist = counts / counts.sum().clamp(min=1)
                logs = torch.log(torch.where(dist > 0, dist, torch.ones_like(dist)))
                H_t += -(dist * logs).sum() / np.log(dist.shape[0]) / 3 # normalize by log(n_bins) and divide by 3 for the 3 dimensions
            H_r = 0
            # q.view(-1, 4) converts shape from (4, n) to (n, 4)
            rotvec = roma.unitquat_to_rotvec(roma.quat_wxyz_to_xyzw(q.view(-1, 4)))
            # convert to spherical coordinates
            r = torch.norm(rotvec, dim=-1)  # [0, pi]
            theta = torch.acos(rotvec[:, 2] / r)  # [0, pi]
            phi = torch.sign(rotvec[:, 1]) * torch.acos(rotvec[:, 0] / torch.norm(rotvec[:, :2], dim=-1))  # [-pi, pi]
            spherical_coordinates = torch.stack([r, theta, phi], -1)
            
            limits = [(0, np.pi), (0, np.pi), (-np.pi, np.pi)]

            # rotation entropy
            for i in range(3):
                limit = limits[i]
                counts = spherical_coordinates[..., i].histc(N_BINS, limit[0], limit[1])
                dist = counts / counts.sum()
                logs = torch.log(torch.where(dist > 0, dist, 1))
                H_r += -(dist * logs).sum() / np.log(dist.shape[0]) / 3

            return H_t, H_r
        
        def joint_entropy(joints, joint_limits, n_bins=N_BINS):
            H_j = 0
            for d in range(joints.shape[1]):
                counts = torch.histc(joints[:, d].float(), bins=n_bins, min=joint_limits[0][d], max=joint_limits[1][d])
                dist = counts / counts.sum().clamp(min=1)
                logs = torch.log(torch.where(dist > 0, dist, torch.ones_like(dist)))
                H_j += -(dist * logs).sum() / np.log(dist.shape[0]) / joints.shape[1]
            return H_j
        
        t = torch.tensor(genomes[:, Population.idx_translation()])
        q = torch.tensor(genomes[:, Population.idx_quaternion()])
        # Back to the joint_names order of end_effector.yaml, the order of qpos_min / qpos_max below
        finger_qpos = self.gripper.finger_qpos_from_archive_order(torch.tensor(genomes[:, Population.idx_finger_qpos()]))

        trans_limits = [-0.5, 0.5]
        if torch.any(t < trans_limits[0]) or torch.any(t > trans_limits[1]):
            print(f"Warning: translation out of bounds: {t.min()} to {t.max()}")
        
        joint_limits = [self.gripper.ee_params['qpos_min'], self.gripper.ee_params['qpos_max']]

        H_t, H_r = pose_entropy(t, q, trans_limits, n_bins=N_BINS)
        H_j = joint_entropy(finger_qpos, joint_limits, n_bins=N_BINS)
        total_entropy = 0.5 * H_j.mean() + 0.5 * (H_t.mean() + H_r.mean())
    
        print(f"Pose entropy: H_t={H_t:.4f}, H_r={H_r:.4f}, H_j={H_j:.4f}, Total entropy={total_entropy:.4f}")
        return H_t, H_r, H_j, total_entropy
    
    def compute_archive_completeness(self):
        """Share of the archive's cells (translation bins x rotation bins x grasp modes) that the run filled.
        Counts every entry of archive.jsonl, not only the replayed grasps. The bin counts come from the current
        qd_params.yaml: they must match the ones the run was generated with."""
        max_num_entries = self.qd_params["bin_per_axis_rot"] ** 3 * self.qd_params["bin_per_axis_trans"] ** 3 * self.gripper.number_of_grasp_modes
        with open(os.path.join(LOCAL_DATA_DIR, self.run_name, "archive.jsonl"), "r") as f:
            num_entries = sum(1 for line in f if line.strip()) - 1  # minus the header line
        completeness = num_entries / max_num_entries
        print(f"Archive completeness: {completeness:.4f} ({num_entries}/{max_num_entries})")
        
        return completeness
        
    def save_results(self, robustness_ext_wrench, good_grasps, grasp_score, failed_grasps, grasp_validity, robustness_obj_pose, valid_attempts, total_attempts, H_t, H_r, H_j, total_entropy, completeness):
        
        # Save to YAML
        yaml = YAML()
        yaml.default_flow_style = None
        
        # read results if present
        if os.path.exists(os.path.join(LOCAL_DATA_DIR, self.run_name, f"grasp_score.yaml")):
            with open(os.path.join(LOCAL_DATA_DIR, self.run_name, f"grasp_score.yaml"), 'r') as f:
                results = yaml.load(f)
        else:
            results = {}
            
        # if the file is empty
        if results is None:
            results = {}
            
        # formatted_list = ruamel_list_format(grasp_score.cpu().numpy().tolist())
        # formatted_dict = []
        # for i in range(len(local_idxs)):
        #     formatted_dict.append({str(local_idxs[i]): formatted_list[i]})

        results[self.obj_name] = {}
        results[self.obj_name]["robustness_ext_wrench"] = {}
        results[self.obj_name]["robustness_ext_wrench"]["value"] = robustness_ext_wrench
        results[self.obj_name]["robustness_obj_pose"] = {}
        results[self.obj_name]["robustness_obj_pose"]["value"] = robustness_obj_pose
        results[self.obj_name]["robustness_obj_pose"]["valid_attempts"] = valid_attempts
        results[self.obj_name]["robustness_obj_pose"]["total_attempts"] = total_attempts
        
        results[self.obj_name]["replay_res"] = {}
        results[self.obj_name]["replay_res"]["good_grasps"] = good_grasps
        results[self.obj_name]["replay_res"]["total_grasps"] = self.n_best
        results[self.obj_name]["replay_res"]["failed_idx"] = ruamel_list_format(failed_grasps)

        results[self.obj_name]["entropy_H_t"] = H_t.item()
        results[self.obj_name]["entropy_H_r"] = H_r.item()
        results[self.obj_name]["entropy_H_j"] = H_j.item()
        results[self.obj_name]["entropy_total"] = total_entropy.item()
        results[self.obj_name]["completeness"] = completeness
        
        results[self.obj_name]["only_valid_grasps"] = {}
        results[self.obj_name]["only_valid_grasps"]["count"] = torch.sum(grasp_validity).item()
        results[self.obj_name]["only_valid_grasps"]["robustness_ext_wrench"] = torch.mean(grasp_score[grasp_validity]).item() if torch.sum(grasp_validity) > 0 else 0.0
        
        with open(os.path.join(LOCAL_DATA_DIR, self.run_name, f"grasp_score.yaml"), 'w') as f:
            yaml.dump(results, f)
        
    def evaluate_archive(self, target_grasp_idx=None):
        device = DEVICE
        ids, genomes, grasp_configs, pregrasp_configs, grasp_modes, w_t_obj, w_q_obj = self.load_archive()      
        
        # Select specific grasps from the archive if target_grasp_idx is provided
        if target_grasp_idx is not None:
            if grasp_configs.shape[0] < len(target_grasp_idx):
                raise ValueError(f"Out of bounds: Increase n_best to at least {len(target_grasp_idx)}")
            target_grasp_idx = np.array(target_grasp_idx)
            target_grasp_idx_torch = torch.from_numpy(target_grasp_idx).to(device)
            grasp_configs = grasp_configs[target_grasp_idx_torch]
            pregrasp_configs = pregrasp_configs[target_grasp_idx_torch]
            w_t_obj = w_t_obj[target_grasp_idx_torch]
            w_q_obj = w_q_obj[target_grasp_idx_torch]
            grasp_modes = grasp_modes[target_grasp_idx]
            ids = np.array(ids)[target_grasp_idx]
        
        # Start evaluation process
        
        good_grasps, static_grasp_score, failed_grasps, grasp_validity = self.replay_grasp(grasp_configs, grasp_modes, w_t_obj, w_q_obj, self.render_mode)
        robustness_obj_pose, valid_attempts, total_attempts, failure_count = self.compute_robustness_obj_pose(pregrasp_configs, grasp_modes, w_t_obj, w_q_obj)
        robustness_ext_wrench, dynamic_grasp_score = self.compute_robustness_external_wrenches(pregrasp_configs, grasp_modes, w_t_obj, w_q_obj)
        H_t, H_r, H_j, total_entropy = self.compute_grasp_diversity(genomes)
        completeness = self.compute_archive_completeness()
        self.save_results(robustness_ext_wrench, good_grasps, dynamic_grasp_score, failed_grasps, grasp_validity, robustness_obj_pose, valid_attempts, total_attempts, H_t, H_r, H_j, total_entropy, completeness)

        return
        
if __name__ == "__main__":
    from argparse import ArgumentParser
    arg_parser = ArgumentParser()
    arg_parser.add_argument("--run", type=str, default="", help="Run folder name or path in local_data/. Default: the latest run.")
    arg_parser.add_argument("--obj_name", type=str, default="", help="Object to replay the grasps on. Default: the run's own object.")
    arg_parser.add_argument("--n_best", type=int, default=-1,
                            help="Number of best grasps to replay, one environment each (at most --max_envs). "
                                 "Default: as many as --max_envs allows.")
    arg_parser.add_argument("--max_envs", type=int, default=100,
                            help="Maximum number of parallel environments, i.e. grasps replayed. Default: 100.")
    arg_parser.add_argument("--render_mode", action="store_true",
                            help="Open the viewer and wait for C before evaluating.")
    args = arg_parser.parse_args()
    
    target_grasp_idx = None
    
    # ##################################################
    # args.obj_name = "reconstructed_earmuffs_00_sam3d"
    
    # ##################################################
    # target_grasp_idx = [196]
    # ##################################################
    
    rs = ReplaySimulation(
        obj_name=args.obj_name,
        n_best=args.n_best,
        render_mode=args.render_mode,
        run=args.run,
        max_envs=args.max_envs,
    )
    
    rs.evaluate_archive(target_grasp_idx=target_grasp_idx)
    
    

    