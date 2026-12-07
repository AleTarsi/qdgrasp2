
"""
This modules orechestrates the evaluation, including grasping and trajctory. (with different baselines)
"""
import math
import numpy as np
import torch
from typing import List
from tqdm import tqdm
from typing import List, Dict, Any
import genesis as gs

from genesis_simulation import Genesis_simulation

from population import Population  
import pdb
from qdgrasp2.quaternions import quat_rotate_torch, quat_mult_torch, quat_conjugate_torch, batch_quat_mult_torch
from qdgrasp2.torch_utils import count_unique_per_row
from qdgrasp2.scores import finger_settling_score
from qdgrasp2.utils import get_end_effector_params, get_number_of_parents, get_simulation_params
from qdgrasp2.gripper import Gripper
from qdgrasp2.device import DEVICE
from dataclasses import dataclass
from qdgrasp2.quaternions import rotvec_to_quat_torch

GRAVITY = 9.81  # m/s^2, used to scale the endurance-test force to the object's weight (gravity itself is off in the scene)

@dataclass
class EvaluationScore():
    force_endurance_score: torch.Tensor
    contact_surface_score: torch.Tensor
    obj_motion_score: torch.Tensor
    finger_vel_score: torch.Tensor
    obj_pose_resilience: torch.Tensor

    def __iter__(self):
        for key in self.__dict__.keys():
            yield key, self.__dict__[key]
            
    def to_numpy(self) -> Dict[str, np.ndarray]:
        return {key: value.cpu().numpy() for key, value in self}
        
        
class EvaluationSimulation():
    def __init__(self, simulator):

        self.simulator: Genesis_simulation = simulator
        
        # Used as buffer for neighbors score computation.
        device = DEVICE
        self.obj_t_tool_archive : torch.Tensor = torch.zeros((0, 3), device=device)
        self.obj_q_tool_archive : torch.Tensor = torch.zeros((0, 4), device=device)
        self.grasping_score_archive : torch.Tensor = torch.zeros((0,), device=device)
        
        # Pass rate of candidate generation is checked once, on the first batch of the run
        self._first_batch_checked = False
    
    def randomize_obj_pose(self, pop_size: int, original_w_t_obj: np.ndarray, original_w_q_obj: np.ndarray):
        device = DEVICE
        random_rotation = torch.normal(mean=0.0, std=1.0, size=(pop_size, 4), dtype=torch.float32, device=device)
        random_rotation = random_rotation / torch.norm(random_rotation, dim=1, keepdim=True)  
        # The config pose comes as float64 numpy arrays: convert to float32 here, like everything else on the GPU
        original_w_q_obj = torch.as_tensor(original_w_q_obj, dtype=torch.float32, device=device).repeat(pop_size, 1)
        rand_w_q_obj = quat_mult_torch(random_rotation, original_w_q_obj)
        rand_w_t_obj = torch.as_tensor(original_w_t_obj, dtype=torch.float32, device=device).repeat(pop_size, 1)
        
        return rand_w_t_obj, rand_w_q_obj
    
    def validate_mutated_genomes(self,
                         n_parents,
                         genomes,
                         parents_configs,
                         grasp_modes,
                         pop_size,
                         w_t_obj,
                         w_q_obj,
                         gripper,
                         robot_joints_idx,
                         grasp_gen_bb,
                         penetration_threshold,
                         verbose: bool = False
                        ) -> None:
        
        
        # Genomes are expressed in the world frame
        
        if verbose:
            print(f"Selected parents: {n_parents}, Pop size: {pop_size},  \
                    Total candidates for evaluation: {genomes.shape[0]}"
            )        

        # Known parents configs
        if n_parents > 0:       
            grasp_config_mutated, error_mutated = self.simulator.ik(
                positions=genomes[:n_parents, Population.idx_translation()],
                quaternions=genomes[:n_parents, Population.idx_quaternion()],
                init_qpos=parents_configs[:n_parents],
                envs_idx=np.arange(n_parents),
                dofs_idx_local=robot_joints_idx
            )
            
        # Random genomes
        grasp_config_random, error_random = self.simulator.ik(
            positions=genomes[n_parents:, Population.idx_translation()],
            quaternions=genomes[n_parents:, Population.idx_quaternion()],
            envs_idx=np.arange(n_parents, pop_size),
            dofs_idx_local=robot_joints_idx
        )
        
        if n_parents > 0:
            grasp_config = torch.cat((grasp_config_mutated, grasp_config_random), dim=0)
            error = torch.cat((error_mutated, error_random), dim=0)
        else:
            grasp_config = grasp_config_random
            error = error_random
            
        # Correct finger_position for the grasp configs as the IK solver messes them up.
        # Joints that the grasp mode does not actuate start at 0 (Gripper.zero_unactuated_joints), in the genome too
        genomes[:, Population.idx_finger_qpos()] = gripper.zero_unactuated_joints(genomes[:, Population.idx_finger_qpos()], grasp_modes)
        grasp_config[:, Population.idx_finger_qpos()] = genomes[:, Population.idx_finger_qpos()]
        
        # compute norm of torch tensor and compare with threshold
        mask_translation = torch.linalg.norm(error[:, :3], dim=1) < 5e-4 # Threshold for translation error
        mask_rotation = torch.linalg.norm(error[:, 3:6], dim=1) < 5e-3 # Threshold for rotation error
        mask_ik = mask_translation & mask_rotation
        
        if verbose:
            print(f"IK success rate: {mask_ik.sum().item()} / {grasp_config.shape[0]} candidates")
            print(f"shape grasp_config: {grasp_config.shape}, shape error: {error.shape}, shape mask_ik: {mask_ik.shape}")
        
        # Reset obj pose and set robot dof and finger dof
        self.prepare_scene(grasp_configs=grasp_config, w_t_obj=w_t_obj, w_q_obj=w_q_obj, simulation_step=True)
        
        tool_t_ee_torch = torch.tensor(gripper.ee_params["tool_t_ee"], dtype=torch.float32).repeat(grasp_config.shape[0], 1)
        
        w_t_tool, w_q_tool = self.simulator.get_robot_link_pose(self.simulator.end_effector_id)
        
        # Calculate the end-effector position in the object frame. 
        obj_t_tool = quat_rotate_torch(quat_conjugate_torch(w_q_obj), w_t_tool - w_t_obj)
        obj_q_tool = quat_mult_torch(quat_conjugate_torch(w_q_obj), w_q_tool)
        
        obj_t_ee = obj_t_tool + quat_rotate_torch(obj_q_tool, tool_t_ee_torch)
        
        mask_inside_bb = (torch.all(obj_t_ee >= grasp_gen_bb[:, 0, :], dim=1) & torch.all(obj_t_ee <= grasp_gen_bb[:, 1, :], dim=1))
        
        # Check for penetration with the object
        robot_obj_penetration = self.simulator.get_contacts_penetration()
        penetration_check = robot_obj_penetration < penetration_threshold
        mask_penetration = penetration_check.all(dim=1) 
        
        # Combine the IK mask and the bounding box mask to determine which genomes are valid
        mask_valid = mask_ik & mask_inside_bb & mask_penetration
        if verbose:
            print(f"successful IK and inside bounding box: {mask_valid.sum().item()} / {grasp_config.shape[0]} candidates")
        
        # How many candidates each filter rejected (a candidate can fail several)
        rejections = {
            "candidates": genomes.shape[0],
            "ik": int((~mask_ik).sum().item()),
            "outside_box": int((~mask_inside_bb).sum().item()),
            "penetration": int((~mask_penetration).sum().item()),
        }
    
        return genomes[mask_valid], grasp_config[mask_valid], grasp_modes[mask_valid], w_t_obj[mask_valid], w_q_obj[mask_valid], rejections
        
    def gen_mutated_valid_genomes(self,
                         selected_parents,
                         parents_configs,
                         parents_grasp_modes,
                         parents_w_t_objs,
                         parents_w_q_objs,
                         gripper: Gripper,
                         grasp_gen_bb: np.ndarray,
                         pop_size,
                         original_w_t_obj,
                         original_w_q_obj,
                         mutation_position_range,
                         mutation_rotation_range,
                         penetration_threshold,
                         max_candidate_batches: int = 50,
                        ) -> None:
        """Generate candidate batches until pop_size of them pass IK, the box check and the penetration check.
        Raises RuntimeError after max_candidate_batches batches without enough valid candidates."""
        
        robot_joints_idx = self.simulator.get_robot_joints_idx()
        
        n_parents = get_number_of_parents(selected_parents)
        
        genomes = torch.tensor([]) 
        grasp_configs = torch.tensor([]) 
        grasp_modes = torch.tensor([])
        w_t_obj = torch.tensor([])
        w_q_obj = torch.tensor([])
        
        totals = {"candidates": 0, "ik": 0, "outside_box": 0, "penetration": 0}
        n_batches = 0
        
        while(genomes.shape[0] < pop_size):
            
            if n_batches >= max_candidate_batches:
                raise RuntimeError(self._no_valid_candidates_message(genomes.shape[0], pop_size, n_batches, totals))
            n_batches += 1
        
            # Generate mutated genomes from selected parents and random individuals unitil reaching the population size
            new_genomes, new_parents_configs, new_grasp_modes, new_w_t_obj, new_w_q_obj = Population.get_mutated_genomes(
                selected_parents=selected_parents,
                parents_configs=parents_configs,
                grasp_modes=parents_grasp_modes,
                parents_w_t_objs=parents_w_t_objs,
                parents_w_q_objs=parents_w_q_objs,
                pop_size=pop_size,
                gripper=gripper,
                original_w_t_obj=original_w_t_obj,
                original_w_q_obj=original_w_q_obj,
                grasp_gen_bb=grasp_gen_bb,
                mutation_position_range=mutation_position_range,
                mutation_rotation_range=mutation_rotation_range
            )       
            
            
            validated_genomes, validated_grasp_configs, validated_grasp_modes, validated_w_t_obj, validated_w_q_obj, rejections = self.validate_mutated_genomes(
                n_parents=n_parents,
                genomes=new_genomes,
                grasp_modes=new_grasp_modes,
                parents_configs=new_parents_configs,
                pop_size=pop_size,
                w_t_obj=new_w_t_obj,
                w_q_obj=new_w_q_obj,
                gripper=gripper,
                robot_joints_idx=robot_joints_idx,
                grasp_gen_bb=grasp_gen_bb,
                penetration_threshold=penetration_threshold,
                verbose=False
            )
            
            genomes = torch.cat((genomes, validated_genomes), dim=0)
            grasp_configs = torch.cat((grasp_configs, validated_grasp_configs), dim=0)
            grasp_modes = torch.cat((grasp_modes, validated_grasp_modes), dim=0)
            w_t_obj = torch.cat((w_t_obj, validated_w_t_obj), dim=0)
            w_q_obj = torch.cat((w_q_obj, validated_w_q_obj), dim=0)
            
            for key in totals:
                totals[key] += rejections[key]
            pass_rate = validated_genomes.shape[0] / max(rejections["candidates"], 1)
            print(f"Generated {genomes.shape[0]}/{pop_size} valid genomes (batch {n_batches}, pass rate {pass_rate:.1%})")
            
            # Warn once, on the very first batch of the run, if almost nothing passes: bad settings show up in seconds
            if not self._first_batch_checked:
                self._first_batch_checked = True
                if pass_rate < 0.01:
                    print("WARNING: " + self._rejection_summary(totals) + ". The search may stop after "
                          f"{max_candidate_batches} batches (max_candidate_batches). " + self._rejection_hint(totals))
                
        return genomes[:pop_size], grasp_configs[:pop_size], grasp_modes[:pop_size], w_t_obj[:pop_size], w_q_obj[:pop_size]

    @staticmethod
    def _rejection_summary(totals: dict) -> str:
        n = max(totals["candidates"], 1)
        return (f"of {totals['candidates']} candidates, IK failed {totals['ik'] / n:.1%}, outside box {totals['outside_box'] / n:.1%}, "
                f"penetration {totals['penetration'] / n:.1%} (a candidate can fail several)")

    @staticmethod
    def _rejection_hint(totals: dict) -> str:
        hints = {
            "ik": "Most fail IK: check that object_pose.w_t_obj (simulation.yaml) is within the arm's reach.",
            "outside_box": "Most land outside the box: check the object mesh and its scale in <object>.urdf "
                           "and the gripper's tool_t_ee (end_effector.yaml).",
            "penetration": "Most penetrate the object: check penetration_threshold (simulation.yaml) and the object's collision mesh.",
        }
        worst = max(hints, key=lambda k: totals[k])
        return hints[worst]

    def _no_valid_candidates_message(self, n_valid: int, pop_size: int, n_batches: int, totals: dict) -> str:
        return (f"Only {n_valid}/{pop_size} valid candidates after {n_batches} batches (max_candidate_batches): "
                + self._rejection_summary(totals) + ". " + self._rejection_hint(totals))

    def prepare_scene(self, grasp_configs: torch.Tensor = None, w_t_obj: torch.Tensor = None, w_q_obj: torch.Tensor = None, compliancy: str = "default", friction_value: float = 1.0, simulation_step: bool = True) -> None:
        
        device = DEVICE
        
        # Reset the simulation -> objects may move during discovery.
        # Set robot config to the robot config in the archive
        self.simulator.simulation_reset()
        self.simulator.simulation_set_friction(friction_value)
        
        if grasp_configs is not None:
            self.simulator.set_robot_config(grasp_configs)
            self.simulator.robot.control_dofs_position(grasp_configs)
        
        # Set object pose to the pose in the archive
        if w_t_obj is not None and w_q_obj is not None:
            self.simulator.set_object_pose(w_t_obj, w_q_obj, envs_idx=torch.arange(self.simulator.scene.n_envs, device=device))
                    
        # Set kp and kv
        self.simulator.set_kp_kv(compliancy=compliancy)
        
        if simulation_step:
            self.simulator.simulation_step()  
    
    def evaluate_static_grasps(self, grasp_modes, pop_size, gripper: Gripper, fingers_dofs_idx: List[int], original_w_t_obj, original_w_q_obj, penetration_threshold, nb_steps_close, nb_steps_assess, verbose=False, debug=False, disable_tqdm=False):
        
        device = DEVICE
        
        # Close the fingers
        fingers_close_velocity = gripper.get_random_close_forces(pop_size, grasp_modes, norm = gripper.ee_params["finger_close_velocity"])
        self.simulator.close_fingers_velocity(fingers_close_velocity, fingers_dofs_idx)
        
        # Prevent the object from moving raising its mass
        original_mass = self.simulator.object.get_mass()
        self.simulator.object.set_mass(1e9)
        
        for _ in tqdm(range(nb_steps_close), desc="Closing fingers as fast as possible", disable=disable_tqdm):
            self.simulator.simulation_step() 
            # import time; time.sleep(0.02)
            
        # Restore the original mass of the object
        self.simulator.object.set_mass(original_mass)
        
        for _ in tqdm(range(nb_steps_assess), desc="Stabilizing object after grasping", disable=disable_tqdm):
            self.simulator.simulation_step()
            # import time; time.sleep(0.02)
            
        # Stop PD control on fingers’ velocities
        self.simulator.close_fingers_velocity(torch.zeros_like(fingers_close_velocity), fingers_dofs_idx)
        
        # Compute the end-effector position in the object frame
        w_t_tool, w_q_tool = self.simulator.get_robot_link_pose(gripper.end_effector_id)
        w_t_obj, w_q_obj = self.simulator.get_object_pose()
        
        obj_t_tool = quat_rotate_torch(quat_conjugate_torch(w_q_obj), w_t_tool - w_t_obj)
        obj_q_tool = quat_mult_torch(quat_conjugate_torch(w_q_obj), w_q_tool)
        
        delta_t = torch.norm(w_t_obj - original_w_t_obj, dim=1)
        delta_q = quat_mult_torch(w_q_obj, quat_conjugate_torch(original_w_q_obj))
        angle_diff = 2 * torch.atan2(torch.norm(delta_q[:,1:], dim=1), delta_q[:,0])  # Angle difference in radians
        
        std_dev_t = 0.01  # if delta_t == std_dev_t, then exp(-1/2) = 0.6
        std_dev_r = 0.1   # if angle_diff == std_dev_r, then exp(-1/2) = 0.6
    
        score_t = torch.exp(   -delta_t**2/(2 * std_dev_t**2))
        score_r = torch.exp(-angle_diff**2/(2 * std_dev_r**2))
        
        # Score the contact and determine if the grasp is valid
        grasping_validity, contacts_idx = self.simulator.simulation_utils_contact_detection(
                gripper=gripper,
                penetration_threshold=penetration_threshold,
                fingers_dofs_idx=fingers_dofs_idx,
                verbose=verbose,
                debug=debug)
            
        # Save the final velocity of the end-effector fingers
        finger_qvel = self.simulator.robot.get_dofs_velocity(fingers_dofs_idx)
        
        # 1 when the actuated fingers have stopped on the object, 0 when they still close at full commanded speed
        finger_vel_score = finger_settling_score(finger_qvel, fingers_close_velocity)
        
        # Save the final pose of the end-effector fingers
        idx_fingers_dof = self.simulator.get_idx_fingers_dof(gripper.end_effector_id, gripper.ee_params["joint_names"])
        
        # Convert contact idx to contact counts
        unique_tip_contact_counts = count_unique_per_row(contacts_idx, range_values=self.simulator.ee_tips_geom_idx)
        contact_surface_score = unique_tip_contact_counts / gripper.mode2nfingers(grasp_modes)
        contact_surface_score = torch.clamp(contact_surface_score, min=0.0, max=1.0) # extra contacts by unactuated fingers

        genome_joint_config = self.simulator.get_robot_config()
        finger_qpos_final = genome_joint_config[:, idx_fingers_dof]   
        
        
        return obj_t_tool, obj_q_tool, w_t_obj, w_q_obj, genome_joint_config, finger_qpos_final, grasping_validity, contact_surface_score, contacts_idx, score_t, score_r, finger_vel_score
    

    def evaluate_obj_pose_resilience(self, grasp_configs, grasp_modes, pop_size, gripper: Gripper, fingers_dofs_idx: List[int],
                                      w_t_obj, w_q_obj, compliancy, penetration_threshold, force, torque, contacts_idx,
                                      nb_steps_force, randomize_force_dir, num_obj_pose_randomizations,
                                      obj_pose_noise_t_std, obj_pose_noise_r_std, disable_tqdm=False):
        """Pose resilience with the push test: for each randomization, add small noise to the object pose, re-grasp, run
        evaluate_dynamic_grasps with the same force and torque, and average the endurance scores (0..1).
        The noise is Gaussian: obj_pose_noise_t_std [m] per axis on the position, obj_pose_noise_r_std [rad] per axis
        on the rotation vector of the orientation change."""
        device = DEVICE
        iter = num_obj_pose_randomizations
        sum_force_endurance = torch.zeros((pop_size,), device=device)
        if iter <= 0:
            # Test switched off: score 0 for every grasp (dividing by iter would give NaN scores)
            return sum_force_endurance
        for i in range(iter):
            t_noise = torch.normal(mean=0.0, std=obj_pose_noise_t_std, size=(pop_size, 3)).to(device)
            q_noise = rotvec_to_quat_torch(torch.normal(mean=0.0, std=obj_pose_noise_r_std, size=(pop_size, 3)).to(device))
            local_w_t_obj_noisy = w_t_obj + t_noise
            local_w_q_obj_noisy = quat_mult_torch(w_q_obj, q_noise)

            ##### Reset the scene with the noisy object pose, then push (evaluate_dynamic_grasps closes the fingers)
            self.prepare_scene(grasp_configs, w_t_obj=local_w_t_obj_noisy, w_q_obj=local_w_q_obj_noisy, compliancy=compliancy, simulation_step=True)
            sum_force_endurance += self.evaluate_dynamic_grasps(
                grasp_modes=grasp_modes,
                pop_size=pop_size,
                gripper=gripper,
                fingers_dofs_idx=fingers_dofs_idx,
                force=force,
                torque=torque,
                penetration_threshold=penetration_threshold,
                contacts_idx=contacts_idx,
                nb_steps_force=nb_steps_force,
                disable_tqdm=disable_tqdm,
                randomize_force_dir=randomize_force_dir,
            )
        return sum_force_endurance / iter

    def perturbation_magnitudes(self, force_factor: float, torque_arm: float):
        """Force [N] and torque [Nm] of the endurance test: force = force_factor * object weight, torque = force * torque_arm."""
        force = force_factor * self.simulator.object_mass * GRAVITY
        torque = force * torque_arm
        return force, torque

    def evaluate_dynamic_grasps(self, grasp_modes, pop_size, gripper: Gripper, fingers_dofs_idx: List[int], force, torque, penetration_threshold, contacts_idx, nb_steps_force=50, disable_tqdm=False, randomize_force_dir=True):
        """Push the grasped object and score how long the grasp holds.

        A constant external force [N] and torque [Nm] act at the object's centre of mass, in the world frame.
        Each is either a magnitude (float: random direction per env; the force direction is re-drawn three times
        during the test if randomize_force_dir) or a (pop_size, 3) tensor of explicit vectors.

        The score is the last step at which the grasp is valid, divided by the number of steps.
        """
        device = DEVICE
        
        def random_unit_vectors():
            v = torch.normal(mean=0.0, std=1.0, size=(pop_size, 3), dtype=torch.float32, device=device)
            return v / torch.norm(v, dim=1, keepdim=True)
        
        randomize_force = type(force) != torch.Tensor
        applied_force = force * random_unit_vectors() if randomize_force else force.to(device).float()
        applied_torque = torque * random_unit_vectors() if type(torque) != torch.Tensor else torque.to(device).float()

        # The endurance time is the time that the grasp withstand the external force
        force_endurance_score = torch.zeros((pop_size,), device=device)
        valid_history = torch.ones((pop_size,), device=device).bool()
        
        # Close the fingers
        self.simulator.set_kp_kv(compliancy="stiff")
        fingers_close_force = gripper.get_random_close_forces(pop_size, grasp_modes, norm = gripper.ee_params["finger_endurance_force"])
        self.simulator.close_fingers_force(fingers_close_force, fingers_dofs_idx)
            
        for i in tqdm(range(nb_steps_force), desc="Waiting for contact detection", disable=disable_tqdm):
            
            # Push the object; the wrench is cleared after every step, so it is re-applied each step
            self.simulator.apply_obj_external_wrench(applied_force, applied_torque)
            
            grasping_validity, new_contacts_idx = self.simulator.simulation_utils_contact_detection(
                gripper=gripper,
                penetration_threshold=penetration_threshold,
                fingers_dofs_idx=fingers_dofs_idx,
                verbose=False,
                debug=False)
            
            # Check contacts did not change from initial grasp and grasp after applying force
            # padded with 9999 value - assuming the maximum contact id is less than 9999
            mask = grasping_validity
            
            force_endurance_score = torch.where(mask, (i/(nb_steps_force-1)), force_endurance_score)

            self.simulator.simulation_step()
            # import time
            # time.sleep(0.02)  # Add a small delay to avoid overwhelming the simulation

            if randomize_force and randomize_force_dir and i%(nb_steps_force//3) == 0: 
                applied_force = force * random_unit_vectors()
            
        # unique_ee_contact_counts = count_unique_per_row(contacts_idx, range_values=self.simulator.ee_geom_idx)
        # extra_contacts_count = unique_ee_contact_counts - gripper.mode2nfingers(grasp_modes)
        # extra_contacts_count = torch.max(extra_contacts_count, torch.zeros_like(extra_contacts_count))
                
        # Discount force endurance based on extra contacts
        force_endurance_score = force_endurance_score #* torch.exp(-extra_contacts_count/2) # when extra_contacts_count = 2, reduce by 0.37 the force
        return force_endurance_score
    
    def compute_evaluation_score(self, grasping_validity, force_endurance_score, contact_surface_score, score_t, score_r, finger_vel_score, obj_pose_resilience, score_weights):
        grasp_mask = grasping_validity
                
        # Remove unvalid grasps
        force_endurance_score = torch.where(grasp_mask, force_endurance_score, torch.zeros_like(force_endurance_score))
        contact_surface_score = torch.where(grasp_mask, contact_surface_score, torch.zeros_like(contact_surface_score))
        score_t = torch.where(grasp_mask, score_t, torch.zeros_like(score_t))
        score_r = torch.where(grasp_mask, score_r, torch.zeros_like(score_r))
        finger_vel_score = torch.where(grasp_mask, finger_vel_score, torch.zeros_like(finger_vel_score))
        obj_pose_resilience = torch.where(grasp_mask, obj_pose_resilience, torch.zeros_like(obj_pose_resilience))
        
        w_force_endure = score_weights["w_force_endure"]
        w_contact_surf = score_weights["w_contact_surf"]
        w_obj_motion = score_weights["w_obj_motion"]
        w_finger_motion = score_weights["w_finger_motion"]
        w_obj_pose_resilience = score_weights["w_obj_pose_resilience"]

        grasping_score = w_force_endure * force_endurance_score + w_contact_surf * contact_surface_score + w_obj_motion * (score_t * score_r) + w_finger_motion * finger_vel_score + w_obj_pose_resilience * obj_pose_resilience
        
        # diversity_score, neighbors_idx = self.compute_neighbors_score(
        #     current_obj_t_tool=obj_t_tool,
        #     current_obj_q_tool=obj_q_tool,
        #     current_grasping_score=partial_score,
        # )
        
        single_scores = EvaluationScore(
            force_endurance_score=force_endurance_score,
            contact_surface_score=contact_surface_score,
            obj_motion_score=score_t * score_r,
            finger_vel_score=finger_vel_score,
            obj_pose_resilience=obj_pose_resilience,
        )
        
        return grasping_score, single_scores
        
    def evaluation_process(self,
                           grasp_configs: torch.Tensor,
                           grasp_modes: torch.Tensor,
                           pop_size: int,
                           gripper: Gripper,
                           fingers_dofs_idx: List[int],
                           w_t_obj: torch.Tensor,
                           w_q_obj: torch.Tensor,
                           perturbation_force,
                           perturbation_torque,
                           num_obj_pose_randomizations: int,
                           obj_pose_noise_t_std: float,
                           obj_pose_noise_r_std: float,
                           compliancy: str,
                           score_weights: Dict[str, float],
                           penetration_threshold: float,
                           nb_steps_close: int = 1,
                           nb_steps_assess: int = None,
                           nb_steps_force: int = 150,
                           debug: bool = False,
                           verbose: bool = False,
                           disable_tqdm: bool = False,
                           randomize_force_dir: bool = True
                           ) -> List[Dict[str, Any]]:
        
        
        if nb_steps_assess is None:
            nb_steps_assess = gripper.nb_steps_assess

        ##### Reset the scene and prepare the robot for static evaluation
        self.prepare_scene(grasp_configs, w_t_obj=w_t_obj, w_q_obj=w_q_obj, compliancy=compliancy, simulation_step=True)
        
        ##### Evaluate metrics during hand closure
        obj_t_tool, obj_q_tool, modified_w_t_obj, modified_w_q_obj, genome_joint_config, finger_qpos_final, \
        grasping_validity, contact_surface_score, contacts_idx, score_t, score_r, finger_vel_score = self.evaluate_static_grasps(
            grasp_modes=grasp_modes,
            pop_size=pop_size,
            gripper=gripper,
            fingers_dofs_idx=fingers_dofs_idx,
            original_w_t_obj=w_t_obj,
            original_w_q_obj=w_q_obj,
            penetration_threshold=penetration_threshold,
            nb_steps_close=nb_steps_close,
            nb_steps_assess=nb_steps_assess,
            verbose=verbose,
            debug=debug,
            disable_tqdm=disable_tqdm
        )
        
        ##### Endure external force and torque
        force_endurance_score = self.evaluate_dynamic_grasps(
            grasp_modes=grasp_modes,
            pop_size=pop_size,
            gripper=gripper,
            fingers_dofs_idx=fingers_dofs_idx,
            force=perturbation_force,
            torque=perturbation_torque,
            penetration_threshold=penetration_threshold,
            contacts_idx=contacts_idx,
            nb_steps_force=nb_steps_force,
            disable_tqdm=disable_tqdm,
            randomize_force_dir=randomize_force_dir
        )
        
        obj_pose_resilience = self.evaluate_obj_pose_resilience(
            grasp_configs=grasp_configs,
            grasp_modes=grasp_modes,
            pop_size=pop_size,
            gripper=gripper,
            fingers_dofs_idx=fingers_dofs_idx,
            w_t_obj=modified_w_t_obj,
            w_q_obj=modified_w_q_obj,
            compliancy=compliancy,
            penetration_threshold=penetration_threshold,
            force=perturbation_force,
            torque=perturbation_torque,
            contacts_idx=contacts_idx,
            nb_steps_force=nb_steps_force,
            randomize_force_dir=randomize_force_dir,
            num_obj_pose_randomizations=num_obj_pose_randomizations,
            obj_pose_noise_t_std=obj_pose_noise_t_std,
            obj_pose_noise_r_std=obj_pose_noise_r_std,
            disable_tqdm=disable_tqdm,
        )
        
        ##### Compute final evaluation score
        grasping_score, single_scores = self.compute_evaluation_score(
            grasping_validity=grasping_validity,
            force_endurance_score=force_endurance_score,
            contact_surface_score=contact_surface_score,
            score_t=score_t,
            score_r=score_r,
            finger_vel_score=finger_vel_score,
            obj_pose_resilience=obj_pose_resilience,
            score_weights=score_weights
        )
        # print(f"Grasping score: {single_scores.force_endurance_score[0].cpu().numpy()},\n {single_scores.contact_surface_score[0].cpu().numpy()},\n {single_scores.obj_motion_score[0].cpu().numpy()},\n {single_scores.finger_vel_score[0].cpu().numpy()}")
        # pdb.set_trace()
        
        return obj_t_tool, obj_q_tool, modified_w_t_obj, modified_w_q_obj, finger_qpos_final, grasping_score, grasping_validity, genome_joint_config, single_scores
    
    
    def compute_neighbors_score(self, current_obj_t_tool, current_obj_q_tool, current_grasping_score):
        
        # use genomes generated at the previous step to compute the diversity score   
        obj_t_tool = torch.cat((current_obj_t_tool, self.obj_t_tool_archive), dim=0)
        obj_q_tool = torch.cat((current_obj_q_tool, self.obj_q_tool_archive), dim=0)
        grasping_score = torch.cat((current_grasping_score, self.grasping_score_archive), dim=0)        
        
        threshold_t = 0.02
        threshold_q = 0.2
        min_number_of_neighbors = 2
        
        # compute the diversity score only for the best genomes in the current population
        # _, best_indices = torch.sort(current_grasping_score, descending=True)
        # number_of_best = pop_size
        # best_indices = best_indices[:number_of_best] 
        # best_obj_t_tool = obj_t_tool[best_indices]
        # best_obj_q_tool = obj_q_tool[best_indices]
        
        # compute euclidean distance btw the best genomes and all the other genomes
        euclidean_distances = torch.cdist(current_obj_t_tool, obj_t_tool)
        mask_t = torch.where(euclidean_distances < threshold_t, torch.ones_like(euclidean_distances), torch.zeros_like(euclidean_distances)).bool()
        
        q_error = batch_quat_mult_torch(quat_conjugate_torch(current_obj_q_tool), obj_q_tool)
        
        # compute the quaternion distance btw the best genomes and the other genomes that are close in euclidean distance
        rotation_distances = 2*torch.atan2(torch.norm(q_error[:, :, 1:], dim=2), torch.abs(q_error[:, :,0]))  # shape: (num_close,)
        
        # weight the score of the neighbors based on the distance and the grasping score
        mask_rot = torch.where(rotation_distances < threshold_q, torch.ones_like(rotation_distances), torch.zeros_like(rotation_distances)).bool()
        neighbors_idx = mask_t & mask_rot
        n_neighbors = torch.sum(neighbors_idx, dim=1)
        pdb.set_trace()
        score_neighbors = torch.sum(grasping_score[None, :] * neighbors_idx, dim=1) / n_neighbors    
        
        def norm_pdf(x, loc=0.0, scale=1.0):
            x = torch.as_tensor(x, dtype=torch.float32)
            exp = torch.exp(-0.5 * ((x - loc) / scale) ** 2)/ (scale * (2 * torch.pi) ** 0.5)
            return exp / torch.max(exp)
        
        euclidean_distances_neighbors = torch.where(neighbors_idx, euclidean_distances, torch.tensor(float('inf')))
        rotation_distances_neighbors = torch.where(neighbors_idx, rotation_distances, torch.tensor(float('inf')))
        
        distance_t = norm_pdf(euclidean_distances_neighbors, loc=0.0, scale=threshold_t/3)
        distance_q = norm_pdf(rotation_distances_neighbors, loc=0.0, scale=threshold_q/3)
        tot_distance = distance_t * distance_q
        
        weighted_scores = torch.sum(score_neighbors.unsqueeze(1) * tot_distance, dim=1)/n_neighbors
        mask_num_neighbors = torch.where(n_neighbors > min_number_of_neighbors, torch.ones_like(n_neighbors), torch.zeros_like(n_neighbors)).bool()
        
        weighted_scores = torch.where(mask_num_neighbors, weighted_scores, torch.zeros_like(weighted_scores))
        # normalize the score to be between 0 and 1
        max = torch.max(weighted_scores)
        if max > 0:
            weighted_scores = weighted_scores / max
            
        # Score must not be higher than the current score, neighbors cannot push the score higher.
        normalized_score = torch.where(weighted_scores < current_grasping_score, weighted_scores, current_grasping_score)
        
        self.obj_t_tool_archive = current_obj_t_tool
        self.obj_q_tool_archive = current_obj_q_tool
        self.grasping_score_archive = current_grasping_score

        return normalized_score, neighbors_idx
    
    
    
    def save_and_load(self):
        
        torch.save(grasp_configs, "grasp_configs.pt")
        np.save("genome_list.npy", genome_list)
        {"format": "genome: [x,y,z,qw,qx,qy,qz], behaviour descriptor: [theta,phi,omega]", "idx": 20181, "genome": [-0.05626337602734566, -0.020258666947484016, 0.15490996837615967, 0.04733971133828163, 0.9519253969192505, 0.3018546402454376, -0.021929321810603142, 0.4717143476009369, 1.263217568397522, 1.2829797267913818, 1.6353989839553833, 0.4704105257987976, 0.46245521306991577, 1.15337336063385, 1.6355228424072266, 0.47056102752685547, 0.44958916306495667, 1.0543912649154663, 1.6381837129592896, 1.091453194618225, 1.163774847984314, 0.43839773535728455, 1.5088919401168823], "grasping_score": 0.6750018908887909, "behavior_descriptor": [-2.796, 0.368, 3.047], "genome_joint_config": [-1.8203074932098389, 0.5571994185447693, 2.7544593811035156, -2.1147890090942383, -0.10032158344984055, 1.43887197971344, -2.168825626373291, 0.4717143476009369, 1.263217568397522, 1.2829797267913818, 1.6353989839553833, 0.4704105257987976, 0.46245521306991577, 1.15337336063385, 1.6355228424072266, 0.47056102752685547, 0.44958916306495667, 1.0543912649154663, 1.6381837129592896, 1.091453194618225, 1.163774847984314, 0.43839773535728455, 1.5088919401168823], "single_scores": [1.0, 1.0, 0.0002577552515270386, 0.03622708894850192, 0.5000014006583636]}

        # grasp_configs = torch.load("grasp_configs.pt")
        grasp_configs = torch.tensor([-1.821360468864441, 0.5571069717407227, 2.7553226947784424, -2.105031728744507, -0.10906784236431122, 1.4526022672653198, -2.1684446334838867, 0.44543761014938354, 1.2857099771499634, 1.319408893585205, 1.6317052841186523, 0.47041329741477966, 0.45471975207328796, 1.145830750465393, 1.6349033117294312, 0.4705675542354584, 0.4362855553627014, 1.050678014755249, 1.6408004760742188, 1.0923655033111572, 1.1637868881225586, 0.4396494925022125, 1.5165636539459229])
        # genome_list = np.load("genome_list.npy", allow_pickle=True)
        # i = 0
        genome_list = torch.tensor([[-0.028721969574689865, -0.06889861822128296, 0.1690707951784134, -0.11159193515777588, 0.8918008208274841, 0.4055705964565277, -0.16658730804920197, 0.4710180163383484, 0.9411207437515259, 0.9433513879776001, 0.9443411231040955, 0.44130730628967285, 0.7676435708999634, 0.8361628651618958, 0.9020282626152039, 0.3949052393436432, 0.6404151320457458, 0.7691116333007812, 0.8817568421363831, 0.9407892823219299, 1.0266542434692383, 0.6364254355430603, 0.8499560952186584]])
        
        # grasp_configs = grasp_configs[i:qd_params["pop_size"]+i]
        self.simulator.robot.set_dofs_position(grasp_configs)
        self.simulator.scene.step()

        print(f"genome_list = {genome_list}")
    

