"""This module processes the ppulation change, especially individual mutation"""

import pdb
import torch
import numpy as np
from qdgrasp2.quaternions import quat_rotate_torch, quat_mult_torch, rotvec_to_quat_torch, quat_conjugate_torch
from qdgrasp2.end_effectors import Gripper

class Population:
    def __init__(self):
        pass

    @staticmethod
    def create_genome(t, q, finger_qpos):
        return torch.concatenate((t, q, finger_qpos), dim=1)

    @staticmethod
    def idx_translation():
        return slice(0, 3)

    @staticmethod
    def idx_quaternion():
        return slice(3, 7)

    @staticmethod
    def idx_finger_qpos():
        return slice(7, None)
    
    @staticmethod
    def random_finger_joints(n_random: int, ndof: int, qpos_init_min: torch.Tensor, qpos_init_max: torch.Tensor, gripper: Gripper) -> tuple[torch.Tensor, torch.Tensor]:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Generate a random finger pose within the specified range for each individual in the population
        uniform_qpos = torch.rand(size=(n_random, ndof), dtype=torch.float32, device=device)
                    
        finger_qpos = qpos_init_min + uniform_qpos * (qpos_init_max - qpos_init_min)
        
        # Copy the values of finger_qpos for joints that are mirrored
        qpos_mirror = gripper.ee_params["qpos_mirror"]
        uniques = list(set(qpos_mirror))
        for unique in uniques:
            if unique != "":
                idx_unique = np.where(np.array(qpos_mirror) == unique)[0]
                finger_qpos[:, idx_unique] = finger_qpos[:, idx_unique[0]].unsqueeze(1).repeat(1, len(idx_unique))
            
        return finger_qpos
        

    @staticmethod
    def gen_random_finger_pose(n_random: int, gripper: Gripper) -> torch.Tensor:
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        qpos_init_min = torch.tensor(gripper.ee_params["qpos_init_min"], dtype=torch.float32, device=device)
        qpos_init_max = torch.tensor(gripper.ee_params["qpos_init_max"], dtype=torch.float32, device=device)            
        
        ndof = gripper.ee_params["ndof"]
        finger_qpos = Population.random_finger_joints(n_random, ndof, qpos_init_min, qpos_init_max, gripper)
            
        return finger_qpos
    
    @staticmethod
    def mutate_finger_pose(selected_parents: torch.Tensor, gripper: Gripper) -> tuple[torch.Tensor, int]:
        
        # TODO: Check if we need to change the finger mutation, now is equal to random case
        # An idea can be to open the fingers of a certain amount in degrees, proportionally to the force scaling use in the grasp mode.
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")   
        
        qpos_init_min = torch.tensor(gripper.ee_params["qpos_init_min"], dtype=torch.float32, device=device)
        qpos_init_max = torch.tensor(gripper.ee_params["qpos_init_max"], dtype=torch.float32, device=device)            
        
        ndof = gripper.ee_params["ndof"]
        
        n_random = selected_parents.shape[0]
        finger_qpos = Population.random_finger_joints(n_random, ndof, qpos_init_min, qpos_init_max, gripper)

        return finger_qpos
    
    
    @staticmethod
    def region_index(points: torch.Tensor, limits_min, limits_max, bin_per_axis: int) -> torch.Tensor:
        """Region of each point (N, 3) in a grid of bin_per_axis**3 regions over the box [limits_min, limits_max]:
        x_bin * bin_per_axis**2 + y_bin * bin_per_axis + z_bin. Points outside the box go to the nearest edge region."""
        bins = []
        for axis in range(3):
            limits = torch.linspace(float(limits_min[axis]), float(limits_max[axis]), steps=bin_per_axis + 1,
                                    dtype=points.dtype, device=points.device)
            # Inner boundaries only, so bins are 0..bin_per_axis-1
            bins.append(torch.bucketize(points[:, axis].contiguous(), limits[1:-1]))
        return bins[0] * bin_per_axis ** 2 + bins[1] * bin_per_axis + bins[2]

    @staticmethod
    def tool_to_ee_translation(obj_t_tool: torch.Tensor, obj_q_tool: torch.Tensor, gripper: Gripper) -> torch.Tensor:
        """Fingertip (ee) point of each grasp from its tool (wrist) pose, both in the object frame.
        Same conversion as mutate_genomes and Archive.store: obj_t_ee = obj_t_tool + obj_q_tool * tool_t_ee."""
        tool_t_ee = torch.tensor(gripper.ee_params["tool_t_ee"], dtype=obj_t_tool.dtype,
                                 device=obj_t_tool.device).repeat(obj_t_tool.shape[0], 1)
        return obj_t_tool + quat_rotate_torch(obj_q_tool, tool_t_ee)

    @staticmethod
    def bias_random_mutations(obj_min: torch.Tensor, obj_max: torch.Tensor, parents_obj_t_ee: torch.Tensor, n_random: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Pick n_random regions of the box, favouring regions with few parents, and return their min and max corners.
        parents_obj_t_ee are the parents' fingertip points in the object frame (see tool_to_ee_translation)."""

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        bin_per_axis = 3  # Number of regions to divide the space into

        x_limits = torch.linspace(obj_min[0], obj_max[0], steps=bin_per_axis+1, device=device)
        y_limits = torch.linspace(obj_min[1], obj_max[1], steps=bin_per_axis+1, device=device)
        z_limits = torch.linspace(obj_min[2], obj_max[2], steps=bin_per_axis+1, device=device)

        def region_idx_to_xyz(region_idx, bin_per_axis):
            x_bin = region_idx // (bin_per_axis ** 2)
            y_bin = (region_idx % (bin_per_axis ** 2)) // bin_per_axis
            z_bin = region_idx % bin_per_axis
            return x_bin, y_bin, z_bin

        # Region of each parent; parents outside the box are counted in the nearest edge region
        region_bins = Population.region_index(parents_obj_t_ee, obj_min, obj_max, bin_per_axis)
        count_list = [torch.sum(region_bins == i).item() for i in range(bin_per_axis ** 3)] # **3 for x, y, z
        
        total_genomes = parents_obj_t_ee.shape[0]
        probabilities = (total_genomes - torch.Tensor(count_list)) / total_genomes
        # Probabilities with size nbins, this function returns idx in [0, nbins-1], with P(i) = probabilities[i]
        sampled_indices = torch.multinomial(probabilities, n_random, replacement=True)

        # Region (x_bin, y_bin, z_bin) spans limits[bin] .. limits[bin + 1] on each axis
        x_bins, y_bins, z_bins = region_idx_to_xyz(sampled_indices, bin_per_axis)
        min_corner = torch.stack((x_limits[x_bins], y_limits[y_bins], z_limits[z_bins]), dim=1)
        max_corner = torch.stack((x_limits[x_bins + 1], y_limits[y_bins + 1], z_limits[z_bins + 1]), dim=1)
        
        return min_corner, max_corner

    @staticmethod
    def generate_random_mutations(n_random: int, w_t_obj: np.ndarray, w_q_obj: np.ndarray, grasp_gen_bb: torch.tensor, gripper: Gripper, selected_parents: torch.Tensor = None) -> torch.Tensor:
        # TODO: Generate Grasping poses starting from the obj center, and using approaching vectors
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
          
        obj_min_corner = grasp_gen_bb[:, 0, :]
        obj_max_corner = grasp_gen_bb[:, 1, :]
        
        tool_t_ee = torch.tensor(gripper.ee_params["tool_t_ee"], dtype=torch.float32, device=device).repeat(n_random, 1)
        
        # Generate random approach direction as unit vectors in 3D space plus a random rotation around that direction
        approach_direction = torch.normal(mean=0.0, std=1.0, size=(n_random, 4), dtype=torch.float32, device=device)
        approach_direction = approach_direction / torch.norm(approach_direction, dim=1, keepdim=True)  
        
        # Random contact point on the object's surface
        t_contact_norm = torch.rand(n_random, 3, dtype=torch.float32, device=device)  # Random points in [0, 1]
        
        # If selected_parents is provided, bias the random mutations towards unexplored areas
        if n_random > 0 and selected_parents is not None:
            # Bin parents by their fingertip point, the point random candidates are sampled as (genomes hold the wrist)
            parents_obj_t_ee = Population.tool_to_ee_translation(
                selected_parents[:, Population.idx_translation()],
                selected_parents[:, Population.idx_quaternion()],
                gripper,
            )
            min_corner, max_corner = Population.bias_random_mutations(obj_min_corner[0, :], obj_max_corner[0, :], parents_obj_t_ee, n_random)
        else:
            min_corner = obj_min_corner
            max_corner = obj_max_corner
        
        obj_t_ee = min_corner + t_contact_norm * (max_corner - min_corner) # Scale to object's bounding box
        obj_q_ee = torch.tensor([1,0,0,0], dtype=torch.float32, device=device).repeat(n_random, 1)
        
        # wrist/tool pose in the ee frame
        ee_q_tool = quat_conjugate_torch(approach_direction)  # Inverse of the approach direction quaternion
        ee_t_tool = -quat_rotate_torch(ee_q_tool, tool_t_ee)  # Rotate the tool translation into the ee frame and negate
        
        # end effector pose in the object frame
        obj_t_tool = obj_t_ee + quat_rotate_torch(obj_q_ee, ee_t_tool)
        obj_q_tool = quat_mult_torch(obj_q_ee, ee_q_tool)
        
        # end effector pose in the world frame
        w_t_tool = w_t_obj + quat_rotate_torch(w_q_obj, obj_t_tool)
        w_q_tool = quat_mult_torch(w_q_obj, obj_q_tool)
        
        finger_qpos = Population.gen_random_finger_pose(n_random, gripper)
        
        genome_random_t = w_t_tool
        genome_random_q = w_q_tool
        finger_qpos = finger_qpos

        selected_genomes = Population.create_genome(genome_random_t, genome_random_q, finger_qpos)
        return selected_genomes

    @staticmethod
    def mutate_genomes(selected_parents, parents_w_t_objs, parents_w_q_objs, grasp_gen_bb, mutation_coef_xyz, mutation_coef_q, gripper: Gripper):

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        obj_t_tool = torch.tensor(selected_parents[:, Population.idx_translation()], dtype=torch.float32, device=device)
        obj_q_tool = torch.tensor(selected_parents[:, Population.idx_quaternion()], dtype=torch.float32, device=device)
        
        obj_diagonal = torch.linalg.norm(grasp_gen_bb[0, 1, :] - grasp_gen_bb[0, 0, :])
        
        n_genomes = selected_parents.shape[0]
        
        # Divide by 2 to keep mutation 95% of the time within the specified range
        half_mutation_coef_xyz = obj_diagonal * mutation_coef_xyz / 2
        half_mutation_coef_q = mutation_coef_q / 2

        # Mutate translation part with Gaussian noise.
        # mutation_t = np.random.normal(scale=half_mutation_coef_xyz, size=(n_genomes, 3))
        mutation_t = torch.normal(mean=0, std=half_mutation_coef_xyz, size=(n_genomes, 3), dtype=torch.float32, device=device)
        tool_t_ee = torch.tensor(gripper.ee_params["tool_t_ee"], dtype=torch.float32, device=device).repeat(n_genomes, 1)
        tool_q_ee = torch.tensor(gripper.ee_params["tool_q_ee"], dtype=torch.float32, device=device).repeat(n_genomes, 1)
        
        # obj_t_ee = obj_q_tool * tool_t_ee + obj_t_tool
        obj_t_ee = obj_t_tool + quat_rotate_torch(obj_q_tool, tool_t_ee)
        obj_t_ee_mutated = obj_t_ee + mutation_t
        obj_q_ee = quat_mult_torch(obj_q_tool, tool_q_ee)
                
        obj_t_tool_mutated = obj_t_ee_mutated + quat_rotate_torch(obj_q_ee, -tool_t_ee)

        # Mutate quaternion part with Gaussian noise
        axis = torch.normal(mean=0, std=1.0, size=(n_genomes, 3), dtype=torch.float32, device=device)
        axis /= torch.linalg.norm(axis, dim=1, keepdim=True)  # Normalize to unit vectors

        # Using a normal distribution
        angle = torch.normal(mean=0, std=half_mutation_coef_q, size=(n_genomes,1), dtype=torch.float32, device=device)  # Random angles in radians
        delta_q = rotvec_to_quat_torch((angle * axis))  # Shape (N, 4)
        obj_q_tool_mutated = quat_mult_torch(obj_q_tool, delta_q)  # Apply the rotation to the original quaternions

        # Finger positions needs to be reset
        mutated_finger_qpos = Population.mutate_finger_pose(selected_parents, gripper=gripper)
        
        w_t_tool = parents_w_t_objs + quat_rotate_torch(parents_w_q_objs, obj_t_tool_mutated)
        w_q_tool = quat_mult_torch(parents_w_q_objs, obj_q_tool_mutated)
        
        mutated_finger_qpos = mutated_finger_qpos
        
        mutated_genomes = Population.create_genome(w_t_tool, w_q_tool, mutated_finger_qpos)
        return mutated_genomes

    @staticmethod
    def get_mutated_genomes(
        selected_parents,
        parents_configs,
        grasp_modes,
        parents_w_t_objs,
        parents_w_q_objs,
        pop_size,
        gripper: Gripper,
        original_w_t_obj,
        original_w_q_obj,
        grasp_gen_bb,
        mutation_coef_xyz,
        mutation_coef_q,
    ):
        if selected_parents is None:
            n_random = pop_size
            selected_parents = Population.generate_random_mutations(
                n_random, original_w_t_obj, original_w_q_obj, grasp_gen_bb, gripper
            )
            parents_configs = [None] * n_random
            
            grasp_modes= gripper.get_random_grasp_modes(n_random)
            
            return selected_parents, parents_configs, grasp_modes, original_w_t_obj, original_w_q_obj

        # Select successes and fill the rest with random individuals
        selected_parents = np.asarray(selected_parents, dtype=float)
        parents_configs = np.asarray(parents_configs, dtype=float)
        grasp_modes = np.asarray(grasp_modes, dtype=int)
        parents_w_t_objs = np.asarray(parents_w_t_objs, dtype=float)
        parents_w_q_objs = np.asarray(parents_w_q_objs, dtype=float)
        
        current_nb_parents = selected_parents.shape[0]
        target_nb_success = pop_size // 2
        if target_nb_success == 0:
            target_nb_success = 1  # Ensure at least one parent is selected if pop_size is very small

        # If we have more parents than the target number of successes, we can sample without replacement
        if current_nb_parents > target_nb_success:
            selected_indices = np.random.choice(range(current_nb_parents), target_nb_success, replace=False)
        else:
            selected_indices = np.random.choice(range(current_nb_parents), target_nb_success, replace=True)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        selected_parents = torch.from_numpy(selected_parents[selected_indices]).to(device).float()
        parents_configs = torch.from_numpy(parents_configs[selected_indices]).to(device).float()
        grasp_modes = torch.from_numpy(grasp_modes[selected_indices]).to(device).int() 
        parents_w_t_objs = torch.from_numpy(parents_w_t_objs[selected_indices]).to(device).float()
        parents_w_q_objs = torch.from_numpy(parents_w_q_objs[selected_indices]).to(device).float()
        
        # Fill the rest of the population with random individuals (pop_size - pop_size//2 when pop_size is odd)
        target_nb_random = pop_size - target_nb_success
        
        rand_w_t_obj = original_w_t_obj[:target_nb_random]
        rand_w_q_obj = original_w_q_obj[:target_nb_random]
        
        # Mutate selected parents and generate random individuals
        genome_mutated = Population.mutate_genomes(
            selected_parents, parents_w_t_objs, parents_w_q_objs, grasp_gen_bb, mutation_coef_xyz, mutation_coef_q, gripper
        )

        genome_random = Population.generate_random_mutations(target_nb_random, rand_w_t_obj, rand_w_q_obj, grasp_gen_bb, gripper, selected_parents)
        genome_list = torch.cat((genome_mutated, genome_random), dim=0)
        
        random_grasp_modes = gripper.get_random_grasp_modes(target_nb_random)
        grasp_modes = torch.cat((grasp_modes, random_grasp_modes), dim=0)
        
        w_t_obj = torch.cat((parents_w_t_objs, rand_w_t_obj), dim=0)
        w_q_obj = torch.cat((parents_w_q_objs, rand_w_q_obj), dim=0)
        
        # Reset finger positions for all parents configurations.
        idx = Population.idx_finger_qpos()
        parents_configs[:, idx] = genome_list[:target_nb_success, idx]  # Reset finger positions for all
        
        return genome_list, parents_configs, grasp_modes, w_t_obj, w_q_obj
