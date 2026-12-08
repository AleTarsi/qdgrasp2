
"""This module manages the outcome archive during the whole exploration process """

from ast import If
import pdb
import random

import numpy as np
import os

import torch
from qdgrasp2.quaternions import quat_to_euler_torch, quat_mult_torch, quat_conjugate_torch, quat_rotate_torch
from qdgrasp2.gripper import Gripper
from qdgrasp2.device import DEVICE
import json
import time
from population import Population
from evaluation import EvaluationScore


from qdgrasp2.paths import LOCAL_DATA_DIR


class BehaviorDescriptor:
    @staticmethod
    def get_pos_box():
        return slice(0, 1)
    @staticmethod
    def get_rot_box():
        return slice(1, 2)
    @staticmethod
    def get_graspmode():
        return slice(2, 3)

class Archive():
    def __init__(self, object_name, pop_size):
        
        self.archive_map : dict  = dict()
        self.pregrasp_clearance = None  # Gripper.pregrasp_clearance, set by store() and written in the header
        
        experiment_name = f"{time.strftime('%Y-%m-%d')}_Time_{time.strftime('%H-%M-%S')}_{object_name}"          
        self.run_name = experiment_name  # folder of this run in local_data/
        self.archive_path = os.path.join(LOCAL_DATA_DIR, experiment_name, ".archive")
        os.makedirs(os.path.join(LOCAL_DATA_DIR, experiment_name), exist_ok=True)
    
    def select_MAP_Elite_Success_Explorer(self, pop_size):
        "Return a list of genomes to be mutated, selected from the archive and random individuals."
        
        size_selection = pop_size // 2 
        if size_selection == 0: size_selection = 1  # Ensure at least one parent is selected
        orderer_archive_only_True = self.order_by_fitness()
        success_parents = orderer_archive_only_True[:size_selection]
        
        selected_genomes: list[np.ndarray] = []
        selected_configs: list = []
        
        def extract_genomes_and_configs(individuals):
            genomes = [ind["genome"] for ind in individuals]
            configs = [ind["pregrasp_joint_config"] for ind in individuals]
            grasp_modes = [ind["behavior_descriptor"][BehaviorDescriptor.get_graspmode()] for ind in individuals]
            w_t_objs = [ind["w_t_obj"] for ind in individuals]
            w_q_objs = [ind["w_q_obj"] for ind in individuals]
            return genomes, configs, grasp_modes, w_t_objs, w_q_objs
        
        # If there are no successful individuals, return Nones
        if len(success_parents) == 0:
            selected_genomes = None
            selected_configs = None
            selected_grasp_modes = None
            selected_w_t_objs = None
            selected_w_q_objs = None
            return selected_genomes, selected_configs, selected_grasp_modes, selected_w_t_objs, selected_w_q_objs
        
        weights = [ind["grasping_score"] for ind in success_parents]
        if sum(weights) == 0:
            weights = [1] * len(success_parents)  # Assign equal weights if all fitness values are zero
        
        # Return success individuals
        if len(success_parents) >= size_selection:
            selected_success = random.choices(success_parents, weights=weights, k=size_selection)
        else:
            selected_success = (
                success_parents
                + random.choices(success_parents, weights=weights, k=size_selection - len(success_parents))
            )
        
        genomes_success, configs_success, grasp_modes, w_t_objs, w_q_objs = extract_genomes_and_configs(selected_success)
        selected_genomes = genomes_success
        selected_configs = configs_success
        selected_grasp_modes = grasp_modes
        selected_w_t_objs = w_t_objs
        selected_w_q_objs = w_q_objs

        return selected_genomes, selected_configs, selected_grasp_modes, selected_w_t_objs, selected_w_q_objs

    def create_archive_entry(self, id, genome, grasping_score, behavior_descriptor, pregrasp_joint_config, single_scores, w_t_obj, w_q_obj):
        return {
            "id": id,
            "genome": genome,
            "grasping_score": grasping_score,
            "single_scores": single_scores,
            "behavior_descriptor": tuple(int(x) for x in behavior_descriptor),
            "pregrasp_joint_config": pregrasp_joint_config,
            "w_t_obj": w_t_obj,
            "w_q_obj": w_q_obj
        }
        
    def create_archive_header(self):
        return {
            "id": "str",
            "genome": "[x,y,z,qw,qx,qy,qz,finger_dofs]",
            "grasping_score": "float",
            "single_scores": ["force_endurance_score", "contact_surface_score", "obj_motion_score", "finger_vel_score", "obj_pose_resilience"],
            "behavior_descriptor": "[x,y,z,roll,pitch,yaw,grasp_mode]",
            "pregrasp_joint_config": "[joint1, joint2, ...]",
            "pregrasp_clearance": self.pregrasp_clearance,
            "w_t_obj": "[x,y,z]",
            "w_q_obj": "[qw,qx,qy,qz]"
        }
    
    @staticmethod
    def resolve_run_name(run: str = "") -> str:
        """Folder name of a run in local_data/: `run` as a folder name or path, or the latest run if empty."""
        if run == "":
            runs = sorted(d for d in os.listdir(LOCAL_DATA_DIR) if os.path.isdir(os.path.join(LOCAL_DATA_DIR, d))) \
                if os.path.isdir(LOCAL_DATA_DIR) else []
            if not runs:
                raise FileNotFoundError(f"No runs found in {LOCAL_DATA_DIR}")
            return runs[-1]  # names start with the date and time, so the last one is the latest
        run_name = os.path.basename(os.path.normpath(run))
        if not os.path.isdir(os.path.join(LOCAL_DATA_DIR, run_name)):
            raise FileNotFoundError(f"Run '{run_name}' not found in {LOCAL_DATA_DIR}")
        return run_name

    @staticmethod
    def get_archive_info(run_name: str = ""):
        # Read the json archive of the given run, or of the latest one
        run_name = Archive.resolve_run_name(run_name)
        info = json.loads(open(os.path.join(LOCAL_DATA_DIR, run_name, f"generation_info.json"), 'r').read())
        return info, run_name
    

    def save_archive(self, name_jsonl: str, archive: list):
        # Save the filtered archive to a separate file
        with open(name_jsonl, "w", encoding="utf-8") as f:
            # Header
            f.write(json.dumps(self.create_archive_header()) + "\n")
            # Archive entries
            for entry in archive:
                f.write(json.dumps(entry, default=self.convert) + "\n")
    
    @staticmethod
    def load_archive(run_name: str = ""):
        # Read the json archive of the given run, or of the latest one
        run_name = Archive.resolve_run_name(run_name)
        print(f"Selected the run: {run_name}")
        archive_path = os.path.join(LOCAL_DATA_DIR, run_name, f"archive_filtered.jsonl")
        
        print(f"Loading archive from: {archive_path}")
        ids = []
        genomes = []
        grasping_score = []
        pregrasp_configs = []
        grasp_modes = []
        w_t_obj = []
        w_q_obj = []
        with open(archive_path, 'r') as f:
            next(f) # Skip the header line
            for line in f:
                data = json.loads(line)
                # Process the data as needed
                ids.append(data["id"])
                genomes.append(data["genome"])
                pregrasp_configs.append(data["pregrasp_joint_config"])
                grasping_score.append(data["grasping_score"])
                grasp_modes.append(data["behavior_descriptor"][BehaviorDescriptor.get_graspmode()])
                w_t_obj.append(data["w_t_obj"])
                w_q_obj.append(data["w_q_obj"])
            
        return run_name, np.array(ids), np.array(genomes), np.array(grasping_score), np.array(pregrasp_configs), np.array(grasp_modes), np.array(w_t_obj), np.array(w_q_obj)

    def filter_archive(self, ordered_archive, single_scores_thresholds: dict, max_size: int = 250):
        """Filter archive entries using all configured score thresholds."""
        data = single_scores_thresholds

        if not ordered_archive:
            return []

        conditions = np.array([
            [
                elem["grasping_score"] >= data["min_grasp_score"],
                elem["single_scores"]["force_endurance_score"] >= data["force_endurance_threshold"],
                elem["single_scores"]["contact_surface_score"] >= data["contact_threshold"],
                elem["single_scores"]["obj_motion_score"] >= data["obj_motion_threshold"],
                elem["single_scores"]["finger_vel_score"] >= data["finger_motion_threshold"],
                elem["single_scores"]["obj_pose_resilience"] >= data["obj_pose_resilience_threshold"],
            ]
            for elem in ordered_archive
        ], dtype=bool)

        mask = np.all(conditions, axis=1)

        filtered_archive = [elem for elem, keep in zip(ordered_archive, mask) if keep]
        filtered_archive = filtered_archive[:max_size]
        
        return filtered_archive

    def store(self, 
              obj_t_tool: torch.Tensor,
              obj_q_tool: torch.Tensor,
              w_t_obj: torch.Tensor,
              w_q_obj: torch.Tensor,
              finger_qpos_final: torch.Tensor,
              gripper: Gripper,
              grasping_score: torch.Tensor,
              grasp_modes: torch.Tensor,
              pregrasp_joint_config: torch.Tensor,
              grasp_gen_bb: torch.Tensor,
              single_scores: EvaluationScore,
              generation: int,
              pop_size: int,
              qd_params: dict):

        self.pregrasp_clearance = gripper.pregrasp_clearance

        # Convert quaternion to Euler angles for behavior descriptor
        tool_q_ee = torch.tensor(gripper.ee_params["tool_q_ee"], device=obj_q_tool.device, dtype=torch.float32).repeat(pop_size, 1)
        obj_q_ee = quat_mult_torch(quat_conjugate_torch(tool_q_ee), obj_q_tool)
        obj_r_ee = quat_to_euler_torch(obj_q_ee)
        
        device = DEVICE
        
        ### ROTATION SPACE
        bin_per_axis = qd_params["bin_per_axis_rot"]  # Number of regions to divide the space into

        # Region of each grasp over [-pi, pi]^3; round-off just past +-pi goes to the edge region
        rot_min, rot_max = [-np.pi] * 3, [np.pi] * 3
        region_bins_rot = torch.Tensor(Population.region_index(obj_r_ee, rot_min, rot_max, bin_per_axis))
        region_bins_rot = region_bins_rot.cpu().numpy()
        
        ### TRANSLATION SPACE
        tool_t_ee = torch.tensor(gripper.ee_params["tool_t_ee"], device=device, dtype=torch.float32).repeat(pop_size, 1)
        obj_t_ee = obj_t_tool + quat_rotate_torch(obj_q_tool, tool_t_ee)
        
        bin_per_axis = qd_params["bin_per_axis_trans"]  # Number of regions to divide the space into
        
        # Region of each grasp's fingertip point in the grasp box; points outside the box go to the nearest edge region.
        # grasp_gen_bb first dim is batch dim, then min and max corners, then xyz coordinates
        region_bins_tran = torch.Tensor(Population.region_index(obj_t_ee, grasp_gen_bb[0, 0], grasp_gen_bb[0, 1], bin_per_axis))
        region_bins_tran = region_bins_tran.cpu().numpy()
        
        # Convert tensors to numpy arrays 
        obj_t_tool = obj_t_tool.cpu().numpy()
        obj_q_tool = obj_q_tool.cpu().numpy()
        w_t_obj = w_t_obj.cpu().numpy()
        w_q_obj = w_q_obj.cpu().numpy()
        finger_qpos_final = finger_qpos_final.cpu().numpy()
        grasping_score = grasping_score.cpu().numpy()
        grasp_modes = grasp_modes.cpu().numpy()
        
        key_t = region_bins_tran.reshape(-1, 1)
        key_r = region_bins_rot.reshape(-1, 1)
        grasp_modes = grasp_modes.reshape(-1, 1)

        keys = np.concatenate((key_t, key_r, grasp_modes), axis=1)
        
        pregrasp_joint_config = pregrasp_joint_config.cpu().numpy()
        single_scores = single_scores.to_numpy()
        
        name_jsonl = self.archive_path.replace(".archive", "archive.jsonl")
        count = 0
        for i in range(pop_size):
            
            if grasping_score[i] < qd_params["grasping_threshold"]:
                continue
            
            key = tuple(keys[i])  # Convert the key to a tuple for dictionary usage
            
            # Key and entry of the possible element to add
            new_entry = self.create_archive_entry(
                id=generation * pop_size + i,
                genome=np.concatenate((obj_t_tool[i], obj_q_tool[i], finger_qpos_final[i]), axis=0),
                grasping_score=grasping_score[i],
                behavior_descriptor=keys[i],
                pregrasp_joint_config=pregrasp_joint_config[i],
                single_scores={key: single_scores[key][i] for key in single_scores.keys()},
                w_t_obj=w_t_obj[i],
                w_q_obj=w_q_obj[i]
            )
            
            # Keep the better of the new grasp and the one already in this cell of the archive
            if key in self.archive_map:
                if grasping_score[i] > self.archive_map[key]["grasping_score"]:
                    self.archive_map[key] = new_entry
                    count += 1
            else:
                self.archive_map[key] = new_entry
                
        print(f"Genome was substituted in the archive {count} times.")
        
        ordered_archive = self.order_by_fitness(threshold=qd_params["grasping_threshold"])
        filtered_archive = self.filter_archive(ordered_archive, qd_params["archive_thresholds"], max_size=qd_params["archive_max_size"])

        # Save the entire archive to a JSONL file
        self.save_archive(name_jsonl, ordered_archive)
        # Save the filtered archive to a separate JSONL file
        self.save_archive(name_jsonl.replace(".jsonl", "_filtered.jsonl"), filtered_archive)

        print(f"archive stored in {name_jsonl}")
        
        return filtered_archive
        
    def order_by_fitness(self, threshold: float = 0):
        """Order archive individuals by fitness and compute archive statistics."""
        
        elements = np.array(list(self.archive_map.values()))
        mask = [el["grasping_score"] >= threshold for el in self.archive_map.values()]
        successful_elements = elements[mask]

        # Sort by fitness (descending)
        ordered_archive = sorted(
            successful_elements,
            key=lambda el: -el["grasping_score"],
        )

        return ordered_archive
    
    def statistics(self,
             start_time, 
             ordered_archive,
             generation,
             pop_size,
             object_name,
             w_t_obj,
             w_q_obj,
             baseline_grasp,
             end_effector_id):
            
        file_name = self.archive_path.replace(".archive", "generation_info.json")
        total_time = time.strftime("%H:%M:%S", time.gmtime( time.time() - start_time))
        
        data = {
            "object_name": object_name,
            "end_effector_id": end_effector_id,
            "generation": generation + 1,
            "pop_size": pop_size,
            "nbr_succes_in_archive": len(ordered_archive),
            "size_archive": len(self.archive_map),
            "total_execution_time": total_time,
            "w_t_obj": w_t_obj,
            "w_q_obj": w_q_obj,
            "baseline_grasp": baseline_grasp,
        }

        with open(file_name, "w") as f:
            json.dump(data, f, default=self.convert, indent=4)
            print("########GENERATION############")
            print(f"Execution time stored in {file_name}")
            print(f"Execution TIME = {total_time} seconds")
    
    
    @staticmethod
    def convert(o):
        if isinstance(o, dict):
            return o.values() #return value of dict
        if isinstance(o, np.generic):
            return o.item()  # Converts np.float32, np.int64, etc.
        if isinstance(o, np.ndarray):
            return o.tolist()  # Converts arrays to normal Python lists
        raise TypeError(f"Object of type {type(o)} is not JSON serializable")
    