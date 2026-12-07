#!/usr/bin/env python3

import pdb
from typing import Dict, List
from tqdm import tqdm
import time
import numpy as np

from qdgrasp2.utils import get_qd_params, get_simulation_params, get_end_effector_params, get_obj_bounds

# from population import 
from archive import Archive
from evaluation import EvaluationSimulation
from genesis_simulation import Genesis_simulation

import torch
from qdgrasp2.device import DEVICE
from qdgrasp2.end_effectors import create_gripper, Gripper


class QDTrajectory():
    "Defines QDTraj"

    def __init__(self, qd_params_path, object_name="", end_effector_id=""):
        
        # qd_params.yaml, with the command-line overrides applied; both phases use these
        qd_params = get_qd_params(qd_params_path)
        if object_name != "":
            qd_params["object_name"] = object_name
        if end_effector_id != "":
            qd_params["end_effector_id"] = end_effector_id
        self.qd_params = qd_params
        sim_params = get_simulation_params()
        
        self.object_name = qd_params["object_name"]
        print(f"Object: {self.object_name}, end effector: {qd_params['end_effector_id']}")
            
        pop_size = qd_params["pop_size"]
            
        self.qd_archive: Archive = Archive(
            object_name=self.object_name,
            pop_size=pop_size
        )
        
        if pop_size <= 10:
            render_mode = True
        else:
            render_mode = False
            
        # render_mode = True

        simulator = Genesis_simulation(end_effector_id=qd_params["end_effector_id"], robot_id=qd_params["robot_id"])
        simulator.build_scene(
            pop_size=pop_size,
            w_t_obj= sim_params["w_t_obj"],
            w_q_obj= sim_params["w_q_obj"],
            scale_object=1,
            render_mode=render_mode,
            object_name=self.object_name,
            end_effector_id=qd_params["end_effector_id"],
            obj_vis_mode=sim_params["vis_object_collision"],
            robot_vis_mode=sim_params["vis_robot_collision"],
            contact_vis=sim_params["vis_contacts"]
        )
        
        self.qd_evaluation = EvaluationSimulation(simulator)
        
    def genereation_iteration_process(self, start_time):
        "This function is the core of QDTraj, it is the generation loop based on selection-mutation and evaluation process"

        qd_params = self.qd_params
        sim_params = get_simulation_params()
        gripper = create_gripper(qd_params["end_effector_id"])
        
        nb_generations = qd_params["nb_generations"]
        pop_size = qd_params["pop_size"]
        original_w_t_obj = sim_params["w_t_obj"]
        original_w_q_obj = sim_params["w_q_obj"]      
        
        # Grasp box: the mesh's bounding box, centred on (min + max) / 2, grown by offset_around_object
        mesh_min, mesh_max = get_obj_bounds(self.object_name)
        grasp_gen_min_corner = mesh_min - np.array([sim_params["offset_around_object"]]*3)
        grasp_gen_max_corner = mesh_max + np.array([sim_params["offset_around_object"]]*3)
        grasp_gen_bb = torch.tensor(
            np.stack([grasp_gen_min_corner, grasp_gen_max_corner]),
            dtype=torch.float32,
            device=DEVICE,
        ).repeat(pop_size, 1, 1)
        
        fingers_dofs_idx = self.qd_evaluation.simulator.get_end_effector_joints_idx()
        
        perturbation_force, perturbation_torque = self.qd_evaluation.perturbation_magnitudes(
            sim_params["perturbation_force_factor"], sim_params["perturbation_torque_arm"])
        print(f"Perturbation: {perturbation_force:.2f} N, {perturbation_torque:.3f} Nm "
              f"(factor {sim_params['perturbation_force_factor']} x weight, mass {self.qd_evaluation.simulator.object_mass:.3f} kg)")
        
        for generation in tqdm(range(nb_generations), desc="total_generations"):
            
            # At early evolution stages keep exploring regions that were less explored. At later stages, focus on improving the best solutions.
            evolution_stage = 0 if generation/nb_generations < 0.8 else 1
            
            rand_w_t_obj, rand_w_q_obj = self.qd_evaluation.randomize_obj_pose(pop_size=pop_size, original_w_t_obj=original_w_t_obj, original_w_q_obj=original_w_q_obj)
            
            self.qd_evaluation.prepare_scene(
                w_t_obj=rand_w_t_obj,
                w_q_obj=rand_w_q_obj,
            )

            # Select parents to be mutated from archive
            selected_parents, parents_configs, grasp_modes, parents_w_t_objs, parents_w_q_objs = self.qd_archive.select_MAP_Elite_Success_Explorer(
                pop_size=qd_params["pop_size"],
            )
            
            # Generate mutated genomes from selected parents and random individuals unitil reaching the population size
            genome_list, grasp_configs, grasp_modes, w_t_obj, w_q_obj = self.qd_evaluation.gen_mutated_valid_genomes(
                selected_parents=selected_parents,
                parents_configs=parents_configs,
                parents_grasp_modes=grasp_modes,
                parents_w_t_objs=parents_w_t_objs,
                parents_w_q_objs=parents_w_q_objs,
                gripper=gripper,
                grasp_gen_bb=grasp_gen_bb,
                pop_size=qd_params["pop_size"],
                original_w_t_obj=rand_w_t_obj,
                original_w_q_obj=rand_w_q_obj,
                mutation_coef_xyz=qd_params["mutation_coef_xyz"],
                mutation_coef_q=qd_params["mutation_coef_q"],
                penetration_threshold=sim_params["penetration_threshold"],
                max_candidate_batches=qd_params["max_candidate_batches"],
            )
            
            ######################################################
            debug = False
            if debug == True:
                self.qd_evaluation.save_and_load()
            ######################################################
            
            obj_t_tool, obj_q_tool, modified_w_t_obj, modified_w_q_obj, finger_qpos_final, grasping_score, grasping_validity, genome_joint_config, single_scores = (
                self.qd_evaluation.evaluation_process(
                    grasp_configs,
                    grasp_modes=grasp_modes,
                    pop_size=qd_params["pop_size"],
                    gripper=gripper,
                    fingers_dofs_idx=fingers_dofs_idx,
                    w_t_obj=w_t_obj,
                    w_q_obj=w_q_obj,
                    perturbation_force=perturbation_force,
                    perturbation_torque=perturbation_torque,
                    num_obj_pose_randomizations=qd_params["num_obj_pose_randomizations"],
                    compliancy="default",
                    score_weights=qd_params["score_weights"],
                    penetration_threshold=sim_params["penetration_threshold"],
                    disable_tqdm=True,
                )
            )
            
            if gripper.end_effector_id == "wonik_allegro_hand":
                finger_qpos_final = finger_qpos_final[:, [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]]
                
            ordered_archive = self.qd_archive.store(
                obj_t_tool, 
                obj_q_tool, 
                modified_w_t_obj,
                modified_w_q_obj,
                finger_qpos_final, 
                gripper,
                grasping_score, 
                grasp_modes,
                genome_joint_config, 
                grasp_gen_bb,
                single_scores,
                generation,
                pop_size,
                evolution_stage,
                qd_params
            )
            
            self.qd_archive.statistics(
                start_time=start_time,
                ordered_archive=ordered_archive,
                generation=generation,
                pop_size=qd_params["pop_size"],
                object_name=self.object_name,
                w_t_obj=sim_params["w_t_obj"],
                w_q_obj=sim_params["w_q_obj"],
                baseline_grasp="MAP-Elite",
                end_effector_id=qd_params["end_effector_id"]
            )
            
        print(f"END {nb_generations} generations")


def main():
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("--object_name", type=str, default="", help="Default: object_name in qd_params.yaml.")
    parser.add_argument("--end_effector_id", type=str, default="",
                        help="Default: end_effector_id in qd_params.yaml. One of the grippers in end_effector.yaml.")
    parser.add_argument("--qd_params_path", type=str, default=None)
    parser.add_argument("--export", action="store_true",
                        help="At the end, export this run's filtered archive to local_data/<run>/<object>.json (as convert_results.py does).")
    args = parser.parse_args()
    
    
    start : float = time.time()
    QDTraj_algo : QDTrajectory = QDTrajectory(args.qd_params_path, args.object_name, args.end_effector_id)
    QDTraj_algo.genereation_iteration_process(start_time=start)
    
    if args.export:
        from convert_results import export_run
        export_run(QDTraj_algo.qd_archive.run_name)
    
    width = 35
    text = "END"

    print("\n".join([
            "#" * width,
            "#" * width,
            "#" * width,
            "#" + " " * (width - 2) + "#",
            "#" + text.center(width - 2) + "#",
            "#" + " " * (width - 2) + "#",
            "#" * width,
            "#" * width,
            "#" * width,
        ]))
    
if __name__ == '__main__':
    main()
