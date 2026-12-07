from multiprocessing.util import debug
from typing import List
import pdb
import sys
import os
import torch
from tqdm import tqdm
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import genesis as gs
import numpy as np
from qdgrasp2.end_effectors import create_gripper, Gripper
from qdgrasp2.device import DEVICE, genesis_backend

from qdgrasp2.quaternions import quat_to_R_torch, quat_conjugate_torch, quat_rotate_torch
from qdgrasp2.torch_utils import set_of_unique_per_row, count_unique_per_row
from qdgrasp2.utils import get_robot_params, get_simulation_params

from qdgrasp2.paths import ROBOT_MODELS_DIR, OBJ_MODELS_DIR

class Genesis_simulation:

    def __init__(self, end_effector_id: str, robot_id: str):
        
        self.sim_params = get_simulation_params()
        self.end_effector_id = end_effector_id
        self.robot_id = robot_id
        
        # Gripper
        self.gripper = create_gripper(self.end_effector_id)


        robot_params = get_robot_params(self.robot_id)
        self.robot_joints_names = robot_params["joint_names"]
        
        self.ee_geom_idx = None
        
    def build_scene(self, pop_size, w_t_obj, w_q_obj, scale_object, render_mode, object_name, end_effector_id, obj_vis_mode, robot_vis_mode, contact_vis, floating_gripper=False, rendered_envs_idx=None, center_envs_at_origin=True):
        
        gs.init(backend=genesis_backend(), theme="dark")

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=self.sim_params["sim_time_step"],
                gravity=(0, 0, 0),
            ),
            rigid_options=gs.options.RigidOptions(
                constraint_solver=gs.constraint_solver.Newton, integrator=gs.integrator.implicitfast, box_box_detection=True
            ),
            show_viewer = render_mode,
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(3.5, 0.0, 2.5),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(
                show_world_frame=False,  # visualize the coordinate frame of `world` at its origin
                shadow=False,
                plane_reflection=False,
                world_frame_size=1.0,  # length of the world frame in meter
                show_link_frame=False,  # do not visualize coordinate frames of entity links
                show_cameras=False,  # do not visualize mesh and frustum of the cameras added
                ambient_light=(0.20, 0.20, 0.20),  # ambient light setting
                rendered_envs_idx=list(range(pop_size)) if rendered_envs_idx is None else rendered_envs_idx,
                lights=[
                    {
                        "type": "directional",
                        "dir": (0.6, 0.5, -1.0),
                        "color": (1.0, 1.0, 1.0),
                        "intensity": 3.0,
                    }
                ],
            ),
            profiling_options=gs.options.ProfilingOptions(
                show_FPS=False,  # enable profiling
            )
        )
        # Add plane floor
        self.scene.add_entity(gs.morphs.Plane())
            
        path_obj = os.path.join(OBJ_MODELS_DIR, object_name, f"{object_name}.urdf")
        self.object = self.scene.add_entity(
            material=gs.materials.Rigid(rho=1000),
            morph=gs.morphs.URDF(
                file=path_obj,
                pos=w_t_obj,  
                quat=w_q_obj, 
                scale=scale_object,
                convexify=True,
                fixed=True,
                coacd_options = gs.options.CoacdOptions(
                    threshold=0.05,
                    max_convex_hull=16,
                    resolution=2000,
                    preprocess_mode="auto",
                ),
            ),
            visualize_contact = contact_vis,
            vis_mode = obj_vis_mode,
        )

        self.floating_gripper = floating_gripper
        robot_path = Path(ROBOT_MODELS_DIR) / end_effector_id / "panda.xml"
        with TemporaryDirectory() as model_dir:
            if floating_gripper:
                floating_path = Path(model_dir) / "gripper.xml"
                self._write_floating_gripper(robot_path, floating_path, end_effector_id)
                robot_path = floating_path
            self.robot = self.scene.add_entity(
                gs.morphs.MJCF(file=str(robot_path)),
                material=gs.materials.Rigid(gravity_compensation=1.0),
                vis_mode=robot_vis_mode,
            )

        # self.display_debug_tool.cam = self.scene.add_camera(
        #     res=(1280, 960), pos=(3.5, 0.0, 2.5), lookat=w_t_obj[:3], fov=30, GUI=False
        # )
        # self.display_debug_tool.cam2 = self.scene.add_camera(
        #     res=(1280, 960), pos=(-3.5, 0.0, 2.5), lookat=w_t_obj[:3], fov=30, GUI=False
        # )
        # self.display_debug_tool.cam3 = self.scene.add_camera(
        #     res=(1280, 960), pos=(-3.5, 0.0, 2.5), lookat=w_t_obj[:3], fov=30, GUI=False
        # )
        # self.display_debug_tool.cam4 = self.scene.add_camera(
        #     res=(1280, 960), pos=(-3.5, 0.0, 2.5), lookat=w_t_obj[:3], fov=30, GUI=False
        # )
        
        print("##### begin build parallel")

        self.scene.build(
            n_envs=pop_size,
            env_spacing=(1.2, 1.2),
            center_envs_at_origin=center_envs_at_origin,
        )

        print("##### end build parallel")
        
        self.end_effector = self.robot.get_link(end_effector_id)
        self.ee_geom_idx = torch.tensor(self.get_end_effector_geom_idx(filter_geoms='all'), device=DEVICE)
        self.ee_tips_geom_idx = torch.tensor(self.get_end_effector_geom_idx(filter_geoms='only_tips'), device=DEVICE)
        self.util_geoms_link_required = torch.tensor([geom.idx for geom in self.object.geoms], device=DEVICE)
        
        # Moving link of the object (child of its floating joint) and its mass, read before any temporary set_mass
        self.object_link = self.object.get_joint("obj_joint").link
        self.object_mass = float(self.object.get_mass())
        # pdb.set_trace()

    @staticmethod
    def _write_floating_gripper(robot_path, output_path, end_effector_id):
        model = ET.parse(robot_path)
        root = model.getroot()
        world = root.find("worldbody")
        hand = world.find(f".//body[@name='{end_effector_id}']")
        hand.attrib.pop("pos", None)
        hand.attrib.pop("quat", None)
        hand.insert(0, ET.Element("freejoint", name="gripper_base"))
        for body in list(world):
            world.remove(body)
        world.append(hand)
        compiler = root.find("compiler")
        compiler.set("meshdir", str(robot_path.parent / compiler.get("meshdir", "")))
        joint_names = {joint.get("name") for joint in hand.iter("joint")}
        for actuator in root.findall("actuator"):
            for entry in list(actuator):
                if "joint" in entry.attrib and entry.get("joint") not in joint_names:
                    actuator.remove(entry)
            if not len(actuator):
                root.remove(actuator)
        for keyframe in root.findall("keyframe"):
            root.remove(keyframe)
        model.write(output_path, encoding="utf-8")

    def gripper_dof_targets(self, poses, finger_positions):
        """Convert world position, quaternion and finger targets to Genesis DOF positions."""
        self.robot.set_qpos(torch.cat((poses, finger_positions), dim=1))
        return self.robot.get_dofs_position()
        
    def get_end_effector_joints_idx(self) -> List[int]:
        if self.end_effector_id in ["franka_hand", "wonik_allegro_hand", "UMI"]:
            return self.get_idx_fingers_dof(self.end_effector_id, self.gripper.ee_params["joint_names"])
        else:
            raise NotImplementedError(f"End effector {self.end_effector_id} not implemented for index retrieval.")
        
    def get_robot_joints_idx(self) -> List[int]:
        if self.floating_gripper:
            return list(range(6))
        if self.robot_id in ["fer"]:
            return [self.robot.get_joint(name).dofs_idx_local[0] for name in self.robot_joints_names]
        else:
            raise NotImplementedError(f"Robot {self.robot_id} not implemented for index retrieval.")
        
    def get_end_effector_geom_idx(self, filter_geoms: str) -> List[int]:
        if self.end_effector_id == "franka_hand":
            if filter_geoms == 'only_tips' or filter_geoms == 'all': # Contact can happen only on the tips for the franka hand
                return [geom.idx for geom in self.robot.geoms if geom.link.name in self.gripper.ee_params["link_names"] and geom.type.name == "BOX"]
        if self.end_effector_id == "UMI":
            if filter_geoms == 'only_tips' or filter_geoms == 'all': # Contact can happen only on the tips for the franka hand
                return [geom.idx for geom in self.robot.geoms if geom.link.name in self.gripper.ee_params["link_names"]]
        if self.end_effector_id == "wonik_allegro_hand":
            if filter_geoms == 'only_tips':
                return [geom.idx for geom in self.robot.geoms if geom.link.name in self.gripper.ee_params["link_names"] and geom.type.name == "CAPSULE"]
            elif filter_geoms == 'all':
                return [geom.idx for geom in self.robot.geoms if geom.link.name in self.gripper.ee_params["link_names"]]
        else:
            raise NotImplementedError(f"End effector {self.end_effector_id} not implemented for geometry index retrieval.")
    
    def get_robot_config(self):
        return self.robot.get_dofs_position()[:]

    def set_robot_config(self, grasp_configs, dofs_idx_local = None, simulation_step = False):
        # Direct set of robot joints
        self.robot.set_dofs_position(grasp_configs, dofs_idx_local)
        
        if simulation_step:
            self.scene.step()
            
    def ik(self, positions, quaternions, envs_idx, dofs_idx_local, init_qpos = None):
        grasp_config, error = self.robot.inverse_kinematics(
            link=self.end_effector,
            pos=torch.tensor(positions, dtype=torch.float64),
            quat=torch.tensor(quaternions, dtype=torch.float64),
            respect_joint_limit=True,
            return_error=True,
            init_qpos=torch.tensor(init_qpos, dtype=torch.float64) if init_qpos is not None else None,
            envs_idx=torch.tensor(envs_idx, dtype=torch.int64),
            dofs_idx_local=torch.tensor(dofs_idx_local, dtype=torch.int64),
        )
        return grasp_config, error 
    
    def plan(self, q):     
        path, is_invalid = self.robot.plan_path(
            qpos_goal=q,
            return_valid_mask=True,
            num_waypoints=10,)
        
        return path, is_invalid
            
    def get_robot_link_pose(self, link_id): 
        
        w_t_tool: torch.Tensor = self.robot.get_link(link_id).get_pos()
        w_q_tool: torch.Tensor = self.robot.get_link(link_id).get_quat()
        
        return w_t_tool, w_q_tool
            
    def get_object_pose(self):
        w_t_obj: torch.Tensor = self.object.get_pos()
        w_q_obj: torch.Tensor = self.object.get_quat()
        
        return w_t_obj, w_q_obj
            
    def set_object_pose(self, w_t_obj, w_q_obj, envs_idx = None, simulation_step = False):
        self.object.set_pos(pos=w_t_obj, envs_idx=envs_idx)
        self.object.set_quat(quat=w_q_obj, envs_idx=envs_idx)
        if simulation_step:
            self.scene.step()
        
    def simulation_step(self):
        self.scene.step()
        
    def simulation_reset(self):
        self.scene.reset()
        
    def get_obj_joint_idx(self, joint_name: str) -> int:
        return self.object.get_joint(joint_name).dofs_idx_local
    

    def control_obj_dofs_force(self, force, dofs_idx):
        self.object.control_dofs_force(force, dofs_idx)
        
    def apply_obj_external_wrench(self, force, torque):
        """Apply a force [N] and a torque [Nm], world frame, at the object's centre of mass, (n_envs, 3) each.
        Genesis clears external wrenches after every step: call this before each step it should act on."""
        self.object_link.apply_external_wrench(force, torque, ref=gs.link_ref_frame.link_COM)
        
    def control_robot_dofs_position(self, position, dofs_idx):
        self.robot.control_dofs_position(position, dofs_idx)
        
    def get_contacts_penetration(self):
        return self.object.get_contacts()["penetration"]
    
    def set_joint_params(self, entity, local_id, kp, kv, force_limit):

        entity.set_dofs_force_range(lower=np.array([-force_limit]), upper=np.array([force_limit]), dofs_idx_local=local_id)
        entity.set_dofs_kp(kp=[kp], dofs_idx_local=local_id)
        entity.set_dofs_kv(kv=[kv], dofs_idx_local=local_id)

    def set_kp_kv(self, compliancy:str = "default"):
        
        if compliancy == "compliant":
            robot_joint_kp = 0.001
            robot_joint_kv = 0.001
            finger_joint_kp = 1
            finger_joint_kv = 1
            force_limit = 10000
        if compliancy == "default":
            robot_joint_kp = 10
            robot_joint_kv = 10
            finger_joint_kp = 5
            finger_joint_kv = 5
            force_limit = 10000
        if compliancy == "stiff":
            robot_joint_kp = 10000
            robot_joint_kv = 10000
            finger_joint_kp = 10
            finger_joint_kv = 10
            force_limit = 10000
            
        self.set_joint_params(self.robot, self.get_end_effector_joints_idx(), finger_joint_kp, finger_joint_kv, force_limit)
        self.set_joint_params(self.robot, self.get_robot_joints_idx(), robot_joint_kp, robot_joint_kv, force_limit)

    def simulation_utils_contact_detection(self, gripper: Gripper, penetration_threshold: float, fingers_dofs_idx: list, verbose: bool = False, debug: bool = False):

        contacts = self.robot.get_contacts()
        global_idx_geom_a = contacts["geom_a"]
        global_idx_geom_b = contacts["geom_b"]
        valid_mask = contacts["valid_mask"] # <- contains -1 to pad the tensor to the same size when there is no contact
        penetration = contacts["penetration"]
        
        # TODO: Here I am marking as wrong grasp the cases in which the thumb touches the other fingers.

        # Verify if contact a is link and contact b is end effector or vice versa
        is_link_required_a = torch.isin(global_idx_geom_a, self.util_geoms_link_required)
        is_end_effector_b = torch.isin(global_idx_geom_b, self.ee_geom_idx)
        
        is_link_required_b = torch.isin(global_idx_geom_b, self.util_geoms_link_required)
        is_end_effector_a = torch.isin(global_idx_geom_a, self.ee_geom_idx)        
        
        # Condition where (A=link & B=effector) OR (A=effector & B=link)
        case_a = is_end_effector_a & is_link_required_b
        case_b = is_end_effector_b & is_link_required_a
        
        # 1. Do not consider invalid contacts in case_a or case_b by doing: (case_x | ~valid_mask)
        # 2. Check that you are only in one of the two cases by doing: ((case_x & ~valid_mask) & ~case_y).all(dim=1)
        # 3.  Combine the two cases with an OR operation. 
        # -> Contacts must be either all belonging to one single case or invalid.
        # -> You are sure that there are no contact to other links except for object and end effector.
        valid_contact_a = ((case_a | ~valid_mask) & ~case_b).all(dim=1)
        valid_contact_b = ((case_b | ~valid_mask) & ~case_a).all(dim=1)
        valid_contact = valid_contact_a | valid_contact_b
        
        # Check for penetration threshold
        penetration_mask = penetration < penetration_threshold

        # Check that the fingers are not completely closed or completely open
        finger_qpos = self.robot.get_qpos(fingers_dofs_idx)
        if gripper.ee_params['minimum_finger_opening'] != None:
            finger_pose_mask = finger_qpos > finger_qpos.new_tensor(gripper.ee_params['minimum_finger_opening'])
        elif gripper.ee_params['maximum_finger_opening'] != None:
            finger_pose_mask = finger_qpos <= finger_qpos.new_tensor(gripper.ee_params['maximum_finger_opening'])
        else:
            finger_pose_mask = torch.ones_like(finger_qpos, dtype=torch.bool)    
        
        # Count how many unique geometries are in contact with the end effector for each environment
        cond_a = valid_contact_a.unsqueeze(1)
        cond_b = valid_contact_b.unsqueeze(1)

        # Take global_idx_geom_a if cond_a is True, else take global_idx_geom_b if cond_b is True, else fill with -1
        idx = torch.where(cond_a, global_idx_geom_a, torch.where(cond_b, global_idx_geom_b, torch.full_like(global_idx_geom_a, -1)))
        unique_contacts_idx = set_of_unique_per_row(idx) 
        
        grasping_validity = valid_contact & valid_mask.any(dim=1) & penetration_mask.all(dim=1) & finger_pose_mask.all(dim=1)

        if verbose or debug:
            print(f"case_a: {case_a}")
            print(f"valid_contact_a: {valid_contact_a}")
            print(f"case_b: {case_b}")
            print(f"valid_contact_b: {valid_contact_b}")
            print(f"valid_contact: {valid_contact}")
            print(f"valid_mask: {valid_mask}")
            print(f"finger_pose_mask: {finger_pose_mask}")
            print(f"penetration_mask: {penetration_mask}")
            print(f"grasping_validity: {grasping_validity}")
            unique_tip_contact_counts = count_unique_per_row(idx, range_values=self.ee_tips_geom_idx)
            unique_ee_contact_counts = count_unique_per_row(idx, range_values=self.ee_geom_idx)
            print(f"unique_tip_contact_counts: {unique_tip_contact_counts} | max contacts: {len(self.ee_tips_geom_idx)}")
            print(f"unique_ee_contact_counts: {unique_ee_contact_counts} | max contacts: {len(self.ee_geom_idx)}")
            
        if debug:
            pdb.set_trace()
            
        return grasping_validity, unique_contacts_idx

    def reset_scene(
        self,
        w_t_obj,
        w_q_obj,
    ):
        self.scene.reset()
        self.set_kp_kv()

        self.object.set_pos(pos=w_t_obj)
        self.object.set_quat(quat=w_q_obj)

        self.scene.step()

    def simulation_set_object_util_articulation_pos(self, articulation_value_tensor: torch.Tensor):
        self.object.set_dofs_position(articulation_value_tensor, [self.dof_local_on_object])
        self.scene.step()

    def simulation_set_friction(self, friction_value: float = 1.0):
        
        for link in self.object.links:
            link.set_friction(friction_value)
        for link in self.robot.links:
            link.set_friction(friction_value)

    def get_idx_fingers_dof(self, end_effector_id: str, joint_names: List[str]) -> List[int]:
        
        if end_effector_id in ["franka_hand", "wonik_allegro_hand", "UMI"]:
            joint_idx = []
            for joint in joint_names:
                joint_idx += [
                    candidate.dofs_idx_local[0] for candidate in self.robot.joints if candidate.name == joint
                ]

            return joint_idx
        else:
            raise ValueError("End effector not recognized. Please implement the logic for the new end effector.")

    def close_fingers_velocity(self, fingers_close_force, fingers_dofs_idx):
        self.robot.control_dofs_velocity(fingers_close_force, fingers_dofs_idx)      
        
    def close_fingers_force(self, fingers_close_force, fingers_dofs_idx):
        self.robot.control_dofs_force(fingers_close_force, fingers_dofs_idx)            
            
    def simulation_read_range_activation_init(self):
        return self.object.get_dofs_position()[:, self.dof_local_on_object].clone()

    def simulation_read_eef_frame_in_object_frame(self, object_pose_in_world_frame):
        eef_pos_in_object_frame = self.center_hand.get_pos() - object_pose_in_world_frame
        eef_quat = self.center_hand.get_quat()
        eef_frame_to_save = torch.cat([eef_pos_in_object_frame, eef_quat], dim=1)  # TO dO mettre quat dans obj frame !!
        return eef_frame_to_save

    def simulation_read_robot_dofs_position(self):
        return self.robot.get_dofs_position().clone()

    def simulation_read_activation_range(self):
        return self.object.get_dofs_position()[:, self.dof_local_on_object].clone()

    def get_robot_ndofs(self):
        return self.robot._n_dofs, self.object._n_dofs

