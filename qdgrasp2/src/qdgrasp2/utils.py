import torch
import yaml
import os
import numpy as np
import trimesh
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation

from ruamel.yaml.comments import CommentedSeq

from qdgrasp2.paths import DEFAULT_CONFIG_DIR, OBJ_MODELS_DIR, config_path


def unit_quaternion(q, name: str = "quaternion", tol: float = 1e-3) -> np.ndarray:
    """Return q [w, x, y, z] as a unit quaternion. Warns if it was not normalized, raises if it is zero."""
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)
    if q.shape != (4,) or norm < 1e-9:
        raise ValueError(f"{name} must be a non-zero quaternion [w, x, y, z], got {q.tolist()}")
    if abs(norm - 1.0) > tol:
        print(f"Warning: {name} {q.tolist()} has norm {norm:.4f}, normalizing it.")
    return q / norm


def get_simulation_params():
    path = config_path("simulation.yaml")
    with open(path, "r") as file:
        data = yaml.safe_load(file)

    return {
        "sim_time_step": data["sim_time_step"],
        "penetration_threshold": data["penetration_threshold"],
        "perturbation_force_factor": data["perturbation_force_factor"],
        "perturbation_torque_arm": data["perturbation_torque_arm"],
        "offset_around_object": data["offset_around_object"],
        "w_t_obj": np.array(data["object_pose"]["w_t_obj"]),
        "w_q_obj": unit_quaternion(data["object_pose"]["w_q_obj"], name="object_pose.w_q_obj"),
        "vis_robot_collision": data["visualize"]["robot_collision"],
        "vis_object_collision": data["visualize"]["object_collision"],
        "vis_contacts": data["visualize"]["contacts"],
    }


def parse_end_effector_params(end_effector_params):
    
    return {
        "ndof": end_effector_params["ndof"],
        "joint_names": end_effector_params["joint_names"],
        "link_names": end_effector_params["link_names"],
        "qpos_init_min": end_effector_params["qpos_init_min"],
        "qpos_init_max": end_effector_params["qpos_init_max"],
        "qpos_mirror": end_effector_params["qpos_mirror"],
        "qpos_min": end_effector_params["qpos_min"],
        "qpos_max": end_effector_params["qpos_max"],
        "tool_t_ee": np.array(end_effector_params["tool_t_ee"]),
        "tool_q_ee": np.array(end_effector_params["tool_q_ee"]),
        "finger_close_velocity": end_effector_params["finger_close_velocity"],
        "finger_endurance_force": end_effector_params["finger_endurance_force"],
        "minimum_finger_opening": end_effector_params.get("minimum_finger_opening", None),
        "maximum_finger_opening": end_effector_params.get("maximum_finger_opening", None)   
    }
    
def setups_with_end_effector(end_effector_id):
    """Names of the setups in config/ whose end_effector.yaml specifies end_effector_id."""
    config_root = os.path.dirname(DEFAULT_CONFIG_DIR)
    setups = []
    for name in sorted(os.listdir(config_root)):
        path = os.path.join(config_root, name, "end_effector.yaml")
        if os.path.isfile(path):
            with open(path, "r") as file:
                if end_effector_id in (yaml.safe_load(file) or {}):
                    setups.append(name)
    return setups


def get_end_effector_params(end_effector_id):
    """Parameters of the setup's end effector, from config/<setup>/end_effector.yaml. The file holds one entry, the hand
    named by end_effector_id in qd_params.yaml; asking for another hand is an error."""
    path = config_path("end_effector.yaml")
    with open(path, "r") as file:
        data = yaml.safe_load(file) or {}
    if len(data) != 1:
        raise ValueError(f"{path} must specify exactly one end effector, found {list(data)}")
    if end_effector_id not in data:
        examples = setups_with_end_effector(end_effector_id)
        raise ValueError(f"{path} specifies the end effector '{next(iter(data))}', not '{end_effector_id}': the entry "
                         f"of end_effector.yaml must be the hand named by end_effector_id in qd_params.yaml"
                         + (f" (the '{end_effector_id}' parameters are in config/{examples[0]}/end_effector.yaml)"
                            if examples else ""))
    return parse_end_effector_params(data[end_effector_id])


def get_obj_info(label: str) -> dict:
    info_path = os.path.join(OBJ_MODELS_DIR, label, f"{label}_info.yaml")

    if not os.path.exists(info_path): 
        raise FileNotFoundError(f"Info file for object '{label}' not found.")

    return yaml.safe_load(open(info_path, 'r'))


def get_obj_bounds(label: str) -> tuple[np.ndarray, np.ndarray]:
    """Min and max corners (m, object frame) of the object's visual mesh, scaled by the mesh scale in its URDF,
    as the simulator loads it (scale_object=1). The box centre is (min + max) / 2, which differs from
    <object>_info.yaml's centroid (the surface mean) for asymmetric objects."""
    # The scale is only in the URDF, which trimesh does not read
    model_dir = os.path.join(OBJ_MODELS_DIR, label)
    mesh_el = ET.parse(os.path.join(model_dir, f"{label}.urdf")).getroot().find(".//visual/geometry/mesh")
    if mesh_el is None:
        raise ValueError(f"No visual mesh in {label}.urdf")
    scale = np.array([float(s) for s in mesh_el.get("scale", "1 1 1").split()])
    bounds = trimesh.load(os.path.join(model_dir, mesh_el.get("filename")), force="mesh").bounds * scale
    return bounds[0], bounds[1]

def get_qd_params(path: str = None) -> dict:
    
    if path == None:
        path = config_path("qd_params.yaml")
        
    with open(path, "r") as file:
        data = yaml.safe_load(file)

    return {
            "robot_id": data["robot_id"],
            "end_effector_id": data["end_effector_id"],
            "pop_size": data["pop_size"],
            "nb_generations": data["nb_generations"],
            "object_name": data["object_name"],
            "mutation_rotation_range": data["mutation_rotation_range"],
            "mutation_position_range": data["mutation_position_range"],
            "bin_per_axis_rot": data["bin_per_axis_rot"],
            "bin_per_axis_trans": data["bin_per_axis_trans"],
            "num_obj_pose_randomizations": data["num_obj_pose_randomizations"],
            "obj_pose_noise_t_std": data["obj_pose_noise_t_std"],
            "obj_pose_noise_r_std": data["obj_pose_noise_r_std"],
            "grasping_threshold": data["grasping_threshold"],
            "archive_max_size": data["archive_max_size"],
            "max_candidate_batches": data.get("max_candidate_batches", 50),
            "score_weights": {
                "w_force_endure": data["score_weights"]["w_force_endure"],
                "w_contact_surf": data["score_weights"]["w_contact_surf"],
                "w_obj_motion": data["score_weights"]["w_obj_motion"],
                "w_finger_motion": data["score_weights"]["w_finger_motion"],
                "w_obj_pose_resilience": data["score_weights"]["w_obj_pose_resilience"],
            },
            "archive_thresholds": {
                "min_grasp_score": data["archive_thresholds"]["min_grasp_score"],
                "force_endurance_threshold": data["archive_thresholds"]["force_endurance_threshold"],
                "contact_threshold": data["archive_thresholds"]["contact_threshold"],
                "obj_motion_threshold": data["archive_thresholds"]["obj_motion_threshold"],
                "finger_motion_threshold": data["archive_thresholds"]["finger_motion_threshold"],
                "obj_pose_resilience_threshold": data["archive_thresholds"]["obj_pose_resilience_threshold"],
            }
    }

def get_robot_params(robot_id: str) -> dict:
    path = config_path("robot.yaml")
    with open(path, "r") as file:
        data = yaml.safe_load(file)

    if robot_id not in data:
        raise ValueError(f"Robot name '{robot_id}' not found in the configuration file.")

    return {
            "ndof": data[robot_id]["ndof"],
            "joint_names": data[robot_id]["joint_names"]
    }

# Custom representer for lists to ensure flow style formatting
def ruamel_list_format(array: np.ndarray) -> CommentedSeq:
    """Returns a ruamel.yaml object with flow style formatting for lists."""
    # Convert the numpy arrays to CommentedSeq for custom formatting
    list = CommentedSeq(np.array(array).tolist())
    # Force flow style (inline format) for both lists
    list.fa.set_flow_style()

    return list

def R_to_quat(R: np.ndarray, scalar_first: bool = True) -> np.ndarray:
    """Convert rotation matrix to quaternion (order: [w,x,y,z])."""
    assert R.shape == (3, 3), "The input matrix must be a 3x3 rotation matrix."
    q = Rotation.from_matrix(R).as_quat(scalar_first=scalar_first)
    return q


def quat_to_R(quaternion, scalar_first: bool = True) -> np.ndarray:
    """Convert quaternion to rotation matrix."""
    quaternion = np.array(quaternion)
    R = Rotation.from_quat(quaternion, scalar_first=scalar_first).as_matrix()
    return np.array(R)


def H_from_Rt(R: np.ndarray = np.ones((3, 3)), t: np.ndarray = np.zeros(3)) -> np.ndarray:
    H = np.eye(4)
    H[:3, :3] = R
    H[:3, 3] = np.array(t).reshape(3)  # Ensure t is a column vector
    return H


def get_number_of_parents(selected_parents):
    if selected_parents is None:
        return 0
    return len(selected_parents)

def rotvec_to_quat(rotvec, scalar_first: bool = True):
    r = Rotation.from_rotvec(rotvec)
    q = r.as_quat(scalar_first=scalar_first)
    return q

def quat_to_rotvec(quaternion, scalar_first: bool = True):
    r = Rotation.from_quat(quaternion, scalar_first=scalar_first)
    rotvec = r.as_rotvec()
    return rotvec

def rotvec_to_R(rotvec):
    r = Rotation.from_rotvec(rotvec)
    R = r.as_matrix()
    return R

def R_to_rotvec(R):
    r = Rotation.from_matrix(R)
    rotvec = r.as_rotvec()
    return rotvec

def quat_multiply(q1, q2, scalar_first: bool = True):
    """Multiply two quaternions."""
    q = Rotation.from_quat(q1, scalar_first=scalar_first) * Rotation.from_quat(q2, scalar_first=scalar_first)
    return q.as_quat(scalar_first=scalar_first)

def quat_conj(q, scalar_first: bool = True):
    """Compute the conjugate of a quaternion."""
    return Rotation.from_quat(q, scalar_first=scalar_first).inv().as_quat(scalar_first=scalar_first)
