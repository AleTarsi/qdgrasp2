"""The end effectors: one Gripper subclass per hand, registered in GRIPPER_CLASSES. The base class is in gripper.py."""
import pdb

import torch
from qdgrasp2.device import DEVICE
try:
    from qdgrasp2.gripper import Gripper
except ImportError:
    from .gripper import Gripper # Import from ros2


class ParallelGripper(Gripper):
    """Two-finger gripper with one grasp mode: both fingers close with the same command."""

    number_of_grasp_modes = 1
    pregrasp_clearance = 0.01  # m
    # Fingertip contacts expected in a grasp (denominator of the contact surface score). Required.
    contacts_per_grasp: int = None

    _REQUIRED_SETTINGS = Gripper._REQUIRED_SETTINGS + ("contacts_per_grasp",)

    def get_random_grasp_modes(self, pop_size: int):
        return torch.zeros((pop_size, 1), dtype=torch.int64, device=DEVICE)

    def mode2nfingers(self, grasp_modes: torch.Tensor):
        return torch.zeros_like(grasp_modes).squeeze() + self.contacts_per_grasp

    def get_random_close_forces(self, pop_size: int, grasp_modes: torch.Tensor, norm: float):
        return torch.tile(torch.tensor([-norm] * self.ee_params["ndof"], device=DEVICE), (pop_size, 1))

    def perturbate_grasp_pose(self, grasp_configs: torch.Tensor, finger_joints_idx: list, grasp_modes: torch.Tensor, clearance: float = 0.01):
        grasp_configs = grasp_configs.clone()
        grasp_configs[:, finger_joints_idx] += clearance
        qpos_min = torch.tensor(self.ee_params["qpos_min"], dtype=grasp_configs.dtype, device=grasp_configs.device)
        qpos_max = torch.tensor(self.ee_params["qpos_max"], dtype=grasp_configs.dtype, device=grasp_configs.device)
        grasp_configs[:, finger_joints_idx] = torch.clamp(grasp_configs[:, finger_joints_idx], min=qpos_min, max=qpos_max)
        return grasp_configs


class FrankaHand(ParallelGripper):
    # Only the box-shaped finger pads can touch the object; 5 pads per finger
    contact_geom_type = "BOX"
    tip_geom_type = "BOX"
    contacts_per_grasp = 10

    def __init__(self, end_effector_id: str = "franka_hand"):
        super().__init__(end_effector_id)


class UMI(ParallelGripper):
    # The UMI fingers are single meshes: every finger geom counts, one contact per finger
    contacts_per_grasp = 2

    def __init__(self, end_effector_id: str = "UMI"):
        super().__init__(end_effector_id)


class WonikAllegro(Gripper):
    
    # The archive stores the 16 finger joints thumb first (th, ff, mf, rf),
    # while `joint_names` and the robot model use ff, mf, rf, th. Index i of the archive order is joint ARCHIVE_ORDER[i].
    ARCHIVE_ORDER = [12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

    number_of_grasp_modes = 8
    contact_geom_type = None  # every geom of the finger links counts as a contact
    tip_geom_type = "CAPSULE"  # The capsules geometries are the fingertips
    pregrasp_clearance = 0.15 # rads 
    # The fingers close at about 1 rad/s and need longer than the parallel grippers to reach the object. On the mug,
    # 250 steps keep as many valid grasps as 150 and raise the contact score; 500 halves the valid grasps.
    nb_steps_assess = 250

    def __init__(self, end_effector_id: str = "wonik_allegro_hand"):
        super().__init__(end_effector_id)

    def finger_qpos_to_archive_order(self, finger_qpos):
        """ff, mf, rf, th -> th, ff, mf, rf (thumb first). Works on torch tensors and numpy arrays."""
        return finger_qpos[:, WonikAllegro.ARCHIVE_ORDER]

    def finger_qpos_from_archive_order(self, finger_qpos):
        """th, ff, mf, rf -> ff, mf, rf, th, the order of `joint_names` and of the joint limits in end_effector.yaml."""
        inverse = [WonikAllegro.ARCHIVE_ORDER.index(j) for j in range(len(WonikAllegro.ARCHIVE_ORDER))]
        return finger_qpos[:, inverse]

    def get_random_grasp_modes(self, pop_size: int):
        return torch.randint(0, self.number_of_grasp_modes, (pop_size, 1), device=DEVICE)
    
    def mode2nfingers(self, grasp_modes: torch.Tensor):
        nfigers = torch.zeros_like(grasp_modes)
        nfigers[grasp_modes == 0] = 4
        nfigers[grasp_modes == 1] = 4
        nfigers[grasp_modes == 2] = 4
        nfigers[grasp_modes == 3] = 4
        nfigers[grasp_modes == 4] = 4
        nfigers[grasp_modes == 5] = 4
        nfigers[grasp_modes == 6] = 2
        nfigers[grasp_modes == 7] = 2
        return nfigers.squeeze()
    
    @staticmethod
    def mode2grasp(grasp_modes: torch.Tensor, low: torch.Tensor, mid: torch.Tensor, high: torch.Tensor, zero: torch.Tensor):
        
        if grasp_modes == 0:
            # grasp_1 = base slower - tip faster
            return torch.stack([zero, low, mid, mid, zero, low, mid, mid, zero, low, mid, mid, zero, zero, high, high], dim=1)
        elif grasp_modes == 1:

            ########################################
            # I DONT LIKE THIS MODALITY
            ########################################
            
            # grasp_2 = base slower - tip faster | thumber base slower than other’s base force
            return torch.stack([zero, low, mid, mid, zero, low, mid, mid, zero, low, mid, mid, zero, zero, mid, mid], dim=1)
        elif grasp_modes == 2:
            # grasp_4 = base slower - tip faster | thumber base slower than other’s base force | other thumb joints to 0
            return torch.stack([zero, low, mid, mid, zero, low, mid, mid, zero, low, mid, mid, zero, zero, mid, zero], dim=1)
        elif grasp_modes == 3:
            # grasp_5 = base 0 - mid slow - tip faster | thumber base slower than other’s base force | other thumb joints to 0
            return torch.stack([zero, zero, mid, mid, zero, zero, mid, mid, zero, zero, mid, mid, zero, zero, mid, zero], dim=1)
        elif grasp_modes == 4:
            # grasp 15 = base 0 - mid slow - tip faster | thumber base 0
            return torch.stack([zero, zero, mid, mid, zero, zero, mid, mid, zero, zero, mid, mid, zero, zero, zero, mid], dim=1)
        elif grasp_modes == 5:
            # grasp 22 = base fast - tip 0
            return torch.stack([zero, high, zero, zero, zero, high, zero, zero, zero, high, zero, zero, zero, zero, high, zero], dim=1)
        elif grasp_modes == 6:
            # grasp 24 = base slow - tip fast | only thumber and ff
            return torch.stack([zero, low, mid, mid, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, mid, mid], dim=1)
        elif grasp_modes == 7:
            # grasp 33 = base fast - tip 0 | only thumber and ff
            return torch.stack([zero, high, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, high, zero], dim=1)
    
    def unactuated_joints_mask(self, grasp_modes: torch.Tensor):
        """The joints of the fingers that the row's grasp mode leaves idle: fingers whose 4 joints all have a zero
        command in mode2grasp (the middle and ring fingers in modes 6 and 7). Joints with a zero command on a finger
        that does close, such as the abduction joints, keep their value."""
        grasp_modes = grasp_modes.reshape(-1)
        n, device = grasp_modes.shape[0], grasp_modes.device
        ones, zeros = torch.ones((1, 1), device=device), torch.zeros((1, 1), device=device)
        commands = torch.cat([WonikAllegro.mode2grasp(mode, ones, ones, ones, zeros).reshape(1, -1)
                              for mode in range(self.number_of_grasp_modes)], dim=0)  # (n_modes, 16)
        # joint_names order: ff, mf, rf, th, 4 joints each
        idle_finger = (commands.reshape(-1, 4, 4) == 0).all(dim=2, keepdim=True)  # (n_modes, 4 fingers, 1)
        per_mode = idle_finger.expand(-1, 4, 4).reshape(-1, 16)
        return per_mode[grasp_modes.long()] if n else torch.zeros((0, self.ee_params["ndof"]), dtype=torch.bool, device=device)

    def get_random_close_forces(self, pop_size: int, grasp_modes: torch.Tensor, norm: float, random_factor: float = 0.25):
        
        device = DEVICE
        
        low = 0.75
        mid = 1.0
        high = 1.25
        zero = 0.0
        
        lows = torch.tensor(low, device=device) + torch.rand(pop_size, 1, device=device) * random_factor
        mids = torch.tensor(mid, device=device) + torch.rand(pop_size, 1, device=device) * random_factor
        highs = torch.tensor(high, device=device) + torch.rand(pop_size, 1, device=device) * random_factor
        zeros = torch.tensor(zero, device=device).repeat(pop_size, 1) # + torch.rand(pop_size, 1, device=device) * random_factor
        
        # Grasps should be of size (pop_size, 16) and each row should be one of the grasps
        grasps = torch.zeros((pop_size, 16), device=device)
        grasp_modes = grasp_modes.squeeze()  # Ensure grasp_modes is a 1D tensor for indexing
        
        for mode in range(8):
            mask = (grasp_modes == mode)
            if mask.any():
                grasps[mask] = WonikAllegro.mode2grasp(mode, lows[mask], mids[mask], highs[mask], zeros[mask]).squeeze()

        return grasps * norm
    
    def perturbate_grasp_pose(self, grasp_configs: torch.Tensor, finger_joints_idx: list, grasp_modes: torch.Tensor, clearance: float = 0.01):

            grasp_configs = grasp_configs.clone()
            finger_motion = torch.zeros((grasp_configs.shape[0], len(finger_joints_idx)), dtype=grasp_configs.dtype, device=grasp_configs.device)
            
            low = 0.7
            mid = 0.85
            high = 1.0
            zero = 0.0
            
            lows = torch.tile(torch.tensor(clearance, device=grasp_configs.device), (grasp_configs.shape[0], 1)) * low
            mids = torch.tile(torch.tensor(clearance, device=grasp_configs.device), (grasp_configs.shape[0], 1)) * mid
            highs = torch.tile(torch.tensor(clearance, device=grasp_configs.device), (grasp_configs.shape[0], 1)) * high
            zeros = torch.tile(torch.tensor(clearance, device=grasp_configs.device), (grasp_configs.shape[0], 1)) * zero
            
            
            grasp_modes = grasp_modes.squeeze()  # Ensure grasp_modes is a 1D tensor for indexing
            
            for mode in range(8):
                mask = (grasp_modes == mode)
                if mask.any():
                    finger_motion[mask] = WonikAllegro.mode2grasp(mode, lows[mask], mids[mask], highs[mask], zeros[mask]).squeeze()
            
            grasp_configs[:, finger_joints_idx] -= finger_motion
            qpos_min = torch.tensor(self.ee_params["qpos_min"], dtype=grasp_configs.dtype, device=grasp_configs.device)
            qpos_max = torch.tensor(self.ee_params["qpos_max"], dtype=grasp_configs.dtype, device=grasp_configs.device)
            grasp_configs[:, finger_joints_idx] = torch.clamp(grasp_configs[:, finger_joints_idx], min=qpos_min, max=qpos_max)

            return grasp_configs   

# end_effector_id (as in config/<setup>/end_effector.yaml and assets/robot_models/<end_effector_id>/) -> its Gripper class
GRIPPER_CLASSES = {
    "franka_hand": FrankaHand,
    "wonik_allegro_hand": WonikAllegro,
    "UMI": UMI,
}


def get_gripper_class(end_effector_id: str) -> type:
    if end_effector_id not in GRIPPER_CLASSES:
        raise ValueError(f"Unknown end effector '{end_effector_id}': known ones are {sorted(GRIPPER_CLASSES)} "
                         f"(register new ones in GRIPPER_CLASSES, qdgrasp2/end_effectors.py)")
    return GRIPPER_CLASSES[end_effector_id]


def create_gripper(end_effector_id: str) -> Gripper:
    return get_gripper_class(end_effector_id)(end_effector_id)

if __name__ == "__main__":
    pop_size =150000
    import time
    tic = time.time()
    gripper = create_gripper("wonik_allegro_hand")
    grasps = gripper.get_random_close_forces(pop_size, torch.randint(0, 8, (pop_size,), device=DEVICE), norm=gripper.ee_params["finger_close_velocity"])
    print(f"Time taken for {pop_size} grasps: {time.time() - tic:.4f} seconds")
    pdb.set_trace()
    
    # gripper = create_gripper("wonik_allegro_hand")
    
    # pdb.set_trace()