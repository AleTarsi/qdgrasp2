import pdb

import numpy as np
import torch
from abc import ABC, abstractmethod
try:
    from qdgrasp2.utils import get_end_effector_params
except ImportError:
    from .utils import get_end_effector_params # Import from ros2


class Gripper(ABC):
    
    def __init__(self, end_effector_id: str):
        self.end_effector_id = end_effector_id
        self.ee_params = get_end_effector_params(end_effector_id)
        self.number_of_grasp_modes = -1
    
    @abstractmethod
    def get_random_grasp_modes(pop_size: int):
        pass
    
    @abstractmethod
    def mode2nfingers(grasp_modes: torch.Tensor):
        pass
    
    @abstractmethod
    def get_random_close_forces(pop_size: int):
        pass
    
    def get_end_effector_id(self):
        return self.end_effector_id
    
    @abstractmethod
    def get_pregrasp_pose(self, grasp_configs: torch.Tensor, finger_joints_idx: list, grasp_modes: torch.Tensor, clearance: float = 0.01):
        pass

class FrankaHand(Gripper):
    
    def __init__(self, end_effector_id: str = "franka_hand"):
        super().__init__(end_effector_id)
        self.number_of_grasp_modes = 1

    @staticmethod
    def get_random_grasp_modes(pop_size: int):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.zeros((pop_size,1), dtype=torch.int64, device=device) 
    
    @staticmethod
    def mode2nfingers(grasp_modes: torch.Tensor):
        return torch.zeros_like(grasp_modes).squeeze() + 10 # 5 contact tassels for each finger 
    
    def get_random_close_forces(self, pop_size: int, grasp_modes: torch.Tensor, norm: float):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.tile(torch.tensor([-norm]*self.ee_params["ndof"], device=device), (pop_size, 1))

    def get_pregrasp_pose(self, grasp_configs: torch.Tensor, finger_joints_idx: list, grasp_modes: torch.Tensor, clearance: float = 0.01):
        grasp_configs = grasp_configs.clone()
        grasp_configs[:, finger_joints_idx] += clearance
        qpos_min = torch.tensor(self.ee_params["qpos_min"], dtype=grasp_configs.dtype, device=grasp_configs.device)
        qpos_max = torch.tensor(self.ee_params["qpos_max"], dtype=grasp_configs.dtype, device=grasp_configs.device)
        grasp_configs[:, finger_joints_idx] = torch.clamp(grasp_configs[:, finger_joints_idx], min=qpos_min, max=qpos_max)
        return grasp_configs        
    
class UMI(Gripper):
    
    def __init__(self, end_effector_id: str = "UMI"):
        super().__init__(end_effector_id)
        self.number_of_grasp_modes = 1

    @staticmethod
    def get_random_grasp_modes(pop_size: int):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.zeros((pop_size,1), dtype=torch.int64, device=device) 
    
    @staticmethod
    def mode2nfingers(grasp_modes: torch.Tensor):
        return torch.zeros_like(grasp_modes).squeeze() + 2 # 1 for each finger
    
    def get_random_close_forces(self, pop_size: int, grasp_modes: torch.Tensor, norm: float):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.tile(torch.tensor([-norm]*self.ee_params["ndof"], device=device), (pop_size, 1))

    def get_pregrasp_pose(self, grasp_configs: torch.Tensor, finger_joints_idx: list, grasp_modes: torch.Tensor, clearance: float = 0.01):
        grasp_configs = grasp_configs.clone()
        grasp_configs[:, finger_joints_idx] += clearance
        qpos_min = torch.tensor(self.ee_params["qpos_min"], dtype=grasp_configs.dtype, device=grasp_configs.device)
        qpos_max = torch.tensor(self.ee_params["qpos_max"], dtype=grasp_configs.dtype, device=grasp_configs.device)
        grasp_configs[:, finger_joints_idx] = torch.clamp(grasp_configs[:, finger_joints_idx], min=qpos_min, max=qpos_max)
        return grasp_configs  
    
class WonikAllegro(Gripper):
    
    def __init__(self, end_effector_id: str = "wonik_allegro_hand"):
        super().__init__(end_effector_id)
        self.number_of_grasp_modes = 8
        
    @staticmethod
    def get_random_grasp_modes(pop_size: int):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.randint(0, 8, (pop_size, 1), device=device)
    
    @staticmethod
    def mode2nfingers(grasp_modes: torch.Tensor):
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
    
    def get_random_close_forces(self, pop_size: int, grasp_modes: torch.Tensor, norm: float, random_factor: float = 0.25):
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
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
    
    def get_pregrasp_pose(self, grasp_configs: torch.Tensor, finger_joints_idx: list, grasp_modes: torch.Tensor, clearance: float = 0.01):

            grasp_configs = grasp_configs.clone()
            finger_motion = torch.zeros((grasp_configs.shape[0], len(finger_joints_idx)))
            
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
            
            return grasp_configs   

def create_gripper(end_effector_id: str) -> Gripper:
    if end_effector_id == "franka_hand":
        return FrankaHand(end_effector_id)
    elif end_effector_id == "wonik_allegro_hand":
        return WonikAllegro(end_effector_id)
    elif end_effector_id == "UMI":
        return UMI(end_effector_id)
    else:
        raise ValueError(f"Unknown gripper type: {end_effector_id}")

if __name__ == "__main__":
    pop_size =150000
    import time
    tic = time.time()
    gripper = create_gripper("wonik_allegro_hand")
    grasps = gripper.get_random_close_forces(pop_size, torch.randint(0, 8, (pop_size,), device="cuda"), norm=gripper.ee_params["finger_close_force"])
    print(f"Time taken for {pop_size} grasps: {time.time() - tic:.4f} seconds")
    pdb.set_trace()
    
    # gripper = create_gripper("wonik_allegro_hand")
    
    # pdb.set_trace()