"""Gripper: the abstract base class of the end effectors. The hands themselves are in end_effectors.py."""
import torch
from abc import ABC, abstractmethod
try:
    from qdgrasp2.utils import get_end_effector_params
except ImportError:
    from .utils import get_end_effector_params # Import from ros2


class Gripper(ABC):
    """One end effector. Everything that differs between hands lives here (class settings and methods) or in the
    hand's entry of end_effector.yaml, so the rest of the code never tests end_effector_id by name.

    To add a hand: subclass Gripper (or ParallelGripper), set the class settings below, implement the abstract
    methods, and add it to GRIPPER_CLASSES in end_effectors.py.
    """

    # ---- Class settings: every subclass must set those marked "required" ----
    # Number of grasp modes (closing strategies); grasp modes are integers 0 .. number_of_grasp_modes - 1. Required.
    number_of_grasp_modes: int = None
    # A finger link can have several collision shapes, and only some of them are meant to touch the object (e.g. the
    # Franka finger pads): a grasp where the object touches any other shape of the hand is rejected as invalid.
    contact_geom_type: str = None
    # The contact surface score rewards grasps where the expected fingertips touch the object, not other parts of
    # the fingers (e.g. the Allegro capsule tips, not the finger phalanges).
    tip_geom_type: str = None
    # Opening added to the closed fingers to get the pre-grasp stored in the archive (pregrasp_joint_config), in joint
    # units. Clamped to the joint limits, so the actual opening can be smaller.
    pregrasp_clearance: float = 0.0
    # Simulation steps between closing the fingers and checking the grasp (contacts, finger velocity). Slow hands need
    # more for their fingers to reach the object, but the longer the fingers keep closing, the more grasps turn invalid.
    nb_steps_assess: int = 150

    _REQUIRED_SETTINGS = ("number_of_grasp_modes",)
    # Per-finger-joint lists in end_effector.yaml, which must have ndof values
    _PER_JOINT_KEYS = ("joint_names", "qpos_init_min", "qpos_init_max", "qpos_mirror", "qpos_min", "qpos_max",
                       "minimum_finger_opening", "maximum_finger_opening")

    def __init__(self, end_effector_id: str):
        self.end_effector_id = end_effector_id
        self.ee_params = get_end_effector_params(end_effector_id)
        self._check_settings()

    def _check_settings(self):
        """Fail at start-up, with the name of the problem, instead of mid-run."""
        cls = type(self).__name__
        missing = [name for name in self._REQUIRED_SETTINGS if getattr(self, name) is None]
        if missing:
            raise TypeError(f"{cls} must set the class setting(s) {missing} (see Gripper)")
        ndof = self.ee_params["ndof"]
        for key in self._PER_JOINT_KEYS:
            value = self.ee_params.get(key)
            if isinstance(value, (list, tuple)) and len(value) != ndof:
                raise ValueError(f"end_effector.yaml, {self.end_effector_id}.{key}: {len(value)} values for ndof = {ndof}")

    def get_end_effector_id(self):
        return self.end_effector_id

    # ---- Geoms: which collision shapes of the hand count as contacts and as fingertips ----
    def is_contact_geom(self, geom) -> bool:
        """A geom of the hand (Genesis RigidGeom) that may touch the object in a valid grasp."""
        return geom.link.name in self.ee_params["link_names"] and \
            (self.contact_geom_type is None or geom.type.name == self.contact_geom_type)

    def is_tip_geom(self, geom) -> bool:
        """A fingertip geom, counted by the contact surface score."""
        return geom.link.name in self.ee_params["link_names"] and \
            (self.tip_geom_type is None or geom.type.name == self.tip_geom_type)

    # ---- Finger order in the archive ----
    # The simulator reads and writes finger joints in the order of `joint_names` in end_effector.yaml (the same order
    # as the robot model). The archive genome may use another order, expected by tools
    # downstream. These two methods convert between them; by default the orders are the same.
    def finger_qpos_to_archive_order(self, finger_qpos: torch.Tensor) -> torch.Tensor:
        """(N, ndof) finger joints in `joint_names` order -> the order stored in the archive genome."""
        return finger_qpos

    def finger_qpos_from_archive_order(self, finger_qpos: torch.Tensor) -> torch.Tensor:
        """Inverse of finger_qpos_to_archive_order: archive genome order -> `joint_names` order."""
        return finger_qpos

    def joint_config_to_archive_order(self, joint_config, finger_dofs_idx: list):
        """Copy of (N, n_joints) robot configs with the finger joints (columns finger_dofs_idx, in `joint_names`
        order) put in the archive genome order; the arm joints are unchanged. Torch tensors or numpy arrays."""
        out = joint_config.clone() if isinstance(joint_config, torch.Tensor) else joint_config.copy()
        out[:, finger_dofs_idx] = self.finger_qpos_to_archive_order(joint_config[:, finger_dofs_idx])
        return out

    def joint_config_from_archive_order(self, joint_config, finger_dofs_idx: list):
        """Inverse of joint_config_to_archive_order: finger joints from archive order back to `joint_names` order."""
        out = joint_config.clone() if isinstance(joint_config, torch.Tensor) else joint_config.copy()
        out[:, finger_dofs_idx] = self.finger_qpos_from_archive_order(joint_config[:, finger_dofs_idx])
        return out

    # ---- Joints left unactuated by a grasp mode ----
    def unactuated_joints_mask(self, grasp_modes: torch.Tensor) -> torch.Tensor:
        """(N, ndof) bool, True for the finger joints that the grasp mode of each row does not close (zero command
        in get_random_close_forces). By default every joint is actuated."""
        n = grasp_modes.reshape(-1).shape[0]
        return torch.zeros((n, self.ee_params["ndof"]), dtype=torch.bool, device=grasp_modes.device)

    def zero_unactuated_joints(self, finger_qpos: torch.Tensor, grasp_modes: torch.Tensor) -> torch.Tensor:
        """Copy of (N, ndof) finger joints, in `joint_names` order, with the joints that the grasp mode does not
        actuate set to 0, or to the nearest joint limit when 0 is outside [qpos_min, qpos_max]."""
        finger_qpos = finger_qpos.clone()
        mask = self.unactuated_joints_mask(grasp_modes).to(finger_qpos.device)
        qpos_min = torch.tensor(self.ee_params["qpos_min"], dtype=finger_qpos.dtype, device=finger_qpos.device)
        qpos_max = torch.tensor(self.ee_params["qpos_max"], dtype=finger_qpos.dtype, device=finger_qpos.device)
        zero = torch.clamp(torch.zeros_like(qpos_min), min=qpos_min, max=qpos_max).expand_as(finger_qpos)
        return torch.where(mask, zero, finger_qpos)

    # ---- Grasp modes and finger motion: each hand implements these ----
    @abstractmethod
    def get_random_grasp_modes(self, pop_size: int) -> torch.Tensor:
        """(pop_size, 1) random grasp modes."""

    @abstractmethod
    def mode2nfingers(self, grasp_modes: torch.Tensor) -> torch.Tensor:
        """Expected number of fingertip contacts for each grasp mode (denominator of the contact surface score)."""

    @abstractmethod
    def get_random_close_forces(self, pop_size: int, grasp_modes: torch.Tensor, norm: float) -> torch.Tensor:
        """(pop_size, ndof) finger joint commands that close the hand, scaled by norm."""

    @abstractmethod
    def perturbate_grasp_pose(self, grasp_configs: torch.Tensor, finger_joints_idx: list, grasp_modes: torch.Tensor,
                              clearance: float = 0.01) -> torch.Tensor:
        """Copy of grasp_configs with the fingers opened by clearance (pre-grasp pose), within the joint limits."""
