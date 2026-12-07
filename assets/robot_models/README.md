# Robot models

MuJoCo MJCF models of the Franka Emika Panda arm, one per end effector.
The simulation loads `<end_effector_id>/panda.xml` (see `ROBOT_MODELS_DIR` in
`qdgrasp2/src/qdgrasp2/paths.py` and `scripts/genesis_simulation.py`), so each
folder name is the hand's `end_effector_id`. The hand's parameters (joint names, limits, `tool_t_ee`, ...) are in
`config/<setup>/end_effector.yaml` of the setups that use it, and must agree with the model.

Every folder holds its own MJCF files and an `assets/` folder with the meshes they
use (`meshdir="assets"`).

## Source

The models and meshes come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie):

- `franka_emika_panda/`: the Panda arm, with and without the Franka Hand
  (`panda.xml`, `panda_nohand.xml`) and its meshes.
- `wonik_allegro/`: the Wonik Allegro Hand (`left_hand.xml`, `right_hand.xml`)
  and its meshes.

Menagerie distributes these models under their own licenses, copied here from the
Menagerie model folders. Keep them with any copy of these files:

| Folder | License file | License |
| --- | --- | --- |
| `franka_hand/`, `UMI/` | `LICENSE` | Apache-2.0 (Menagerie `franka_emika_panda/LICENSE`) |
| `wonik_allegro_hand/` | `LICENSE_franka_emika_panda` | Apache-2.0, for the Panda arm |
| | `LICENSE_wonik_allegro` | BSD-2-Clause, Copyright (c) 2016 SimLab, for the Allegro hand (Menagerie `wonik_allegro/LICENSE`) |

The `UMI/` and `wonik_allegro_hand/` models are modified from the originals, as described below.

## Folders

| Folder | File | Origin |
| --- | --- | --- |
| `franka_hand/` | `panda.xml` | Menagerie `franka_emika_panda/panda.xml`: Panda arm with the standard Franka Hand parallel gripper. |
| `UMI/` | `panda.xml` | Derived from Menagerie `franka_emika_panda/panda.xml`: the Franka Hand body is kept, but both fingers use our `umi01.obj` mesh (UMI gripper fingers) for visual and collision geometry. |
| | `assets/umi01.obj` | Ours, not from Menagerie. |
| `wonik_allegro_hand/` | `panda.xml` | Derived from Menagerie `franka_emika_panda/panda_nohand.xml` with the right Allegro hand from `wonik_allegro/right_hand.xml` mounted on the flange (body `wonik_allegro_hand`, no adapter plate: increase the `0.107` offset by the connector depth to model one). |
| | `left_hand.xml`, `right_hand.xml` | Menagerie `wonik_allegro/`, unchanged, standalone hands (not loaded by the code). |

Mesh files in `assets/`:

- Panda arm (`link0`…`link7`, `*.obj` visual parts and `*.stl` / `link5_collision_*.obj` collision meshes),
  Franka Hand (`hand*`, `finger_*`): from Menagerie `franka_emika_panda/assets/`.
- Allegro hand (`base_link*.stl`, `link_*.stl`): from Menagerie `wonik_allegro/assets/`.

Some meshes are copied but not referenced by the model in their folder:
`finger_0.obj` and `finger_1.obj` in `UMI/`, and the Franka Hand meshes
(`hand*`, `finger_*`) and `link_4.0.stl` in `wonik_allegro_hand/`.

## Adding an end effector

1. Create `<end_effector_id>/` with a `panda.xml` and its `assets/`, and a setup whose `config/<setup>/end_effector.yaml`
   specifies the hand (see the main README).
2. Add a `Gripper`
   subclass (base class in `qdgrasp2/src/qdgrasp2/gripper.py`) in
   `qdgrasp2/src/qdgrasp2/end_effectors.py` and register it in `GRIPPER_CLASSES`.
