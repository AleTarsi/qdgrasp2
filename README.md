# qdgrasp2: quality-diversity grasp generation in Genesis

Generates grasp poses using quality-diversity (QD) algorithms in Genesis World.


## Quick start

You need Linux x86-64, an NVIDIA GPU, [pixi](https://pixi.sh) and `git`.

**1. Clone the repository:**

```bash
git clone https://github.com/AleTarsi/qdgrasp2
cd qdgrasp2
```

**2. Install the environment:**

```bash
pixi install
```

**3. Generate grasps for the example mug with the Franka hand:**

```bash
pixi run main --object_name mug --end_effector_id franka_hand
```

The run writes its archive to `local_data/<date>_Time_<time>_mug/`.

**4. Replay the 50 best grasps of that run:**

```bash
pixi run replay --render_mode
```

`replay` picks the latest run in `local_data/` unless you pass `--run <folder>`. It replays the
grasps, one environment each (max envs set to 50 by default). `--render_mode` opens the viewer and allows to inspect the grasps.

### Output

Each run writes a folder `local_data/<date>_Time_<time>_<object>/` containing:

| file | content |
|---|---|
| `archive.jsonl` | every archive cell: genome (wrist pose in the object frame + finger joints), scores, behaviour descriptor, object pose |
| `archive_filtered.jsonl` | the cells that pass `archive_thresholds` |
| `generation_info.json` | object, hand, generations, population size, run time |
| `<object>.json` | export of the filtered archive (after `convert` or `--export`) |


## Configuration

Parameters live in `config/<setup>/`:

| file | content |
|---|---|
| `qd_params.yaml` | object, hand, population size, generations, archive bins, score weights, filter thresholds |
| `simulation.yaml` | time step, penetration threshold, perturbation force, `offset_around_object`, object pose |
| `end_effector.yaml` | per hand: joints, joint limits, initial finger ranges, `tool_t_ee` |
| `robot.yaml` | arm parameters |

The setup is `Default` unless you set `SETUP_NAME`. A setup that does not exist yet is created as a copy of
`config/Default/`:

```bash
SETUP_NAME=Setup_01 pixi run main
```

### Objects

Objects are read from `$OBJ_DATA_DIR/models/<name>/`. The default is
[assets/object_data/models/](assets/object_data/models/), with `mug` and `earmuffs`. An object needs:
- `<name>.urdf`, whose visual mesh, with its scale, defines the grasp box;
- the visual and collision meshes the URDF refers to;
- `<name>_info.yaml`.

To use another dataset:

```bash
OBJ_DATA_DIR=/path/to/object_data pixi run main --object_name <name>
```

### Adding an end effector

An end effector is identified by its `end_effector_id` (for example `franka_hand`). How to add `<end_effector_id>`:

**1. Robot model.** Create a new folder `assets/robot_models/<end_effector_id>/` with your robot‘s model.

**2. Parameters.** Add a `<end_effector_id>:` entry to `config/<setup>/end_effector.yaml` (in `config/Default/` so new
setups get it too):

| key | meaning |
|---|---|
| `ndof`, `joint_names` | finger joints, in the MJCF's names |
| `link_names` | finger links whose geoms count as contacts |
| `qpos_init_min`, `qpos_init_max` | range of the random initial finger joints |
| `qpos_mirror` | joints with the same letter get the same random value; `""` means independent |
| `qpos_min`, `qpos_max` | joint limits |
| `tool_t_ee`, `tool_q_ee` | grasp point offset from the wrist  |
| `finger_close_force`, `finger_endurance_force` | finger forces when closing and during the force test |
| `minimum_finger_opening` or `maximum_finger_opening` | optional: grasps outside it are invalid |

The grasp point of a candidate is its wrist position plus `tool_t_ee` rotated by the wrist orientation. It sets
the candidate's archive cell and the sampling box, so put it where the hand closes. For the Franka hand it lies
between the fingertips. For the Allegro hand it is a fixed point in front of the palm, and it does not follow
the fingers.

**3. Gripper class.** In [end_effectors.py](qdgrasp2/src/qdgrasp2/end_effectors.py), subclass `Gripper` and
register it in `create_gripper`. It defines the grasp modes (`number_of_grasp_modes`,
`get_random_grasp_modes`, `mode2nfingers`), the closing forces per mode (`get_random_close_forces`) and the
pre-grasp opening (`perturbate_grasp_pose`). For a parallel gripper, copy `FrankaHand`.


## Acknowledgement

This project builds on top of:

- J. Huber, F. Hélénon, M. Kappel, E. Chelly, M. Khoramshahi, F. B. Amar, and S. Doncieux, "Speeding up
  6-DoF grasp sampling with quality-diversity," 2024. [arXiv:2403.06173](https://arxiv.org/abs/2403.06173)
- M. Kappel, M. Khoramshahi, L. Annabi, F. B. Amar, and S. Doncieux, "QDTraj: Exploration of diverse
  trajectory primitives for articulated objects robotic manipulation," 2026.
  [arXiv:2604.22551](https://arxiv.org/abs/2604.22551)
  ([code](https://gitlab.isir.upmc.fr/kappel/genesis_compliant_manipulation),
  [trajectory dataset](https://huggingface.co/datasets/mathildekappel/trajectory_primitive))
