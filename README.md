# qdgrasp2: quality-diversity grasp generation in Genesis



Generates grasp poses using quality-diversity (QD) algorithms in Genesis World.

![teaser](assets/teaser.png)

Currently supports the Franka hand,Franka hand with UMI fingers and  Allegro hand.

## Quick start

Dependencies are managed by [pixi](https://pixi.sh).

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
pixi run generate --object_name mug --pop_size 500
```

The run writes its archive to `local_data/<date>_Time_<time>_<object_name>/`.

`--pop_size` (population size) is the number of grasps simulated in parallel in each generation. A run tries `pop_size` x `nb_generations` grasps, so a larger value explores more grasp candidates and finds better grasps. However, increasing the population size also increases GPU memory usage and simulation time. 

**4. Replay the 50 best grasps of that run:**

```bash
pixi run replay --render_mode
```

`replay` picks the latest run in `local_data/` unless you pass `--run <folder>`. It replays the
grasps, one environment each (max envs set to 50 by default). `--render_mode` opens the viewer and allows to inspect the grasps.

### Grasp representation
Grasps are represented by a genome. The genome consists of wrist  + n_finger_joints values: the wrist pose in the object frame (position + quaternion) and the finger joints. 

### Archive
The archive stores grasp candidates sorted by scores. A behaviour descriptor (BD) is computed for each grasp candidate discretizing into bins the wrist position and the wrist orientation, but also considering the closing strategy of the hand. Between grasp candidates with the same BD, only the one with the highest score is kept in the archive. The archive is stored in `archive.jsonl` and can be filtered by different thresholds defined in `qd_params.yaml`. 


| file | content |
|---|---|
| `archive.jsonl` | every archive cell: genome (wrist pose in the object frame + finger joints), scores, behaviour descriptor, object pose |
| `archive_filtered.jsonl` | the cells that pass `archive_thresholds` |
| `generation_info.json` | object, hand, generations, population size, run time |


## Configuration

Parameters live in `config/<setup>/`:

| file | content |
|---|---|
| `qd_params.yaml` | object, hand, population size, generations, archive bins, score weights, filter thresholds |
| `simulation.yaml` | time step, penetration threshold, perturbation force, `offset_around_object`, object pose |
| `end_effector.yaml` | the setup's hand: joints, joint limits, initial finger ranges, `tool_t_ee` (see below) |
| `robot.yaml` | arm parameters |

The setup is `Default` unless you set `SETUP_NAME`. To change the parameters, create your own setup and edit its
files, instead of editing `config/Default/`:

```bash
cp -r config/Default config/my_setup # 1. create the setup from Default
# 2. edit config/my_setup/*.yaml: object, hand, population size, ...
SETUP_NAME=my_setup pixi run generate  # 3. run with it
```

A setup that does not exist yet is also created as a copy of `config/Default/` the first time you run with it. In config there are examples to copy the parameters from. `config/Setup_00/` (Franka hand), `config/Setup_01/` (Allegro hand) and `config/Setup_02/` (UMI).

### Objects

Objects are read from `$OBJ_DATA_DIR/models/<name>/`. The default is
[assets/object_data/models/](assets/object_data/models/), with `mug` and `earmuffs`. An object needs:
- `<name>.urdf`, whose visual mesh, with its scale, defines the grasp box;
- the visual and collision meshes the URDF refers to;
- `<name>_info.yaml`.

To add an object, put its mesh (`.stl`, `.ply` or `.obj`) in `$OBJ_DATA_DIR/models/<name>/<name>.<ext>` and run
`pixi run add_object <name>`: it writes the other files (see
[assets/object_data/models/README.md](assets/object_data/models/README.md)).

The environment variable `OBJ_DATA_DIR` can be set to a folder with your own objects if you want to store them outside the repository.

### Adding an end effector

**1. Robot model.** Create a new folder `assets/robot_models/<end_effector_id>/` with your robot‘s model.

**2. Parameters.** Create a setup for the hand (for example by copying `config/Default/`), set `end_effector_id` in
its `qd_params.yaml`, and replace the entry of its `end_effector.yaml` with a `<end_effector_id>:` entry with these keys:

| key | meaning |
|---|---|
| `ndof`, `joint_names` | finger joints, in the MJCF's names |
| `link_names` | finger links whose geometries count as contacts |
| `qpos_init_min`, `qpos_init_max` | range of the random initial finger joints |
| `qpos_mirror` | joints with the same letter get the same random value; `""` means independent |
| `qpos_min`, `qpos_max` | joint limits |
| `tool_t_ee`, `tool_q_ee` | grasp point offset from the wrist. (Read note below the table.)  |
| `finger_close_velocity` | target finger joint velocity while closing (m/s for slide joints, rad/s for revolute joints) |
| `finger_endurance_force` | force (N, slide joints) or torque (Nm, revolute joints) of each finger joint holding the object while forces are applied to it |
| `minimum_finger_opening` or `maximum_finger_opening` | optional: grasps outside it are invalid |

The grasp point of a candidate is its wrist position plus `tool_t_ee` rotated by the wrist orientation. It sets
the candidate's archive cell and the sampling box, so put it where the hand closes. For the Franka hand it lies
between the fingertips. For the Allegro hand it is a fixed point in front of the palm, and it does not follow
the fingers.

**3. Gripper class.** In [end_effectors.py](qdgrasp2/src/qdgrasp2/end_effectors.py), subclass `Gripper`
(the abstract base class, in [gripper.py](qdgrasp2/src/qdgrasp2/gripper.py)) and register it in `GRIPPER_CLASSES`.


## Acknowledgement

This project builds on top of:

- J. Huber, F. Hélénon, M. Kappel, E. Chelly, M. Khoramshahi, F. B. Amar, and S. Doncieux, "Speeding up
  6-DoF grasp sampling with quality-diversity," 2024. [arXiv:2403.06173](https://arxiv.org/abs/2403.06173)
- M. Kappel, M. Khoramshahi, L. Annabi, F. B. Amar, and S. Doncieux, "QDTraj: Exploration of diverse
  trajectory primitives for articulated objects robotic manipulation," 2026.
  [arXiv:2604.22551](https://arxiv.org/abs/2604.22551)
  ([code](https://gitlab.isir.upmc.fr/kappel/genesis_compliant_manipulation),
  [trajectory dataset](https://huggingface.co/datasets/mathildekappel/trajectory_primitive))


## License

Copyright (c) 2026 Sorbonne Université, Institut des Systèmes Intelligents et de Robotique (ISIR)

Licensed under the EUPL

This project is distributed under the European Union Public Licence v. 1.2 (EUPL-1.2); see [LICENSE](LICENSE).
The robot models in [assets/robot_models/](assets/robot_models/) keep their own licenses, listed in
[assets/robot_models/README.md](assets/robot_models/README.md).
