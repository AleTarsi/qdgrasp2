# qdgrasp2: quality-diversity grasp generation in Genesis

qdgrasp2 searches for many different, robust grasps of an object in the
[Genesis](https://github.com/Genesis-Embodied-AI/Genesis) simulator. A MAP-Elites style
quality-diversity search keeps the best grasp found in each region of grasp space. It saves them as an
archive that you can replay, filter and export.

![Teaser: archive grasps on a mug (Franka hand) and on earmuffs (Allegro hand)](docs/teaser.png)
*Every dot is an archive candidate's grasp point, coloured by grasping score. The red glyphs are a spread of
the best grasps: two-finger forks for the Franka hand, approach direction for the Allegro hand.*

## Acknowledgement

This project builds on **QDTraj** by Mathilde Kappel (ISIR, Sorbonne Université): its quality-diversity
exploration in Genesis and its archive format.
- Code: [gitlab.isir.upmc.fr/kappel/genesis_compliant_manipulation](https://gitlab.isir.upmc.fr/kappel/genesis_compliant_manipulation)
- Trajectory dataset: [huggingface.co/datasets/mathildekappel/trajectory_primitive](https://huggingface.co/datasets/mathildekappel/trajectory_primitive)

## How it works

Each generation evaluates `pop_size` grasp candidates in parallel:
- **Half are mutations** of grasps already in the archive, with small changes to position, orientation
  and finger joints.
- **Half are random**, sampled in a box around the object: the mesh's bounding box grown by
  `offset_around_object`. The 3×3×3 regions of that box that hold few archive grasps are sampled more often.

A free-floating gripper evaluates candidates whose grasp points fall inside the box and whose initial
penetration is within tolerance. Its grasping score combines four tests (weights in `qd_params.yaml`):
force endurance under an external push, contact surface, finger motion, and resilience to object pose
changes.

The archive has one cell per combination of grasp point position (8 bins per axis), wrist orientation
(8 bins per axis) and grasp mode. Candidates scoring below `grasping_threshold` are dropped. Otherwise a
candidate fills an empty cell, or replaces the cell's grasp if it scores higher.

Supported hands are `franka_hand`, `wonik_allegro_hand` and `UMI`. The reachability scan mounts the
selected hand on the Franka arm (`robot_id: fer`).

## Installation

You need 64-bit Linux or Windows with an NVIDIA GPU and [pixi](https://pixi.sh).

```bash
git clone <this repo> qdgrasp2
cd qdgrasp2
pixi install
```

Pixi installs Python 3.10, CUDA-enabled PyTorch, Genesis and an editable copy of `qdgrasp2`.
On Linux it also installs the CUDA toolkit. On Windows, PyTorch supplies its own CUDA runtime
and uses the system NVIDIA driver. Every `pixi run` sets the paths the code reads using
[env.sh](env.sh) on Linux or [env.bat](env.bat) on Windows.

## Usage

```bash
# Generate an archive (values not given come from config/<setup>/qd_params.yaml)
pixi run main --object_name mug --end_effector_id franka_hand

# Check arm IK for every grasp in the latest run at one randomly sampled object pose
pixi run ik-scan --seed 42 --viewer

# Re-evaluate a run's best grasps (default: the latest run)
pixi run replay --run <folder in local_data/> --n_best 50

# Export a run's filtered archive to local_data/<run>/<object>.json
pixi run convert --run <folder in local_data/>

# Unit tests
pixi run test
```

`ik-scan` reads `archive.jsonl` and writes the feasible IK endpoints and their original scores to
`ik_scan.json` in the same run folder. Use `--run` to select an earlier run. The scan samples a random
orientation and a translation within 5 cm per axis of the configured object position by default.
`--position-radius` sets that translation range in meters. `--viewer` cycles through reachable grasps
from highest to lowest total quality (grasp quality plus IK quality), holding each for two seconds.
The scan checks joint limits and pose error
at the grasp endpoint. Real execution also requires a collision-free trajectory.
Add `--physics` to watch the robot close its fingers and test whether the grasp holds under the
object's weight for half a second. The viewer reports the result for each grasp.

`pixi run main ... --export` runs the export at the end of the search. To generate and export several objects
one after another, stopping at the first failure:

```bash
scripts/run.sh mug earmuffs
END_EFFECTOR=wonik_allegro_hand scripts/run.sh earmuffs
```

### Output

Each run writes a folder `local_data/<date>_Time_<time>_<object>/` containing:

| file | content |
|---|---|
| `archive.jsonl` | every archive cell: genome (wrist pose in the object frame + finger joints), scores, behaviour descriptor, object pose |
| `archive_filtered.jsonl` | the cells that pass `archive_thresholds` |
| `generation_info.json` | object, hand, generations, population size, run time |
| `<object>.json` | export of the filtered archive (after `convert` or `--export`) |

### Inspecting a run

```bash
pixi run python qdgrasp2/debug/visualize_archive.py --run <folder in local_data/> [--filtered]
```

This opens a window with the object, the grasp box and its 3×3×3 regions, and every archive candidate's
grasp point coloured by score.

## Configuration

Parameters live in `config/<setup>/`:

| file | content |
|---|---|
| `qd_params.yaml` | object, hand, population size, generations, archive bins, score weights, filter thresholds |
| `simulation.yaml` | time step, penetration threshold, perturbation force, `offset_around_object`, object pose |
| `end_effector.yaml` | per hand: joints, joint limits, initial finger ranges, `tool_t_ee` |
| `robot.yaml` | arm parameters |

The setup is `Default` unless you set `QD_SETUP`. A setup that does not exist yet is created as a copy of
`config/Default/`:

```bash
QD_SETUP=Setup_01 pixi run main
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

### Grasp point

The grasp point of a candidate is its wrist position plus `tool_t_ee` rotated by the wrist orientation
(`end_effector.yaml`). It sets the candidate's archive cell and the sampling box. For the Franka hand it lies
between the fingertips. For the Allegro hand it is a fixed point in front of the palm, and it does not
follow the fingers.

## Repository layout

```
scripts/              main.py (search), population.py, archive.py, evaluation.py,
                      genesis_simulation.py, replay_simulation.py, convert_results.py
qdgrasp2/src/qdgrasp2 the package: paths, configuration loading, grippers, quaternions
qdgrasp2/tests        unit tests (pytest)
qdgrasp2/debug        visualize_archive.py
config/               parameter setups (Default, Setup_00, ...)
assets/               robot models and object data
docs/                 teaser.png and make_teaser.py
local_data/           runs (git-ignored)
```

## Teaser

[docs/teaser.png](docs/teaser.png) is rendered offscreen from two runs' archives:

```bash
pixi run python docs/make_teaser.py --runs <mug run> <earmuffs run>
```
