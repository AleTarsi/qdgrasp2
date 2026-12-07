#!/usr/bin/env bash
# Environment variables for this repository.
# Sourced automatically by pixi on activation (`pixi run ...`, `pixi shell`), see [activation] in pixi.toml.
# You can also source it manually: `source env.sh`.

# Repository root: the folder of this file. Not PIXI_PROJECT_ROOT, which may belong to another active pixi project.
# A QDGRASP2_PATH already in your shell is ignored.
export QDGRASP2_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Configuration setup to load from config/<SETUP_NAME>/ (copied from config/Default if missing).
# Choose it with SETUP_NAME (e.g. `SETUP_NAME=Setup_01 pixi run ...`); a SETUP_NAME already in your shell is ignored.
export SETUP_NAME="${SETUP_NAME:-Default}"

# Object data folder: models/<name>/<name>.urdf, <name>_info.yaml, ....
# Defaults to this repo's assets/object_data. To use another one, set OBJ_DATA_DIR before running,
# e.g. `OBJ_DATA_DIR=~/code/sam6d/workspace/src/pose_estimation/object_data pixi run ...`.
export OBJ_DATA_DIR="${OBJ_DATA_DIR:-$QDGRASP2_PATH/assets/object_data}"
