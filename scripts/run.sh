#!/usr/bin/env bash
# Generate and export grasp archives for one or more objects, one after another:
#   scripts/run.sh mug earmuffs
#   SETUP_NAME=my_setup scripts/run.sh earmuffs     (with your setup config/my_setup/, which sets the hand)
# Each object runs `pixi run generate --export --object_name <object>` (search, then export of that run to
# local_data/<run>/<object>.json). With no objects, object_name in qd_params.yaml is used.
# Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -eq 0 ]]; then
    pixi run generate --export
    exit
fi
for obj in "$@"; do
    echo "=== $obj"
    pixi run generate --export --object_name "$obj"
done
