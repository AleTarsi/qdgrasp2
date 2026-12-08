#!/usr/bin/env bash
# Generate and export grasp archives for one or more objects, one after another:
#   scripts/run.sh mug earmuffs
#   END_EFFECTOR=wonik_allegro_hand scripts/run.sh earmuffs
# Each object runs `pixi run generate --export --object_name <object>` (search, then export of that run to
# local_data/<run>/<object>.json). With no objects, and without END_EFFECTOR, the values in qd_params.yaml are used.
# Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."
ee_args=()
if [[ -n "${END_EFFECTOR:-}" ]]; then
    ee_args=(--end_effector_id "$END_EFFECTOR")
fi
if [[ $# -eq 0 ]]; then
    pixi run generate --export "${ee_args[@]}"
    exit
fi
for obj in "$@"; do
    echo "=== $obj"
    pixi run generate --export --object_name "$obj" "${ee_args[@]}"
done
