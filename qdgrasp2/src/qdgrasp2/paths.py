"""Every folder the code reads from or writes to, defined once.

The roots come from environment variables set by env.sh, which pixi sources on activation
(`pixi run ...`, `pixi shell`). Outside pixi, run `source env.sh` first.
"""
import os
import shutil


def _require_env(name: str) -> str:
    """Return the environment variable `name`, or raise if it is missing or empty (see env.sh)."""
    value = os.environ.get(name)
    if not value:
        raise EnvironmentError(f"{name} is not set: run through pixi or source env.sh")
    return value


# ROOT OF THE REPOSITORY
ROOT_DIR = _require_env("QDGRASP2_PATH")

# CONFIGURATION: config/<SETUP_NAME>/, created from config/Default/ on first use (see config_path)
SETUP_NAME = _require_env("SETUP_NAME")
DEFAULT_CONFIG_DIR = os.path.join(ROOT_DIR, "config", "Default")
CONFIG_DIR = os.path.join(ROOT_DIR, "config", SETUP_NAME)

# ASSETS
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
ROBOT_MODELS_DIR = os.path.join(ASSETS_DIR, "robot_models")  # <end_effector_id>/panda.xml

# OBJECT DATA: models/<name>/<name>.urdf, <name>_info.yaml, ...
OBJ_DATA_DIR = _require_env("OBJ_DATA_DIR")
OBJ_MODELS_DIR = os.path.join(OBJ_DATA_DIR, "models")

# OUTPUTS: one folder per run, <date>_Time_<time>_<object_name>/, with the exported <object_name>.json
# (git-ignored)
LOCAL_DATA_DIR = os.path.join(ROOT_DIR, "local_data")


def ensure_config() -> str:
    """Create config/<SETUP_NAME>/ as a copy of config/Default/ if it does not exist yet, and return it."""
    if not os.path.isdir(CONFIG_DIR):
        print(f"The configuration directory for setup: {SETUP_NAME} "
              f"does not exist. Creating a copy from Default!")
        try:
            shutil.copytree(DEFAULT_CONFIG_DIR, CONFIG_DIR)
        except FileExistsError:  # created meanwhile by another process
            pass
    return CONFIG_DIR


def config_path(filename: str) -> str:
    """Path of `filename` in the current setup's config folder, which is created from Default if missing."""
    return os.path.join(ensure_config(), filename)
