@echo off
rem Use this script's directory as the repository root.
for %%I in ("%~dp0.") do set "QD_TRAJ_PATH=%%~fI"
set "SETUP_NAME=Default"
if defined QD_SETUP set "SETUP_NAME=%QD_SETUP%"
if not defined OBJ_DATA_DIR set "OBJ_DATA_DIR=%QD_TRAJ_PATH%\assets\object_data"
