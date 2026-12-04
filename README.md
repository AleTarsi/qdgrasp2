# QDTraj code documentation : SIMULATION & ROS2 deployment

This code enable to generate offline archive on genesis and deploy outcome archive on real world set up. 

![Project Image](other_pkgs/assets_readme/simulation_assets/into_picture.png)  
*Plug-and-play QDTraj exploration algorithm*


### Installation 

Required to start your project : GPU CUDA 

- Python 3.10.12
- GPU 
- genesis-world 0.3.13 (intsallation explianed bellow)

1. Clone this repo :

```bash
git clone https://gitlab.isir.upmc.fr/kappel/genesis_compliant_manipulation
``` 

2. Go inside the repo :
```bash
cd genesis_compliant_manipulation
```

3. create a virtual environment to isolate the project dependencies. You can use venv (included with Python 3) or conda:

- With conda (prefered version)

Create your environment above our conda requirment yaml file : `conda_environment.yaml`
```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda env create -f other_pkgs/environments_requirements/conda_environment.yml
conda activate genesis_conda_env
```

## First start

To run an exploration on a given articulation of a given object (given action primitive), run the following command : 

```bash
cd genesis_simulation
python3 -m simulation_codes.main --object_name "000" --joint_nature hinge --item_joint_to_activate 0
```

After genesis scene builing you should see something like <img src="other_pkgs/assets_readme/simulation_assets/tqdm_pict.png" alt="Project Image" width="600"/>  

The archive you just generated is stored in [`other_packages/results`](other_packages/results)

This main command run de QDTraj exploration specifying the action primitive parameters required inputs : 

 <img src="other_pkgs/assets_readme/simulation_assets/primitive.png" alt="Project Image" width="400"/> 

So the main required parameters the user must input at the begining of each exploration are :

- **--object_name** The object "000" is the experimental_box object id, it can be another object id like "690" from PartNetMobility. This object URDF must be in the file  [`other_packages/dataset`](other_packages/dataset). You can even run the code using your own urdf as soon as it has the same file strucutre as the exemple one given in [`other_packages/dataset`](other_packages/dataset).

If trajectory exploration (else just just let default parameters)
- **--joint_nature** and  **--item_joint_to_activate 0**. Referst to the articualtion you want to activate on the object. `--joint_nature hinge --item_joint_to_activate 0` referes to the first prismatic joint of the object.

- **--init_articulation_state** whether if you want to close or open the articulation.


Quick optional argument you can alsp play with are some QD hyperpareters : 
- **nb_generations**
- **pop_size**
If you wan to see all parameters that user can change, go to [`simulation_codes/arguments_pkg`](simulation_codes/arguments_pkg)


## ⚠️ Warning If you only want to run a graps exploration use the flag **--activate_mode False**

For exemple : 
```bash
python3 -m simulation_codes.main --object_name "000" --joint_nature hinge --item_joint_to_activate 0 --nb_generations 200 --pop_size 500
```

### Reproduction results 
To analyze the generated archives and view the results, add the flags --analyse_mode and --render_mode when running the script. 
```bash
 python3 -m simulation_codes.main --object_name "000" --joint_nature hinge --item_joint_to_activate 0 --render_mode --version 0 --analyse_mode
```


Some ready to deploy of trajectories are on the [`other_packages/results`](other_packages/results) in the githubpage. But if you want more trajectories download the one of the Hugging Face QDTraj public repo. 
[https://huggingface.co/datasets/mathildekappel/trajectory_primitive](https://huggingface.co/datasets/mathildekappel/trajectory_primitive)

# Integration QDTrajectory: 

Prerequest : ROS2 humble 

![Project Image](other_pkgs/assets_readme/integration_assets/ros2_QDtraj.png)  
*Plug-and-play QDTraj exploration algorithm*


## Installation

### Workspace installation
Clone our repo 
```bash
git clone https://gitlab.isir.upmc.fr/kappel/ws_moveit_git 
cd ws_moveit_git
```

Source ros humble 
```bash
source /opt/ros/humble/setup.bash
```


Build the workspace
```bash
colcon build --parallel-workers 1
```
A new directory and install file is created 

Source the installation :

```bash
source install/setup.bash
```

### Robot/Laptop communication configuration

Make sure to have configured the robot network :

<img src="other_pkgs/assets_readme/integration_assets/robot_network.png" alt="Project Image" width="300"/>  

Go to the robot page and unlock joints and activate FCI, put the robot in execution mode 


<img src="other_pkgs/assets_readme/integration_assets/welcome_franka.png" alt="Project Image" width="300"/>  

first communication in terminal :
```bash 
ros2 launch franka_fr3_moveit_config moveit.launch.py robot_ip:=172.16.0.2 load_gripper:=true rviz:=false
```
You should see your real robot on Rviz :
``

<img src="other_pkgs/assets_readme/integration_assets/rviz_robot.png" alt="Project Image" width="300"/>  

Prepare the demo : go to home position :

```bash
ros2 launch franka_bringup example.launch.py controller_name:=move_to_start_example_controller
```

The robot should go to its home position

<video src="go_home.mp4" width="300" controls></video>

## Launch plug and play Real-robot Demo


1. Run `ros2 launch orchestrator_pkg simple_launch.py ` to start our plug and play demo. 

This launch file works by steps, at each step the user has to press next to go forward in the process. After a calibration phase, moveit will select the best trajectory wich avoid collision and deploy with compliant control. Each step is describe in the detaile step section.


## Detailed step
(sequence monitored by the orchestrator launcher `simple_launch.py`)

### Loading the articulated object model (`object_state_publisher node`)
This node loads the input articulated object URDF as an independant RobotModel publisher on the ropic `object/robot_description`.
In this work we use namesapce `object` to consider 2 robot in scene. 
After this node you should see 2 more topics published :
```bash 
ros2 topic list
```
 <img src="other_pkgs/assets_readme/integration_assets/object_topic.png" alt="Project Image" width="200"/>  

### Object 6dof pose input  (`python_parameter_node node`)
`python_parameters_node` is a python node wich enables to display a window to manually input the position of the object frame in the base reference frame with cursor (`base_object <-> base`). Bondaries have been set so that it matches with the robot workspace. 

<img src="other_pkgs/assets_readme/integration_assets/calibration.png" alt="Project Image" width="300"/> 

The values of this parameters is collected and published on `\tf` topic : 
<img src="other_pkgs/assets_readme/integration_assets/rosgraph_python_param.png" alt="Project Image" width="300"/> 

Here is the `rqt_tf_tree` illustrating all tf

<img src="other_pkgs/assets_readme/integration_assets/frames_all.png" alt="Project Image" width="300"/> 

Thanks to `tf` synchronisation, the outcome archive key frames are easaly accesible both in object reference frame and robot reference frame. Indeed `tf` provides coordinate transforms between any two frames in a system 

Here is an exemple with a few trajectory read (and only the first key frame for visualisation memeory issue)

<img src="other_pkgs/assets_readme/integration_assets/frames.svg" width="1500" />

### Object articulation value input (`object_articulation_node node`)
The user has to manually select the position of the object joints.
Thanks to both positioning and joint configration we configure a moveit planning scene considering 2 obtacles :
- The table itself
- The object itself
- (Optional) A safety wall is also parametrizable 



### Trajectory deployment (`move_group_trajectory_complex_node`)

Use next of the RvizVisulaToolsGui to go next step
<img src="other_pkgs/assets_readme/integration_assets/gui.png" alt="Project Image" width="500"/> 


- **step 1: Initialise moveitScene**  Instanciate MoveGroupInterface by setting setting an eff, control tolerances and planning group.

Instanciate `PlanningSceneInterface`(from moveit2 `moveit::planning_interface::PlanningSceneInterface`) 
Set moveit *CollisionObject* for objects in scene :
- Box : plane of 1m * 5cm * 0.02m for the table 
- Box : Optional safety Wall
- Idem for safety all. Create a collisonObject for 
- Mesh : Each part of the articulated object is loaded as a separate collison object. Each position of the mesh is uploaded reading frame_id fublished by the `/tf` topic

Here is the state of the MoveitScene


<img src="other_pkgs/assets_readme/integration_assets/collison_scene.png" alt="Project Image" width="500"/> 


- **step2: open gripper:** Send a Goal to open gripper

```bash
auto open_goal = GripperCommand::Goal();
  open_goal.command.position = 0.04;  // valeur pour ouverture max (selon ton modèle)
  open_goal.command.max_effort = 200.0;
```

- **step3: Find good trajectory candidate**

A loop on all outcome archive solution is passed util one solution actually depoyable in this scene is found. 
To determine if a trajecotry is deployable the code is the following one :

**A. plan from init to pre_grasp (`my_plan`)** : We set a `virtual_target` PoseStamped reprenting the first robot eef key frame target in the robot reference frame. This virtual pose is the pre-grasp pose. The pregrasp pose is computed by offsetting the graps pose by 0.15m along the z axis of the grasp pose. Doing this allows to facilitate Moveit2 converging to a solution. Indeed the more often the graps pose is very close to the object leading to long time complting or failure plan due to collision with the scene. We use `plan()`, the moveit motion plan that takes the eef (`fr3_arm`) to the pre-grasp target. No execution is performed the resulting plan is stored in plan.
The position and orientation tolerance that are used for reaching the goal when moving to a pose are set manually(`setGoalPositionTolerance` and `setGoalOrientationTolerance`). If avalid plan is found go to  step B else other candidate is tested

<div style="display: flex; justify-content: center; gap: 20px;">
  <img src="other_pkgs/assets_readme/integration_assets/pre_grasp_simple.png" width="200"/>
  <img src="other_pkgs/assets_readme/integration_assets/go_pre_grasp_pose_real.png" width="200"/>
  <img src="other_pkgs/assets_readme/integration_assets/pre_grasp.png" width="200"/>

  
</div>



**B. plan from pre_grasp to grasp (`my_plan_approach`)**: We update the StartState to the current state of the robot in the virtual planning scene ( ! Nothing is deployed yet that is why we artificially set new start state). We remove object collision. We compute cartesian from pre-grasp to grasp poitn with linear waypoints to reach. From graps to pregrasp-we compute a sequence of close `waypoints_approach` which make a straight line between the approach point and the grasp point (6 key points).


<div style="display: flex; justify-content: center; gap: 20px;">
  <img src="other_pkgs/assets_readme/integration_assets/pre_grasp_to_grasp_simple.png" width="300"/>
  <img src="other_pkgs/assets_readme/integration_assets/pre_grasp_to_grasp.png" width="300"/>
</div>


If the plan is possible Step C else other candidate


**C. plan from grasp to trajectory (`trajetory`):** We set StartState to virtual last state pointer again. 
We read key frames waypoint (70 key points) from `tf` and put it on the object `std::vector<geometry_msgs::msg::Pose> waypoints`. 
Then we use moveit to comuteCartesianPath again:

```bash
double fraction = move_group.computeCartesianPath(
          waypoints,
          0.01, // eef_step
          0.0,  // jump_threshold
          trajectory
      );
```

This Moveit2 fucntion computes a Cartesian path that follows specified waypoints with a step size of at most eef_step meters between end effector configurations of consecutive points in the result trajectory.

If the trajectory is succesful we found the candidate, else check other candidate

- **step 4: Compliant deployment** 
We execute the 3 plan computed. Given a plan, `plan` from moveit execute the motion on the real robot while waiting for completion. Return true on success.
The pregrasp plan (plan A: `my_plan`) is executed, and right after the plan from pre-graps to grasp (plan B: `my_plan_approach`) is executed.Then the gripper is closed using Action Goal and the sequence of key frame is followed by the end eef (plan: C`trajectory`).
The controleur gains are set compliant so that the robot softly follows plan. 
To change the gain : go to `src/franka_fr3_moveit_config/config/fr3_ros_controllers.yaml`

```bash 
gains:
      
        fr3_joint1: { p: 100., d: 10., i: 0., i_clamp: 1. }
        fr3_joint2: { p: 100., d: 10., i: 0., i_clamp: 1. }
        fr3_joint3: { p: 100., d: 10., i: 0., i_clamp: 1. }
        fr3_joint4: { p: 100., d: 10., i: 0., i_clamp: 1. }
        fr3_joint5: { p: 100., d: 8., i: 0., i_clamp: 1. }
        fr3_joint6: { p: 100., d: 8., i: 0., i_clamp: 1. }
        fr3_joint7: { p: 20., d: 4., i: 0., i_clamp: 1. }
```

<img src="other_pkgs/assets_readme/integration_assets/trajectory.png" width="300"/>


- **step5: Data visualisation**
You can plot different real robot paramet while playing in live to monitor sensor parameter using plotguggler.
 ```bash
sudo apt install ros-humble-franka-msgs #if not installed
ros2 run plotjuggler plotjuggler 
```

<img src="other_pkgs/assets_readme/integration_assets/plot_juggler.png" width="300"/>

Then once the robot is moving you can monitor different real robot parameters.

<img src="other_pkgs/assets_readme/integration_assets/torque_monitoring.png" width="300"/>

- **step5 : Reald data aquisition** We put all joint data quisition on rosbag. We can visualise it online or offline with plotjuggler


At the beging start recording your data
```bash 
ros2 bag record -a
ros2 run orcherstrator_pkg simple_launch.py
# just before running  ros2 launch moveit2_tutorials move_group_go_grasp_pose_collision_january_compliant.launch.py 

```
To replay a bag file: 
```bash
cd ws_moveit_git
mkdir bag_file
ros2 bag play  other_pkgs/assets_readme/integration_assets/rosbag2_2026_04_14-15_46_47/ --clock (to run from ws_moveit_git/bag_files)
```

Rosbag publishes fake replay topics. With only the ros bag running if you run a `ros2 topic list` you will have all the topic present in the recorded experiement
```bash 
/attached_collision_object
/clicked_point
/clock
/display_contacts
/display_planned_path
/dynamic_joint_states
/events/read_split
/events/write_split
/fr3_arm_controller/controller_state
/fr3_arm_controller/state
/fr3_arm_controller/transition_event
/franka/joint_states
/franka_gripper/joint_states
/franka_robot_state_broadcaster/current_pose
/franka_robot_state_broadcaster/desired_end_effector_twist
/franka_robot_state_broadcaster/desired_joint_states
/franka_robot_state_broadcaster/external_joint_torques
/franka_robot_state_broadcaster/external_wrench_in_base_frame
/franka_robot_state_broadcaster/external_wrench_in_stiffness_frame
/franka_robot_state_broadcaster/last_desired_pose
/franka_robot_state_broadcaster/measured_joint_states
/franka_robot_state_broadcaster/robot_state
/franka_robot_state_broadcaster/transition_event
/goal_pose
/initialpose
/joint_state_broadcaster/transition_event
/joint_states
/monitored_planning_scene
/motion_plan_request
/move_group_go_grasp_pose
/object/joint_states
/object/robot_description
/parameter_events
/planning_scene
/planning_scene_world
/robot_description
/rosout
/rviz_visual_tools_gui
/tf
/tf_static
/trajectory_execution_event
```
on another terminal:

```bash
ros2 run plotjuggler plotjuggler 
```
<img src="other_pkgs/assets_readme/integration_assets/ros_bag.png" width="300"/>

Press start to run visualisation, drag and drop data you want to display. 

If you want to visualize on rviz  :
```bash
ros2 run rviz2 rviz2 
```

## Optional object pose calibration 
SCRIPT CALIBRATION : ros2 launch moveit2_tutorials move_group_interface_calibration.launch.py 
ros2 run aruco_pkg orbbec_marker_publisher2

# future work 
Integration of this messages in genesis simulation 


### util commands
```bash
ros2 run rqt_console rqt_console
ros2 run rqt_controller_manager rqt_controller_manager
ros2 run rviz2 rviz2
ros2 daemon stop
ros2 daemon start
ros2 run rqt_tf_tree rqt_tf_tree --force-discover
ros2 run tf2_ros tf2_echo base base_object
ros2 launch franka_bringup example.launch.py controller_name:=move_to_start_example_controller # Go home

```


## Versions
Development version 

## Authors
List the author(s) of the project here!  
* ** Mathilde Kappel** kappel@isir.upmc.fr 

## License

