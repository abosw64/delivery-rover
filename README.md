# Dynamic Obstacle Avoidance Delivery Rover

**A Jetson Orin Nano rover that plans the shortest route to a drop-off point, avoids obstacles it sees with one camera, docks on an AprilTag and drives back home.**

<p align="center">
  <img src="docs/media/hero_run.gif" width="300" alt="The rover leaves home, drives around the bags and the bucket, docks at the tag and returns home">
  <br><em>A full mission on the real robot (5x speed): start at home, deliver at goal A, return home.</em>
</p>

Developed by Owen Moon, John Hyatt and Alex Boswell as the final project for
ME/EE 5990: Edge AI and Robotics, University of Vermont, Fall 2026.
Instructor: Dr. Alireza Fath.

| Member | Main role | Link |
|---|---|---|
| Owen Moon | Electronics, ROS 2 integration | [LinkedIn](https://www.linkedin.com/in/owen-moon-066739275/) · [GitHub](https://github.com/omoon011615) |
| John Hyatt | Mechanical design, AprilTag docking prototype, documentation | [LinkedIn](https://www.linkedin.com/in/john-hyatt-097b2b389/) · [GitHub](https://github.com/jhyatt2004) |
| Alex Boswell | Perception, RL training (Q-learning in simulation) | [LinkedIn](https://www.linkedin.com/in/alex-boswell/) · [GitHub](https://github.com/abosw64) |

## Table of contents
1. [Overview and motivation](#overview-and-motivation)
2. [Demo](#demo)
3. [System architecture](#system-architecture)
4. [Hardware](#hardware)
5. [Software and libraries](#software-and-libraries)
6. [Installation](#installation)
7. [Usage](#usage)
8. [Technical approach](#technical-approach)
9. [Results and evaluation](#results-and-evaluation)
10. [Limitations, ethics and future work](#limitations-ethics-and-future-work)
11. [Repository structure](#repository-structure)
12. [Acknowledgments and references](#acknowledgments-and-references)
13. [AI-use disclosure](#ai-use-disclosure)
14. [License](#license)

## Overview and motivation

Sidewalk and indoor delivery robots (Serve Robotics, Starship) must reach a precise drop-off point while
people and objects that are not on any map get in the way. We built a small version of that problem on
the course kit: a two-wheel rover with **one camera, no wheel encoders and no range sensor** that has to

* plan the shortest route on a known course map,
* notice boxes that are not on the map and re-plan around them,
* wait for moving obstacles (people) instead of swerving,
* stop at the right drop-off point, and drive back home.

Everything runs on the Jetson Orin Nano in real time (15 FPS, about 35 ms per frame).

**Key features**
* A* route planning on an occupancy grid, with live re-planning when the camera finds an unmapped obstacle.
* Camera-only obstacle detection by floor-colour segmentation, converted to metres in 9 image strips.
* A **visual gyro** (phase correlation between frames) for heading, because the motors have no encoders.
* AprilTag docking at each drop-off; each tag sighting also corrects the dead-reckoning position.
* A 2-D simulator that runs the same navigator code, used to test every change before it goes on the robot.
* A tabular Q-learning local controller trained in simulation, kept as an experiment.

**Course modules integrated**

| Module | Where it is used |
|---|---|
| M2: Vision | floor segmentation, visual gyro, AprilTag detection and pose (`perception.py`, `tags.py`) |
| M4: Autonomous robotics, ROS 2, navigation | ROS 2 Jazzy nodes, A* planner, navigation state machine (`bringup.py`, `nav_node.py`, `planner.py`, `navigator.py`) |
| M5: Reinforcement learning in simulation | Q-learning controller trained in our simulator (`train_rl.py`, `rl_policy.py`) |
| M3: Ethics and safety | safety stop, people-aware waiting, discussion below |

## Demo

| Real robot: docking at the drop-off tag (real time) | Simulation: re-planning around 2 unmapped boxes | Simulation: waiting for a crossing person |
|---|---|---|
| <img src="docs/media/real_docking.gif" width="230" alt="Rover lines up with the tag and stops in front of it"> | <img src="docs/media/sim_static.gif" width="300" alt="Top-down simulation, rover re-plans around orange boxes"> | <img src="docs/media/sim_person.gif" width="300" alt="Top-down simulation, a purple person crosses the route"> |
| The rover switches to steering by the tag in the last metre and stops 0.40 m from it. | Orange: boxes not on the map. Dashed blue: current A* plan. Green: driven path. | Purple: a person walking across the route. The state name shows WAIT while the robot lets it pass. |

**Full demo videos:** [run 1](https://youtube.com/shorts/KAG7LjgDY5g) · [run 2](https://youtube.com/shorts/DIVtwrXvxZ8) (YouTube Shorts).

## System architecture

<p align="center">
  <img src="docs/media/architecture.png" width="850" alt="Block diagram of the ROS 2 nodes">
  <br><em>Data flow: webcam → camera_node → perception_node → nav_node → motor_node → motors. All nodes run on the Jetson.</em>
</p>

`bringup.py` starts four nodes in one process (Terminal 1); `nav_node.py` runs on its own (Terminal 2) so its keyboard controls work.

| Node | Subscribes | Publishes / provides |
|---|---|---|
| `camera_node` (ME 5990 lab) | USB webcam | `/image_raw` (`sensor_msgs/Image`) |
| `perception_node` | `/image_raw` | `/obstacles` (`Float32MultiArray`: motion, yaw rate, confidence, 9 free distances in m), `/tags` (`[id, distance m, bearing rad, ...]`), service `/perception_node/relearn_floor` |
| `nav_node` | `/obstacles`, `/tags`, `/wheels` | `/cmd_vel` (`geometry_msgs/Twist`), `/nav_state` (`String`) |
| `motor_node` | `/cmd_vel` | `/wheels` (left/right power actually sent), GPIO PWM to the L298N |
| `view_node` | `/nav_state` (camera picture and bars shared in-process from `perception_node`) | live camera view at `http://<jetson-ip>:8080` |

The navigator is a state machine. The same `navigator.py` drives both the real robot and the simulator:

```mermaid
flowchart TD
  IDLE -->|G key| PLAN
  PLAN -->|A* path found| FOLLOW
  PLAN -->|no path| ESCAPE
  FOLLOW -->|corridor blocked| CHECK
  FOLLOW -->|picture frozen while driving| BACKUP
  FOLLOW -->|tag in view near the goal| DOCK
  FOLLOW -->|at goal, no tag in view| SEARCH
  SEARCH -->|tag found| DOCK
  DOCK -->|0.40 m from the tag| ARRIVED
  CHECK -->|cleared by itself| FOLLOW
  CHECK -->|moving, 1 s watch| WAIT
  CHECK -->|static| AVOID
  WAIT -->|clear 0.6 s| FOLLOW
  WAIT -->|6 s timeout| AVOID
  AVOID -->|mark on map, re-plan OK| FOLLOW
  AVOID -->|no path| ESCAPE
  ESCAPE -->|turn to freer side, drive 0.3 m, re-plan| FOLLOW
  BACKUP --> AVOID
  ARRIVED -->|D key or 10 s| PLAN
  ARRIVED -->|last goal| DONE
```

## Hardware

<p align="center">
  <img src="docs/media/robot_side1.jpeg" width="210" alt="Side view of the rover">
  <img src="docs/media/robot_side2.jpeg" width="210" alt="Side view of the rover">
  <img src="docs/media/robot_front.jpeg" width="210" alt="Front view with the webcam">
  <img src="docs/media/robot_angle.jpeg" width="210" alt="Diagonal view">
  <br><em>The rover after the Dec 1 rebuild: Jetson Orin Nano on a 3D-printed chassis, Lenovo webcam on the front, rear swivel caster.</em>
</p>

**Bill of materials**

| Part | Qty | Source | Notes |
|---|---|---|---|
| NVIDIA Jetson Orin Nano Super Developer Kit | 1 | course kit | 7 W power mode |
| microSD card, 128 GB | 1 | course kit | JetPack 7.2.1 image |
| L298N dual H-bridge motor driver | 1 | course kit | |
| TT gear motor with wheel | 2 | course kit | differential drive, no encoders |
| Rear swivel cart caster | 1 | added | replaced the kit ball caster |
| Lenovo FHD USB webcam | 1 | added | replaced the Arducam CSI camera (see Limitations) |
| USB power bank (Jetson) + motor battery pack | 1 + 1 | course kit | power bank mounted at the rear for balance |
| 3D-printed lower chassis (motor and caster mount) | 1 | printed | [`hardware/cad/chassis.stl`](hardware/cad/chassis.stl) |
| 3D-printed upper deck (Jetson and camera mount) | 1 | printed | [`hardware/cad/upper_structure.stl`](hardware/cad/upper_structure.stl) |
| Jumper wires, breadboard, tape | | course kit | |
| AprilTags (tag36h11 ID 0 and 1) | 2 | `rover/print/` | shown on a screen or printed, 11.9 cm black square |

**Wiring.** Same as the ME 5990 teleop lab. L298N inputs on the Jetson 40-pin header (board numbering):
left motor ENA/IN1/IN2 = pins 29/31/37, right motor ENB/IN3/IN4 = pins 32/15/33. PWM is generated in software.
Grounds of the Jetson and the motor battery are joined. The webcam goes into any USB 3 port.

**Camera mounting.** The lens is 11.7 cm above the floor and tilted 20.8° down. These two numbers turn image rows
into distances, so re-measure them (`CAM_HEIGHT_M`, `CAM_TILT_DEG` in `rover/config.py`) if you change the mount.

<p align="center">
  <img src="docs/media/cad_preview.png" width="700" alt="Rendered previews of the two STL files">
  <br><em>The two 3D-printed parts (STL files in <code>hardware/cad/</code>). The yellow lower chassis holds the motors; the deck carries the Jetson and the webcam.</em>
</p>

**Course.** Any flat floor with a taped rectangle. We used a 1.83 x 1.49 m kitchen course (below) and a
3.21 x 2.06 m course (`rover/maps/course.json`). Drop-offs are AprilTags shown on a tablet or printed on card.

<p align="center">
  <img src="docs/media/kitchen_course.jpg" width="320" alt="Kitchen test course with tape, obstacles and a tag on a tablet">
  <br><em>Test course on Dec 1: taped boundary, two unmapped canisters, and the goal-A tag on a tablet.</em>
</p>

## Software and libraries

| Library / framework | Version | Purpose in this project |
|---|---|---|
| JetPack (L4T) | 7.2.1 (L4T R39.2.1) | Jetson OS, CUDA, drivers |
| Ubuntu | 24.04 | operating system (from JetPack) |
| Python | 3.12.3 (Jetson), 3.11 (laptop sim) | all code |
| ROS 2 | Jazzy (rclpy 7.1.12) | node communication (`rclpy`, `std_msgs`, `sensor_msgs`, `geometry_msgs`, `std_srvs`) |
| OpenCV | 5.1.0 (Jetson), ≥ 4.8 elsewhere | camera capture, floor segmentation (`calcBackProject`), visual gyro (`phaseCorrelate`), AprilTag detection (`cv2.aruco`) |
| NumPy | 1.26.4 | arrays, occupancy grid, Q-table |
| Jetson.GPIO | 2.1.13 | motor driver pins |
| matplotlib, Pillow | ≥ 3.8, ≥ 10.0 (laptop only) | README figures and GIFs (`scripts/make_figures.py`) |

The pip-installable packages are in [`requirements.txt`](requirements.txt) (robot and simulator) and
[`requirements-dev.txt`](requirements-dev.txt) (adds the plotting packages). There is no trained neural network to
download: the floor model is learned from the first camera frame at start-up, and the only learned file,
the Q-table (`rover/models/q_table.npz`, 37 kB), is in the repository.

## Installation

### On the Jetson (fresh JetPack 7.2.1)

```bash
# 1. ROS 2 Jazzy (Ubuntu 24.04). The ME 5990 lab script install_ros2.sh does the same.
sudo apt update && sudo apt install -y software-properties-common curl
sudo add-apt-repository -y universe
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list
sudo apt update && sudo apt install -y ros-jazzy-ros-base

# 2. Get the code
git clone https://github.com/abosw64/delivery-rover.git
cp -r delivery-rover/rover ~/delivery_rover

# 3. Python environment (run.sh looks for ~/edgeai or ~/ME5990/edgeai first, then /usr/bin/python3)
python3 -m venv --system-site-packages ~/edgeai
~/edgeai/bin/pip install -r delivery-rover/requirements.txt
```

`run.sh` sets the motor pins' pin-mux with `busybox devmem` and starts the program as root, so it asks for
your sudo password. It picks the first Python that can import `cv2`, `numpy` and `rclpy`.

**Course files.** The robot code also needs 10 files from the ME 5990 Lab 4 Part 2 materials (`lab4p2.zip`),
which belong to the course staff and are not in this repository:
`camera_node.py`, `robot_lib.py`, `ros_lib.py`, `ml_lib.py`, `teleop_node.py`, `train_model.py`, `run.sh`,
`ros_env.sh`, `fastdds_udp.xml`, `install_ros2.sh`. Copy them into `~/delivery_rover/` without replacing
any of our files (our `motor_node.py` is an adapted version of the lab one). The simulator does not need them.

### On a laptop (simulator only)

```bash
git clone https://github.com/abosw64/delivery-rover.git
cd delivery-rover
python -m pip install -r requirements-dev.txt
```

## Usage

### Before the first run
1. Measure your course and edit `rover/maps/course.json`: arena size, start pose, and each goal as
   `{"tag": [x, y], "facing_deg": ..., "id": ...}` (`facing_deg` 180 = facing back toward the start).
2. Show `rover/print/tag36h11_id1.png` (goal A) and `tag36h11_id0.png` (home) on a screen or print them.
   Measure the **black square** and set `TAG_SIZES_CM` in `rover/config.py`. Keep the tag's top edge below
   about 15 cm, or it leaves the camera's view at the 0.40 m docking stop.
3. Check the camera: put a box 50 cm in front of the robot. The middle bars of the live view should read about 0.50.
4. Wheels off the floor first. Then check the gyro sign: spin the robot left with `teleop_node.py`; the
   `th` value in Terminal 2 must go **up**, otherwise set `GYRO_SIGN = -1.0`.

### Run a mission (two SSH terminals)

```bash
# Terminal 1 (leave running): camera + perception + motors + live view at http://<jetson-ip>:8080
cd ~/delivery_rover && ./run.sh bringup.py          # add --no-motors for a camera-only test

# Terminal 2: the mission (starts PAUSED)
cd ~/delivery_rover && ./run.sh nav_node.py         # or: ./run.sh nav_node.py --goals A home
```

Put the robot on the start mark with clear floor in front of it (the floor colour is learned from the
bottom of the first picture), then press **G**.

| Key (Terminal 2) | Action |
|---|---|
| G | go |
| SPACE | pause (motors stop) |
| D | cargo taken, continue to the next goal |
| H | go home |
| R | reset the pose to the start (while paused) |
| C | re-learn the floor colour |
| X | quit |

**Expected output.** Terminal 2 prints every state change, for example `PLAN -> FOLLOW`, `FOLLOW -> CHECK`,
`DOCK -> ARRIVED`, with the pose estimate. The live view shows the camera picture, the 9 free-space bars and the
navigator state. Each run is logged to `logs/nav_<date>_<time>.csv`.

**Stopping safely.** Press SPACE (pause) or X (quit) in Terminal 2. Ctrl-C in Terminal 1 stops all nodes
and turns the motors off. `motor_node` also stops the motors by itself when no `/cmd_vel` arrives for 0.5 s,
so a crashed or disconnected `nav_node` cannot leave the robot driving.

### Simulation (laptop)

```bash
cd rover
python sim.py --seed 4 --dynamic --plot run.png   # one run, prints every state change
python evaluate.py --n 40 --out ../docs/RESULTS.md
python train_rl.py                                # Q-learning, about 2 min
cd .. && python scripts/make_figures.py           # regenerate the README figures
```

### Troubleshooting

| Problem | Fix |
|---|---|
| The robot turns past the target heading | The camera heading arrives ~0.2 s late; turns within 40° of the target are already pulsed. Lower `TURN_SPEED`. |
| Grey or patterned floor shows as obstacles | Press **C** with clear floor in front, or raise `FLOOR_THRESHOLD`. |
| Tag distance is wrong | `TAG_SIZES_CM` must be the black square only, not the white border. |
| The robot drives in a curve | Re-measure `LEFT_TRIM` / `RIGHT_TRIM` with `trim_calibrate.py` / `straight_test.py`. |
| `no aruco module` | The OpenCV in use is too old or lacks aruco; install `opencv-python>=4.8` in the venv. |
| Motors do not move | Start through `./run.sh` (it sets the pin-mux and needs sudo), not `--no-motors`, and check the motor battery. |

## Technical approach

**Why no neural network for obstacles.** Our proposal planned an object detector. On the course the useful
question is not "what is it" but "how far is free floor in each direction", so we replaced detection with
floor segmentation. It needs no training data, finds any object that is not floor-coloured, and runs in
about 9 ms on the Jetson CPU. We also removed the ultrasonic sensor: one reading straight ahead added little
over 9 camera strips across a 68° field of view.

**Perception (`perception.py`).** At start-up a hue-saturation histogram (9 x 6 bins) is learned from the
bottom-centre of the picture. Each new frame is back-projected onto it; pixels below `FLOOR_THRESHOLD` are
"not floor". For each of 9 vertical strips the lowest non-floor row is converted to a ground distance with
the camera height, tilt and field of view (flat-floor pinhole model), capped at 1.0 m.

**Visual gyro.** Phase correlation between consecutive grey frames, on the top third of the picture (far
away, so the shift is mostly rotation), gives the yaw rate. Weak matches are replaced by the last good rate.
On the robot it tracks the heading to within a few degrees over a 2 m straight line.

**Odometry (`drive_model.py`).** Speed comes from the applied wheel power through a measured motor curve
(stall below 34 %) and the Lab 4 calibration (27.94 cm/s, 210 °/s); heading comes from the visual gyro.

**Planning (`planner.py`).** The course map becomes a 3 cm occupancy grid with the robot radius added as a
margin. 8-connected A* finds the route and line-of-sight pruning reduces it to a few waypoints.
Obstacles the camera confirms as static are written into the grid and the route is re-planned.

**Docking (`tags.py`, `navigator.py`).** AprilTags (tag36h11) are read with OpenCV's aruco module at full
640 x 480 resolution. Distance comes from the tag's apparent size; bearing from its image position.
Within 1.5 m of a goal the robot steers by the tag, swings onto the tag's straight-ahead line if it
arrives from the side, and stops 0.40 m away. Every sighting corrects the x, y estimate.

**Reinforcement learning (Module 5, `train_rl.py`).** A tabular Q-learning controller with 1,792 states
(free distance left, centre and right, bearing to the next waypoint, obstacles beside the robot) and 5 actions,
trained for thousands of episodes in our simulator. It was weaker than the rule-based follower (results
below), so it stays available as `--policy rl` but does not drive the robot.

**Simulator instead of Isaac Sim.** Isaac Sim was too heavy for fast iteration on our laptops. `sim.py` is a 2-D
world that models the motor curve, unknown wheel slip, camera noise, the 0.2 s heading delay, gyro drift and
the 21 cm tail swing of our chassis, and runs the same `Navigator` class. A 40-run evaluation takes seconds.

**Edge deployment.** All processing runs on the Jetson CPU at 15 FPS (35 to 38 ms per frame including
full-resolution tag detection) in the 7 W power mode. No model compression was needed because the pipeline has
no network; TensorRT was not used. Frames for floor and gyro are downscaled to 320 px wide.

**Alternatives we tried and dropped:** ultrasonic sensor, a trained free/blocked image classifier (the Lab 4
approach), PI heading control (worse in simulation), an edge-of-map filter and a reverse move after delivery
(both caused bumps in simulation).

## Results and evaluation

**Milestone 1 success criterion:** *the robot navigates an obstacle course and delivers its cargo without
crashing*, taking the shortest route (Milestone 3 goal).

**Real robot, final course** (3.21 x 2.06 m, `rover/maps/course.json`, 2 to 3 unmapped obstacles, mission start → A → home).
All 12 logged missions from Dec 5 and Dec 7 are counted; per-run details are in
[docs/real_runs/SUMMARY.md](docs/real_runs/SUMMARY.md) and the raw logs are next to it.

| Metric | Result |
|---|---|
| Delivered at goal A (docked on the tag) | **7 of 12** runs (7 of 10 not stopped early by the operator) |
| Full round trip, A then home | **4 of 12** runs |
| Time to A (median, 7 deliveries) | 27 s (17 to 74 s) |
| Time for the round trip (median, 4 runs) | 78 s (58 to 101 s) |
| Runs ending with "no path found" | 3 of 12 (each after 15 avoid events had blocked the map) |
| Runs with at least one back-up (camera picture froze while driving = robot stuck against something) | 10 of 10 that left the start |

<p align="center">
  <img src="docs/media/real_paths.png" width="750" alt="Estimated paths of the four completed real missions">
  <br><em>The four completed round trips, as estimated by the robot itself (visual gyro + motor model). Wiggles are re-plans around obstacles and tag searches.</em>
</p>

Earlier results on the 1.83 x 1.49 m kitchen course (Dec 1):

| Run | Delivered at A | Back home | What limited it |
|---|---|---|---|
| 15:20 | No | No | Turns overshot because of camera heading lag; fixed with pulsed turns |
| 15:27 | Yes, 24 s | No | Stuck at the boundary tape near the goal |
| 15:36 | Yes, 19 s | No | Heading drift: reached home but did not know it |
| 15:48 | Yes | Yes, 54 s total | None |
| 16:02 | No | No | Spun searching for the tag at the start |
| 16:10 | No | No | Grey tiles read as obstacles; floor model fixed |
| 16:14 | Yes, 8 s | Yes | Return wandered after a wrong tag distance |

**Jetson performance:** 15 FPS, 35 to 38 ms per frame (floor, gyro and tags); goal-A tag read in 29 of 30 frames at 1.56 m.

**Simulation** (40 runs per row, start to goal A on `maps/course.json` with 2 unmapped boxes; full table in
[docs/RESULTS.md](docs/RESULTS.md)):

<p align="center">
  <img src="docs/media/sim_results.png" width="800" alt="Bar chart of delivery success in simulation">
  <br><em>Delivery success in simulation. Tag docking roughly doubles the share of precise deliveries; the Q-learning controller is the weakest.</em>
</p>

| Scenario | Method | Success (< 0.30 m) | Within 0.15 m | Collision-free | Time (s) |
|---|---|---|---|---|---|
| static | rule-based + tag docking | 97.5 % | 92.5 % | 95 % | 16.3 |
| static | rule-based, no tags | 50.0 % | 37.5 % | 98 % | 17.5 |
| static | Q-learning + tag docking | 42.5 % | 27.5 % | 90 % | 24.9 |
| person crossing | rule-based + tag docking | 75.0 % | 67.5 % | 78 % | 23.5 |
| person crossing | rule-based, no tags | 37.5 % | 20.0 % | 82 % | 21.0 |
| person crossing | Q-learning + tag docking | 35.0 % | 27.5 % | 68 % | 30.1 |

**Against the Milestone 1 criterion.** *Delivering* works: the robot reached and docked at A in 7 of 12 real
runs and completed the full round trip in 4. *Without crashing* is only partly met: in every real run that got
going the robot got stuck against an obstacle or the tape at least once and had to back up; in simulation 95 % of
static runs are collision-free, but a crossing person causes a bump in 22 % of runs. *Shortest route:* simulated
paths are 87 % as short as the A* optimum on the true map.

## Limitations, ethics and future work

**Known failure cases**
* **Heading drift.** Without wheel encoders the heading comes only from the camera; after many turns it drifts, and a
  tag sighting then corrects x, y in the wrong frame. This is the main reason return trips fail.
* **Tail swing.** The robot pivots on its front axle, so its tail swings out about 21 cm in a turn and can clip obstacles
  that the front camera has already passed.
* **Floor segmentation** assumes one floor colour. Rugs, strong shadows, or obstacles the colour of the floor fail.
* **Flat-floor assumption.** Distances are wrong on slopes, and overhanging obstacles are not seen.
* **Arducam CSI camera** never answered on either port (I2C error -121), most likely a cable problem, so we use a USB webcam.

**Ethics and safety (Module 3)**
* *Safety:* the motors stop within 0.5 s if commands stop, SPACE pauses at any time, and the robot waits for moving
  obstacles instead of driving around them. Its low speed (~0.3 m/s) and mass limit harm, but it has no bumper or cliff
  sensor; the taped edge of our course marks a real drop-off edge that the map keeps it away from.
* *Privacy:* the camera sees people. Frames are processed in memory and are not stored or sent anywhere; the live view
  is served only on the local network and the logs keep only poses and states. A real deployment would need visible
  notice of the camera and access control on the live view.
* *Bias:* the floor model is learned on the spot, so there is no training-set bias, but obstacle detection depends on
  colour contrast: dark-clothed people on dark floors or floor-coloured objects are detected late. The simulator's
  "people" are simple discs; real pedestrians move less predictably.

**Future work:** correct the heading with the tag pose (solvePnP on the tag corners), add wheel encoders or an IMU,
get the CSI camera working, fix the tail swing with a centred caster, and test a learned segmentation network
(TensorRT, FP16) for floors with patterns.

## Repository structure

```
delivery-rover/
├── README.md, LICENSE, requirements.txt, requirements-dev.txt
├── rover/                    code that runs on the Jetson (copy to ~/delivery_rover)
│   ├── bringup.py            starts camera, perception, motor and view nodes (Terminal 1)
│   ├── nav_node.py           mission, odometry, keyboard, logging (Terminal 2)
│   ├── navigator.py          navigation state machine (shared by robot and simulator)
│   ├── planner.py            occupancy grid + A*
│   ├── perception.py         floor segmentation, visual gyro, motion score
│   ├── tags.py               AprilTag detector (adapted from John Hyatt's tag_lib.py)
│   ├── drive_model.py        motor curve and dead-reckoning odometry
│   ├── motor_node.py         L298N motor driver node (adapted from the ME 5990 lab node)
│   ├── config.py             all calibrated settings
│   ├── sim.py, evaluate.py   2-D simulator and evaluation metrics
│   ├── train_rl.py, rl_policy.py, models/   Q-learning controller and its Q-table
│   ├── fov_calibrate.py, trim_calibrate.py, straight_test.py   calibration tools
│   ├── maps/                 course maps (course.json, kitchen.json)
│   └── print/                AprilTag images for the drop-offs
├── hardware/cad/             STL files of the 3D-printed chassis and upper deck
├── scripts/make_figures.py   regenerates the figures in docs/media/ and docs/real_runs/SUMMARY.md
└── docs/
    ├── RESULTS.md            simulation results table
    ├── real_runs/            nav_node logs of the real missions + SUMMARY.md
    └── media/                GIFs, photos and figures used in this README
```

## Acknowledgments and references

* The ME 5990 course materials and the NVIDIA Jetson AI teaching-kit labs (Dr. Alireza Fath): the camera, motor and
  teleop nodes and helper libraries from Lab 4 Part 2, and the Lab 4 Part 1 motion calibration.
* John Hyatt's earlier `delivery_bot` prototype: the AprilTag idea and detector code, adapted into `rover/tags.py`.
* References:
  1. P. E. Hart, N. J. Nilsson, B. Raphael, "A Formal Basis for the Heuristic Determination of Minimum Cost Paths," *IEEE Trans. Systems Science and Cybernetics*, 1968. [doi:10.1109/TSSC.1968.300136](https://doi.org/10.1109/TSSC.1968.300136)
  2. E. Olson, "AprilTag: A robust and flexible visual fiducial system," *ICRA 2011*. [april.eecs.umich.edu](https://april.eecs.umich.edu/software/apriltag)
  3. C. J. C. H. Watkins, P. Dayan, "Q-learning," *Machine Learning* 8, 1992. [doi:10.1007/BF00992698](https://doi.org/10.1007/BF00992698)
  4. M. J. Swain, D. H. Ballard, "Color Indexing" (histogram back-projection), *IJCV* 7, 1991. [doi:10.1007/BF00130487](https://doi.org/10.1007/BF00130487)
  5. OpenCV documentation: [ArUco / AprilTag detection](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html), [phaseCorrelate](https://docs.opencv.org/4.x/d7/df3/group__imgproc__motion.html).
  6. [ROS 2 Jazzy documentation](https://docs.ros.org/en/jazzy/).
  7. [NVIDIA Jetson Orin Nano Developer Kit](https://developer.nvidia.com/embedded/learn/get-started-jetson-orin-nano-devkit).
  8. Serve Robotics, [serverobotics.com](https://www.serverobotics.com/), the sidewalk delivery robots that motivated the project.

## AI-use disclosure

* **Claude Code (Anthropic)** drafted most of the navigator, planner, perception, simulator, RL and ROS node code, the
  figure script and this README. The team reviewed it, tested every change in simulation, and tuned it on the robot.
* **Flowcharts of AI-assisted code:** the navigator state machine ([System architecture](#system-architecture)) and the
  node block diagram ([docs/media/architecture.png](docs/media/architecture.png)).

## License

MIT, see [LICENSE](LICENSE). The ME 5990 course files listed under Installation are not part of this repository
and are not covered by this license.
