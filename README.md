# Dynamic Obstacle Avoidance Delivery Rover

ME 5990 Edge AI & Robotics, Group 7 (Owen Moon, John Hyatt, Alex Boswell), University of Vermont, Fall 2026.

A Jetson Orin Nano rover that delivers cargo to named goals on a course. It plans the shortest
route with A*, drives it, spots obstacles with the camera, waits for moving ones (people) and
re-plans around static ones. Modules covered: M2 (vision), M4 (ROS 2 / navigation), M5 (RL in simulation).

## Hardware

Jetson Orin Nano (7 W mode), L298N with 2 TT motors (pins 29/31/37 and 32/15/33, same wiring as the
teleop lab), rear swivel caster, Lenovo FHD USB webcam (68° field of view, lens 11.7 cm high, tilted 20.8° down),
power bank + motor battery. No wheel encoders and no sonar. An Arducam CSI camera is wired but not yet detected.

## How it works

```
camera_node --/image_raw--> perception_node --/obstacles--> nav_node --/cmd_vel--> motor_node --> wheels
                                                               ^                        |
                                                               +--------/wheels---------+
```

* **perception** (`perception.py`): learns the floor colour, then reports how far the floor reaches
  in 9 vertical strips of the image, in metres (camera height and tilt turn image rows into distances).
  It also runs a **visual gyro**, which measures turning from the shift between frames, and a motion score.
* **odometry** (`drive_model.py`): speed comes from wheel power plus the Lab 4 calibration
  (27.94 cm/s, 210 °/s). Heading comes from the visual gyro. The robot has no encoders, so without
  the gyro the pose drifts badly: in simulation (before tag docking), delivery success dropped from 92.5 % to 22.5 %.
* **planner** (`planner.py`): occupancy grid built from `maps/course.json`, then 8-connected A*
  and line-of-sight pruning to get the shortest path as a few waypoints.
* **navigator** (`navigator.py`): the state machine below. The same code drives the real robot and the simulator.
* **simulator** (`sim.py`, `evaluate.py`): 2-D world with wheel slip, sensor noise and walking people.
  It is used to test every change. `train_rl.py` trains a tabular Q-learning local controller (M5).

```mermaid
flowchart TD
  IDLE -->|G key| PLAN
  PLAN -->|A* path found| FOLLOW
  PLAN -->|no path| ESCAPE
  FOLLOW -->|corridor blocked| CHECK
  FOLLOW -->|picture frozen while driving| BACKUP
  FOLLOW -->|at goal| ARRIVED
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

## Drop-off tag (end of each delivery)

Each delivery goal is a box with an AprilTag on its front (docking approach and detector adapted from
John Hyatt's `delivery_bot`). The robot plans to a point 0.8 m in front of the tag. On the final leg it
switches to steering by the tag, swinging onto the tag's straight-ahead line if it arrives from the side,
and stops 0.40 m from it. Every sighting corrects the dead-reckoning position, so the trip home starts
from an accurate spot. If the tag isn't in view at the goal, the robot turns in 25° steps looking for it.

1. Show `rover/print/tag36h11_id0.png` (goal A) and `tag36h11_id1.png` (home) full-screen on a tablet or
   laptop, or print them. Measure each **black square** and put the sizes in `TAG_SIZES_CM` in `config.py`
   (our course: A = 4 in = 10.2 cm, home = 5 in = 12.7 cm). Keep the white border.
2. Keep each tag upright and **low**: its top edge must stay under ~15 cm, or it leaves the camera's view at the
   0.40 m docking stop. On a screen, put the tag at the bottom of the screen and keep the screen near vertical.
3. In `maps/course.json`, give each goal as `{"tag": [x, y] of the tag face, "facing_deg": ..., "id": ...}`
   (`facing_deg` 180 = facing back toward the start), and list each screen/box under `obstacles`.
   A `home` goal with a tag makes the robot dock at home too, which corrects its position at the end.

In simulation, tag docking raises delivery within 15 cm of the drop-off point from 25 % to 77.5 %
(see `docs/RESULTS.md`).

## Run it on the robot

Copy the `rover/` folder to the Jetson as `~/delivery_rover`, then:

```bash
# Terminal 1 (leave running): camera + perception + motors + live view at http://<jetson-ip>:8080
cd ~/delivery_rover && ./run.sh bringup.py          # add --no-motors for a camera-only test

# Terminal 2: the mission (starts PAUSED)
cd ~/delivery_rover && ./run.sh nav_node.py         # or: ./run.sh nav_node.py --goals B home
```

Keys in Terminal 2: **G** go, **SPACE** pause, **D** cargo taken, **H** go home, **R** reset pose (while paused),
**C** re-learn floor colour, **X** quit. Each run is logged to `logs/nav_*.csv`.

Before the first run:
1. Measure the course and edit `maps/course.json` (arena size, known walls, start pose, goals A/B).
2. Measure `CAM_HEIGHT_M` and `CAM_TILT_DEG` in `config.py`. To check them, put a box 50 cm in front of the
   robot: the live view's middle bars should read about 0.50.
3. Put the robot on the floor with clear floor in front when starting (the floor colour is learned
   from the bottom of the first picture), or press **C** later.
4. Wheels-off test first. Then check the gyro sign: spin the robot left with `teleop_node.py`. The
   `th` value in Terminal 2 must go **up**. If it goes down, set `GYRO_SIGN = -1.0`.

## Simulation (any laptop with Python 3 and NumPy)

```bash
cd rover
python sim.py --seed 4 --dynamic --plot run.png   # one run, prints every state change
python evaluate.py --n 40 --out ../docs/RESULTS.md
python train_rl.py                                # Q-learning, ~2 min
```

Current results are in [docs/RESULTS.md](docs/RESULTS.md). With tag docking, the rule-based controller delivers in 85 % of
static runs and 75 % of runs with a person crossing (40 runs each). The Q-learning controller was much weaker (about 10 %, measured before the motor-curve and tag changes):
the camera only sees ±34°, so a purely reactive policy cannot handle obstacles beside the robot.
It stays available as `--policy rl` as an experiment.

## Files

| file | what |
|---|---|
| `bringup.py` | starts camera, perception, motor and view nodes |
| `nav_node.py` | mission, odometry, keyboard, logging |
| `navigator.py`, `planner.py`, `drive_model.py`, `perception.py` | the logic (pure Python, unit-testable) |
| `tags.py` | AprilTag detector (adapted from John Hyatt's `tag_lib.py`) |
| `sim.py`, `evaluate.py`, `train_rl.py`, `rl_policy.py` | simulation, metrics, Q-learning |
| `fov_calibrate.py` | measures the camera's field of view by spinning one turn (and checks the gyro sign) |
| `trim_calibrate.py`, `straight_test.py` | motor trim and straight-line heading-hold tests along a strip of red tape |
| `maps/course.json`, `print/` | our kitchen course, and the printable/screen tags |
| `camera_node.py`, `robot_lib.py`, `ros_lib.py`, `ml_lib.py`, `teleop_node.py`, `train_model.py`, `run.sh`, `ros_env.sh`, `fastdds_udp.xml`, `install_ros2.sh` | ME 5990 Lab 4 course files (unchanged, `motor_node.py` adapted) |

## AI use

The navigator, planner, perception, simulator, RL and ROS nodes were drafted with Claude (Anthropic) and then
reviewed, tested in simulation and tuned on the robot by the team. The flowchart above documents the
navigator logic, as the course requires.

## License

MIT for Group 7's code (see `LICENSE`). The course files listed above belong to the ME 5990 course staff.
