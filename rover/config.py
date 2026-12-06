# config.py - Delivery Rover settings (ME 5990 Group 7).
# Change values HERE, save, then restart the program. MEASURE = measure on YOUR robot.
# Camera / motor names are the same as in the Lab 4 config.py.

# ---------------- camera (same as Lab 4) ----------------
CAMERA = "auto"        # "auto", "csi" (ribbon camera) or "usb" (our robot: Lenovo USB webcam)
FLIP = 0               # 0 = as is, 2 = rotate 180 deg (image upside-down?)
USB_DEVICE = None      # None = find the webcam automatically, or a number (0 = /dev/video0)
FRAME_W, FRAME_H = 640, 480   # size the camera driver delivers. Tags are read at this size; camera_node
                              # publishes a 320 px copy for floor detection + gyro (Dec 1: 4 in tag was ~16 px at 320)
LIVE_VIEW_PORT = 8080         # live view: http://<jetson-ip>:8080

# ---------------- camera geometry (perception turns image rows into metres) ----------------
CAM_HEIGHT_M = 0.117   # lens height: measured 4 5/8 in after the Dec 1 rebuild
CAM_TILT_DEG = 20.8    # camera looks DOWN this much (tape vanishing point, after the Dec 1 rebuild)
CAM_HFOV_DEG = 68.2    # horizontal field of view, measured with fov_calibrate.py (two turns: 69.4, 67.1)
CAM_VFOV_DEG = 53.9    # vertical field of view (from HFOV, 4:3 picture)
MAX_VIEW_M = 1.0       # distances beyond this are reported as MAX_VIEW_M ("far enough")
N_SECTORS = 9          # the image is split into this many vertical strips, left -> right
FLOOR_THRESHOLD = 10   # 0-255 back-projection value that "looks like floor" (10 + 9x6 bins: our brown+grey tile, Dec 1)

# ---------------- visual gyro (heading from the camera, fixes dead-reckoning drift) ----------------
USE_VISUAL_GYRO = True
GYRO_SIGN = 1.0        # if the pose turns the WRONG way while spinning, set -1.0
GYRO_MIN_RESPONSE = 0.15   # weaker matches give garbage shifts: the last good turn rate is used instead
GYRO_TOP_FRAC = 0.33   # use the top third of the picture (far away, little parallax when driving)

# ---------------- motors (same as Lab 4) ----------------
DRIVE_SPEED = 60       # % power at /cmd_vel linear.x = 1.0
TURN_SPEED = 60        # % power at /cmd_vel angular.z = 1.0
MIN_SPEED = 40         # TT motors do not turn below ~40 %, small commands are raised to this
LEFT_TRIM = 1.00       # cart caster (Dec 1): right motor ~10-16 % stronger (pivot test + left veer)
RIGHT_TRIM = 0.90      # provisional - re-measure after moving the power bank (straight_test.py open-loop part)
CMD_TIMEOUT = 0.5      # s without /cmd_vel -> motors stop (safety timer)
# relative wheel speed vs motor power (%), ESTIMATED from the Dec 1 tape tests: the motors stall below
# ~35 %, are already fast at 40 %, and gain little above 60 % (so 40/80 % barely steers)
MOTOR_CURVE = [(0, 0.0), (34, 0.0), (40, 0.75), (60, 0.87), (100, 1.0)]

# ---------------- dead reckoning calibration (values from our Lab 4 Part 1 calibration) ----------------
CM_PER_SEC = 27.94     # cm driven per second with both wheels at DRIVE_SPEED
DEG_PER_SEC = 210.0    # degrees turned per second spinning in place at TURN_SPEED

# ---------------- mission ----------------
MAP_FILE = "maps/course.json"  # arena size, known walls, start pose and named delivery goals
MISSION = ["A", "home"]        # goals visited in order ("home" = start position)
POLICY = "rule"                # local controller: "rule" (default) or "rl" (models/q_table.npz, experimental)
DELIVERY_WAIT_S = 10.0         # at a goal: wait for D key (cargo taken) or this many seconds

# ---------------- drop-off AprilTag (docking idea and detector from John's delivery_bot) ----------------
# Print tag36h11 ID 0, tape it UPRIGHT and LOW (about lens height) on the front of the drop-off box,
# facing the way the robot arrives. In maps/course.json give the goal as the TAG position + facing.
TAG_SIZE_CM = 10.2     # side of the BLACK square (not the white border): 4 in on the tablet (Dec 1 course)
TAG_SIZES_CM = {0: 11.9, 1: 11.9}   # per tag ID, overrides TAG_SIZE_CM. Dec 5: black square 4.7 in tall (5 in wide) on both
                                    # screens; the vertical edges set the distance.
DOCK_STOP_M = 0.40     # stop when the camera is this far from the tag
DOCK_RANGE_M = 1.5     # start steering by the tag once it is seen and the goal is this close
LOG_DIR = "logs"
