#!/usr/bin/env python3
"""rl_policy.py - the Q-learning local controller (Module 5: value-based RL in simulation).

State, 4 x 4 x 4 x 7 x 2 x 2 = 1792 discrete states:
  free distance LEFT / CENTRE / RIGHT    camera (+ sonar), each binned: < 0.20 / < 0.35 / < 0.60 m / farther
  bearing to the next waypoint           7 bins: hard right ... straight ... hard left
  something right BESIDE the robot       left side yes/no, right side yes/no
                                         (SideMemory: obstacles the camera saw in the last few seconds,
                                          carried along with the odometry - the camera only sees +-31 deg,
                                          so without this the robot forgets a box as soon as it passes it)
Actions (normalized /cmd_vel):
  0 forward   1 forward + left   2 forward + right   3 spin left   4 spin right
The Q-table is learned in sim.py by train_rl.py and saved to models/q_table.npz.
QPolicy.act() picks the action with the highest Q value (greedy, no exploration on the robot).
"""
import math

import numpy as np

ACTIONS = [(1.0, 0.0), (1.0, 0.5), (1.0, -0.5), (0.0, 1.0), (0.0, -1.0)]
ACTION_NAMES = ["FWD", "FWD+L", "FWD+R", "SPIN-L", "SPIN-R"]
CLEAR_EDGES = (0.20, 0.35, 0.60)                             # metres -> 4 bins
BEARING_EDGES_DEG = (-90.0, -35.0, -10.0, 10.0, 35.0, 90.0)  # 7 bins
SIDE_GAP = 0.10                                              # m between robot body and obstacle = "beside"
N_CLEAR = len(CLEAR_EDGES) + 1
N_BEARING = len(BEARING_EDGES_DEG) + 1
N_STATES = N_CLEAR ** 3 * N_BEARING * 4
N_ACTIONS = len(ACTIONS)


def three_sectors(sectors):
    "N sector distances (left -> right) -> (left, centre, right) = minimum of each third."
    n = len(sectors)
    if n == 3:
        return float(sectors[0]), float(sectors[1]), float(sectors[2])
    a, b = n // 3, n - n // 3
    if a == 0:
        a, b = 1, n - 1
    left = min(sectors[:a])
    centre = min(sectors[a:b]) if b > a else min(sectors)
    right = min(sectors[b:])
    return float(left), float(centre), float(right)


def clear_bin(d):
    for i, e in enumerate(CLEAR_EDGES):
        if d < e:
            return i
    return len(CLEAR_EDGES)


def bearing_bin(bearing_rad):
    deg = math.degrees(bearing_rad)
    for i, e in enumerate(BEARING_EDGES_DEG):
        if deg < e:
            return i
    return len(BEARING_EDGES_DEG)


def state_index(left, centre, right, bearing_rad, side_left=False, side_right=False):
    s = clear_bin(left)
    s = s * N_CLEAR + clear_bin(centre)
    s = s * N_CLEAR + clear_bin(right)
    s = s * N_BEARING + bearing_bin(bearing_rad)
    return s * 4 + 2 * int(bool(side_left)) + int(bool(side_right))


class SideMemory:
    """Short-term obstacle memory: camera sector hits closer than 'near' are stored as world points
    (using the odometry pose) for 'keep' seconds, so the robot still knows about a box after it has
    left the camera's view and is right beside the robot."""

    def __init__(self, hfov_deg=62.0, front_offset=0.08, robot_radius=0.12, near=0.6, keep=4.0):
        self.hfov = math.radians(hfov_deg)
        self.front = front_offset
        self.radius = robot_radius
        self.near, self.keep = near, keep
        self.points = []                      # (x, y, t)

    def reset(self):
        self.points = []

    def update(self, pose, sectors, now):
        x, y, th = pose
        n = len(sectors)
        fx, fy = x + self.front * math.cos(th), y + self.front * math.sin(th)
        for i, d in enumerate(sectors):
            if d < self.near:
                a = self.hfov / 2.0 - (i + 0.5) * self.hfov / n
                lat = d * math.tan(a)
                self.points.append((fx + d * math.cos(th) - lat * math.sin(th),
                                    fy + d * math.sin(th) + lat * math.cos(th), now))
        self.points = [p for p in self.points if now - p[2] <= self.keep][-300:]

    def sides(self, pose):
        "(something beside on the LEFT, ... on the RIGHT) - within SIDE_GAP of the robot's flank."
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        left = right = False
        for px, py, _ in self.points:
            dx, dy = px - x, py - y
            fwd, lat = dx * c + dy * s, -dx * s + dy * c
            if -0.20 <= fwd <= 0.20 and abs(lat) - self.radius < SIDE_GAP:
                if lat > 0:
                    left = True
                else:
                    right = True
        return left, right


def new_table():
    return np.zeros((N_STATES, N_ACTIONS), np.float32)


def save_table(path, q, info=""):
    np.savez(path, q=q, info=np.array(str(info)))


class QPolicy:
    def __init__(self, path=None, q=None, memory=None):
        if q is None:
            d = np.load(path, allow_pickle=False)
            q = d["q"]
            self.info = str(d["info"]) if "info" in d.files else ""
        else:
            self.info = "in-memory table"
        if q.shape != (N_STATES, N_ACTIONS):
            raise ValueError("q_table has shape %s, expected %s - retrain with train_rl.py"
                             % (q.shape, (N_STATES, N_ACTIONS)))
        self.q = q
        self.memory = memory or SideMemory()
        self.last_action = 0

    def state(self, sectors, bearing_rad, pose=None, now=None):
        "Discrete state; also feeds the side memory when the pose is known."
        l, c, r = three_sectors(sectors)
        sl = sr = False
        if pose is not None:
            self.memory.update(pose, sectors, 0.0 if now is None else now)
            sl, sr = self.memory.sides(pose)
        return state_index(l, c, r, bearing_rad, sl, sr), (l, c, r)

    def act(self, sectors, bearing_rad, pose=None, now=None):
        "Greedy action for this observation -> (lin, ang)."
        s, (l, c, r) = self.state(sectors, bearing_rad, pose, now)
        row = self.q[s]
        if np.any(row != 0):
            a = int(np.argmax(row))
        elif c < CLEAR_EDGES[0]:                  # state never seen in training: play safe
            a = 3 if l >= r else 4
        else:
            a = 1 if bearing_rad > 0.3 else (2 if bearing_rad < -0.3 else 0)
        self.last_action = a
        return ACTIONS[a]
