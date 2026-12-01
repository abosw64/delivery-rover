#!/usr/bin/env python3
"""nav_node.py - the delivery mission (Terminal 2, bringup.py must be running in Terminal 1).

  ./run.sh nav_node.py                 mission from config.py (MISSION, POLICY), starts PAUSED
  ./run.sh nav_node.py --goals B home  other goals (names from maps/course.json)
  ./run.sh nav_node.py --policy rl     Q-learning local controller (models/q_table.npz)

Keys:  G = go / resume     SPACE = pause      D = cargo taken (leave the delivery point)
       H = go home now     R = reset pose to the map start (while paused)
       C = re-learn the floor colour (clear floor in front!)          X / Ctrl+C = quit

  Subscribes /obstacles and /tags (perception_node), /wheels (motor_node)
  Publishes  /cmd_vel (to motor_node), /nav_state (std_msgs/String, JSON for the live view)
Pose = dead reckoning: speed from /wheels + calibration, heading rate from the visual gyro.
Every control step is written to logs/nav_<date>_<time>.csv.
"""
import os
import json
import math
import time
import argparse
import datetime

import ros_lib as R2
R2.need_ros()
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Float32MultiArray, String
from std_srvs.srv import Trigger

import config as C
import robot_lib as R
import drive_model as DM
from planner import GridMap
from navigator import Navigator, Obs

HERE = os.path.dirname(os.path.abspath(__file__))
RATE = 10.0          # control steps per second
STALE = 0.5          # s: perception older than this -> stop (camera/bringup problem)


class NavNode(Node):
    def __init__(self, nav, gridmap):
        super().__init__("nav_node")
        self.nav, self.map = nav, gridmap
        self.odom = DM.Odometry(*gridmap.start)
        self.enabled = False
        self.wheels, self.t_wheels = (0.0, 0.0), 0.0
        self.obs, self.t_obs = None, 0.0
        self.yaw, self.t_yaw = None, 0.0
        self.tags, self.t_tags = [], 0.0
        self.t_last = time.monotonic()
        self.zeros_left = 0
        self.gyro_used = 0
        self.steps = 0
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.state_pub = self.create_publisher(String, "/nav_state", 10)
        self.create_subscription(Float32MultiArray, "/obstacles", self.on_obstacles, 10)
        self.create_subscription(Float32MultiArray, "/wheels", self.on_wheels, 10)
        self.create_subscription(Float32MultiArray, "/tags", self.on_tags, 10)
        self.relearn = self.create_client(Trigger, "/perception_node/relearn_floor")
        self.create_timer(1.0 / RATE, self.tick)
        os.makedirs(os.path.join(HERE, C.LOG_DIR), exist_ok=True)
        self.log_path = os.path.join(HERE, C.LOG_DIR, datetime.datetime.now().strftime("nav_%Y%m%d_%H%M%S.csv"))
        self.log = open(self.log_path, "w")
        self.log.write("t,enabled,state,x,y,theta,lin,ang,left,right,yaw_rate,ahead,motion\n")
        self.t0 = time.monotonic()

    def on_wheels(self, msg):
        if len(msg.data) >= 2:
            self.wheels, self.t_wheels = (float(msg.data[0]), float(msg.data[1])), time.monotonic()

    def on_tags(self, msg):
        d = list(msg.data)
        self.tags = [(int(d[i]), d[i + 1], d[i + 2]) for i in range(0, len(d) - 2, 3)]
        self.t_tags = time.monotonic()

    def on_obstacles(self, msg):
        d = list(msg.data)
        if len(d) < 4:
            return
        now = time.monotonic()
        self.obs = Obs(sectors=d[3:], motion=d[0])
        self.t_obs = now
        if C.USE_VISUAL_GYRO and not math.isnan(d[1]):        # VisualGyro already filters bad frames
            self.yaw, self.t_yaw = d[1], now

    def update_pose(self, now):
        dt = now - self.t_last
        self.t_last = now
        left, right = self.wheels if now - self.t_wheels < C.CMD_TIMEOUT else (0.0, 0.0)
        v, w = self.odom.model.velocity(left, right)
        if self.yaw is not None and now - self.t_yaw < 0.25:
            w = self.yaw
            self.gyro_used += 1
        self.odom.update_vw(v, w, min(dt, 0.3))

    def tick(self):
        now = time.monotonic()
        self.update_pose(now)
        pose = self.odom.pose
        fresh = self.obs is not None and now - self.t_obs < STALE
        lin = ang = 0.0
        if self.enabled:
            if fresh:
                self.obs.tags = self.tags if now - self.t_tags < 0.3 else []
                lin, ang = self.nav.step(pose, self.obs, now - self.t0)
                if self.nav.pose_fix is not None:          # the drop-off tag told us where we are
                    self.odom.x, self.odom.y = self.nav.pose_fix
                    self.nav.pose_fix = None
            else:
                self.nav.msg = "no /obstacles - is bringup.py running?"
            self.cmd_pub.publish(self._twist(lin, ang))
            self.zeros_left = 3
        elif self.zeros_left > 0:                  # paused: send 'stop' a few times, then stay quiet
            self.zeros_left -= 1                   # (so teleop_node can drive the robot meanwhile)
            self.cmd_pub.publish(Twist())
        self.steps += 1
        if self.steps % 2 == 0:
            snap = self.nav.snapshot(pose)
            snap["enabled"] = self.enabled
            self.state_pub.publish(String(data=json.dumps(snap)))
        ahead = self.nav.ahead_distance(self.obs) if fresh else None
        self.log.write("%.2f,%d,%s,%.3f,%.3f,%.3f,%.2f,%.2f,%.0f,%.0f,%s,%s,%s\n" % (
            now - self.t0, self.enabled, self.nav.state, pose[0], pose[1], pose[2], lin, ang,
            self.wheels[0], self.wheels[1], "" if self.yaw is None else "%.3f" % self.yaw,
            "" if ahead is None else "%.2f" % ahead, "%.3f" % self.obs.motion if fresh else ""))

    @staticmethod
    def _twist(lin, ang):
        t = Twist()
        t.linear.x, t.angular.z = float(lin), float(ang)
        return t

    def call_relearn(self):
        if self.relearn.service_is_ready():
            self.relearn.call_async(Trigger.Request())
            return "floor colour re-learned"
        return "perception service not ready"

    def status(self):
        x, y, th = self.odom.pose
        return "%-7s %-8s x %.2f y %.2f th %4.0f | %s" % (
            self.nav.state, "DRIVING" if self.enabled else "PAUSED", x, y, math.degrees(th), self.nav.msg[:40])

    def on_shutdown(self):
        try:
            self.cmd_pub.publish(Twist())
        finally:
            self.log.close()
            R.give_to_user(os.path.join(HERE, C.LOG_DIR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goals", nargs="+", default=C.MISSION)
    ap.add_argument("--policy", choices=["rule", "rl"], default=C.POLICY)
    ap.add_argument("--map", default=C.MAP_FILE)
    a = ap.parse_args()
    gm = GridMap.load(os.path.join(HERE, a.map))
    missing = [g for g in a.goals if g not in gm.goals]
    if missing:
        print("Unknown goal(s) %s. Goals in %s: %s" % (missing, a.map, sorted(gm.goals)))
        return
    q = None
    if a.policy == "rl":
        from rl_policy import QPolicy
        q = QPolicy(os.path.join(HERE, "models", "q_table.npz"))
    msgs = []
    nav = Navigator(gm, params={"delivery_wait": C.DELIVERY_WAIT_S}, policy=a.policy, q_policy=q,
                    log=lambda s: msgs.append(s))
    nav.set_mission([(g, gm.goals[g]) for g in a.goals])
    R2.init()
    R.stop_on_signals()
    with R.KeyReader() as keys:
        if not keys.ok:
            print("Run this in your SSH terminal (it needs the keyboard).")
            return
        node = NavNode(nav, gm)
        print(__doc__)
        print("Mission: %s   policy: %s   start pose: %.2f %.2f %.0f deg"
              % (" -> ".join(a.goals), a.policy, gm.start[0], gm.start[1], math.degrees(gm.start[2])))
        state = {"t": 0.0}

        def loop():
            for ch in keys.get():
                if ch == "g":
                    node.enabled = True
                    if nav.state in ("IDLE", "DONE", "FAILED"):
                        nav.start()
                elif ch == " ":
                    node.enabled = False
                elif ch == "d":
                    nav.confirm()
                elif ch == "h":
                    nav.go_home()
                elif ch == "r" and not node.enabled:
                    node.odom.reset(*gm.start)
                    gm.clear_discovered()
                    msgs.append("pose reset to the map start")
                elif ch == "c":
                    msgs.append(node.call_relearn())
                elif ch == "x":
                    raise SystemExit
            while msgs:
                print("\r  %-90s" % msgs.pop(0), flush=True)
            now = time.monotonic()
            if now - state["t"] > 0.2:
                state["t"] = now
                print("\r  " + node.status() + "     ", end="", flush=True)
        R2.run_nodes([node], loop=loop, period=0.02)
    print("\nnav stopped. Log: %s" % node.log_path)


if __name__ == "__main__":
    main()
