#!/usr/bin/env python3
"""navigator.py - the delivery robot's brain: a state machine on top of the A* planner.

  step(pose, obs, now) -> (lin, ang)      called ~10 times per second by nav_node (or by sim.py)

States
  IDLE       waiting for start()                      PLAN      A* from the pose to the current goal
  FOLLOW     drive waypoint to waypoint (local controller: "rule" or "rl")
  CHECK      something is in front -> stop and watch it for observe_time: is it MOVING?
  WAIT       dynamic obstacle (person, pet, moving box): wait until it leaves (or wait_timeout)
  AVOID      static obstacle: put it on the map at its estimated position, re-plan around it
  ESCAPE     no path on the map: turn to the freer side and drive a little, then re-plan
  BACKUP     something is VERY close: reverse a little first
  ARRIVED    at a delivery goal: wait for confirm() (D key) or delivery_wait seconds
  DONE / FAILED

Inputs (Obs): sector distances in metres (camera free space, left -> right), sonar range (m),
P(blocked) from the Lab 4 classifier, a motion score, and object detections.
Any of them may be None (sensor missing) - the navigator uses whatever it gets.
Pure Python: the same class drives the real robot and the simulated one.
"""
import math
from dataclasses import dataclass, field

import config as C
import drive_model as DM
from planner import Planner, path_length
import rl_policy as RL

# MobileNet-SSD (PASCAL VOC) classes that can move by themselves
DYNAMIC_CLASSES = {"person", "dog", "cat", "bird", "horse", "sheep", "cow", "bicycle", "motorbike", "car"}

DEFAULTS = dict(
    forward=1.0,            # linear.x while driving
    turn=1.0,               # angular.z while spinning in place
    k_heading=1.2,          # steering gain: ang = k_heading * heading error (rad)
    k_heading_i=0.0,        # integral gain (0 = off). Try ~0.8 on the robot once straight_test.py --ki shows it helps
    max_steer=0.6,          # limit for steering while driving forward (0.8 lets the inner wheel stop, worse in sim)
    rotate_deg=35.0,        # heading error above this -> stop and spin towards the waypoint
    wp_tol=0.12,            # m: waypoint reached
    goal_tol=0.15,          # m: goal reached
    stop_range=0.30,        # m: sonar closer than this -> obstacle ahead
    critical_range=0.13,    # m: closer than this -> back up first
    sector_block=0.30,      # m: camera free distance in the centre below this -> obstacle ahead
    p_block=0.65,           # P(blocked) above this -> obstacle ahead (Lab 4 classifier)
    side_warn=0.40,         # m: a side closer than this pushes the robot away from it
    k_side=1.0,             # strength of that push
    rl_stop_range=0.18,     # rl policy steers by itself, so the safety stop triggers later
    rl_sector_block=0.18,
    observe_time=1.0,       # s: watch an obstacle before deciding static / dynamic
    motion_thresh=0.04,     # mean motion score above this -> dynamic
    range_std_thresh=0.03,  # m: sonar jitter above this while we stand still -> dynamic
    wait_timeout=6.0,       # s: a dynamic obstacle that stays longer is treated as static
    clear_time=0.6,         # s: path must stay clear this long before we drive again
    obstacle_radius=0.05,   # m: size of one discovered obstacle mark on the map
    mark_range=0.60,        # m: camera sectors / sonar closer than this are put on the map
    half_width=0.14,        # m: half the width of the corridor the robot drives through
    stall_time=1.0,         # s: driving forward but the picture does not change -> stuck (0 = off)
    stall_motion=0.015,     # motion score below this while driving = the picture is not changing
    edge_margin=0.0,        # m: >0 ignores camera hits this close to the map edge (boundary tape). Off: real
                            #    walls/furniture can be at the edge (made bumps in sim)
    leave_time=0.0,         # s: >0 reverses this long after a tag delivery (tested Dec 1: more bumps in sim - off)
    pulse_deg=40.0,        # in-place turns closer than this to the target are pulsed (no overshoot)
    align_deg=12.0,        # after a (re)plan: spin until the heading error is below this, then drive
    front_offset=0.08,      # m: robot centre -> camera / sonar
    hfov_deg=C.CAM_HFOV_DEG,
    default_depth=0.25,     # m: obstacle distance if neither sonar nor camera gives one
    revisit_dist=0.25,      # m: hit the same obstacle again within this distance -> skip CHECK
    escape_turn_max=2.5,    # s: maximum spin while escaping
    escape_drive=0.30,      # m: drive this far after escaping, then re-plan
    backup_time=0.5,        # s: reverse this long when something is very close
    delivery_wait=10.0,     # s: at a goal, wait this long for confirm()
    max_replans=15,         # give up (FAILED) after this many re-plans for one goal
    dock_stop=C.DOCK_STOP_M,    # m: stop when the camera is this far from the drop-off tag
    dock_tol=0.05,          # m: close enough to dock_stop
    dock_range=C.DOCK_RANGE_M,  # m: switch to tag steering once the tag is seen and the goal is this close
    k_dock=1.5,             # steering gain on the tag bearing
    dock_box=0.35,          # m: while docking, anything this close to the tag is the drop-off box itself
    dock_frames=3,          # tag must be seen in this many control steps in a row before docking starts
    dock_lost=1.5,          # s: tag not seen this long while docking -> search for it
    search_step=0.15,       # s: one SMALL spin step while searching (~15-20 deg), then stop and look
    search_look=0.6,        # s: hold still after each step so the picture is sharp (blur hides the tag)
    search_steps=24,        # about one full turn, then give up and stop where we are
    tag_goal_tol=0.35,      # m: tag goals: this close to the lining-up point is enough - the tag guides the rest
)


@dataclass
class Obs:
    sectors: list = None          # metres, left -> right (None = no camera data)
    range_m: float = None         # sonar (None = no sonar)
    p_blocked: float = None       # Lab 4 classifier (None = not running)
    motion: float = None          # 0..1 share of changed pixels (only meaningful while stopped)
    detections: list = field(default_factory=list)   # [{"label", "conf", "box": [x0, y0, x1, y1] 0..1}]
    tags: list = field(default_factory=list)          # [(id, distance m, bearing rad + = left)] AprilTags seen


class Navigator:
    def __init__(self, gridmap, params=None, policy="rule", q_policy=None, log=None):
        self.map = gridmap
        self.planner = Planner(gridmap)
        self.p = dict(DEFAULTS)
        if params:
            self.p.update(params)
        self.policy_name = policy
        self.q_policy = q_policy
        self.log = log or (lambda s: None)
        self.state = "IDLE"
        self.msg = "press G to start"
        self.goals = []               # list of (name, (x, y))
        self.goal_i = 0
        self.path = []
        self.wp_i = 0
        self.t_state = 0.0
        self.samples = []
        self.clear_since = None
        self.replans = 0
        self.escape_dir = 1.0
        self.escape_phase = "turn"
        self.escape_t0 = 0.0
        self.escape_start = None
        self.last_avoid = None        # (x, y, t)
        self.after_backup = "AVOID"
        self.last_marks = 0
        self.aligning = False
        self.stall_since = None
        self.last_replan = None      # (x, y, path) of the previous re-plan
        self.i_err, self.t_ctrl = 0.0, None   # PI heading controller state
        self.tag_t = 0.0              # last time the drop-off tag was seen
        self.tag_streak = 0           # consecutive steps with the tag in view (FOLLOW)
        self.spin_ref, self.spin_accum, self.last_th = None, 0.0, None   # spin guard
        self.search_i, self.search_dir = 0, 1.0
        self.turn_tick = 0
        self.pose_fix = None          # (x, y) from the tag: the owner of the odometry applies and clears it
        self.confirmed = False
        self.stats = dict(replans=0, waits=0, avoids=0, escapes=0, backups=0, delivered=0)
        self.now = 0.0
        self.last_cmd = (0.0, 0.0)

    # ---------------- mission control ----------------
    def set_mission(self, goals):
        "goals: list of (name, (x, y))."
        self.goals = list(goals)
        self.goal_i = 0

    @property
    def goal(self):
        return self.goals[self.goal_i] if self.goal_i < len(self.goals) else None

    def start(self):
        if self.state in ("IDLE", "DONE", "FAILED") and self.goal is not None:
            self._go("PLAN", "planning")

    def confirm(self):
        "Cargo taken (D key): leave the delivery point."
        self.confirmed = True

    def go_home(self):
        home = self.map.goals.get("home", self.map.start[:2])
        self.goals = self.goals[:self.goal_i] + [("home", home)]
        if self.state not in ("IDLE",):
            self._go("PLAN", "returning home")

    # ---------------- helpers ----------------
    def _go(self, state, msg=""):
        if state != self.state:
            self.log("%-7s -> %-7s %s" % (self.state, state, msg))
            if state == "FOLLOW":
                self.aligning = True          # face the waypoint before driving off
        self.state, self.msg, self.t_state = state, msg, self.now
        self.samples = []
        self.clear_since = None
        self.stall_since = None

    def _rl(self):
        return self.policy_name == "rl" and self.q_policy is not None

    def fused_sectors(self, obs):
        "Camera sector distances with the sonar folded into the centre sectors (sonar sees straight ahead)."
        if obs.sectors is None:
            if obs.range_m is None:
                return None
            return [1.0, obs.range_m, 1.0]
        s = list(obs.sectors)
        if obs.range_m is not None:
            n = len(s)
            for i in range(n // 3, n - n // 3) if n >= 3 else range(n):
                s[i] = min(s[i], obs.range_m)
        return s

    def sector_angles(self, n):
        "(left edge, right edge) angle of each camera sector in radians, + = left."
        hf = math.radians(self.p["hfov_deg"])
        e = [hf / 2.0 - i * hf / n for i in range(n + 1)]
        return [(e[i], e[i + 1]) for i in range(n)]

    def corridor_distance(self, sectors):
        "Forward distance to the nearest thing the robot would hit if it drove straight (camera)."
        best = float("inf")
        for (a0, a1), d in zip(self.sector_angles(len(sectors)), sectors):
            if d * math.tan(abs(0.5 * (a0 + a1))) < self.p["half_width"]:   # lateral offset of the sector
                best = min(best, d)
        return best

    def ahead_distance(self, obs):
        "Best guess of the free distance straight ahead (m) or None."
        cands = []
        if obs.range_m is not None:
            cands.append(obs.range_m)
        if obs.sectors is not None:
            cands.append(self.corridor_distance(obs.sectors))
        return min(cands) if cands else None

    def blocked_ahead(self, obs, limit=None):
        """Is something in the driving corridor closer than the stop distance?
        limit (m): only look this far (the next waypoint may come before the obstacle)."""
        rl = self._rl()
        stop_r = self.p["rl_stop_range"] if rl else self.p["stop_range"]
        block_s = self.p["rl_sector_block"] if rl else self.p["sector_block"]
        if limit is not None:
            floor = self.p["critical_range"] + 0.05
            stop_r = max(floor, min(stop_r, limit))
            block_s = max(floor, min(block_s, limit))
        if obs.range_m is not None and obs.range_m < stop_r:
            return True
        if obs.sectors is not None and self.corridor_distance(obs.sectors) < block_s:
            return True
        if obs.p_blocked is not None and obs.p_blocked > self.p["p_block"]:
            return True
        return self.dynamic_in_path(obs)

    def dynamic_in_path(self, obs):
        "A detected person/pet in the lower half of the picture and in front of the robot."
        for d in obs.detections or []:
            if d.get("label") in DYNAMIC_CLASSES:
                x0, y0, x1, y1 = d["box"]
                cx = 0.5 * (x0 + x1)
                if y1 > 0.6 and 0.2 < cx < 0.8:
                    return True
        return False

    def _heading_error(self, pose, target):
        x, y, th = pose
        return DM.wrap_angle(math.atan2(target[1] - y, target[0] - x) - th)

    def _local_control(self, pose, obs, target):
        "Drive towards target with the rule-based or the RL controller. Returns (lin, ang)."
        err = self._heading_error(pose, target)
        if self._rl():
            sectors = self.fused_sectors(obs) or [self.p.get("max_view", 1.0)] * 3
            return self.q_policy.act(sectors, err, pose, self.now)
        if abs(err) > math.radians(self.p["rotate_deg"]):
            return self._turn(err)
        # PI heading control: the integral (kept across waypoints - it is the motors' bias) removes
        # the steady error that cheap TT motors leave; it only grows while driving forward
        dt = min(0.3, max(0.0, self.now - self.t_ctrl)) if self.t_ctrl is not None else 0.0
        self.t_ctrl = self.now
        ki = self.p["k_heading_i"]
        if ki > 0:
            lim = self.p["max_steer"] / ki
            self.i_err = DM.clamp(self.i_err + err * dt, -lim, lim)
        ang = DM.clamp(self.p["k_heading"] * err + ki * self.i_err, -self.p["max_steer"], self.p["max_steer"])
        sectors = self.fused_sectors(obs)
        if sectors is not None:
            left, _, right = RL.three_sectors(sectors)
            if min(left, right) < self.p["side_warn"]:
                push = self.p["k_side"] * (min(left, self.p["side_warn"]) - min(right, self.p["side_warn"]))
                ang = DM.clamp(ang + push, -self.p["max_steer"], self.p["max_steer"])
        return self.p["forward"], ang

    def _mark_obstacle(self, pose, obs):
        "Put what the camera sectors / sonar see close by on the map. Returns the centre of the marks."
        r, near = self.p["obstacle_radius"], self.p["mark_range"]
        x, y, th = pose
        fx = x + self.p["front_offset"] * math.cos(th)
        fy = y + self.p["front_offset"] * math.sin(th)
        marks = []
        if obs.sectors is not None:
            for (a0, a1), d in zip(self.sector_angles(len(obs.sectors)), obs.sectors):
                if d < near:
                    lat = d * math.tan(0.5 * (a0 + a1))      # surface point in robot coordinates
                    fwd = d + r                              # mark centre just behind the surface
                    marks.append((fx + fwd * math.cos(th) - lat * math.sin(th),
                                  fy + fwd * math.sin(th) + lat * math.cos(th)))
        if obs.range_m is not None and obs.range_m < near:
            marks.append((fx + (obs.range_m + r) * math.cos(th), fy + (obs.range_m + r) * math.sin(th)))
        if not marks:
            d = self.p["default_depth"] + r
            marks.append((fx + d * math.cos(th), fy + d * math.sin(th)))
        for mx, my in marks:
            self.map.add_disc(mx, my, r)
        self.last_marks = len(marks)
        return (sum(m[0] for m in marks) / len(marks), sum(m[1] for m in marks) / len(marks))

    def _replan(self, pose, why):
        self.replans += 1
        self.stats["replans"] += 1
        if self.replans > self.p["max_replans"]:
            self._go("FAILED", "too many re-plans for goal %s" % self.goal[0])
            return False
        path = self.planner.plan(pose[:2], self.goal[1])
        if path is None and self.map.discovered:
            self.map.clear_discovered(keep_last=self.last_marks)   # old marks may be wrong (drift)
            path = self.planner.plan(pose[:2], self.goal[1])
            if path is None and why == "after escape":
                self.map.clear_discovered()                        # escaped: forget everything
                path = self.planner.plan(pose[:2], self.goal[1])
        if path is None:
            return False
        if not path:
            path = [tuple(self.goal[1])]
        lr = self.last_replan
        self.last_replan = (pose[0], pose[1], path)
        same_spot = lr is not None and math.hypot(lr[0] - pose[0], lr[1] - pose[1]) < 0.03
        same_path = lr is not None and len(lr[2]) == len(path) and \
            all(math.hypot(a[0] - b[0], a[1] - b[1]) < 0.06 for a, b in zip(lr[2], path))
        if why.startswith("around") and same_spot and same_path:
            return False                      # same path from the same spot: re-planning is not helping
        self.path, self.wp_i = path, 0
        self._go("FOLLOW", "%s: %d waypoints, %.2f m" % (why, len(path), path_length([pose[:2]] + path)))
        return True

    # ---------------- main step ----------------
    def step(self, pose, obs, now):
        self.now = now
        obs = self._ignore_edges(pose, obs or Obs())
        cmd = self._step(pose, obs, now)
        self.last_cmd = cmd
        return cmd

    def _step(self, pose, obs, now):
        st = self.state
        dt_state = now - self.t_state
        x, y, th = pose

        if st in ("IDLE", "DONE", "FAILED"):
            return 0.0, 0.0

        if st == "PLAN":
            if self.goal is None:
                self._go("DONE", "mission complete")
                return 0.0, 0.0
            self.replans = 0
            if not self._replan(pose, "to %s" % self.goal[0]) and self.state != "FAILED":
                self._start_escape(obs)
            return 0.0, 0.0

        if st == "FOLLOW":
            gx, gy = self.goal[1]
            tag_goal = self.map.goal_tags.get(self.goal[0])
            seen = self._tag(obs)
            final_leg = self.wp_i >= len(self.path) - 1     # straight line to the goal is known to be clear
            self.tag_streak = self.tag_streak + 1 if seen else 0
            steady = self.tag_streak >= self.p["dock_frames"]        # one glimpse is not enough
            if tag_goal and steady and final_leg and math.hypot(gx - x, gy - y) < self.p["dock_range"]:
                self._go("DOCK", "tag in view (%.2f m) - steering by the tag" % seen[0])
                self.tag_t = now
                return 0.0, 0.0
            # spin guard: a full turn in place without getting anywhere = orbiting the target (Dec 1 run)
            if self.spin_ref is None or math.hypot(x - self.spin_ref[0], y - self.spin_ref[1]) > 0.05:
                self.spin_ref, self.spin_accum = (x, y), 0.0
            elif self.last_th is not None:
                self.spin_accum += abs(DM.wrap_angle(th - self.last_th))
            self.last_th = th
            spun_out = self.spin_accum > 2.0 * math.pi
            tol = self.p["tag_goal_tol"] if tag_goal else self.p["goal_tol"]
            if math.hypot(gx - x, gy - y) < tol or (spun_out and tag_goal):
                if tag_goal:
                    self.search_i = 0
                    self.search_dir = 1.0 if self._tag_bearing_from_map(pose) >= 0 else -1.0
                    self.spin_ref = None
                    self._go("SEARCH", "near the goal, no tag in view - looking around in small steps")
                    return 0.0, 0.0
                self._arrive()
                return 0.0, 0.0
            if spun_out:
                self.spin_ref = None
                if not self._replan(pose, "spun a full turn without progress") and self.state != "FAILED":
                    self._start_escape(obs)
                return 0.0, 0.0
            while self.wp_i < len(self.path) - 1 and \
                    math.hypot(self.path[self.wp_i][0] - x, self.path[self.wp_i][1] - y) < self.p["wp_tol"]:
                self.wp_i += 1
            target = self.path[self.wp_i]
            if self.aligning and not self._rl():
                err = self._heading_error(pose, target)
                if abs(err) > math.radians(self.p["align_deg"]):
                    return self._turn(err)
                self.aligning = False
            lin, ang = self._local_control(pose, obs, target)
            # only the corridor up to the waypoint must be free (a wall behind the goal is fine)
            d_wp = math.hypot(target[0] - x, target[1] - y)
            if lin > 0 and self.blocked_ahead(obs, d_wp + 0.10):
                if obs.range_m is not None and obs.range_m < self.p["critical_range"]:
                    self.after_backup = "AVOID"
                    self._go("BACKUP", "too close (%.2f m)" % obs.range_m)
                    return -self.p["forward"], 0.0
                la = self.last_avoid
                if la and math.hypot(la[0] - x, la[1] - y) < self.p["revisit_dist"] and now - la[2] < 8.0:
                    self._go("AVOID", "same obstacle again")
                else:
                    self._go("CHECK", "obstacle ahead - is it moving?")
                return 0.0, 0.0
            if self._stalled(lin, obs, now):
                self.after_backup = "AVOID"
                self._go("BACKUP", "stuck (picture not changing) - backing up")
                return -self.p["forward"], 0.0
            return lin, ang

        if st == "CHECK":
            blocked = self.blocked_ahead(obs)
            self.samples.append((obs.range_m, obs.motion, self.dynamic_in_path(obs), blocked))
            if not blocked:
                if self.clear_since is None:
                    self.clear_since = now
                if now - self.clear_since >= self.p["clear_time"]:
                    self._go("FOLLOW", "path cleared by itself")
                return 0.0, 0.0
            self.clear_since = None
            if dt_state < self.p["observe_time"]:
                return 0.0, 0.0
            if self._looks_dynamic():
                self.stats["waits"] += 1
                self._go("WAIT", "moving obstacle - waiting")
            else:
                self._go("AVOID", "static obstacle")
            return 0.0, 0.0

        if st == "WAIT":
            if not self.blocked_ahead(obs):
                if self.clear_since is None:
                    self.clear_since = now
                if now - self.clear_since >= self.p["clear_time"]:
                    self._go("FOLLOW", "obstacle left - continuing")
            else:
                self.clear_since = None
                if dt_state > self.p["wait_timeout"]:
                    self._go("AVOID", "waited %.0f s - going around" % dt_state)
            return 0.0, 0.0

        if st == "AVOID":
            self.stats["avoids"] += 1
            ox, oy = self._mark_obstacle(pose, obs)
            self.last_avoid = (x, y, now)
            if not self._replan(pose, "around obstacle at (%.2f, %.2f)" % (ox, oy)) and self.state != "FAILED":
                self._start_escape(obs)
            return 0.0, 0.0

        if st == "BACKUP":
            if dt_state < self.p["backup_time"]:
                return -self.p["forward"], 0.0
            self.stats["backups"] += 1
            self._go(self.after_backup, "backed up")
            return 0.0, 0.0

        if st == "ESCAPE":
            phase, t0 = self.escape_phase, self.escape_t0
            if phase == "turn":
                ahead = self.ahead_distance(obs)
                turned = now - t0
                if (turned > 0.4 and (ahead is None or ahead > 0.5)) or turned > self.p["escape_turn_max"]:
                    self.escape_phase, self.escape_t0, self.escape_start = "drive", now, (x, y)
                return 0.0, self.escape_dir * self.p["turn"]
            if self.blocked_ahead(obs):
                self.escape_phase, self.escape_t0 = "turn", now
                return 0.0, 0.0
            if math.hypot(x - self.escape_start[0], y - self.escape_start[1]) >= self.p["escape_drive"] \
                    or now - t0 > 4.0:
                if not self._replan(pose, "after escape") and self.state != "FAILED":
                    self._start_escape(obs)
                return 0.0, 0.0
            return self.p["forward"], 0.0

        if st == "DOCK":
            seen = self._tag(obs)
            if seen is None:
                if now - self.tag_t > self.p["dock_lost"]:
                    gx, gy = self.goal[1]
                    if math.hypot(gx - pose[0], gy - pose[1]) > 2 * self.p["goal_tol"]:
                        # lost it far from the goal (e.g. one glimpse at the edge of range): keep driving
                        # to the lining-up point instead of searching here (Dec 1: searched at the start)
                        self._go("PLAN", "lost the tag far from the goal - driving on")
                        return 0.0, 0.0
                    self.search_i = 0
                    self.search_dir = 1.0 if self._tag_bearing_from_map(pose) >= 0 else -1.0
                    self._go("SEARCH", "lost the tag - looking around")
                    return 0.0, 0.0
            else:
                self.tag_t = now
                pose = self._fix_pose_from_tag(pose, *seen)      # every sighting corrects x, y
            tg = self.map.goal_tags[self.goal[0]]
            x, y, th = pose
            fo = self.p["front_offset"]
            cam = (x + fo * math.cos(th), y + fo * math.sin(th))
            rel = (cam[0] - tg["xy"][0], cam[1] - tg["xy"][1])     # tag -> camera
            d = math.hypot(*rel)
            off_axis = DM.wrap_angle(math.atan2(rel[1], rel[0]) - tg["facing"])
            if seen is not None and seen[0] <= self.p["dock_stop"] + self.p["dock_tol"]:
                self._arrive()
                return 0.0, 0.0
            if seen is None and now - self.tag_t > 0.3:
                return 0.0, 0.0                       # tag just lost: stop and look (picture may be blurred)
            if abs(off_axis) > math.radians(15) and d > self.p["dock_stop"] + 0.15:
                # off to the side: aim at a point on the tag's straight-ahead line first
                lead = max(self.p["dock_stop"] + 0.10, 0.7 * d)
                target = (tg["xy"][0] + lead * math.cos(tg["facing"]), tg["xy"][1] + lead * math.sin(tg["facing"]))
                err = DM.wrap_angle(math.atan2(target[1] - cam[1], target[0] - cam[0]) - th)
            else:
                err = seen[1] if seen is not None else DM.wrap_angle(
                    math.atan2(-rel[1], -rel[0]) - th)    # final approach: straight at the tag
            if abs(err) > math.radians(25):           # face the target first
                return self._turn(err)
            ang = DM.clamp(self.p["k_dock"] * err, -self.p["max_steer"], self.p["max_steer"])
            # obstacles between us and the box still count (the box itself, at the tag, does not)
            box = self.p["dock_box"]
            if self.blocked_ahead(obs, max(0.0, d - box)) and d - box > self.p["critical_range"]:
                self._go("CHECK", "obstacle between us and the drop-off box")
                return 0.0, 0.0
            if self._stalled(self.p["forward"], obs, now):
                self.after_backup = "DOCK"
                self._go("BACKUP", "stuck while docking - backing up")
                return -self.p["forward"], 0.0
            return self.p["forward"], ang

        if st == "SEARCH":
            seen = self._tag(obs)
            if seen is not None:
                self.tag_t = now
                self._go("DOCK", "found the tag (%.2f m)" % seen[0])
                return 0.0, 0.0
            step, look = self.p["search_step"], self.p["search_look"]
            k = int(dt_state // (step + look))
            if k >= self.p["search_steps"]:
                self._arrive("no tag found - stopped at the estimated goal")
                return 0.0, 0.0
            if dt_state - k * (step + look) < step:
                return 0.0, self.search_dir * self.p["turn"]
            return 0.0, 0.0

        if st == "ARRIVED":
            if self.confirmed or dt_state >= self.p["delivery_wait"]:
                was_tag = self.goal[0] in self.map.goal_tags
                self.goal_i += 1
                self.map.clear_discovered()          # new leg: start with a fresh map
                if self.goal is None:
                    self._go("DONE", "mission complete")
                elif was_tag and self.p["leave_time"] > 0:
                    self._go("LEAVE", "backing away from the drop-off box")
                else:
                    self._go("PLAN", "next goal %s" % self.goal[0])
            return 0.0, 0.0

        if st == "LEAVE":
            # reverse straight out of the docking spot: the tail needs room to swing round, and the
            # box / boundary tape right in front would otherwise block the turn (Dec 1 course run)
            if dt_state < self.p["leave_time"]:
                return -self.p["forward"], 0.0
            self._go("PLAN", "next goal %s" % self.goal[0])
            return 0.0, 0.0

        return 0.0, 0.0

    def _start_escape(self, obs):
        self.stats["escapes"] += 1
        sectors = self.fused_sectors(obs)
        if sectors is not None:
            left, _, right = RL.three_sectors(sectors)
            self.escape_dir = 1.0 if left >= right else -1.0
        else:
            self.escape_dir = -self.escape_dir
        self.escape_phase, self.escape_t0, self.escape_start = "turn", self.now, None
        self._go("ESCAPE", "turning %s" % ("left" if self.escape_dir > 0 else "right"))

    def _ignore_edges(self, pose, obs):
        """Camera hits at (or beyond) the edge of the mapped area are the boundary tape / the world outside,
        not obstacles: the planner already keeps away from the edges. Without this the robot, after docking
        20 cm from the taped edge, saw the tape as a wall and could not turn for home (Dec 1 course run)."""
        if obs.sectors is None or self.p["edge_margin"] <= 0:
            return obs
        x, y, th = pose
        fo, m = self.p["front_offset"], self.p["edge_margin"]
        fx, fy = x + fo * math.cos(th), y + fo * math.sin(th)
        W, H = self.map.width_m, self.map.height_m
        out = list(obs.sectors)
        for i, ((a0, a1), d) in enumerate(zip(self.sector_angles(len(out)), out)):
            if d >= self.p.get("max_view", C.MAX_VIEW_M) - 1e-6:
                continue
            lat = d * math.tan(0.5 * (a0 + a1))
            px = fx + d * math.cos(th) - lat * math.sin(th)
            py = fy + d * math.sin(th) + lat * math.cos(th)
            if px < m or py < m or px > W - m or py > H - m:
                out[i] = C.MAX_VIEW_M
        o = Obs(**{k: getattr(obs, k) for k in obs.__dataclass_fields__})
        o.sectors = out
        return o

    def _turn(self, err):
        """Spin in place towards a heading error. Far away: full speed. Within pulse_deg: pulse
        (2 control ticks on, 2 off: 0.2 s pulses still overcome motor stiction) so the camera heading catches up - on the robot (Dec 1 course run)
        full-speed turns overshot by 20-40 deg and the robot swung back and forth."""
        self.turn_tick += 1
        if abs(err) > math.radians(self.p["pulse_deg"]) or self.turn_tick % 4 < 2:
            return 0.0, math.copysign(self.p["turn"], err)
        return 0.0, 0.0

    def _tag_bearing_from_map(self, pose):
        "Expected bearing (rad, + = left) of the current goal's tag from the map and our pose."
        tg = self.map.goal_tags.get(self.goal[0]) if self.goal else None
        if tg is None:
            return 0.0
        x, y, th = pose
        return DM.wrap_angle(math.atan2(tg["xy"][1] - y, tg["xy"][0] - x) - th)

    def _tag(self, obs):
        "(distance, bearing) of the current goal's drop-off tag if it is in view, else None."
        g = self.goal
        tg = self.map.goal_tags.get(g[0]) if g else None
        if tg is None:
            return None
        for tid, d, b in obs.tags or []:
            if int(tid) == tg["id"]:
                return float(d), float(b)
        return None

    def _fix_pose_from_tag(self, pose, d, b):
        """The tag's map position is known, so its distance and bearing tell us where we are.
        Heading is kept (visual gyro); x, y are replaced. nav_node / sim apply self.pose_fix."""
        tg = self.map.goal_tags[self.goal[0]]
        x, y, th = pose
        fo = self.p["front_offset"]
        cx = tg["xy"][0] - d * math.cos(th + b)
        cy = tg["xy"][1] - d * math.sin(th + b)
        self.pose_fix = (cx - fo * math.cos(th), cy - fo * math.sin(th))
        return (self.pose_fix[0], self.pose_fix[1], th)

    def _arrive(self, msg=None):
        self.stats["delivered"] += 1
        self.confirmed = False
        self._go("ARRIVED", msg or "at %s - waiting for pickup (D)" % self.goal[0])

    def _stalled(self, lin, obs, now):
        """Pushing against something the camera/sonar cannot see (e.g. at a front corner):
        the wheels get power but the camera picture stays the same."""
        if self.p["stall_time"] <= 0 or lin <= 0 or obs.motion is None or self.last_cmd[0] <= 0:
            self.stall_since = None
            return False
        if obs.motion >= self.p["stall_motion"]:
            self.stall_since = None
            return False
        if self.stall_since is None:
            self.stall_since = now
        return now - self.stall_since >= self.p["stall_time"]

    def _looks_dynamic(self):
        s = self.samples
        if not s:
            return False
        det = sum(1 for r, m, d, b in s if d) / float(len(s))
        if det > 0.3:
            return True
        motions = [m for r, m, d, b in s if m is not None]
        if motions and sum(motions) / len(motions) > self.p["motion_thresh"]:
            return True
        ranges = [r for r, m, d, b in s if r is not None]
        if len(ranges) >= 3:
            mean = sum(ranges) / len(ranges)
            std = math.sqrt(sum((r - mean) ** 2 for r in ranges) / len(ranges))
            if std > self.p["range_std_thresh"]:
                return True
        return False

    # ---------------- for the live view / logs ----------------
    def snapshot(self, pose):
        g = self.goal
        return {
            "state": self.state, "msg": self.msg, "policy": self.policy_name,
            "pose": [round(pose[0], 3), round(pose[1], 3), round(pose[2], 3)],
            "goal": [round(g[1][0], 3), round(g[1][1], 3)] if g else None,
            "goal_name": g[0] if g else None,
            "path": [[round(px, 3), round(py, 3)] for px, py in self.path[self.wp_i:]] if self.state == "FOLLOW" else [],
            "discovered": [[round(a, 3), round(b, 3), round(c, 3)] for a, b, c in self.map.discovered],
            "stats": self.stats,
        }
