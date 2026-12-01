#!/usr/bin/env python3
"""sim.py - a small 2-D simulator of the delivery rover (runs on any laptop: only needs NumPy).

  World      arena + rectangular boxes + moving discs ("people") that walk back and forth
  SimRobot   differential drive with the SAME motor model as the real robot (drive_model.py),
             unknown wheel slip (so dead reckoning drifts like on the real robot), and simulated
             sensors: camera free-space sectors, HC-SR04 sonar, motion score, "person" detections
  make_scenario(seed, ...)   course map + random unknown boxes on the route + optional crossing person
  run_episode(scenario, ...) drives the real Navigator through a scenario and returns metrics

  python sim.py                      one random scenario, prints the state changes
  python sim.py --seed 4 --dynamic   with a person crossing the route
  python sim.py --policy rl          use models/q_table.npz (train it with train_rl.py)

This is what we use instead of Isaac Sim: it is fast enough to train the Q-learning controller
(thousands of episodes in a minute or two) and to evaluate every change before it goes on the robot.
"""
import os
import sys
import json
import math
import argparse

import numpy as np

import config as C
import drive_model as DM
from planner import GridMap, Planner, path_length
from navigator import Navigator, Obs

HERE = os.path.dirname(os.path.abspath(__file__))
FRONT_OFFSET = 0.08          # m from the robot centre to the camera / sonar
TAIL_OFFSET, TAIL_RADIUS = 0.12, 0.09   # rear of the robot: circle centred 12 cm behind the axle (reaches ~21 cm)


def camera_min_distance():
    "Ground distance seen by the bottom image row (closer obstacles also show up at this distance)."
    a = math.radians(C.CAM_TILT_DEG + C.CAM_VFOV_DEG / 2.0)
    return C.CAM_HEIGHT_M / math.tan(a) if a > 0 else 0.0


class World:
    def __init__(self, width, height, rects=(), movers=(), tags=()):
        self.w, self.h = float(width), float(height)
        self.rects = [tuple(map(float, r)) for r in rects]
        self.movers = [dict(m) for m in movers]
        self.tags = list(tags)               # [{"xy": (x, y), "facing": rad, "id": n}] drop-off AprilTags
        for m in self.movers:
            m.setdefault("s", 0.0)       # position along its segment, 0..1
            m.setdefault("dir", 1.0)
            m.setdefault("label", "person")
            m["pos"] = self._mover_pos(m)

    @staticmethod
    def _mover_pos(m):
        (x0, y0), (x1, y1) = m["p0"], m["p1"]
        return (x0 + (x1 - x0) * m["s"], y0 + (y1 - y0) * m["s"])

    def step(self, dt, robot=None):
        "Move the people. robot = (x, y, radius): people stop instead of walking into the robot."
        for m in self.movers:
            length = math.hypot(m["p1"][0] - m["p0"][0], m["p1"][1] - m["p0"][1]) or 1.0
            old_s = m["s"]
            m["s"] += m["dir"] * m["speed"] * dt / length
            if m["s"] >= 1.0 or m["s"] <= 0.0:
                m["s"] = min(1.0, max(0.0, m["s"]))
                m["dir"] *= -1.0
            pos = self._mover_pos(m)
            if robot is not None:
                gap = math.hypot(pos[0] - robot[0], pos[1] - robot[1]) - m["radius"] - robot[2]
                if gap < 0.05:
                    m["s"] = old_s           # wait for the robot to get out of the way
                    pos = self._mover_pos(m)
            m["pos"] = pos

    def raycast(self, ox, oy, angles, max_r):
        "Distances along rays from (ox, oy) at the given world angles, capped at max_r."
        angles = np.asarray(angles, np.float64)
        dx, dy = np.cos(angles), np.sin(angles)
        best = np.full(angles.shape, float(max_r))
        with np.errstate(divide="ignore", invalid="ignore"):
            # arena walls (we are inside the box)
            tx = np.where(dx > 1e-9, (self.w - ox) / dx, np.where(dx < -1e-9, -ox / dx, np.inf))
            ty = np.where(dy > 1e-9, (self.h - oy) / dy, np.where(dy < -1e-9, -oy / dy, np.inf))
            best = np.minimum(best, np.maximum(0.0, np.minimum(tx, ty)))
            for x0, y0, x1, y1 in self.rects:          # slab method
                t1x, t2x = (x0 - ox) / dx, (x1 - ox) / dx
                t1y, t2y = (y0 - oy) / dy, (y1 - oy) / dy
                tmin = np.maximum(np.minimum(t1x, t2x), np.minimum(t1y, t2y))
                tmax = np.minimum(np.maximum(t1x, t2x), np.maximum(t1y, t2y))
                hit = (tmax >= np.maximum(tmin, 0.0)) & np.isfinite(tmin)
                t = np.where(tmin > 0, tmin, 0.0)
                best = np.where(hit, np.minimum(best, t), best)
            for m in self.movers:
                cx, cy = m["pos"]
                fx, fy = ox - cx, oy - cy
                b = fx * dx + fy * dy
                c = fx * fx + fy * fy - m["radius"] ** 2
                disc = b * b - c
                t = -b - np.sqrt(np.maximum(disc, 0.0))
                hit = (disc >= 0) & (t >= 0)
                best = np.where(hit, np.minimum(best, t), best)
        return best

    def clearance(self, x, y):
        "Distance from a point to the nearest obstacle surface (negative = inside)."
        d = min(x, y, self.w - x, self.h - y)
        for x0, y0, x1, y1 in self.rects:
            ddx = max(x0 - x, 0.0, x - x1)
            ddy = max(y0 - y, 0.0, y - y1)
            inside = x0 <= x <= x1 and y0 <= y <= y1
            d = min(d, -0.01 if inside else math.hypot(ddx, ddy))
        for m in self.movers:
            d = min(d, math.hypot(x - m["pos"][0], y - m["pos"][1]) - m["radius"])
        return d


class SimRobot:
    def __init__(self, pose, rng, slip=0.03, radius=0.12):
        self.x, self.y, self.th = pose
        self.rng = rng
        self.radius = radius
        self.model = DM.WheelModel()
        # unknown to the robot: each wheel is a bit faster/slower than calibrated
        self.scale_l = 1.0 + rng.normal(0.0, slip)
        self.scale_r = 1.0 + rng.normal(0.0, slip)
        self.odom = DM.Odometry(*pose)
        self.collisions = 0
        self.in_contact = False
        self.travelled = 0.0
        self.v = 0.0
        self.trace = [(self.x, self.y)]
        self.cam_min = camera_min_distance()
        self.gyro = True             # use the visual gyro for the heading (like nav_node)
        self.gyro_noise = 0.05       # rad/s noise of one visual-gyro measurement
        self.gyro_dropout = 0.2      # share of frames without a confident match (blur, blank wall)
        self.gyro_bias = rng.normal(0.0, 0.015)   # rad/s slow drift (Dec 1 tape tests: ~10 deg over 7 s)

    @property
    def pose(self):
        return (self.x, self.y, self.th)

    def hits(self, world, x, y, th):
        """Footprint = the front (radius around the drive axle) + the TAIL, which swings out when the
        robot turns: the back edge is ~19 cm behind the axle (Dec 1 photos; it hit the canister while
        turning around on the kitchen course)."""
        if world.clearance(x, y) < self.radius:
            return True
        tx, ty = x - TAIL_OFFSET * math.cos(th), y - TAIL_OFFSET * math.sin(th)
        return world.clearance(tx, ty) < TAIL_RADIUS

    def step(self, world, lin, ang, dt):
        left, right = DM.wheel_command(lin, ang)
        vl = self.model.v_full * DM.motor_curve(left) * self.scale_l
        vr = self.model.v_full * DM.motor_curve(right) * self.scale_r
        v, w = 0.5 * (vl + vr), (vr - vl) / self.model.track
        v *= 1.0 + self.rng.normal(0.0, 0.03)
        w *= 1.0 + self.rng.normal(0.0, 0.03)
        mid = self.th + 0.5 * w * dt
        nx, ny = self.x + v * dt * math.cos(mid), self.y + v * dt * math.sin(mid)
        nth = DM.wrap_angle(self.th + w * dt)
        self.w = w
        if self.hits(world, nx, ny, nth):
            if not self.in_contact:
                self.collisions += 1
            self.in_contact = True
            if not self.hits(world, self.x, self.y, nth):
                self.th = nth               # turning alone is still possible
            self.v = 0.0
        else:
            self.in_contact = False
            self.travelled += math.hypot(nx - self.x, ny - self.y)
            self.x, self.y, self.th = nx, ny, nth
            self.v = v
        # dead reckoning: speed from the commanded wheel power (no encoders), turn rate from the
        # visual gyro when it has a good match (perception.VisualGyro), otherwise from the wheels too
        v_cmd, w_cmd = self.odom.model.velocity(left, right)
        w_used = w_cmd
        if self.gyro and self.rng.random() > self.gyro_dropout:
            w_used = w + self.gyro_bias + self.rng.normal(0.0, self.gyro_noise)
        self.odom.update_vw(v_cmd, w_used, dt)
        self.trace.append((self.x, self.y))
        return left, right

    def _front(self):
        return (self.x + FRONT_OFFSET * math.cos(self.th), self.y + FRONT_OFFSET * math.sin(self.th))

    def sense(self, world, n_sectors=None, with_sonar=False, with_camera=True):
        n = n_sectors or C.N_SECTORS
        fx, fy = self._front()
        obs = Obs()
        hfov = math.radians(C.CAM_HFOV_DEG)
        if with_camera:
            per = 4
            rel = np.linspace(hfov / 2, -hfov / 2, n * per + 1)
            rel = 0.5 * (rel[:-1] + rel[1:])               # ray centres, left -> right
            d = world.raycast(fx, fy, self.th + rel, C.MAX_VIEW_M)
            d = d * np.cos(rel)                            # ground distance straight ahead (like the camera)
            d = d.reshape(n, per).min(axis=1)
            d = d + self.rng.normal(0.0, 0.02, n) * d
            obs.sectors = [float(min(C.MAX_VIEW_M, max(self.cam_min, v))) for v in d]
        if with_sonar:
            rel = np.radians([-7.5, 0.0, 7.5])
            r = float(world.raycast(fx, fy, self.th + rel, 2.0).min())
            obs.range_m = max(0.02, r + self.rng.normal(0.0, 0.01))
        # motion score: ego-motion makes everything "move"; when stopped only real movers count
        moving_seen = False
        dets = []
        for m in world.movers:
            mx, my = m["pos"]
            dist = math.hypot(mx - fx, my - fy)
            bearing = DM.wrap_angle(math.atan2(my - fy, mx - fx) - self.th)
            if abs(bearing) < hfov / 2 and dist < 2.0:
                moving_seen = moving_seen or (dist < 1.5 and m["speed"] > 0)
                ang_w = 2.0 * math.atan2(m["radius"], max(dist, 0.05)) / hfov
                cx = 0.5 - bearing / hfov
                below = math.atan2(C.CAM_HEIGHT_M, max(dist - m["radius"], 0.01))
                y1 = min(1.0, 0.5 + (below - math.radians(C.CAM_TILT_DEG)) / math.radians(C.CAM_VFOV_DEG))
                dets.append({"label": m["label"], "conf": 0.9,
                             "box": [cx - ang_w / 2, max(0.0, y1 - 0.6), cx + ang_w / 2, y1]})
        if abs(self.v) > 0.01 or abs(getattr(self, "w", 0.0)) > 0.1:
            obs.motion = 0.2
        else:
            obs.motion = (0.08 if moving_seen else 0.005) + abs(self.rng.normal(0.0, 0.005))
        obs.detections = dets
        obs.tags = []
        if abs(getattr(self, "w", 0.0)) < 1.2:                 # fast spin = blurred picture = no tag
            for tg in world.tags:
                tx, ty = tg["xy"]
                d = math.hypot(tx - fx, ty - fy)
                b = DM.wrap_angle(math.atan2(ty - fy, tx - fx) - self.th)
                view = abs(DM.wrap_angle(math.atan2(fy - ty, fx - tx) - tg["facing"]))
                if d < 2.5 and abs(b) < hfov / 2 - math.radians(3) and view < math.radians(60):
                    if float(world.raycast(fx, fy, [self.th + b], d + 0.1)[0]) >= d - 0.06:
                        obs.tags.append((tg["id"], d * (1 + self.rng.normal(0, 0.02)),
                                         b + self.rng.normal(0, 0.01)))
        return obs


# ------------------------------------------------------------------------------------------
# scenarios
# ------------------------------------------------------------------------------------------
def load_course(path=None):
    with open(path or os.path.join(HERE, C.MAP_FILE)) as f:
        return json.load(f)


def true_map(course, extra_rects):
    d = dict(course)
    d["obstacles"] = list(course.get("obstacles", [])) + [list(r) for r in extra_rects]
    return GridMap.from_dict(d)


def make_scenario(seed, n_unknown=2, dynamic=False, course=None, goal=None):
    """Known course + n_unknown boxes that are NOT on the robot's map, placed near the planned route,
    + (optionally) one person walking across the route. Always solvable."""
    rng = np.random.default_rng(seed)
    course = course or load_course()
    known = GridMap.from_dict(course)
    goal_name = goal or rng.choice(sorted(k for k in known.goals if k != "home"))
    start, goal_xy = known.start, known.goals[goal_name]
    route = Planner(known).plan(start[:2], goal_xy)
    pts = [start[:2]] + route
    total = path_length(pts)

    def point_at(frac):
        target = frac * total
        for a, b in zip(pts, pts[1:]):
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            if target <= seg and seg > 0:
                t = target / seg
                return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t,
                        math.atan2(b[1] - a[1], b[0] - a[0]))
            target -= seg
        b, a = pts[-1], pts[-2]
        return (b[0], b[1], math.atan2(b[1] - a[1], b[0] - a[0]))

    rects = []
    for _ in range(200):
        if len(rects) >= n_unknown:
            break
        x, y, heading = point_at(rng.uniform(0.25, 0.8))
        off = rng.uniform(-0.12, 0.12)
        cx, cy = x - off * math.sin(heading), y + off * math.cos(heading)
        half = rng.uniform(0.05, 0.10)
        r = (cx - half, cy - half, cx + half, cy + half)
        tg = known.goal_tags.get(goal_name)
        if tg and math.hypot(cx - tg["xy"][0], cy - tg["xy"][1]) < 0.9:
            continue
        if math.hypot(cx - start[0], cy - start[1]) < 0.45 or math.hypot(cx - goal_xy[0], cy - goal_xy[1]) < 0.4:
            continue
        if any(math.hypot(cx - 0.5 * (q[0] + q[2]), cy - 0.5 * (q[1] + q[3])) < 0.45 for q in rects):
            continue
        tm = true_map(course, rects + [r])
        if Planner(tm, margin=0.14).plan(start[:2], goal_xy) is None:   # leave a gap the robot really fits
            continue
        rects.append(r)
    movers = []
    if dynamic:
        x, y, heading = point_at(rng.uniform(0.35, 0.6))
        nx, ny = -math.sin(heading), math.cos(heading)
        movers.append({"p0": (x - 0.6 * nx, y - 0.6 * ny), "p1": (x + 0.6 * nx, y + 0.6 * ny),
                       "speed": rng.uniform(0.15, 0.3), "radius": 0.10, "s": rng.uniform(0, 1)})
    tm = true_map(course, rects)
    optimal = Planner(tm).plan(start[:2], goal_xy)
    return {
        "seed": int(seed), "course": course, "goal_name": str(goal_name), "goal": goal_xy,
        "start": start, "rects": rects, "movers": movers,
        "tags": [dict(v) for v in known.goal_tags.values()],
        "target": dock_target(known, goal_name),
        "optimal_len": path_length([start[:2]] + optimal) if optimal else float("nan"),
    }


def dock_target(gm, name):
    "Where the robot CENTRE should end: dock_stop + camera offset in front of the tag (or the goal itself)."
    tg = gm.goal_tags.get(name)
    if tg is None:
        return gm.goals[name]
    a = C.DOCK_STOP_M + FRONT_OFFSET
    return (tg["xy"][0] + a * math.cos(tg["facing"]), tg["xy"][1] + a * math.sin(tg["facing"]))


def build_world(scn):
    c = scn["course"]
    return World(c["width_m"], c["height_m"], list(c.get("obstacles", [])) + scn["rects"], scn["movers"],
                 scn.get("tags", []) if scn.get("use_tags", True) else [])


def run_episode(scn, policy="rule", q_policy=None, params=None, max_time=120.0, dt=0.1,
                with_sonar=False, with_camera=True, verbose=False, seed=None, gyro=True, delay_steps=2):
    rng = np.random.default_rng(scn["seed"] + 1000 if seed is None else seed)
    world = build_world(scn)
    bot = SimRobot(scn["start"], rng)
    bot.gyro = gyro
    gm = GridMap.from_dict(scn["course"])
    p = {"delivery_wait": 0.5}
    if params:
        p.update(params)
    log = (lambda s: print("  t=%5.1f  %s" % (t, s))) if verbose else None
    nav = Navigator(gm, params=p, policy=policy, q_policy=q_policy, log=log)
    nav.set_mission([(scn["goal_name"], scn["goal"])])
    t = 0.0
    nav.start()
    poses = []                       # the camera heading arrives ~0.2 s late on the robot (Dec 1 overshoot)
    min_clear = float("inf")
    while t < max_time and nav.state not in ("DONE", "FAILED"):
        obs = bot.sense(world, with_sonar=with_sonar, with_camera=with_camera)
        poses.append(bot.odom.pose)
        seen_pose = poses[max(0, len(poses) - 1 - delay_steps)]
        lin, ang = nav.step(seen_pose, obs, t)
        if nav.pose_fix is not None:
            bot.odom.x, bot.odom.y = nav.pose_fix
            nav.pose_fix = None
        bot.step(world, lin, ang, dt)
        world.step(dt, (bot.x, bot.y, bot.radius))
        min_clear = min(min_clear, world.clearance(bot.x, bot.y) - bot.radius)
        t += dt
    gx, gy = scn.get("target") or scn["goal"]
    err = math.hypot(bot.x - gx, bot.y - gy)
    return {
        "seed": scn["seed"], "policy": policy, "dynamic": bool(scn["movers"]),
        "state": nav.state, "reached": nav.stats["delivered"] > 0,
        "true_goal_error": err, "success": nav.stats["delivered"] > 0 and err < 0.30,
        "collisions": bot.collisions, "time": t, "travelled": bot.travelled,
        "efficiency": (scn["optimal_len"] / bot.travelled) if bot.travelled > 0 else 0.0,
        "min_clearance": min_clear, "trace": bot.trace, **nav.stats,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--unknown", type=int, default=2, help="boxes that are not on the map")
    ap.add_argument("--dynamic", action="store_true", help="a person walks across the route")
    ap.add_argument("--policy", choices=["rule", "rl"], default="rule")
    ap.add_argument("--plot", help="save a PNG of the run (needs OpenCV)")
    a = ap.parse_args()
    q = None
    if a.policy == "rl":
        from rl_policy import QPolicy
        q = QPolicy(os.path.join(HERE, "models", "q_table.npz"))
    scn = make_scenario(a.seed, a.unknown, a.dynamic)
    print("scenario %d: goal %s %s, %d unknown boxes, dynamic=%s, optimal %.2f m"
          % (a.seed, scn["goal_name"], scn["goal"], len(scn["rects"]), a.dynamic, scn["optimal_len"]))
    r = run_episode(scn, a.policy, q, verbose=True)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "trace"})
    if a.plot:
        draw_run(scn, r, a.plot)
        print("saved", a.plot)


def draw_run(scn, result, path, scale=200):
    "PNG of the arena, obstacles and the driven path (green = start, red = goal)."
    import cv2
    c = scn["course"]
    W, H = int(c["width_m"] * scale), int(c["height_m"] * scale)
    img = np.full((H, W, 3), 245, np.uint8)

    def px(x, y):
        return int(x * scale), int(H - y * scale)

    for r in c.get("obstacles", []):
        cv2.rectangle(img, px(r[0], r[3]), px(r[2], r[1]), (90, 90, 90), -1)
    for r in scn["rects"]:
        cv2.rectangle(img, px(r[0], r[3]), px(r[2], r[1]), (40, 120, 230), -1)
    for m in scn["movers"]:
        cv2.line(img, px(*m["p0"]), px(*m["p1"]), (200, 120, 200), 2)
    tr = result["trace"]
    for a, b in zip(tr, tr[1:]):
        cv2.line(img, px(*a), px(*b), (180, 90, 20), 2)
    cv2.circle(img, px(*scn["start"][:2]), 8, (60, 170, 60), -1)
    cv2.circle(img, px(*scn["goal"]), 8, (50, 50, 220), -1)
    cv2.imwrite(path, img)


if __name__ == "__main__":
    sys.exit(main())
