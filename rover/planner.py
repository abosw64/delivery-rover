#!/usr/bin/env python3
"""planner.py - occupancy-grid map + A* shortest path ("path optimization").

  GridMap      the course as a grid of cells: 0 = free, 1 = known wall/box, 2 = obstacle the robot
               discovered while driving (added by the navigator, can be cleared again)
  astar()      8-connected A* with the octile-distance heuristic -> shortest grid path
  prune()      removes every cell that a straight line can skip -> a few waypoints
  Planner      plan((x, y) start, (x, y) goal) -> list of (x, y) waypoints in metres, or None

The map frame: x forward from the start line, y to the left, metres, origin = arena corner.
Obstacles are "inflated" by the robot radius + a margin, so the robot centre can be treated as a point.
Pure NumPy, no ROS: the same code plans on the Jetson and in the simulator.
"""
import json
import heapq
import math

import numpy as np

FREE, STATIC, DISCOVERED = 0, 1, 2
APPROACH_M = 0.80          # tag goals: plan to this far in front of the tag, then dock by the tag
SQRT2 = math.sqrt(2.0)
NEIGHBOURS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
              (-1, -1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (1, 1, SQRT2)]


class GridMap:
    """grid[row, col]: row = y index (0 at y = 0), col = x index (0 at x = 0)."""

    def __init__(self, width_m, height_m, resolution=0.05):
        self.res = float(resolution)
        self.width_m, self.height_m = float(width_m), float(height_m)
        self.cols = int(math.ceil(self.width_m / self.res))
        self.rows = int(math.ceil(self.height_m / self.res))
        self.grid = np.zeros((self.rows, self.cols), np.uint8)
        self.discovered = []          # list of (x, y, r) discs added while driving
        self.start = (0.3, self.height_m / 2.0, 0.0)
        self.goals = {}
        self.goal_tags = {}           # goal name -> {"xy": tag position, "facing": rad, "id": tag id}
        self.robot_radius = 0.12
        self.static_rects = []

    # ---------- loading ----------
    @classmethod
    def from_dict(cls, d):
        m = cls(d["width_m"], d["height_m"], d.get("resolution", 0.05))
        for r in d.get("obstacles", []):
            m.add_rect(*r)
        sx, sy, sdeg = d.get("start", [0.3, m.height_m / 2.0, 0.0])
        m.start = (float(sx), float(sy), math.radians(float(sdeg)))
        m.goals, m.goal_tags = {}, {}
        for k, v in d.get("goals", {}).items():
            if isinstance(v, dict):
                # tag goal: drive to an approach point in front of the tag, then dock by the tag
                tx, ty = float(v["tag"][0]), float(v["tag"][1])
                f = math.radians(float(v.get("facing_deg", 180.0)))
                a = float(v.get("approach_m", APPROACH_M))
                m.goals[k] = (tx + a * math.cos(f), ty + a * math.sin(f))
                m.goal_tags[k] = {"xy": (tx, ty), "facing": f, "id": int(v.get("id", 0))}
            else:
                m.goals[k] = (float(v[0]), float(v[1]))
        m.goals.setdefault("home", (m.start[0], m.start[1]))
        m.robot_radius = float(d.get("robot_radius", 0.12))
        return m

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))

    # ---------- coordinates ----------
    def to_cell(self, x, y):
        return (int(math.floor(y / self.res)), int(math.floor(x / self.res)))

    def to_world(self, rc):
        return ((rc[1] + 0.5) * self.res, (rc[0] + 0.5) * self.res)

    def inside(self, rc):
        return 0 <= rc[0] < self.rows and 0 <= rc[1] < self.cols

    # ---------- editing ----------
    def add_rect(self, x0, y0, x1, y1, value=STATIC):
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        if value == STATIC:
            self.static_rects.append((x0, y0, x1, y1))
        r0, c0 = self.to_cell(x0, y0)
        r1, c1 = self.to_cell(x1 - 1e-9, y1 - 1e-9)
        r0, c0 = max(0, r0), max(0, c0)
        r1, c1 = min(self.rows - 1, r1), min(self.cols - 1, c1)
        if r0 <= r1 and c0 <= c1:
            block = self.grid[r0:r1 + 1, c0:c1 + 1]
            block[block == FREE] = value
            if value == STATIC:
                block[:] = STATIC

    def add_disc(self, x, y, r, value=DISCOVERED):
        rr, cc = np.mgrid[0:self.rows, 0:self.cols]
        cx, cy = (cc + 0.5) * self.res, (rr + 0.5) * self.res
        mask = (cx - x) ** 2 + (cy - y) ** 2 <= r * r
        mask &= self.grid == FREE
        self.grid[mask] = value
        if value == DISCOVERED:
            self.discovered.append((float(x), float(y), float(r)))

    def clear_discovered(self, keep_last=0):
        "Forget discovered obstacles (dead reckoning drifts, so old marks get wrong). Keep the newest N."
        keep = self.discovered[-keep_last:] if keep_last > 0 else []
        self.grid[self.grid == DISCOVERED] = FREE
        self.discovered = []
        for x, y, r in keep:
            self.add_disc(x, y, r)

    # ---------- planning helpers ----------
    def inflated(self, radius):
        "Boolean grid: True where the robot CENTRE may not go (obstacles grown by radius, arena edge too)."
        occ = self.grid != FREE
        n = int(math.ceil(radius / self.res))
        out = occ.copy()
        if n > 0:
            padded = np.pad(occ, n, constant_values=False)
            for dr in range(-n, n + 1):
                for dc in range(-n, n + 1):
                    if dr * dr + dc * dc <= n * n:
                        out |= padded[n + dr:n + dr + self.rows, n + dc:n + dc + self.cols]
        edge = max(1, int(math.ceil(radius / self.res)))
        out[:edge, :] = True
        out[-edge:, :] = True
        out[:, :edge] = True
        out[:, -edge:] = True
        return out


def astar(occ, start, goal):
    "Shortest 8-connected path on a boolean grid (True = blocked). Returns list of (row, col) or None."
    rows, cols = occ.shape
    if occ[start] or occ[goal]:
        return None

    def h(rc):
        dr, dc = abs(rc[0] - goal[0]), abs(rc[1] - goal[1])
        return (dr + dc) + (SQRT2 - 2.0) * min(dr, dc)       # octile distance

    g = {start: 0.0}
    parent = {start: None}
    heap = [(h(start), 0.0, start)]
    closed = set()
    while heap:
        _, gc, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            return path[::-1]
        closed.add(cur)
        r, c = cur
        for dr, dc, cost in NEIGHBOURS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or occ[nr, nc]:
                continue
            if dr and dc and (occ[r + dr, c] or occ[r, c + dc]):
                continue                                         # no cutting corners
            ng = gc + cost
            if ng < g.get((nr, nc), float("inf")):
                g[(nr, nc)] = ng
                parent[(nr, nc)] = cur
                heapq.heappush(heap, (ng + h((nr, nc)), ng, (nr, nc)))
    return None


def line_free(occ, a, b):
    "True if the straight line between cells a and b only crosses free cells (supercover walk)."
    (r0, c0), (r1, c1) = a, b
    n = int(max(abs(r1 - r0), abs(c1 - c0)) * 2) + 1
    for i in range(n + 1):
        t = i / float(n)
        r = int(round(r0 + (r1 - r0) * t))
        c = int(round(c0 + (c1 - c0) * t))
        if occ[r, c]:
            return False
    return True


def prune(occ, cells):
    "Keep only the cells where the path must bend (line-of-sight shortcutting)."
    if not cells or len(cells) < 3:
        return list(cells)
    out = [cells[0]]
    i = 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        while j > i + 1 and not line_free(occ, cells[i], cells[j]):
            j -= 1
        out.append(cells[j])
        i = j
    return out


def nearest_free(occ, rc, max_steps=400):
    "Breadth-first search for the closest free cell (used when drift puts the robot 'inside' a wall)."
    if not occ[rc]:
        return rc
    rows, cols = occ.shape
    seen = {rc}
    frontier = [rc]
    steps = 0
    while frontier and steps < max_steps:
        nxt = []
        for r, c in frontier:
            for dr, dc, _ in NEIGHBOURS:
                q = (r + dr, c + dc)
                if 0 <= q[0] < rows and 0 <= q[1] < cols and q not in seen:
                    if not occ[q]:
                        return q
                    seen.add(q)
                    nxt.append(q)
        frontier = nxt
        steps += 1
    return None


def path_length(points):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


class Planner:
    def __init__(self, gridmap, margin=0.08):
        # margin > (corridor half width - robot radius) in navigator.py, so a planned path never
        # passes so close to a known wall that the obstacle check stops the robot
        self.map = gridmap
        self.margin = margin

    def plan(self, start_xy, goal_xy):
        "Waypoints (x, y) from start to goal (start itself not included), or None if no path exists."
        m = self.map
        occ = m.inflated(m.robot_radius + self.margin)
        s = m.to_cell(*start_xy)
        g = m.to_cell(*goal_xy)
        s = (min(max(s[0], 0), m.rows - 1), min(max(s[1], 0), m.cols - 1))
        g = (min(max(g[0], 0), m.rows - 1), min(max(g[1], 0), m.cols - 1))
        s2, g2 = nearest_free(occ, s), nearest_free(occ, g)
        if s2 is None or g2 is None:
            return None
        cells = astar(occ, s2, g2)
        if cells is None:
            return None
        pts = [m.to_world(c) for c in prune(occ, cells)]
        if pts and math.hypot(pts[0][0] - start_xy[0], pts[0][1] - start_xy[1]) < m.res * 1.5:
            pts = pts[1:]                     # first cell is where we already are
        if g2 == g:
            if pts:
                pts[-1] = (float(goal_xy[0]), float(goal_xy[1]))   # finish exactly on the goal
            else:
                pts = [(float(goal_xy[0]), float(goal_xy[1]))]
        return pts
