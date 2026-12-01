#!/usr/bin/env python3
"""perception.py - camera picture -> what the navigator needs. Pure OpenCV/NumPy (no ROS).

  FreeSpace    floor segmentation: learns the floor colour (bottom-centre of the picture, key C to
               re-learn), marks every pixel that does not look like floor, and for every image column
               finds the lowest non-floor pixel. Camera geometry (height, tilt, field of view in
               config.py) turns that image row into a ground distance in metres.
               -> N_SECTORS distances, left -> right
  VisualGyro   phase correlation between consecutive frames (upper part of the picture = far away,
               so the shift is mostly rotation) -> yaw rate in rad/s + a confidence
  motion_score share of pixels that changed since the last frame (a moving person while we stand still)
"""
import math

import numpy as np
import cv2

import config as C


def row_distances(h, height_m=None, tilt_deg=None, vfov_deg=None, max_view=None):
    "Ground distance (m) seen by every image row; rows above the horizon get max_view."
    height_m = C.CAM_HEIGHT_M if height_m is None else height_m
    tilt = math.radians(C.CAM_TILT_DEG if tilt_deg is None else tilt_deg)
    vfov = math.radians(C.CAM_VFOV_DEG if vfov_deg is None else vfov_deg)
    max_view = C.MAX_VIEW_M if max_view is None else max_view
    fy = (h / 2.0) / math.tan(vfov / 2.0)
    out = np.full(h, max_view, np.float32)
    for y in range(h):
        below = tilt + math.atan((y + 0.5 - h / 2.0) / fy)       # angle below horizontal
        if below > 0.01:
            out[y] = min(max_view, height_m / math.tan(below))
    return out


class FreeSpace:
    def __init__(self, n_sectors=None, threshold=None):
        self.n = n_sectors or C.N_SECTORS
        self.threshold = C.FLOOR_THRESHOLD if threshold is None else threshold
        self.hist = None
        self._dist = {}
        self.last_mask = None
        self.last_rows = None

    def learn(self, img):
        """Floor colour model = coarse hue/saturation histogram of the bottom third of the picture.
        Wide area + coarse bins: our tile floor mixes warm brown and cool grey tiles (Dec 1 course check);
        a small patch / fine bins called the grey tiles 'obstacles'. Keep the floor in front clear when
        learning (start, or key C)."""
        h, w = img.shape[:2]
        hsv = cv2.cvtColor(img[int(0.65 * h):, int(0.1 * w):int(0.9 * w)], cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [9, 6], [0, 180, 0, 256])   # coarse: brown AND grey tiles
        hist = cv2.GaussianBlur(hist, (3, 3), 0)
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        self.hist = hist

    def process(self, img):
        "-> list of N sector distances in metres (left -> right)."
        if self.hist is None:
            self.learn(img)
        h, w = img.shape[:2]
        if h not in self._dist:
            self._dist[h] = row_distances(h)
        dist = self._dist[h]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        bp = cv2.calcBackProject([hsv], [0, 1], self.hist, [0, 180, 0, 256], 1)
        bp = cv2.blur(bp, (5, 5))
        floor = (bp > self.threshold).astype(np.uint8)
        floor = cv2.morphologyEx(floor, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        # drop non-floor specks smaller than ~9 px (tile pattern); a cup at 1 m is still ~14 px wide
        floor = 1 - cv2.morphologyEx(1 - floor, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        self.last_mask = floor
        # lowest row (from the bottom) that starts 3 non-floor pixels in a row, per column
        nf = (floor == 0)[::-1].astype(np.uint8)                       # row 0 = bottom
        run = nf[:-2] & nf[1:-1] & nf[2:]
        has = run.any(axis=0)
        first = np.where(has, run.argmax(axis=0), h)                  # index from the bottom
        rows = np.clip(h - 1 - first, 0, h - 1)
        col_d = np.where(has, dist[rows], C.MAX_VIEW_M).astype(np.float32)
        col_d = cv2.medianBlur(col_d.reshape(1, -1), 5).ravel() if w >= 5 else col_d
        self.last_rows = np.where(has, rows, -1)
        edges = np.linspace(0, w, self.n + 1).astype(int)
        return [float(np.percentile(col_d[edges[i]:edges[i + 1]], 10)) for i in range(self.n)]


class VisualGyro:
    def __init__(self, hfov_deg=None):
        self.hfov = math.radians(C.CAM_HFOV_DEG if hfov_deg is None else hfov_deg)
        self.prev = None
        self.t_prev = None
        self.win = None
        self.good_rate, self.t_good = None, 0.0
        self.last_dt = 0.0

    def update(self, img, t):
        "-> (yaw rate rad/s, confidence 0..1) or (None, 0) for the first frame."
        h, w = img.shape[:2]
        # top third only: far away, so driving forward hardly shifts it (the floor below streams
        # outwards when driving and made the gyro under-read on the robot, Dec 1 tape test)
        g = cv2.cvtColor(img[: int(C.GYRO_TOP_FRAC * h)], cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self.win is None or self.win.shape != g.shape:
            self.win = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_32F)
            self.prev = None
        out = (None, 0.0)
        self.last_dt = 0.0
        if self.prev is not None and t > self.t_prev:
            (dx, _dy), resp = cv2.phaseCorrelate(self.prev, g, self.win)
            self.last_dt = t - self.t_prev
            rate = C.GYRO_SIGN * dx * (self.hfov / w) / self.last_dt
            out = (self._filter(rate, float(resp), t), float(resp))
        self.prev, self.t_prev = g, t
        return out

    def _filter(self, rate, resp, t):
        """Weak matches (motion blur, blank wall) give garbage shifts - measured on the robot, Dec 1.
        strong match -> accept; medium match -> accept only if close to the last good rate;
        otherwise return the last good rate (turn rate changes smoothly) or None if it is too old."""
        good = self.good_rate
        if resp >= 0.3 or (resp >= C.GYRO_MIN_RESPONSE and
                           (good is None or abs(rate - good) < max(1.0, 0.6 * abs(good)))):
            self.good_rate, self.t_good = rate, t
            return rate
        if good is not None and t - self.t_good < 0.3:
            return good
        return None


class MotionScore:
    def __init__(self):
        self.prev = None

    def update(self, img):
        g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(img, (80, 60)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
        score = 0.0
        if self.prev is not None:
            diff = cv2.absdiff(g, self.prev)[int(0.3 * 60):]
            score = float(np.mean(diff > 20))
        self.prev = g
        return score
