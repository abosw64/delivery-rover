#!/usr/bin/env python3
"""tags.py - find the drop-off AprilTag (family tag36h11) with OpenCV's built-in detector.
Adapted from John Hyatt's tag_lib.py (delivery_bot): same detector set-up and the same distance method.
Change: the focal length comes from the measured field of view (config.CAM_HFOV_DEG, fov_calibrate.py).

  finder = TagFinder()
  for tag in finder.detect(bgr):     # closest first
      tag.id, tag.dist_m, tag.bearing   (bearing in rad, + = tag is LEFT of where the camera points)

Distance comes from how tall the tag looks: dist = focal_px * TAG_SIZE / tag_height_px.
The tag's vertical edges are used because they do not shrink when the tag is seen at an angle.
"""
import math

import cv2
import numpy as np

import config as C


class Tag:
    def __init__(self, tag_id, corners, side_px, img_w, f_px, size_m):
        self.id = int(tag_id)
        self.corners = corners                       # 4 x 2 pixel corners
        cx = float(corners[:, 0].mean())
        z = f_px * size_m / max(1.0, side_px)        # distance straight ahead
        x = (cx - img_w / 2.0) * z / f_px             # distance to the right
        self.dist_m = math.hypot(x, z)
        self.bearing = -math.atan2(x, z)

    def __repr__(self):
        return "tag %d: %.2f m, %+.1f deg (left +)" % (self.id, self.dist_m, math.degrees(self.bearing))


class TagFinder:
    def __init__(self, size_cm=None, hfov_deg=None):
        if not hasattr(cv2, "aruco"):
            raise RuntimeError("this OpenCV (%s) has no aruco module - AprilTag detection unavailable"
                               % cv2.__version__)
        A = cv2.aruco
        dictionary = A.getPredefinedDictionary(A.DICT_APRILTAG_36h11)
        try:
            params = A.DetectorParameters()
        except AttributeError:                       # OpenCV older than 4.7
            params = A.DetectorParameters_create()
        try:
            params.cornerRefinementMethod = A.CORNER_REFINE_SUBPIX
        except AttributeError:
            pass
        if hasattr(A, "ArucoDetector"):
            self._detect = A.ArucoDetector(dictionary, params).detectMarkers
        else:
            self._detect = lambda gray: A.detectMarkers(gray, dictionary, parameters=params)
        self.size_m = float(size_cm or C.TAG_SIZE_CM) / 100.0
        hfov = math.radians(hfov_deg or C.CAM_HFOV_DEG)
        self.f_norm = 0.5 / math.tan(hfov / 2.0)      # focal length / picture width

    @staticmethod
    def height_px(q):
        "Average length of the tag's two most vertical edges (corner order goes around the square)."
        e = [q[(i + 1) % 4] - q[i] for i in range(4)]
        pair_a, pair_b = (e[0], e[2]), (e[1], e[3])
        vert = lambda p: abs(p[0][1]) + abs(p[1][1])
        pair = pair_a if vert(pair_a) > vert(pair_b) else pair_b
        return float((np.linalg.norm(pair[0]) + np.linalg.norm(pair[1])) / 2.0)

    def detect(self, bgr):
        "All tags in the picture, closest first."
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        corners, ids, _ = self._detect(gray)
        if ids is None or len(ids) == 0:
            return []
        w = gray.shape[1]
        f_px = self.f_norm * w
        tags = []
        sizes = getattr(C, "TAG_SIZES_CM", {})
        for c, i in zip(corners, np.asarray(ids).flatten()):
            q = np.asarray(c, float).reshape(4, 2)
            size_m = sizes[int(i)] / 100.0 if int(i) in sizes else self.size_m    # each tag can have its own size
            tags.append(Tag(i, q, self.height_px(q), w, f_px, size_m))
        tags.sort(key=lambda t: t.dist_m)
        return tags


def draw_tag(img, tag, scale_x=1.0, scale_y=1.0, color=(255, 0, 255)):
    "Outline a tag on img (img may be a resized copy of the picture the tag was found in)."
    pts = np.round(tag.corners * [scale_x, scale_y]).astype(np.int32)
    cv2.polylines(img, [pts], True, color, 2)
    p = tuple(int(v) for v in pts.min(axis=0))
    cv2.putText(img, "tag %d %.2f m" % (tag.id, tag.dist_m), (max(0, p[0]), max(12, p[1] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
