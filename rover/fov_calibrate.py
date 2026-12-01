#!/usr/bin/env python3
"""fov_calibrate.py - measure the camera's horizontal field of view by spinning in place.

  ./run.sh fov_calibrate.py          spins LEFT two full turns (~30 cm clear space around the robot)

While spinning, the image shift between frames (phase correlation, top third of the picture) is added
up in PIXELS. Frames with a weak match (blur, blank wall) give garbage shifts, so they are replaced by
the last good shift (the turn rate changes smoothly). A full turn is detected when the picture matches
the first frame again.   HFOV = 360 deg * image width / pixels shifted in one turn.
Both turns should give about the same HFOV - if not, something blocked the robot: run again.
"""
import math
import time

import numpy as np
import cv2

import config as C
import robot_lib as R

MIN_RESP = 0.15          # phase-correlation confidence below this = bad frame


def top(img):
    h = img.shape[0]
    return cv2.cvtColor(img[: int(C.GYRO_TOP_FRAC * h)], cv2.COLOR_BGR2GRAY).astype(np.float32)


def main():
    R.stop_on_signals()
    speed = C.MIN_SPEED + 8
    with R.Camera() as cam, R.Robot() as bot:
        time.sleep(1.0)
        first = top(cam.read())
        h, w = first.shape
        win = cv2.createHanningWindow((w, h), cv2.CV_32F)
        prev, total, last = first, 0.0, cam.frame_count
        good_dx, bad, frames = None, 0, 0
        marks = []
        t0 = time.monotonic()
        while time.monotonic() - t0 < 14.0 and len(marks) < 2:
            bot.set_motors(-speed, speed, hold=0.3)            # spin LEFT
            if cam.frame_count == last:
                time.sleep(0.003)
                continue
            last = cam.frame_count
            cur = top(cam.read())
            (dx, _), resp = cv2.phaseCorrelate(prev, cur, win)
            prev = cur
            frames += 1
            ok = resp >= MIN_RESP and (good_dx is None or abs(dx - good_dx) < max(20.0, 0.6 * abs(good_dx)))
            if ok:
                good_dx = dx
            else:
                bad += 1
                dx = good_dx if good_dx is not None else 0.0
            total += dx
            since = total - (marks[-1][0] if marks else 0.0)
            if abs(since) > 2.0 * w:
                (rdx, _), r = cv2.phaseCorrelate(first, cur, win)
                if r > 0.25 and abs(rdx) < w / 4:
                    marks.append((total - rdx, time.monotonic() - t0, r))
        bot.stop()
    print("frames %d, replaced %d weak-match frames" % (frames, bad))
    if not marks:
        print("Did not see the start view again (accumulated %.0f px). Face a scene with more detail and retry." % total)
        return
    prev_px, prev_t, hfovs = 0.0, 0.0, []
    for i, (px, t, r) in enumerate(marks):
        turn = px - prev_px
        hfovs.append(360.0 * w / abs(turn))
        print("turn %d: %.0f px in %.2f s (match %.2f) -> HFOV %.1f deg" % (i + 1, abs(turn), t - prev_t, r, hfovs[-1]))
        prev_px, prev_t = px, t
    if len(hfovs) == 2 and abs(hfovs[0] - hfovs[1]) > 0.1 * min(hfovs):
        print("The two turns disagree by more than 10 % - was the robot blocked? Run again.")
    hfov = float(np.mean(hfovs))
    vfov = math.degrees(2 * math.atan(math.tan(math.radians(hfov) / 2) * C.FRAME_H / C.FRAME_W))
    print("gyro sign: %s" % ("OK (+1.0)" if marks[0][0] > 0 else "REVERSED -> set GYRO_SIGN = -1.0"))
    print("\nPut in config.py:\nCAM_HFOV_DEG = %.1f\nCAM_VFOV_DEG = %.1f" % (hfov, vfov))


if __name__ == "__main__":
    main()
