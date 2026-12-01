#!/usr/bin/env python3
"""trim_calibrate.py - find LEFT_TRIM / RIGHT_TRIM with a straight strip of RED TAPE on the floor.

  ./run.sh trim_calibrate.py               5 short straight runs along the tape (~0.4 m each)
  ./run.sh trim_calibrate.py --runs 3 --time 1.2

Put the robot on the tape, pointing along it, with ~2.5 m of tape in front.
Each run: measure the robot's heading relative to the tape (camera) -> drive straight for --time s
-> stop -> measure again. A heading change means one motor is stronger; the trims are corrected
(the stronger side is turned down, the weaker side stays at 1.00) and the next run uses the new trims.
If the robot ends a run pointing away from the tape, it turns back with short pulses first.
Prints the trims to copy into config.py.
"""
import math
import time
import argparse

import numpy as np
import cv2

import config as C
import robot_lib as R
import drive_model as DM
from perception import row_distances, VisualGyro


def tape_heading(cam, frames=5):
    """Robot heading relative to the tape (rad, + = robot points LEFT of the tape) and the tape's
    lateral offset (m, + = tape is to the left), from red pixels projected onto the floor."""
    heads, offs = [], []
    for _ in range(frames):
        r = tape_from_image(cam.read())
        time.sleep(0.07)
        if r is not None:
            heads.append(r[0])
            offs.append(r[1])
    if len(heads) < 3:
        return None, None
    return float(np.median(heads)), float(np.median(offs))


def tape_from_image(img):
    "(heading rad, lateral offset m) of the robot relative to the red tape in one picture, or None."
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 90, 60), (10, 255, 255)) | cv2.inRange(hsv, (170, 90, 60), (180, 255, 255))
    dist = row_distances(h)
    fx = (w / 2.0) / math.tan(math.radians(C.CAM_HFOV_DEG) / 2.0)
    fwd, lat = [], []
    for y in range(int(0.35 * h), h):
        xs = np.flatnonzero(red[y])
        if len(xs) >= 3 and dist[y] < C.MAX_VIEW_M:
            x = xs.mean()
            fwd.append(dist[y])
            lat.append(-(x - w / 2.0) / fx * dist[y])
    if len(fwd) < 15:
        return None
    b, a = np.polyfit(fwd, lat, 1)            # lateral = a + b * forward
    return -math.atan(b), float(a)


def _gyro_loop(cam, bot, left, right, seconds, stop_at=None):
    """Drive (left %, right %) for 'seconds' while integrating the visual gyro over every new frame.
    stop_at: stop early once the integrated angle reaches this (rad, sign matters). Returns the angle."""
    gyro = VisualGyro()
    total, last_count = 0.0, -1
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        bot.set_motors(left, right, hold=0.3)
        if cam.frame_count != last_count:
            last_count = cam.frame_count
            rate, conf = gyro.update(cam.read(), time.monotonic())
            if rate is not None and gyro.t_prev is not None:
                total += rate * gyro.last_dt
            if stop_at is not None and abs(total) >= abs(stop_at):
                break
        time.sleep(0.005)
    bot.stop()
    # coast: keep integrating while the robot stops
    t_end = time.monotonic() + 0.5
    while time.monotonic() < t_end:
        if cam.frame_count != last_count:
            last_count = cam.frame_count
            rate, conf = gyro.update(cam.read(), time.monotonic())
            if rate is not None:
                total += rate * gyro.last_dt
        time.sleep(0.005)
    return total


def drive_with_gyro(cam, bot, speed, seconds):
    return _gyro_loop(cam, bot, speed, speed, seconds)


def turn_by(cam, bot, angle):
    "Spin in place by 'angle' rad (+ = left) using the visual gyro to know when to stop."
    if abs(angle) < math.radians(3):
        return
    s = 1 if angle > 0 else -1
    _gyro_loop(cam, bot, -s * C.TURN_SPEED, s * C.TURN_SPEED, 3.0, stop_at=angle * 0.85)
    time.sleep(0.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--time", type=float, default=1.0, help="seconds per measured straight run")
    ap.add_argument("--settle", type=float, default=0.3, help="seconds of unmeasured driving first (caster)")
    ap.add_argument("--gain", type=float, default=0.5, help="how much of the measured error to correct per run")
    ap.add_argument("--left", type=float, default=None, help="start LEFT_TRIM (default: config.py)")
    ap.add_argument("--right", type=float, default=None, help="start RIGHT_TRIM (default: config.py)")
    a = ap.parse_args()
    R.stop_on_signals()
    model = DM.WheelModel()
    speed = C.DRIVE_SPEED
    lt = C.LEFT_TRIM if a.left is None else a.left
    rt = C.RIGHT_TRIM if a.right is None else a.right
    print("start trims  LEFT %.3f  RIGHT %.3f   speed %d %%   run %.1f s" % (lt, rt, speed, a.time))
    with R.Camera() as cam, R.Robot() as bot:
        time.sleep(1.0)
        for run in range(1, a.runs + 1):
            h0, off0 = tape_heading(cam)
            if h0 is None:
                print("tape not visible - stopping")
                break
            # point back along the tape if needed (short spin pulses)
            for _ in range(12):
                if abs(h0) < math.radians(6):
                    break
                s = -1 if h0 > 0 else 1                      # pointing left of tape -> spin right
                bot.drive_for(-s * C.TURN_SPEED, s * C.TURN_SPEED, 0.05)
                time.sleep(0.4)
                h0, off0 = tape_heading(cam)
                if h0 is None:
                    break
            if h0 is None:
                print("tape lost while re-aligning - stopping")
                break
            C.LEFT_TRIM, C.RIGHT_TRIM = lt, rt              # robot_lib reads these on every command
            # after a spin the swivel caster points sideways and steers the first few cm:
            # roll a little to straighten it (not measured), then measure the real run
            drive_with_gyro(cam, bot, speed, a.settle)
            h0, off0 = tape_heading(cam)
            if h0 is None:
                print("tape lost while settling - stopping")
                break
            gyro_dh = drive_with_gyro(cam, bot, speed, a.time)
            h1, off1 = tape_heading(cam)
            if h1 is None:
                # tape out of view: trust the gyro, turn back towards the tape, measure again
                print("run %d: tape out of view, gyro says turned %+.1f deg - turning back"
                      % (run, math.degrees(gyro_dh)), flush=True)
                turn_by(cam, bot, -gyro_dh)
                h1, off1 = tape_heading(cam)
                if h1 is None:
                    print("tape still not visible - stopping (put the robot back on the tape)")
                    dh = gyro_dh
                    h1 = h0 + dh
                    lost = True
                else:
                    dh = gyro_dh                             # heading change during the RUN
                    lost = False
            else:
                dh = h1 - h0                                 # + = turned LEFT = right motor stronger
                lost = False
            print("        tape says %+.1f deg, gyro says %+.1f deg" % (math.degrees(dh), math.degrees(gyro_dh)))
            w = dh / a.time
            delta = -a.gain * w * model.track / (model.k * speed)   # needed change of (rt - lt)
            diff = (rt - lt) + delta
            if diff < 0:
                lt, rt = 1.0, 1.0 + diff                     # right motor stronger -> turn right down
            else:
                lt, rt = 1.0 - diff, 1.0                     # left motor stronger -> turn left down
            print("run %d: heading %+5.1f -> %+5.1f deg (turned %+5.1f deg %s, %.0f deg/m)  ->  LEFT_TRIM %.3f  RIGHT_TRIM %.3f"
                  % (run, math.degrees(h0), math.degrees(h1), math.degrees(dh),
                     "left" if dh > 0 else "right", math.degrees(dh) / (model.k * speed * a.time),
                     lt, rt), flush=True)
            if lost:
                break
            time.sleep(0.5)
    print("\nPut these in config.py:\nLEFT_TRIM = %.3f\nRIGHT_TRIM = %.3f" % (lt, rt))


if __name__ == "__main__":
    main()
