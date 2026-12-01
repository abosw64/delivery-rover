#!/usr/bin/env python3
"""straight_test.py - drive straight along the red tape with VISUAL-GYRO heading hold, score it with the tape.

  ./run.sh straight_test.py                 2.5 m with heading hold, then 0.5 m open loop (motor pull)
  ./run.sh straight_test.py --dist 1.5 --no-open

Steering uses ONLY the visual gyro (like nav_node). The tape is used to aim at the start and to
measure the result: heading and sideways offset relative to the tape, logged every frame to
logs/straight_<time>.csv.
"""
import os
import math
import time
import argparse
import datetime

import numpy as np

import config as C
import robot_lib as R
import drive_model as DM
from perception import VisualGyro
from trim_calibrate import tape_heading, tape_from_image, drive_with_gyro

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", type=float, default=2.5, help="metres to drive with heading hold")
    ap.add_argument("--kp", type=float, default=1.5, help="steering gain (angular.z per rad of error)")
    ap.add_argument("--ki", type=float, default=1.0, help="integral gain (angular.z per rad*s of error)")
    ap.add_argument("--no-open", action="store_true", help="skip the open-loop motor-pull segment")
    a = ap.parse_args()
    R.stop_on_signals()
    model = DM.WheelModel()
    os.makedirs(os.path.join(HERE, C.LOG_DIR), exist_ok=True)
    path = os.path.join(HERE, C.LOG_DIR, datetime.datetime.now().strftime("straight_%Y%m%d_%H%M%S.csv"))
    rows = []
    with R.Camera() as cam, R.Robot() as bot:
        time.sleep(1.0)
        h0, off0 = tape_heading(cam)
        if h0 is None:
            print("tape not visible - put the robot on the tape")
            return
        print("start: heading %+.1f deg, offset %+.3f m  (trims L %.2f R %.2f)"
              % (math.degrees(h0), off0, C.LEFT_TRIM, C.RIGHT_TRIM), flush=True)
        # heading in the gyro frame: 0 = start; the tape direction is at -h0
        target = -h0
        gyro = VisualGyro()
        heading, dist, last, i_err = 0.0, 0.0, -1, 0.0
        t0 = t_prev = t_seen = time.monotonic()
        while dist < a.dist and time.monotonic() - t0 < 25.0:
            if cam.frame_count == last:
                time.sleep(0.003)
                continue
            last = cam.frame_count
            img = cam.read()
            now = time.monotonic()
            rate, conf = gyro.update(img, now)
            if rate is not None:                   # VisualGyro filters bad frames itself
                heading += rate * gyro.last_dt
            err = DM.wrap_angle(target - heading)
            # PI control: the integral removes the steady error the motors leave (they barely steer
            # above ~45 % power, so a small P command does nothing - measured Dec 1)
            i_err = DM.clamp(i_err + err * (now - t_prev), -0.4 / max(a.ki, 1e-6), 0.4 / max(a.ki, 1e-6))
            ang = DM.clamp(a.kp * err + a.ki * i_err, -0.8, 0.8)      # 0.8: inner wheel can stop (pivot)
            left, right = DM.wheel_command(1.0, ang)
            bot.set_motors(left, right, hold=0.3)
            v, _ = model.velocity(left, right)
            dist += v * (now - t_prev)
            t_prev = now
            tp = tape_from_image(img)
            if tp is not None:
                t_seen = now
            elif now - t_seen > 1.0:
                bot.stop()
                print("tape out of view for 1 s - stopped (safety)")
                break
            rows.append((now - t0, dist, heading, err, left, right, conf,
                         tp[0] if tp else float("nan"), tp[1] if tp else float("nan")))
        bot.stop()
        time.sleep(0.6)
        h1, off1 = tape_heading(cam)
        tape_h = [r[7] for r in rows if not math.isnan(r[7])]
        tape_o = [r[8] for r in rows if not math.isnan(r[8])]
        print("\nHEADING HOLD %.2f m in %.1f s:" % (dist, rows[-1][0] if rows else 0))
        if h1 is None:
            print("  tape NOT visible at the end (drifted off)")
        else:
            print("  end:  heading %+.1f deg, offset %+.3f m" % (math.degrees(h1), off1))
        if tape_o:
            print("  during the run: max |offset| %.3f m, max |heading| %.1f deg, tape seen in %d of %d frames"
                  % (max(abs(o) for o in tape_o), math.degrees(max(abs(x) for x in tape_h)), len(tape_o), len(rows)))
        print("  gyro heading at the end %+.1f deg (target %+.1f)" % (math.degrees(heading), math.degrees(target)))
        if not a.no_open and h1 is not None:
            time.sleep(0.5)
            hs, _ = tape_heading(cam)
            g = drive_with_gyro(cam, bot, C.DRIVE_SPEED, 1.8)
            he, _ = tape_heading(cam)
            d_open = model.k * C.DRIVE_SPEED * 1.8
            print("\nOPEN LOOP %.2f m (no steering): gyro turned %+.1f deg (%+.0f deg/m)%s" % (
                d_open, math.degrees(g), math.degrees(g) / d_open,
                "" if hs is None or he is None else ", tape turned %+.1f deg (%+.0f deg/m)"
                % (math.degrees(he - hs), math.degrees(he - hs) / d_open)))
    with open(path, "w") as f:
        f.write("t,dist,gyro_heading,err,left,right,gyro_conf,tape_heading,tape_offset\n")
        for r in rows:
            f.write(",".join("%.4f" % v for v in r) + "\n")
    R.give_to_user(path)
    print("log:", path)


if __name__ == "__main__":
    main()
