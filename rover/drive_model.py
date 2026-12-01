#!/usr/bin/env python3
"""drive_model.py - how a /cmd_vel command becomes wheel power, and wheel power becomes motion.

  wheel_command(lin, ang)   normalized Twist (-1..1) -> (left %, right %), exactly like motor_node
  WheelModel                (left %, right %) -> (v m/s, w rad/s) using the calibration in config.py
  Odometry                  integrates (v, w) over time -> pose (x, y, theta) in the map frame

The robot has no wheel encoders, so the pose is dead reckoning: it is only as good as
CM_PER_SEC / DEG_PER_SEC (measure them with calibrate.py) and it drifts over time.
Pure Python, no ROS and no GPIO: used by motor_node, nav_node and the simulator alike.
"""
import math

import config as C


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def wrap_angle(a):
    "Angle in radians wrapped to -pi..pi."
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def mix(lin, ang, drive_speed, turn_speed):
    """Differential drive: (lin, ang) -> (left %, right %).
    Turning LEFT (ang > 0) = left wheel slower/backward, right wheel faster/forward."""
    left = lin * drive_speed - ang * turn_speed
    right = lin * drive_speed + ang * turn_speed
    return left, right


def raise_to_min(v, min_speed):
    """TT motors do not move below about 40 %: small commands are raised to min_speed.
    Commands below HALF of min_speed stop the wheel instead (0 %). Measured on our robot (Dec 1):
    near 40 % a TT motor already runs at a large share of full speed, so 40 / 80 % barely steers -
    stopping the inner wheel (pivot) is the only strong correction."""
    if v == 0 or abs(v) >= min_speed:
        return v
    if abs(v) < 0.5 * min_speed:
        return 0.0
    return min_speed if v > 0 else -min_speed


def wheel_command(lin, ang, drive_speed=None, turn_speed=None, min_speed=None):
    "Normalized Twist -> (left %, right %) after clamping and the minimum-speed rule."
    drive_speed = C.DRIVE_SPEED if drive_speed is None else drive_speed
    turn_speed = C.TURN_SPEED if turn_speed is None else turn_speed
    min_speed = C.MIN_SPEED if min_speed is None else min_speed
    lin = clamp(float(lin), -1.0, 1.0)
    ang = clamp(float(ang), -1.0, 1.0)
    left, right = mix(lin, ang, drive_speed, turn_speed)
    left = clamp(raise_to_min(left, min_speed), -100.0, 100.0)
    right = clamp(raise_to_min(right, min_speed), -100.0, 100.0)
    return left, right


def motor_curve(pct):
    """Relative wheel speed (0..1) for a motor power (%), from config.MOTOR_CURVE.
    Our TT motors (Dec 1 tests): stall below ~35 %, already fast at 40 %, little gain above ~60 %."""
    u = abs(float(pct))
    pts = C.MOTOR_CURVE
    if u <= pts[0][0]:
        g = pts[0][1]
    elif u >= pts[-1][0]:
        g = pts[-1][1]
    else:
        for (u0, g0), (u1, g1) in zip(pts, pts[1:]):
            if u0 <= u <= u1:
                g = g0 + (g1 - g0) * (u - u0) / (u1 - u0)
                break
    return math.copysign(g, pct) if pct else 0.0


class WheelModel:
    """Motor model from two calibration numbers and the motor curve.
    CM_PER_SEC at DRIVE_SPEED %  -> wheel speed at full curve value
    DEG_PER_SEC at TURN_SPEED %  -> effective wheel track (includes wheel slip while spinning).
    k = (m/s) per % AT DRIVE_SPEED - only for rough distance estimates at that one power."""

    def __init__(self, cm_per_sec=None, deg_per_sec=None, drive_speed=None, turn_speed=None):
        cm_per_sec = C.CM_PER_SEC if cm_per_sec is None else cm_per_sec
        deg_per_sec = C.DEG_PER_SEC if deg_per_sec is None else deg_per_sec
        drive_speed = C.DRIVE_SPEED if drive_speed is None else drive_speed
        turn_speed = C.TURN_SPEED if turn_speed is None else turn_speed
        self.k = (cm_per_sec / 100.0) / float(drive_speed)
        self.v_full = (cm_per_sec / 100.0) / motor_curve(drive_speed)         # m/s at curve value 1.0
        v_spin = self.v_full * motor_curve(turn_speed)                         # each wheel while spinning
        self.track = 2.0 * v_spin / math.radians(deg_per_sec)                 # effective track width (m)

    def velocity(self, left_pct, right_pct):
        "Wheel power (%) -> (forward speed m/s, turn rate rad/s, + = left)."
        vl = self.v_full * motor_curve(left_pct)
        vr = self.v_full * motor_curve(right_pct)
        return 0.5 * (vl + vr), (vr - vl) / self.track


class Odometry:
    "Dead-reckoning pose. x forward from the start, y to the left, theta counter-clockwise (rad)."

    def __init__(self, x=0.0, y=0.0, theta=0.0, model=None):
        self.model = model or WheelModel()
        self.reset(x, y, theta)

    def reset(self, x=0.0, y=0.0, theta=0.0):
        self.x, self.y, self.theta = float(x), float(y), float(theta)
        self.distance = 0.0          # total distance driven (m), useful for logs

    @property
    def pose(self):
        return (self.x, self.y, self.theta)

    def update(self, left_pct, right_pct, dt):
        "Advance the pose by dt seconds at the given wheel power. Returns the new pose."
        v, w = self.model.velocity(left_pct, right_pct)
        return self.update_vw(v, w, dt)

    def update_vw(self, v, w, dt):
        mid = self.theta + 0.5 * w * dt                 # midpoint integration: good for arcs
        self.x += v * dt * math.cos(mid)
        self.y += v * dt * math.sin(mid)
        self.theta = wrap_angle(self.theta + w * dt)
        self.distance += abs(v) * dt
        return self.pose
