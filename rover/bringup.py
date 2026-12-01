#!/usr/bin/env python3
"""bringup.py - start the rover's ROS 2 nodes (Terminal 1). Leave it running.

  ./run.sh bringup.py              camera_node + motor_node + perception_node + view_node
  ./run.sh bringup.py --no-motors  camera + perception only (wheels never move)

  camera_node     : /image_raw (from Lab 4 Part 2)
  motor_node      : /cmd_vel -> wheels, publishes /wheels
  perception_node : /image_raw -> /obstacles  Float32MultiArray
                    [motion, yaw_rate (rad/s, NaN = no match), yaw_confidence, d_0 ... d_N-1 (m, left -> right)]
                    service /perception_node/relearn_floor (std_srvs/Trigger)
                    /tags  Float32MultiArray  [id, distance m, bearing rad (+ = left), id, ...] AprilTags
  view_node       : camera + free-space bars + /nav_state at http://<jetson-ip>:8080
"""
import json
import time
import argparse

import cv2

import ros_lib as R2
R2.need_ros()
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, String
from std_srvs.srv import Trigger

import config as C
import robot_lib as R
import perception as P
from camera_node import CameraNode
from rclpy.parameter import Parameter


class PerceptionNode(Node):
    def __init__(self, cam=None):
        super().__init__("perception_node")
        self.free = P.FreeSpace()
        self.gyro = P.VisualGyro()
        self.motion = P.MotionScore()
        self.pub = self.create_publisher(Float32MultiArray, "/obstacles", 10)
        self.tag_pub = self.create_publisher(Float32MultiArray, "/tags", 10)
        try:
            from tags import TagFinder
            self.finder = TagFinder()
        except Exception as e:                       # no aruco module: run without docking
            self.get_logger().warn("AprilTag detection off: %s" % e)
            self.finder = None
        self.tags = []
        self.cam = cam               # tags are read from the FULL camera picture (small tags far away)
        self.tag_w = 320
        self.create_subscription(Image, "/image_raw", self.on_image, R2.sensor_qos(1))
        self.create_service(Trigger, "~/relearn_floor", self.on_relearn)
        self.relearn = False
        self.last = None            # (img, sectors) for the view
        self.n = 0
        self.ms = 0.0

    def on_relearn(self, req, res):
        self.relearn = True
        res.success, res.message = True, "floor colour will be re-learned from the next picture"
        return res

    def on_image(self, msg):
        t0 = time.monotonic()
        img = R2.msg_to_image(msg)
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        if self.relearn:
            self.free.learn(img)
            self.relearn = False
        sectors = self.free.process(img)
        yaw, conf = self.gyro.update(img, t)
        motion = self.motion.update(img)
        out = Float32MultiArray()
        out.data = [float(motion), float("nan") if yaw is None else float(yaw), float(conf)] + sectors
        self.pub.publish(out)
        if self.finder is not None:
            full = self.cam.read() if self.cam is not None else img
            self.tag_w = full.shape[1]
            self.tags = self.finder.detect(full)
            t_out = Float32MultiArray()
            t_out.data = [float(v) for t_ in self.tags for v in (t_.id, t_.dist_m, t_.bearing)]
            self.tag_pub.publish(t_out)
        self.last = (img, sectors)
        self.n += 1
        self.ms = 0.9 * self.ms + 0.1 * 1000.0 * (time.monotonic() - t0)


class ViewNode(Node):
    "Draws the camera, the free-space distance per sector and the navigator state."

    def __init__(self, view, perception):
        super().__init__("view_node")
        self.view, self.perc = view, perception
        self.nav = {}
        self.create_subscription(String, "/nav_state", self.on_nav, 10)
        self.create_timer(0.2, self.draw)

    def on_nav(self, msg):
        try:
            self.nav = json.loads(msg.data)
        except ValueError:
            pass

    def draw(self):
        if self.perc.last is None:
            return
        img, sectors = self.perc.last
        img = cv2.resize(img, (320, int(320 * img.shape[0] / img.shape[1])))
        h, w = img.shape[:2]
        n = len(sectors)
        for i, d in enumerate(sectors):
            frac = min(1.0, d / C.MAX_VIEW_M)
            col = (0, 0, 255) if d < 0.3 else ((0, 200, 255) if d < 0.6 else (0, 200, 0))
            x0, x1 = int(i * w / n) + 1, int((i + 1) * w / n) - 1
            cv2.rectangle(img, (x0, h - 1 - int(frac * 0.4 * h)), (x1, h - 1), col, 2)
            cv2.putText(img, "%.2f" % d, (x0 + 2, h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        from tags import draw_tag
        sx = 320.0 / self.perc.tag_w
        for t_ in self.perc.tags:
            draw_tag(img, t_, sx, sx)
        lines = ["perception %.0f ms" % self.perc.ms]
        if self.nav:
            p = self.nav.get("pose", [0, 0, 0])
            lines += ["%s  %s" % (self.nav.get("state"), self.nav.get("msg", "")[:34]),
                      "pose x %.2f y %.2f th %.0f" % (p[0], p[1], p[2] * 57.3),
                      "goal %s" % self.nav.get("goal_name")]
        self.view.update(img, lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-motors", action="store_true", help="camera + perception only")
    args = ap.parse_args()
    R2.init()
    R.stop_on_signals()
    bot = cam = view = None
    try:
        cam = R.Camera()
        perc = PerceptionNode(cam)
        cam_node = CameraNode(cam)
        cam_node.set_parameters([Parameter("width", Parameter.Type.INTEGER, 320)])   # tags readable to ~2.5 m
        nodes = [cam_node, perc]
        if not args.no_motors:
            bot = R.Robot()
            from motor_node import MotorNode
            nodes.append(MotorNode(bot))
        view = R.LiveView()
        nodes.append(ViewNode(view, perc))
        print("\nRunning: %s.  Start ./run.sh nav_node.py in a SECOND terminal.  Ctrl+C = stop.\n"
              % ", ".join(n.get_name() for n in nodes), flush=True)
        state = {"t": time.monotonic()}

        def status():
            if time.monotonic() - state["t"] >= 2.0:
                state["t"] = time.monotonic()
                msg = "  camera %.0f FPS | perception %d frames, %.0f ms" % (cam.fps, perc.n, perc.ms)
                for n in nodes:
                    if n.get_name() == "motor_node":
                        msg += " | wheels L %4.0f R %4.0f" % n.last
                print("\r" + msg + "     ", end="", flush=True)
        R2.run_nodes(nodes, loop=status)
    finally:
        if bot is not None:
            bot.close()
        if view is not None:
            view.close()
        if cam is not None:
            cam.close()
        if rclpy.ok():
            rclpy.shutdown()
        print("\nbringup stopped. Wheels off, camera closed.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
