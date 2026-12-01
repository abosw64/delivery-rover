#!/usr/bin/env python3
"""motor_node.py - the robot's wheels as a ROS 2 node.  (Started by bringup.py.)
Based on the ME 5990 Lab 4 Part 2 motor_node (TODO 1-2 completed, mixing moved to drive_model.py
so the simulator uses the exact same maths).

  Subscribes /cmd_vel   geometry_msgs/msg/Twist   linear.x  = forward (-1..1, 1 = max_speed)
                                                  angular.z = turn    (-1..1, + = LEFT, counter-clockwise)
  Publishes  /wheels    std_msgs/msg/Float32MultiArray   [left %, right %] actually sent to the motors
             (nav_node integrates /wheels into the dead-reckoning pose)
  Parameters max_speed, turn_speed, min_speed (%), cmd_timeout (s: no new /cmd_vel -> stop)
"""
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Float32MultiArray

import config as C
import ros_lib as R2
import drive_model as DM


class MotorNode(Node):
    def __init__(self, bot):
        super().__init__("motor_node")
        self.bot = bot
        R2.declare(self, "max_speed", float(C.DRIVE_SPEED))
        R2.declare(self, "turn_speed", float(C.TURN_SPEED))
        R2.declare(self, "min_speed", float(C.MIN_SPEED))
        R2.declare(self, "cmd_timeout", float(C.CMD_TIMEOUT))
        R2.numbers_only(self, ("max_speed", "turn_speed", "min_speed", "cmd_timeout"))
        self.count = 0
        self.last = (0.0, 0.0)
        self.sub = self.create_subscription(Twist, "/cmd_vel", self.on_cmd_vel, 10)
        self.wheels_pub = self.create_publisher(Float32MultiArray, "/wheels", 10)
        self.get_logger().info("motor_node up: listening on /cmd_vel")

    def p(self, name):
        return float(self.get_parameter(name).value)

    def on_cmd_vel(self, msg):
        left, right = DM.wheel_command(msg.linear.x, msg.angular.z,
                                       self.p("max_speed"), self.p("turn_speed"), self.p("min_speed"))
        if self.bot is not None:
            self.bot.set_motors(left, right, hold=min(1.0, self.p("cmd_timeout")))
        self.count += 1
        self.last = (left, right)
        out = Float32MultiArray()
        out.data = [float(left), float(right)]
        self.wheels_pub.publish(out)

    def on_shutdown(self):
        if self.bot is not None:
            self.bot.stop()


if __name__ == "__main__":
    print("Start the motors with:  ./run.sh bringup.py")
