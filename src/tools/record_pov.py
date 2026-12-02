#!/usr/bin/env python3
"""Record the robot's camera POV to an mp4.

Usage (sim must be running):
    source /opt/ros/jazzy/setup.bash
    python3 record_pov.py [seconds=15] [output=pov.mp4]

The output file is written to whatever folder you run it from.
Frames are timed with the image timestamps (sim time), so the video plays at true sim speed.
"""
import sys
from datetime import datetime
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
OUT = sys.argv[2] if len(sys.argv) > 2 else datetime.now().strftime('pov_%Y%m%d_%H%M%S.mp4')   # default name = when recording started

rclpy.init()
n = Node('record_pov')
b = CvBridge()
frames = []
t0 = [None]


def cb(m):
    t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
    if t0[0] is None:
        t0[0] = t
    if t - t0[0] <= DUR:
        frames.append((t, b.imgmsg_to_cv2(m, 'bgr8')))


n.create_subscription(Image, '/camera/image_raw', cb, 10)
while not frames or frames[-1][0] - t0[0] < DUR - 0.05:
    rclpy.spin_once(n, timeout_sec=0.5)

fps = (len(frames) - 1) / (frames[-1][0] - frames[0][0])
h, w = frames[0][1].shape[:2]
o = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
for _, f in frames:
    o.write(f)
o.release()
print(f'saved {OUT}: {len(frames)} frames, {fps:.1f} fps, {DUR:.0f}s')
