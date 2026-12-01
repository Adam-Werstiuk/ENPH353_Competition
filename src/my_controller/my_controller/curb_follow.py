import cv2
import numpy as np
from .lane_follower import PID


class CurbFollower:
    def __init__(self, max_speed=0.6, min_speed=0.15, kp=1.5, ki=0.0, kd=0.2,
                 thresh_val=200, bandTop=0.85, bandBottom=0.95,
                 laneHalfWidthFrac=0.25, minPixels=30):
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.pid = PID(kp, ki, kd)
        self.thresh_val = thresh_val
        self.bandTop = bandTop
        self.bandBottom = bandBottom
        self.laneHalfWidthFrac = laneHalfWidthFrac   # half the lane width, as a fraction of image width (tune)
        self.minPixels = minPixels                   # fewer white pixels than this = "no line seen"
        self.last_angular = 0.0

    def lineMask(self, frame):
        grayFrame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(grayFrame, self.thresh_val, 255, cv2.THRESH_BINARY_INV)
        return cv2.bitwise_not(thresh)   # flip so the lines are white (255) and everything else is 0

    def laneError(self, lines):
        h, w = lines.shape
        band = lines[int(self.bandTop * h):int(self.bandBottom * h), :]

        leftHalf = band[:, :w // 2]
        rightHalf = band[:, w // 2:]
        leftFound = cv2.countNonZero(leftHalf) > self.minPixels
        rightFound = cv2.countNonZero(rightHalf) > self.minPixels

        halfLane = self.laneHalfWidthFrac * w
        if leftFound:
            leftX = np.nonzero(leftHalf)[1].mean()
        if rightFound:
            rightX = np.nonzero(rightHalf)[1].mean() + w // 2

        if leftFound and rightFound:
            laneCentre = (leftX + rightX) / 2
        elif leftFound:
            laneCentre = leftX + halfLane
        elif rightFound:
            laneCentre = rightX - halfLane
        else:
            return None

        return (laneCentre - w / 2) / (w / 2)   # -1 (far left) ... +1 (far right)

    def step(self, frame, t):
        lines = self.lineMask(frame)
        error = self.laneError(lines)

        if error is None:
            return self.min_speed, self.last_angular, lines

        angular = -self.pid.update(error, t)
        linear = max(self.min_speed, self.max_speed * (1 - abs(error)))
        self.last_angular = angular
        return linear, angular, lines