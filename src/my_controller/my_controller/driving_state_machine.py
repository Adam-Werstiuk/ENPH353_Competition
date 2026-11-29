# Driving state machine: decides what the robot is doing (following the road, stopping at the
# crosswalk, ...) and returns the (linear, angular) command for each camera frame.

from enum import Enum, auto
import math

import numpy as np

from .lane_follower import LaneFollower
from .detectors import isCrosswalkAhead, crosswalkAngle, resetPedestrianWait, isCrosswalkClear, isRoundaboutAhead, isRoundaboutOpen
from .roundabout_state import RoundaboutStateMachine, Roundabout_State


class State(Enum):
    WAIT = auto()             # before the start signal
    LANE_FOLLOW = auto()      # normal driving on the road
    CROSSWALK_ALIGN = auto()  # stopped, turning in place until the crosswalk stripes are horizontal in the image
    CROSSWALK_STOP = auto()   # stopped at the crosswalk, waiting for the pedestrian to clear
    CROSSWALK_CROSS = auto()  # driving straight across the crosswalk
    TRUCK_DETECTION = auto() # robot stops at the roundabout entrance and waits for the truck 
    ROUNDABOUT = auto() # robot drives through the roundabout 
    DONE = auto()


def wrapAngle(a):
    return math.atan2(math.sin(a), math.cos(a))


# Where the robot stops to watch the truck before entering the roundabout: (x, y) in metres and yaw in radians (world frame)
ROUNDABOUT_STOP_POSE = (-4.0, 1.4, 0.0)


class DrivingStateMachine:

    def __init__(self, follower=None, crosswalk_detector=None, nHits=5, crosswalkTimeoutSec=15.0, crosswalkSettleSec=0.2,
                 alignTolDeg=1.5, alignHits=3, alignKp=2.0, alignMinTurn=0.15, alignMaxTurn=0.6, alignTimeoutSec=8.0,
                 roundaboutHits=5, roundaboutSlowRadius=0.6, roundaboutStopRadius=0.08, roundaboutYawTolDeg=3.0, roundaboutAlignTimeoutSec=4.0, roundaboutSearchStartDelay=25.0, roundaboutFallbackSec=30.0, truckSettleSec=0.5, truckTimeoutSec=40.0):
        # detectors 
        self.follower = follower or LaneFollower()
        self.lastDebug = None       # debug image from the lane follower on the last frame (None when it was not the one driving)
        self.crosswalk_ahead = crosswalk_detector or isCrosswalkAhead   # default: the real detector

        # crosswalk stuff
        self.nHits = nHits          # consecutive crosswalk detections required before stopping
        self.crosswalk_hits = 0     # how many detections in a row we have seen so far
        self.pedestrianSeenMoving = False
        self.pedestrianLastMotionTime = None
        self.crosswalkTimeoutSec = crosswalkTimeoutSec   # give up waiting and cross anyway after this long
        self.crosswalkSettleSec = crosswalkSettleSec     # after stopping, ignore motion for this long (the braking itself looks like motion)
        self.alignTolDeg = alignTolDeg            # stripes count as horizontal when within this many degrees
        self.alignHits = alignHits                # ...for this many frames in a row
        self.alignKp = alignKp                    # turn rate (rad/s) per radian of stripe tilt
        self.alignMinTurn = alignMinTurn          # slowest turn (rad/s), so the robot doesn't stall near the end
        self.alignMaxTurn = alignMaxTurn          # fastest turn (rad/s)
        self.alignTimeoutSec = alignTimeoutSec    # give up aligning (and just stop) after this long
        self.align_hits = 0
        self.crosswalkDone = False                       # there is only one crosswalk: once crossed, stop looking for it
        self.prevFrame = None       # the previous camera frame, for motion detection

        # roundabout stuff
        self.roundaboutHits = roundaboutHits      # consecutive isRoundaboutAhead detections required before stopping
        self.roundabout_hits = 0
        self.roundaboutSearchStartDelay = roundaboutSearchStartDelay   # seconds after finishing the crosswalk before we start looking for the roundabout
        self.roundaboutFallbackSec = roundaboutFallbackSec   # if the crosswalk is never crossed, start searching this long after start anyway
        self.crosswalkDoneTime = None             # time we finished crossing the crosswalk (None = not crossed yet)
        self.roundaboutSlowRadius = roundaboutSlowRadius   # start slowing down this close to ROUNDABOUT_STOP_POSE (m)
        self.roundaboutStopRadius = roundaboutStopRadius   # stop when this close to it (m)
        self.roundaboutYawTolDeg = roundaboutYawTolDeg     # then turn in place until the heading is within this of the stop yaw
        self.roundaboutAlignTimeoutSec = roundaboutAlignTimeoutSec
        self.minDistToStop = None                          # closest we have been so far while approaching the stop point
        self.truckSettleStart = None                       # time we last finished turning (restarts the settle clock)
        self.pose = None                                   # latest (x, y, yaw) from odometry, set each step()
        self.roundaboutDone = False               # there is only one roundabout: once through it, never look for it again
        self.roundabout = None                    # the RoundaboutStateMachine, created fresh each time we enter ROUNDABOUT

        #truck stuff 
        self.truckWasNear = False # where is the truck (used by isRoundaboutOpen)
        self.truckGoneCount = 0   # consecutive frames with no truck motion since it was last near (used by isRoundaboutOpen)
        self.truckSettleSec = truckSettleSec      # after stopping, ignore motion for this long (the braking itself looks like motion)
        self.truckTimeoutSec = truckTimeoutSec    # give up waiting for a gap and go anyway after this long


        #General state stuff 
        self.state = State.WAIT
        self.t_mark = 0.0   # time the current state was entered

    def _go(self, new_state, t):
        print(f"[state] {self.state.name} -> {new_state.name} at t={t:.2f}s")
        self.state = new_state
        self.t_mark = t

    def step(self, frame, t, pose=None):
        """Returns (linear, angular) for this frame. t = elapsed seconds. pose = (x, y, yaw) in the world frame from
        odometry, or None if not available yet."""

        self.pose = pose
        self.lastDebug = None

        prev = self.prevFrame       # frame from the last call (None on the first call)
        self.prevFrame = frame

        if self.state == State.WAIT:
            self._go(State.LANE_FOLLOW, t)   # TODO: only leave WAIT after the start/score message
            return 0.0, 0.0

        if self.state == State.LANE_FOLLOW:
            # remember previous outputs: count consecutive True results, reset on any False
            if not self.crosswalkDone and self.crosswalk_ahead(frame):
                self.crosswalk_hits += 1
            else:
                self.crosswalk_hits = 0

            if self.crosswalk_hits >= self.nHits:
                self.crosswalk_hits = 0   # start fresh for the next time we are in LANE_FOLLOW
                self.align_hits = 0
                self._go(State.CROSSWALK_ALIGN, t)
                return 0.0, 0.0

            # roundabout ahead? same idea: only stop after several detections in a row
            # only look for the roundabout once we are past the crosswalk (plus the delay), or after the fallback time, and only once
            afterCrosswalk = (self.crosswalkDoneTime is not None
                              and t - self.crosswalkDoneTime >= self.roundaboutSearchStartDelay)
            fallback = t >= self.roundaboutFallbackSec    # t = seconds since the controller started
            searchOpen = not self.roundaboutDone and (afterCrosswalk or fallback)
            slowCap = None
            if searchOpen and pose is not None:
                # position-based: stop at ROUNDABOUT_STOP_POSE using the robot's odometry
                sx, sy, _ = ROUNDABOUT_STOP_POSE
                dist = math.hypot(pose[0] - sx, pose[1] - sy)
                self.minDistToStop = dist if self.minDistToStop is None else min(self.minDistToStop, dist)
                # stop when close enough, or when we have passed the closest point (the road may miss the exact point)
                passedIt = self.minDistToStop < 2 * self.roundaboutSlowRadius / 3 and dist > self.minDistToStop + 0.03
                if dist <= self.roundaboutStopRadius or passedIt:
                    print(f"[roundabout] stopping at ({pose[0]:.2f}, {pose[1]:.2f}), {dist:.2f} m from the stop point")
                    self.truckWasNear = False
                    self.truckGoneCount = 0
                    self.truckSettleStart = None
                    self.minDistToStop = None
                    self._go(State.TRUCK_DETECTION, t)
                    return 0.0, 0.0
                if dist < self.roundaboutSlowRadius:
                    slowCap = 0.2                      # creep up to the stop point so we do not overshoot it
            elif searchOpen and isRoundaboutAhead(frame):
                # no odometry yet: fall back to the camera detector
                self.roundabout_hits += 1
                if self.roundabout_hits >= self.roundaboutHits:
                    self.roundabout_hits = 0
                    self.truckWasNear = False
                    self.truckGoneCount = 0
                    self._go(State.TRUCK_DETECTION, t)
                    return 0.0, 0.0
            else:
                self.roundabout_hits = 0

            linear, angular, self.lastDebug = self.follower.step(frame, t)
            if slowCap is not None:
                linear = min(linear, slowCap)
            return linear, angular

        if self.state == State.CROSSWALK_ALIGN:
            # turn in place until the stripes are horizontal in the image
            angle = crosswalkAngle(frame)
            if angle is not None and abs(angle) <= self.alignTolDeg:
                self.align_hits += 1
            else:
                self.align_hits = 0

            if self.align_hits >= self.alignHits:
                print(f"[crosswalk] aligned (tilt {angle:+.1f} deg)")
                resetPedestrianWait(self)
                self._go(State.CROSSWALK_STOP, t)
                return 0.0, 0.0
            if t - self.t_mark > self.alignTimeoutSec:
                print(f"[crosswalk] could not align within {self.alignTimeoutSec:.0f}s, continuing anyway")
                resetPedestrianWait(self)
                self._go(State.CROSSWALK_STOP, t)
                return 0.0, 0.0
            if angle is None:                  # stripes not visible right now: hold still rather than spin blindly
                return 0.0, 0.0
            # positive tilt = robot yawed left of the crosswalk = turn right (negative angular.z in ROS)
            turn = self.alignKp * np.radians(abs(angle))
            turn = max(self.alignMinTurn, min(self.alignMaxTurn, turn))
            return 0.0, -turn if angle > 0 else turn

        if self.state == State.CROSSWALK_STOP:
            # TODO: tune; wait until the pedestrian has left the crosswalk
            if t - self.t_mark < self.crosswalkSettleSec:    # still braking: motion now is not the pedestrian
                return 0.0, 0.0
            if isCrosswalkClear(frame, prev, self, t):
                self._go(State.CROSSWALK_CROSS, t)
            elif t - self.t_mark > self.crosswalkTimeoutSec:
                # never saw a safe moment (e.g. the pedestrian was missed): cross anyway instead of waiting forever
                print(f"[crosswalk] timeout after {self.crosswalkTimeoutSec:.0f}s, crossing anyway")
                self._go(State.CROSSWALK_CROSS, t)
            return 0.0, 0.0

        if self.state == State.CROSSWALK_CROSS:
            # TODO: tune the speed and duration to the crosswalk length
            if t - self.t_mark > 2.0:
                self.crosswalkDone = True
                self.crosswalkDoneTime = t   # the roundabout search starts roundaboutSearchStartDelay seconds after this
                self._go(State.LANE_FOLLOW, t)
            return 0.5, 0.0

        if self.state == State.TRUCK_DETECTION:
            # stopped at the roundabout entrance, watching the truck (the motion detector needs the robot to be still)
            # first turn in place to the stop heading (if we have odometry), so the camera sees the roundabout properly
            if pose is not None and t - self.t_mark < self.roundaboutAlignTimeoutSec:
                yawErr = wrapAngle(ROUNDABOUT_STOP_POSE[2] - pose[2])      # positive = need to turn left
                if abs(math.degrees(yawErr)) > self.roundaboutYawTolDeg:
                    turn = max(0.15, min(0.6, 2.0 * abs(yawErr)))
                    self.truckSettleStart = t                              # restart the settle clock until we stop turning
                    return 0.0, (turn if yawErr > 0 else -turn)
            settleFrom = max(self.t_mark, self.truckSettleStart or self.t_mark)
            if t - settleFrom < self.truckSettleSec:
                return 0.0, 0.0
            if isRoundaboutOpen(frame, prev, self):
                self.roundabout = RoundaboutStateMachine()   # fresh timers and counters
                self._go(State.ROUNDABOUT, t)
            elif t - self.t_mark > self.truckTimeoutSec:
                print(f"[roundabout] timeout after {self.truckTimeoutSec:.0f}s, going anyway")
                self.roundabout = RoundaboutStateMachine()
                self._go(State.ROUNDABOUT, t)
            return 0.0, 0.0

        if self.state == State.ROUNDABOUT:
            # hand the driving to the roundabout machine until it reports it is done
            linear, angular = self.roundabout.step(frame, t)
            if self.roundabout.state == Roundabout_State.DONE:
                self.roundaboutDone = True
                self._go(State.LANE_FOLLOW, t)
            return linear, angular

        return 0.0, 0.0   # DONE
