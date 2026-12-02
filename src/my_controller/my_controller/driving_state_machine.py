# Driving state machine: decides what the robot is doing (following the road, stopping at the
# crosswalk, ...) and returns the (linear, angular) command for each camera frame.

from enum import Enum, auto
import math

import cv2
import numpy as np

from .lane_follower import LaneFollower
from .detectors import isCrosswalkAhead, crosswalkAngle, resetPedestrianWait, isCrosswalkClear, isRoundaboutOpen, whiteLineAngle
from .roundabout_state import RoundaboutStateMachine, Roundabout_State
from .teleportState import Teleport_State, TeleportAndFifthBoardStateMachine
from .board_detector import extract_banner, describe_board
from .board_voter import BoardVoter

class State(Enum):

    WAIT = auto()             # before the start signal
    LANE_FOLLOW = auto()      # normal driving on the road
    CROSSWALK_ALIGN = auto()  # stopped, turning in place until the crosswalk stripes are horizontal in the image
    CROSSWALK_STOP = auto()   # stopped at the crosswalk, waiting for the pedestrian to clear
    CROSSWALK_CROSS = auto()  # driving straight across the crosswalk
    APPROACH_ROUNDABOUT = auto()  # stopped linearly, turning left until the white border line of the roundabout entrance is horizontal
    TRUCK_DETECTION = auto() # robot stops at the roundabout entrance and waits for the truck 
    ROUNDABOUT = auto() # robot drives through the roundabout 
    TELEPORT = auto()         # teleport to the dirt-road landing and line up with the fifth board (see teleportState.py)
    LOOK_AT_FOURTH_BOARD = auto()
    DONE = auto()


class DrivingStateMachine:

    def __init__(self, follower=None, crosswalk_detector=None, nHits=5, crosswalkTimeoutSec=15.0, crosswalkSettleSec=0.1, debugCrosswalk=True,
                 alignTolDeg=2.0, alignHits=2.0, alignKp=2.0, alignMinTurn=0.15, alignMaxTurn=0.6, alignTimeoutSec=3.0,
                 minTurnTimeToRoundabout=0.75, leftTurnAngular=0.3, approachTurnSpeed=0.15, approachSpeed=0.3, approachMinDeg=-1.0, approachMaxDeg=10.0,
                 approachTimeoutSec=10.0, truckSettleSec=0.5, truckTimeoutSec=40.0, reader = None, startInTeleport=False):
        # detectors 
        self.follower = follower or LaneFollower()
        self.lastDebug = None       # debug image from the lane follower on the last frame (None when it was not the one driving)
        self.crosswalk_ahead = crosswalk_detector or isCrosswalkAhead   # default: the real detector

        # crosswalk stuff
        self.nHits = nHits          # consecutive crosswalk detections required before stopping
        self.crosswalk_hits = 0     # how many detections in a row we have seen so far
        self.pedestrianSeenMoving = False
        self.pedestrianLastMotionTime = None
        self.pedestrianLastX = None
        self.pedestrianMotionStart = None
        self.crosswalkTimeoutSec = crosswalkTimeoutSec   # give up waiting and cross anyway after this long
        self.crosswalkSettleSec = crosswalkSettleSec     # after stopping, ignore motion for this long (the braking itself looks like motion)
        self.alignTolDeg = alignTolDeg            # stripes count as horizontal when within this many degrees
        self.alignHits = alignHits                # ...for this many frames in a row
        self.alignKp = alignKp                    # turn rate (rad/s) per radian of stripe tilt
        self.alignMinTurn = alignMinTurn          # slowest turn (rad/s), so the robot doesn't stall near the end
        self.alignMaxTurn = alignMaxTurn          # fastest turn (rad/s)
        self.alignTimeoutSec = alignTimeoutSec    # give up aligning (and just stop) after this long
        self.align_hits = 0
        self.debugCrosswalk = debugCrosswalk              # TEMP: print what the pedestrian motion detector sees every frame while waiting
        self.lastMotion = (False, None, None)
        self.crosswalkDone = False                       # there is only one crosswalk: once crossed, stop looking for it
        self.prevFrame = None       # the previous camera frame, for motion detection
        self.timeOfRoundaboutExit = 0

        # roundabout stuff. Once the third board has been read (or the big turn happened with no board), keep lane
        # following until the lane follower has been turning left for minTurnTimeToRoundabout seconds, then stop driving
        # forward and turn left until the white border line of the entrance is horizontal (APPROACH_ROUNDABOUT), then
        # watch the truck, then drive into the roundabout by hand: drive straight for enterSec, then turn left for
        # turnSec, then follow the ring (the timings are set in roundabout_state.py).
        self.minTurnTimeToRoundabout = minTurnTimeToRoundabout   # lane follower must be turning left this long to count as "the turn"
        self.leftTurnAngular = leftTurnAngular    # lane follower angular.z (rad/s) above this = turning left
        self.approachTurnSpeed = approachTurnSpeed   # rad/s, how fast to turn left while lining up with the white line
        self.approachMinDeg = approachMinDeg      # white line counts as lined up when its tilt is between approachMinDeg...
        self.approachMaxDeg = approachMaxDeg      # ...and approachMaxDeg (positive = slopes down to the right in the image)
        self.approachTimeoutSec = approachTimeoutSec  # give up lining up (and go on to the truck check) after this long
        self.approachSpeed = approachSpeed        # m/s forward while turning left to line up with the white line
        self.leftTurnStart = None                 # when the current run of left turning began (None = not turning left)
        self.roundaboutOptions = {}               # RoundaboutStateMachine uses its own defaults (enterSec, turnSec, ... in roundabout_state.py); put overrides here
        self.roundaboutApproachStart = None       # time the third board was read / the big turn finished (None = not yet)
        self.roundaboutDone = False               # there is only one roundabout: once through it, never look for it again
        self.roundabout = None                    # the RoundaboutStateMachine, created fresh each time we enter ROUNDABOUT
        self.teleport = None                      # the TeleportAndFifthBoardStateMachine, created when we leave the roundabout

        #truck stuff 
        self.truckWasNear = False # where is the truck (used by isRoundaboutOpen)
        self.truckGoneCount = 0   # consecutive frames with no truck motion since it was last near (used by isRoundaboutOpen)
        self.truckSettleSec = truckSettleSec      # after stopping, ignore motion for this long (the braking itself looks like motion)
        self.truckTimeoutSec = truckTimeoutSec    # give up waiting for a gap and go anyway after this long

        # Board reading stuff
        self.reader = reader
        self.fourthVoter = BoardVoter(min_readings=1)
        self.fourthBoardDone = False
        self.fourthResult = None
        self.fourthPhase = None         # 'DRIVE', 'TURN', 'HOLD' or 'BACK' while looking for the fourth board
        self.fourthPhaseT = 0.0         # when the current phase started
        self.fourthTurned = 0.0         # how long we turned right, so we turn back the same amount
        #Teleportation state (the machine itself is created when we leave the fourth-board look)
        self.fifthBoardDone = False 
        self.fifthResult = None

        self.startInTeleport = startInTeleport    # TESTING: skip everything and go straight to the teleport state at the start

        #General state stuff 
        self.state = State.WAIT
        self.t_mark = 0.0   # time the current state was entered

    def _go(self, new_state, t):
        print(f"[state] {self.state.name} -> {new_state.name} at t={t:.2f}s")
        self.state = new_state
        self.t_mark = t

    def onThirdBoardRead(self, tNow, tRead=None):
        """Call when the third board is done: ThirdBoardTracker finished (read it, or gave up after the big turn with no
        board), or the normal reader submitted clue 3. From now on the first sustained left turn in lane following
        starts the roundabout approach. (tRead is kept only for the old call signature.) Only the first call counts."""
        if self.roundaboutDone or self.roundaboutApproachStart is not None:
            return
        self.roundaboutApproachStart = tNow
        self.leftTurnStart = None
        print(f"[roundabout] third board done at t={tNow:.2f}s, waiting for a left turn of >= {self.minTurnTimeToRoundabout:.1f}s")

    def step(self, frame, t):
        """Returns (linear, angular) for this frame. t = elapsed seconds."""
        self.lastMotion = (False, None, None)      # set by the motion detectors if they run on this frame
        linear, angular = self._step(frame, t)
        self._drawMotion(frame)
        return linear, angular

    def _drawMotion(self, frame):
        """If a motion detector (pedestrian or truck) found something on this frame, draw a red circle on its centroid
        in the debug image."""
        found, pos, area = self.lastMotion
        if not found or pos is None:
            return
        if self.lastDebug is None:
            self.lastDebug = frame.copy()
        cx, cy = int(pos[0]), int(pos[1])
        cv2.circle(self.lastDebug, (cx, cy), 14, (0, 0, 255), 3)     # hollow red ring (BGR)
        cv2.circle(self.lastDebug, (cx, cy), 3, (0, 0, 255), -1)     # filled red dot at the centre
        cv2.putText(self.lastDebug, f"motion area {int(area)}", (max(5, cx - 60), max(15, cy - 22)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

    def _step(self, frame, t):
        self.lastDebug = None

        prev = self.prevFrame       # frame from the last call (None on the first call)
        self.prevFrame = frame

        if self.state == State.WAIT:
            if self.startInTeleport:         # TESTING: jump straight to the teleport state
                self.teleport = TeleportAndFifthBoardStateMachine(reader=self.reader)
                self._go(State.TELEPORT, t)
                return 0.0, 0.0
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

            linear, angular, self.lastDebug = self.follower.step(frame, t)

            # third board done: once the lane follower has been turning left for minTurnTimeToRoundabout, stop driving
            # forward and line up with the roundabout entrance
            if self.roundaboutApproachStart is not None and not self.roundaboutDone:
                if angular > self.leftTurnAngular:
                    if self.leftTurnStart is None:
                        self.leftTurnStart = t
                    if t - self.leftTurnStart >= self.minTurnTimeToRoundabout:
                        print("[roundabout] left turn detected, turning to face the white line")
                        self.leftTurnStart = None
                        self._go(State.APPROACH_ROUNDABOUT, t)
                        return self.approachSpeed, self.approachTurnSpeed
                else:
                    self.leftTurnStart = None

            # after the roundabout: go and look at the fourth board (once)
            if self.roundaboutDone and not self.fourthBoardDone and t - self.timeOfRoundaboutExit >= 3.5:
                self._go(State.LOOK_AT_FOURTH_BOARD, t)
                return 0.0, 0.0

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
            clear = isCrosswalkClear(frame, prev, self, t)
            if self.debugCrosswalk:
                found, pos, area = self.lastMotion
                sinceMotion = None if self.pedestrianLastMotionTime is None else t - self.pedestrianLastMotionTime
                print(f"[ped] t={t:6.2f} moving={found!s:5} x={'-' if pos is None else format(pos[0]/frame.shape[1], '.2f')} "
                      f"area={'-' if area is None else int(area):>6} seenMoving={self.pedestrianSeenMoving!s:5} "
                      f"sinceMotion={'-' if sinceMotion is None else format(sinceMotion, '.2f')} clear={clear}")
            if clear:
                self._go(State.CROSSWALK_CROSS, t)
            elif t - self.t_mark > self.crosswalkTimeoutSec:
                # never saw a safe moment (e.g. the pedestrian was missed): cross anyway instead of waiting forever
                print(f"[crosswalk] timeout after {self.crosswalkTimeoutSec:.0f}s, crossing anyway")
                self._go(State.CROSSWALK_CROSS, t)
            return 0.0, 0.0

        if self.state == State.CROSSWALK_CROSS: # tested 
            if t - self.t_mark > 2.25:
                self.crosswalkDone = True
                self._go(State.LANE_FOLLOW, t)
            return 1.0, 0.0

        if self.state == State.APPROACH_ROUNDABOUT:
            # creep forward (approachSpeed) while turning left (ccw) until the white border line is flat across the image
            self.lastDebug = frame.copy()                      # draw the detected flat line on the camera view
            angle = whiteLineAngle(frame, debug=self.lastDebug)
            cv2.putText(self.lastDebug, 'tilt ' + ('-' if angle is None else f'{angle:+.1f} deg'), (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            aligned = angle is not None and self.approachMinDeg <= angle <= self.approachMaxDeg
            if aligned or t - self.t_mark > self.approachTimeoutSec:
                why = f"white line flat (tilt {angle:+.1f} deg)" if aligned else f"timeout after {self.approachTimeoutSec:.0f}s"
                print(f"[roundabout] {why}, stopped, watching the truck")
                self.truckWasNear = False
                self.truckGoneCount = 0
                self._go(State.TRUCK_DETECTION, t)
                return 0.0, 0.0
            return self.approachSpeed, self.approachTurnSpeed

        if self.state == State.TRUCK_DETECTION:
            # stopped at the roundabout entrance, watching the truck (the motion detector needs the robot to be still)
            if t - self.t_mark < self.truckSettleSec:
                return 0.0, 0.0
            if isRoundaboutOpen(frame, prev, self):
                self.roundabout = RoundaboutStateMachine(**self.roundaboutOptions)   # fresh timers and counters
                self._go(State.ROUNDABOUT, t)
            elif t - self.t_mark > self.truckTimeoutSec:
                print(f"[roundabout] timeout after {self.truckTimeoutSec:.0f}s, going anyway")
                self.roundabout = RoundaboutStateMachine(**self.roundaboutOptions)
                self._go(State.ROUNDABOUT, t)
            return 0.0, 0.0

        if self.state == State.ROUNDABOUT:
            # hand the driving to the roundabout machine until it reports it is done
            linear, angular = self.roundabout.step(frame, t)
            if self.roundabout.state == Roundabout_State.DONE:
                self.roundaboutDone = True
                self.timeOfRoundaboutExit = t
                self.roundaboutApproachStart = None
                self._go(State.LANE_FOLLOW, t)
            return linear, angular

        if self.state == State.TELEPORT:
            # hand the driving to the teleport machine (teleport, line up with the fifth board, read it)
            before = self.teleport.state
            linear, angular = self.teleport.step(frame, t)
            if before == Teleport_State.TELEPORT and self.teleport.state != Teleport_State.TELEPORT:
                self.follower.pid.reset()          # old steering memory is wrong at the new spot
                self.crosswalk_hits = 0

            if self.teleport.state == Teleport_State.DONE and not self.fifthBoardDone:
                self.fifthBoardDone = True
                self.fifthResult = self.teleport.result     # picked up and submitted by my_controller
                print(f"[teleport] fifth board read: {self.fifthResult}, stopping")
                self._go(State.DONE, t)                     # nothing is written after the fifth board yet: stay still
                return 0.0, 0.0
            return linear, angular

        if self.state == State.LOOK_AT_FOURTH_BOARD:
            DRIVE_T = 1.5       # seconds of PID lane following before each look (re-straightens the robot)
            TURN_SPEED = 0.4    # rad/s
            MAX_TURN_T = 2.0    # give up turning right after this long if no board shows up
            HOLD_T = 1.0        # seconds holding still, trying to read
            TOTAL_T = 30.0      # give up on the board after this long
            MIN_AREA = 2000     # board must be at least this big to stop turning and to read

            if self.fourthPhase is None:                            # first frame in this state
                self.fourthPhase = 'DRIVE'
                self.fourthPhaseT = t
            e = t - self.fourthPhaseT
            finished = False

            if self.fourthPhase == 'DRIVE':                         # 1. normal PID lane following
                if e >= DRIVE_T:
                    self.fourthPhase, self.fourthPhaseT = 'TURN', t
                    return 0.0, 0.0
                linear, angular, self.lastDebug = self.follower.step(frame, t)
                return linear, angular

            if self.fourthPhase == 'TURN':                          # 2. turn right until a big enough board shows up
                banner, board = extract_banner(frame, MIN_AREA)
                describe_board('4th board', banner, board, MIN_AREA, None, t)
                if banner is not None or e >= MAX_TURN_T:
                    self.fourthTurned = e
                    self.fourthPhase, self.fourthPhaseT = 'HOLD', t
                    return 0.0, 0.0
                return 0.0, -TURN_SPEED

            if self.fourthPhase == 'HOLD':                          # 3. hold still and read
                banner, board = extract_banner(frame, MIN_AREA, min_aspect = 1.0)
                reading = None
                if banner is not None:
                    reading = self.reader.read(banner)
                    self.fourthVoter.add(reading, t)
                describe_board('4th board', banner, board, MIN_AREA, reading, t)
                if self.fourthVoter.readings:                       # good reading: stop, no need to turn back
                    finished = True
                elif e >= HOLD_T:
                    self.fourthPhase, self.fourthPhaseT = 'BACK', t
                    return 0.0, 0.0

            if self.fourthPhase == 'BACK':                          # 4. no reading: turn back and try again
                if e < self.fourthTurned:
                    return 0.0, TURN_SPEED
                if t - self.t_mark >= TOTAL_T:                      # out of time
                    finished = True
                else:
                    self.fourthPhase, self.fourthPhaseT = 'DRIVE', t
                    return 0.0, 0.0

            if finished:
                self.fourthResult = self.fourthVoter.best()
                self.fourthBoardDone = True
                self.teleport = TeleportAndFifthBoardStateMachine(reader=self.reader)    # fresh timers
                self._go(State.TELEPORT, t)                         # then teleport on to the fifth board
                return 0.0, 0.0
            return 0.0, 0.0 
        return 0.0, 0.0   # DONE
