from enum import Enum, auto
from .curb_follow import CurbFollower
from .lane_follower import LaneFollower
from .board_detector import find_board_candidates


class Roundabout_State(Enum):

    ENTER = auto()
    CURB_FOLLOW = auto() 
    SIGN_APPROACH = auto()   # saw a sign on the ring: steer straight (at lane-following speed) until it is big enough, then turn left
    EXIT = auto()
    DONE = auto()

class RoundaboutStateMachine: 

    def __init__(self, enterSec=0.5, turnSec = 0.85, exitSec=0.8, minRingSec=5, nHits=3, signSeenArea=500, thresholdAreaForTurn=5000, signApproachTimeoutSec=8.0, debugExit=True):  

        self.state = Roundabout_State.ENTER
        self.follower = LaneFollower()
        self.timeInState = None
        self.exit_hits = 0
        self.enterSec = enterSec        # how long to go straight
        self.turnSec = turnSec          #turning left 
        self.exitSec = exitSec          # how long to turn left onto the exit road 
        self.minRingSec = minRingSec    # don't look for the exit before this much time on the ring 
        self.nHits = nHits    
        self.signSeenArea = signSeenArea                      # a sign this big (blue frame area, px) counts as 'seen' (nHits frames in a row)
        self.thresholdAreaForTurn = thresholdAreaForTurn      # drive straight until the sign's area is bigger than this, then turn left
        self.signApproachTimeoutSec = signApproachTimeoutSec  # turn anyway if the sign never gets big enough in this time
        self.debugExit = debugExit      # TEMP: print the sign area every frame on the ring
        

    def _signArea(self, frame):
        """Area (px) of the biggest sign (blue-framed board) in view, or None if there is none."""
        _mask, boards = find_board_candidates(frame)
        return boards[0]["area"] if boards else None      # boards are sorted biggest first

    def _go(self, new_state, t):
        print(f"[state] {self.state.name} -> {new_state.name} at t={t:.2f}s")
        self.state = new_state
        self.timeInState = t

    def step(self, frame, t):
        """Returns (linear, angular) for this frame. t = elapsed seconds."""

        if self.timeInState is None:               # first call: start the clock
            self.timeInState = t

        if self.state == Roundabout_State.ENTER:
            # drive forward and turn left to get onto the ring
            if t - self.timeInState < self.enterSec:
                return 0.5, 0.0 # drive straight forward. 
            if t - self.timeInState > (self.enterSec + self.turnSec):
                self._go(Roundabout_State.CURB_FOLLOW, t) #curb follow 
            return 0.1, 1.0 #otherwise, the robot is turning

        if self.state == Roundabout_State.CURB_FOLLOW:
            # drive round the ring; once a sign has been in view for nHits frames in a row (and we have been on the ring
            # for minRingSec), head for it
            area = self._signArea(frame)
            if t - self.timeInState > self.minRingSec and area is not None and area >= self.signSeenArea:
                self.exit_hits += 1
            else:
                self.exit_hits = 0
            if self.debugExit:
                print(f"[exit] t={t:6.2f} onRing={t - self.timeInState:5.1f}s signArea={'-' if area is None else int(area):>6} "
                      f"(seen >= {self.signSeenArea}) hits={self.exit_hits}/{self.nHits}")
            if self.exit_hits >= self.nHits:
                self.exit_hits = 0
                self._go(Roundabout_State.SIGN_APPROACH, t)
                linear, _angular, _debug = self.follower.step(frame, t)
                return linear, 0.0
            linear, angular, _debug = self.follower.step(frame, t)
            return linear, angular

        if self.state == Roundabout_State.SIGN_APPROACH:
            # drive straight until the sign looks big enough (= close enough), then turn left onto the exit road
            area = self._signArea(frame)
            if self.debugExit:
                print(f"[exit] t={t:6.2f} approaching sign, area={'-' if area is None else int(area):>6} (turn when > {self.thresholdAreaForTurn})")
            if (area is not None and area > self.thresholdAreaForTurn) or t - self.timeInState > self.signApproachTimeoutSec:
                self._go(Roundabout_State.EXIT, t)
                return 0.3, 1.0
            linear, _angular, _debug = self.follower.step(frame, t)     # keep the lane-following speed, but steer straight
            return linear, 0.0

        if self.state == Roundabout_State.EXIT:
            # turn left onto the exit road
            if t - self.timeInState > self.exitSec:
                self._go(Roundabout_State.DONE, t)
            return 0.3, 1.0

        return 0.0, 0.0  #exit this machine and go back to the main state machine 
        

            

