from enum import Enum, auto
from .lane_follower import LaneFollower
from .board_detector import find_board_candidates


class Roundabout_State(Enum):

    ENTER = auto()
    LANE_FOLLOW = auto() 
    EXIT = auto()
    DONE = auto()

class RoundaboutStateMachine: 

<<<<<<< HEAD
    def __init__(self, enterSec=0.7, turnSec = 0.75, exitSec=0.4, minRingSec=5, nHits=3, thresholdAreaForTurn=1550, ringTimeoutSec=15.5, debugExit=True):  
=======
    def __init__(self, enterSec=0.7, turnSec = 0.75, exitSec=0.4, minRingSec=5, nHits=3, thresholdAreaForTurn=1500, ringTimeoutSec=15.5, debugExit=True):  
>>>>>>> f3f23e418e719198c3267cfee41c1677f1f287ea

        self.state = Roundabout_State.ENTER
        self.follower = LaneFollower()
        self.timeInState = None
        self.exit_hits = 0
        self.enterSec = enterSec        # how long to go straight
        self.turnSec = turnSec          #turning left 
        self.exitSec = exitSec          # how long to turn left onto the exit road 
        self.minRingSec = minRingSec    # don't look for the exit before this much time on the ring 
        self.nHits = nHits              # frames in a row the sign must be bigger than thresholdAreaForTurn before turning
        self.thresholdAreaForTurn = thresholdAreaForTurn      # lane follow until the sign's area is bigger than this, then turn left
        # Fallback by time on the ring. From the logged run: the sign passed 2500 px at onRing=12.7 s and the area reached the
        # 4800 px turn threshold 2.2 s later, i.e. at 14.9 s on the ring. 
        self.ringTimeoutSec = ringTimeoutSec  # turn left onto the exit road once this long on the ring (seconds since LANE_FOLLOW began)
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
                return 0.5, 0.0 # drive straight forward. 0.4 is too low, it just BARELY makes the turn
            if t - self.timeInState > (self.enterSec + self.turnSec):
                self._go(Roundabout_State.LANE_FOLLOW, t)
            return 0.1, 1.0 #otherwise, the robot is turning

        if self.state == Roundabout_State.LANE_FOLLOW:
            # lane follow round the ring; once a sign has been bigger than thresholdAreaForTurn for nHits frames in a row
            # (and we have been on the ring for minRingSec), turn left onto the exit road
            area = self._signArea(frame)
            if t - self.timeInState > self.minRingSec and area is not None and area > self.thresholdAreaForTurn:
                self.exit_hits += 1
            else:
                self.exit_hits = 0
            if self.debugExit:
                print(f"[exit] t={t:6.2f} onRing={t - self.timeInState:5.1f}s signArea={'-' if area is None else int(area):>6} "
                      f"(turn when > {self.thresholdAreaForTurn}) hits={self.exit_hits}/{self.nHits}")
            timedOut = t - self.timeInState >= self.ringTimeoutSec
            if timedOut and self.exit_hits < self.nHits:
                print(f"[exit] {t - self.timeInState:.1f}s on the ring and the sign never reached {self.thresholdAreaForTurn} px, turning anyway")
            if self.exit_hits >= self.nHits or timedOut:
                self._go(Roundabout_State.EXIT, t)
                return 0.3, 1.0
            linear, angular, _debug = self.follower.step(frame, t)
            return linear, angular

        if self.state == Roundabout_State.EXIT:
            # turn left onto the exit road
            if t - self.timeInState > self.exitSec:
                self._go(Roundabout_State.DONE, t)
            return 0.3, 1.0

        return 0.0, 0.0  #exit this machine and go back to the main state machine 
        

            

