from enum import Enum, auto
from .curb_follow import CurbFollower
from .detectors import isLeftExitVisible


class Roundabout_State(Enum):

    ENTER = auto()
    CURB_FOLLOW = auto() 
    EXIT = auto()
    DONE = auto()

class RoundaboutStateMachine: 

    def __init__(self, enterSec=0.5, turnSec = 0.85, exitSec=0.8, minRingSec=5, nHits=5):  

        self.state = Roundabout_State.ENTER
        self.follower = CurbFollower()
        self.timeInState = None
        self.exit_hits = 0
        self.enterSec = enterSec        # how long to go straight
        self.turnSec = turnSec          #turning left 
        self.exitSec = exitSec          # how long to turn left onto the exit road 
        self.minRingSec = minRingSec    # don't look for the exit before this much time on the ring 
        self.nHits = nHits    
        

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
            # only start looking for the exit after a while on the ring
            if t - self.timeInState > self.minRingSec and isLeftExitVisible(frame):
                self.exit_hits += 1
            else:
                self.exit_hits = 0
            if self.exit_hits >= self.nHits:
                self._go(Roundabout_State.EXIT, t)
            linear, angular, _debug = self.follower.step(frame, t)
            return linear, angular

        if self.state == Roundabout_State.EXIT:
            # turn left onto the exit road
            if t - self.timeInState > self.exitSec:
                self._go(Roundabout_State.DONE, t)
            return 0.3, 1.0

        return 0.0, 0.0  #exit this machine and go back to the main state machine 
        

            

