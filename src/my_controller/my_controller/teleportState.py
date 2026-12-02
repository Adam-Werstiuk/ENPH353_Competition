from enum import Enum, auto
import subprocess 
import numpy as np

# the teleportation script: use the first of these that exists
import os
TELEPORT_SH = next((p for p in ("/home/fizzer/ENPH353_Competition/src/tools/data_collection/teleport.sh",
                                "/home/fizzer/2026_competition_ws/src/tools/data_collection/teleport.sh") if os.path.exists(p)),
                   "/home/fizzer/ENPH353_Competition/src/tools/data_collection/teleport.sh")
from .board_detector import find_board_candidates



class Teleport_State(Enum): 

    TELEPORT = auto()
    ALIGN_TO_SIGN = auto() 
    READ_SIGN = auto() 
    DONE = auto() 

class TeleportAndFifthBoardStateMachine: 

    def __init__(self): 

        self.state = Teleport_State.TELEPORT
        self.timeInState = None
        self.teleportDoneAt = None
        self.posTarget = (4.15, 2.3, 220)      # (x, y, yawDeg). This BARELY misses baby yoda, but not exactly on pink line.
        self.teleportLanding = (4.0, 2.4, 180) # landing at the pink line
        self.teleportProc = None
        self.teleportMaxSec = 5.0             # give up waiting after this long
        self.teleportSettleSec = 0.3          #
        self.alignDriveSpeed = 0.2 
        self.alignTurnSpeed = 0.5 # rad / s

    def _go(self, new_state, t):

        print(f"[state] {self.state.name} -> {new_state.name} at t={t:.2f}s")
        self.state = new_state
        self.timeInState = t

    def step(self, frame, t):

        if self.timeInState is None:               # first call: start the clock
            self.timeInState = t

        if self.state == Teleport_State.TELEPORT: 

            if self.teleportProc is None:
                x, y, yawDeg = self.teleportLanding
                # Popen starts the script and returns right away, so the robot code keeps running
                self.teleportProc = subprocess.Popen(['bash', TELEPORT_SH, str(x), str(y), str(yawDeg)])
                self.teleportDoneAt = None

            if self.teleportDoneAt is None and self.teleportProc.poll() is not None:
                self.teleportDoneAt = t                          # the script finished

            finished = self.teleportDoneAt is not None and t - self.teleportDoneAt > self.teleportSettleSec
            timedOut = t - self.timeInState > self.teleportMaxSec
            if finished or timedOut:
                self._go(Teleport_State.ALIGN_TO_SIGN, t)

            return 0.0, 0.0 

        if self.state == Teleport_State.ALIGN_TO_SIGN: 

            xTarget, yTarget, yawTarget = self.posTarget
            x, y, yaw = self.teleportLanding
            turnDeg = np.degrees(np.arctan2(yTarget - y, xTarget - x))
            turnTime = abs(turnDeg * np.pi/180) / self.alignTurnSpeed
            dist = np.sqrt((yTarget - y)**2 + (xTarget - x)**2)
            driveTime = dist / self.alignDriveSpeed

            elapsed = t - self.timeInState

            if elapsed < turnTime:
                return 0.0, self.alignTurnSpeed
            if elapsed < turnTime + driveTime:
                return -self.alignDriveSpeed, 0.0
            self._go(Teleport_State.READ_SIGN, t)
            return 0.0, 0.0 

        # READ_SIGN / DONE: not written yet, so just stay still
        return 0.0, 0.0


        

        