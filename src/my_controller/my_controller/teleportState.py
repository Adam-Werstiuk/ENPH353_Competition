from enum import Enum, auto
import subprocess 
import numpy as np
import cv2

# the teleportation script: use the first of these that exists
import os
TELEPORT_SH = next((p for p in ("/home/fizzer/ENPH353_Competition/src/tools/data_collection/teleport.sh",
                                "/home/fizzer/2026_competition_ws/src/tools/data_collection/teleport.sh") if os.path.exists(p)),
                   "/home/fizzer/ENPH353_Competition/src/tools/data_collection/teleport.sh")
#for the NN: 
from .board_detector import find_board_candidates, extract_banner, find_blue_frame_mask
from .board_voter import BoardVoter


class Teleport_State(Enum): 

    TELEPORT = auto()
    ALIGN_TO_SIGN = auto() 
    READ_SIGN = auto() 
    DONE = auto() 

class TeleportAndFifthBoardStateMachine: 

    def __init__(self, reader=None): 

        self.state = Teleport_State.TELEPORT
        self.timeInState = None
        self.teleportDoneAt = None
        self.posTarget = (4.15, 2.25, 220)      # (x, y, yawDeg). This BARELY misses baby yoda, but not exactly on pink line.
        self.teleportLanding = (4.0, 2.1, 180) # landing at the pink line
        self.teleportProc = None
        self.teleportMaxSec = 5.0             # give up waiting after this long
        self.teleportSettleSec = 0.3          #
        self.alignDriveSpeed = 0.2 
        self.alignTurnSpeed = 0.5 # rad / s
        self.testingDegOffset = 0.0
        self.testingDriveTimeOffset = 0.7

        # for the board reading: 
        self.reader = reader                   # the CharReader (neural network)
        self.voter = BoardVoter(min_readings=1)
        self.result = None
        self.readHoldSec = 8.0                 # stay still this long, reading
        self.minBannerArea = 2000
        # board-detector settings for the fifth board (it is seen at an angle and partly cut off by the image edge, so its
        # width/height ratio is below the usual 1.3). The HSV blue bounds are here too in case its blue is a different shade.
        self.blueLower = (100, 90, 40)         # HSV lower bound (default is (100, 120, 40)); lower saturation = accepts lighter blues
        self.blueUpper = (135, 255, 255)
        self.minAspect = 1.0                   # default is 1.3
        self.maxAspect = 2.2
        self.debugRead = True                  # TEMP: print what the board reader sees, and save frames to debugDir
        self.debugDir = '/tmp/teleport_debug'
        self.readFrames = 0
        self.savedFrame = False

    def _whyNoBoard(self, frame):
        """TEMP: describe the biggest blue blob and which board filter rejected it."""
        mask = find_blue_frame_mask(frame, self.blueLower, self.blueUpper)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) >= 200]
        if not contours:
            return f'the blue mask is empty (HSV {self.blueLower}..{self.blueUpper}), colour threshold too strict or no board in view'
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        aspect = w / h
        rect = area / (w * h)
        corners = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if w < 20 or h < 12:
            reason = 'too small'
        elif not (self.minAspect <= aspect <= self.maxAspect):
            reason = f'aspect {aspect:.2f} outside [{self.minAspect}, {self.maxAspect}]'
        elif rect < 0.6:
            reason = f'rectangularity {rect:.2f} < 0.6'
        elif len(corners) != 4:
            reason = f'{len(corners)} corners instead of 4'
        elif not cv2.isContourConvex(corners):
            reason = 'not convex'
        else:
            reason = 'unknown'
        return f'biggest blue blob area={int(area)} bbox={(x, y, w, h)} -> rejected: {reason}'

    def _debugRead(self, frame, banner, board, reading, t):
        """TEMP: say why the board was or wasn't read on this frame."""
        import os
        self.readFrames += 1
        _mask, boards = find_board_candidates(frame, self.blueLower, self.blueUpper, self.minAspect, self.maxAspect)
        biggest = 'none' if not boards else f"area={int(boards[0]['area'])} bbox={boards[0]['bbox']} aspect={boards[0]['aspect_ratio']:.2f}"
        if self.reader is None:
            why = 'NO READER (reader=None), nothing can be read'
        elif not boards:
            why = 'no blue-framed board found: ' + self._whyNoBoard(frame)
        elif banner is None and board is not None and board['area'] < self.minBannerArea:
            why = f"board too small: {int(board['area'])} < minBannerArea {self.minBannerArea}"
        elif banner is None:
            why = 'board found but the interior could not be cropped (crop_board_interior_gray returned None)'
        else:
            why = f'banner OK, reader returned {reading!r}'
        print(f"[read5] t={t:6.2f} boards={len(boards)} biggest: {biggest} | {why}")
        try:                                   # save what the robot sees so you can look at it
            os.makedirs(self.debugDir, exist_ok=True)
            if not self.savedFrame:
                cv2.imwrite(os.path.join(self.debugDir, 'first_read_frame.png'), frame)
                self.savedFrame = True
            if banner is not None:
                cv2.imwrite(os.path.join(self.debugDir, f'banner_{self.readFrames:03d}.png'), banner)
        except Exception as e:
            print(f"[read5] could not save debug image: {e}")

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
                if self.debugRead:
                    print(f"[teleport] started {TELEPORT_SH} {x} {y} {yawDeg}")
                self.teleportDoneAt = None

            if self.teleportDoneAt is None and self.teleportProc.poll() is not None:
                self.teleportDoneAt = t                          # the script finished
                if self.debugRead:
                    print(f"[teleport] script finished with exit code {self.teleportProc.returncode} at t={t:.2f}s")

            finished = self.teleportDoneAt is not None and t - self.teleportDoneAt > self.teleportSettleSec
            timedOut = t - self.timeInState > self.teleportMaxSec
            if timedOut and not finished and self.debugRead:
                print(f"[teleport] script did not finish within {self.teleportMaxSec:.0f}s, continuing anyway")
            if finished or timedOut:
                self._go(Teleport_State.ALIGN_TO_SIGN, t)

            return 0.0, 0.0 

        if self.state == Teleport_State.ALIGN_TO_SIGN: 

            xTarget, yTarget, yawTarget = self.posTarget
            x, y, yaw = self.teleportLanding
            turnDeg = np.degrees(np.arctan2(yTarget - y, xTarget - x)) - self.testingDegOffset
            turnTime = abs(turnDeg * np.pi/180) / self.alignTurnSpeed
            dist = np.sqrt((yTarget - y)**2 + (xTarget - x)**2)
            driveTime = dist / self.alignDriveSpeed + self.testingDriveTimeOffset

            elapsed = t - self.timeInState
            if self.debugRead and elapsed < 0.15:
                print(f"[teleport] align: turn {turnDeg:+.1f} deg for {turnTime:.2f}s at {self.alignTurnSpeed} rad/s, then drive {driveTime:.2f}s at {-self.alignDriveSpeed} m/s")

            if elapsed < turnTime:
                return 0.0, self.alignTurnSpeed
            if elapsed < turnTime + driveTime:
                return -self.alignDriveSpeed, 0.0
            self._go(Teleport_State.READ_SIGN, t)
            return 0.0, 0.0 

        if self.state == Teleport_State.READ_SIGN:
            banner, board = extract_banner(frame, self.minBannerArea, self.blueLower, self.blueUpper, self.minAspect, self.maxAspect)
            reading = None
            if banner is not None and self.reader is not None:
                reading = self.reader.read(banner)
                self.voter.add(reading, t)
            if self.debugRead:
                self._debugRead(frame, banner, board, reading, t)
            if t - self.timeInState >= self.readHoldSec:
                self.result = self.voter.best()
                if self.debugRead:
                    print(f"[read5] done: {len(self.voter.readings)} readings {self.voter.readings} -> result {self.result!r} "
                          f"(frames looked at: {self.readFrames})")
                self._go(Teleport_State.DONE, t)
            return 0.0, 0.0

        if self.state == Teleport_State.DONE:
            # finished: the result is in self.result; the driving state machine picks it up and takes over
            return 0.0, 0.0

        return 0.0, 0.0

    # fifth board has a different shade of blue than prev boards due to lighting!!


        

        