import math

from .board_detector import extract_banner
from .board_voter import BoardVoter

# ---------------- Settings (tune these) ----------------
TURN_DEG = 55.0           # net heading change that counts as the first right / big left
ARM_DELAY = 5.0           # after the big left is counted, ignore turns for at least this long (s)
STRAIGHT_TIME = 1.5       # ...and require this long without a real turn before arming (s)
TURN_CMD = 0.14           # |angular.z| at or above this is a real turn, not a small correction
CONFIRM_TIME = 0.3        # the next left must be requested for this long (s)

APPROACH_SPEED = 0.25     # linear.x while creeping up to the corner
APPROACH_TIME = 2.5       # MAIN THING TO TUNE: drive straight this long before stopping (s)
SETTLE_TIME = 0.5         # stand still before rotating (s)
SPIN_SPEED = 0.4          # rad/s, positive = left
SPIN_DEG = 90.0           # raise or lower if the real turn is short or long
SCAN_MIN_AREA = 5000      # smallest board (pixels) worth reading
HOLD_TIME = 2.0           # hold still and read for this long (s)


class DirtBoardTracker:
    """Dirt section: count the first right turn and the big left turn. At the next left:
    creep forward, stop, spin 90 degrees left, read the board, then hand back control
    (still facing the new direction). Result ends up in self.result."""

    def __init__(self, reader, log=print):
        self.reader = reader
        self.log = log
        self.voter = BoardVoter(min_readings=1)

        # WAIT_RIGHT -> WAIT_LEFT -> ARMING -> ARMED -> APPROACH -> SETTLE -> SPIN -> HOLD -> DONE
        self.state = 'WAIT_RIGHT'
        self.finished = False
        self.result = None

        self.heading = 0.0        # rad, from commanded turn rate. Positive = left
        self.extreme = 0.0        # furthest-right heading since the first right was counted
        self.last_t = None
        self.t_mark = 0.0         # when the current state started
        self.straight_since = None
        self.left_since = None

    def change_state(self, state, t, message):
        self.state = state
        self.t_mark = t
        self.log(f'Dirt tracker: {message}')

    def step(self, frame, t, angular_cmd):
        """Call every frame while on dirt. angular_cmd is the last command the follower sent.
        Returns None while the follower should drive, else (linear_x, angular_z)."""
        if self.finished:
            return None

        dt = 0.0 if self.last_t is None else t - self.last_t
        self.last_t = t
        if dt < 0 or dt > 1.0:
            dt = 0.0
        elapsed = t - self.t_mark

        if self.state in ('WAIT_RIGHT', 'WAIT_LEFT', 'ARMING', 'ARMED'):
            self.heading += angular_cmd * dt

        # ---------- Watching (the follower is driving) ----------
        if self.state == 'WAIT_RIGHT':
            if self.heading <= -math.radians(TURN_DEG):
                self.extreme = self.heading
                self.change_state('WAIT_LEFT', t, 'first right turn counted')
            return None

        if self.state == 'WAIT_LEFT':
            # Measure the left turn from the furthest-right point
            self.extreme = min(self.extreme, self.heading)
            if self.heading - self.extreme >= math.radians(TURN_DEG):
                self.change_state('ARMING', t, 'big left turn counted')
            return None

        if self.state == 'ARMING':
            # Wait for the big left to really finish, so its tail doesn't trigger the stop
            if abs(angular_cmd) >= TURN_CMD:
                self.straight_since = None
            elif self.straight_since is None:
                self.straight_since = t
            if (elapsed >= ARM_DELAY and self.straight_since is not None
                    and t - self.straight_since >= STRAIGHT_TIME):
                self.change_state('ARMED', t, 'armed for the next left')
            return None

        if self.state == 'ARMED':
            if angular_cmd < TURN_CMD:
                self.left_since = None
                return None
            if self.left_since is None:
                self.left_since = t
            if t - self.left_since < CONFIRM_TIME:
                return None
            self.change_state('APPROACH', t, 'next left found, taking control')
            return (APPROACH_SPEED, 0.0)

        # ---------- Hard-coded sequence (the tracker is driving) ----------
        if self.state == 'APPROACH':
            if elapsed < APPROACH_TIME:
                return (APPROACH_SPEED, 0.0)
            self.change_state('SETTLE', t, 'stopping')
            return (0.0, 0.0)

        if self.state == 'SETTLE':
            if elapsed >= SETTLE_TIME:
                self.change_state('SPIN', t, 'turning left')
            return (0.0, 0.0)

        if self.state == 'SPIN':
            if elapsed < math.radians(SPIN_DEG) / SPIN_SPEED:
                return (0.0, SPIN_SPEED)
            self.change_state('HOLD', t, 'reading board')
            return (0.0, 0.0)

        if self.state == 'HOLD':
            # Skip the first moments so we don't read a frame from while still turning
            if elapsed >= 0.3:
                banner, _ = extract_banner(frame, SCAN_MIN_AREA)
                if banner is not None:
                    self.voter.add(self.reader.read(banner), t)
            if elapsed >= HOLD_TIME:
                self.result = self.voter.best()
                self.finished = True
                self.change_state('DONE', t, f'finished, read: {self.result}')
            return (0.0, 0.0)

        return None