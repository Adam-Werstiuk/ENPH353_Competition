import math
from collections import deque

from .board_detector import extract_banner
from .board_voter import BoardVoter

# ---------------- Settings (tune these) ----------------
TRIGGER_ON_RIGHT_TURN = 2     # start the scan at this right turn (1 = the first one)
RIGHT_TURN_DEG = 50.0         # heading change that counts as a right turn
TURN_WINDOW = 3.0             # seconds of history used to spot a turn
TURN_COOLDOWN = 6.0           # ignore new turns for this long after one is counted

SETTLE_TIME = 0.5             # stand still before scanning (s)
SCAN_SPEED = 0.4              # rotation speed while scanning (rad/s)
MAX_SCAN_DEG = 90.0           # give up after rotating this far
SCAN_MIN_AREA = 5000          # smaller than normal, the board may look small from the corner
HOLD_TIME = 2.0               # seconds held still, reading the board

BACKUP_SPEED = -0.6            # m/s, driving in reverse
BACKUP_TIME = 1.0             # seconds

class SecondBoardTracker:
    """Watches for the Nth right turn, then stops, rotates right until it sees a board,
    reads it, rotates back, and shuts itself down. Result ends up in self.result."""

    def __init__(self, reader, log=print):
        self.reader = reader
        self.log = log
        self.voter = BoardVoter(min_readings=1)

        self.state = 'WATCHING'    # WATCHING -> SETTLE -> ROTATE -> HOLD -> RETURN -> DONE
        self.finished = False
        self.result = None

        # Turn tracking (a rough heading, built from the commanded turn rate)
        self.heading = 0.0
        self.history = deque()
        self.right_turns = 0
        self.cooldown_until = 0.0
        self.last_t = None

        # Scan bookkeeping
        self.t_mark = 0.0
        self.rotate_time = 0.0

    # ---------------- Called every frame ----------------
    def step(self, frame, t, angular_cmd):
        """Returns None while we're not in control. Once the scan starts, returns
        (linear_x, angular_z) to publish. After it finishes, always returns None."""
        if self.finished:
            return None

        dt = 0.0
        if self.last_t is not None:
            dt = t - self.last_t
        self.last_t = t
        if dt > 1.0:
            dt = 0.0

        if self.state == 'WATCHING':
            self.watch(t, dt, angular_cmd)
            return None
        if self.state == 'SETTLE':
            return self.do_settle(t)
        if self.state == 'BACKUP':
            return self.do_backup(t)
        if self.state == 'ROTATE':
            return self.do_rotate(frame, t)
        if self.state == 'HOLD':
            return self.do_hold(frame, t)
        if self.state == 'RETURN':
            return self.do_return(t)
        return None

    # ---------------- Watching for the turn ----------------
    def watch(self, t, dt, angular_cmd):
        self.heading += angular_cmd * dt
        self.history.append((t, self.heading))
        while self.history and (t - self.history[0][0]) > TURN_WINDOW:
            self.history.popleft()

        if t < self.cooldown_until:
            return

        change = self.heading - self.history[0][1]     # negative = turned right
        if change < -math.radians(RIGHT_TURN_DEG):
            self.right_turns += 1
            self.cooldown_until = t + TURN_COOLDOWN
            self.history.clear()
            self.log(f'Right turn #{self.right_turns} detected')
            if self.right_turns == TRIGGER_ON_RIGHT_TURN:
                self.log('Starting second board scan')
                self.state = 'SETTLE'
                self.t_mark = t

    # ---------------- The scan ----------------
    def do_settle(self, t):
        if t - self.t_mark >= SETTLE_TIME:
            self.state = 'BACKUP'
            self.t_mark = t
        return (0.0, 0.0)

    def do_backup(self, t):
        if t - self.t_mark >= BACKUP_TIME:
            self.state = 'ROTATE'
            self.t_mark = t              # rotate_time is measured from here, so the return turn stays correct
            return (0.0, 0.0)
        return (-BACKUP_SPEED, 0.0)      # negative linear.x = reverse

    def do_rotate(self, frame, t):
        self.rotate_time = t - self.t_mark

        banner, board = extract_banner(frame, SCAN_MIN_AREA)
        if banner is not None:
            self.log('Board found, holding still')
            self.state = 'HOLD'
            self.t_mark = t
            return (0.0, 0.0)

        max_time = math.radians(MAX_SCAN_DEG) / SCAN_SPEED
        if self.rotate_time >= max_time:
            self.log('No board found, turning back')
            self.begin_return(t)
            return (0.0, 0.0)

        return (0.0, -SCAN_SPEED)            # negative = rotate right

    def do_hold(self, frame, t):
        banner, board = extract_banner(frame, SCAN_MIN_AREA)
        if banner is not None:
            self.voter.add(self.reader.read(banner), t)

        if t - self.t_mark >= HOLD_TIME:
            self.result = self.voter.best()
            self.log(f'Scan result: {self.result}')
            self.begin_return(t)
        return (0.0, 0.0)

    def begin_return(self, t):
        self.state = 'RETURN'
        self.t_mark = t

    def do_return(self, t):
        if t - self.t_mark >= self.rotate_time:   # turn back for as long as we turned out
            self.shut_down()
            return (0.0, 0.0)
        return (0.0, SCAN_SPEED)

    # ---------------- Shutdown ----------------
    def shut_down(self):
        self.state = 'DONE'
        self.finished = True
        self.history.clear()
        self.log('Second board tracker finished')