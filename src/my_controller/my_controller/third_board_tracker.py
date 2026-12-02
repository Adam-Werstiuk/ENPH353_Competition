import math
from collections import deque

from .board_detector import extract_banner
from .board_voter import BoardVoter
from .board_detector import extract_banner, describe_board

# ---------------- Settings (tune these) ----------------
# Trigger: a big right turn, then a board in view
RIGHT_TURN_DEG = 130.0        # heading change that counts as the turn
TURN_WINDOW = 8.0             # seconds of history used to spot the turn
TRIGGER_MIN_AREA = 4000       # board must be at least this big (px) to trigger
BOARD_LOOK_TIME = 6.0         # seconds after the turn to wait for a board to appear

# Sequence: settle, drive forward, turn left, hold and read, turn back
SETTLE_TIME = 0.5
FORWARD_SPEED = 0.2           # m/s
FORWARD_TIME = 1.0            # seconds
LEFT_TURN_DEG = 20.0          # how far to turn left
TURN_SPEED = 0.4              # rad/s
SCAN_MIN_AREA = 3500
HOLD_TIME = 2.0               # seconds held still, reading the board


class ThirdBoardTracker:
    """After being armed, watches for a big right turn followed by a board in view.
    Then: stop, drive forward a bit, turn left a bit, read the board, turn back,
    and shut itself down. The reading ends up in self.result."""

    def __init__(self, reader, log=print):
        self.reader = reader
        self.log = log
        self.voter = BoardVoter(min_readings=1)

        self.state = 'WATCHING'   # WATCHING -> SETTLE -> FORWARD -> TURN_LEFT -> HOLD -> RETURN -> DONE
        self.finished = False
        self.result = None

        # Turn tracking (a rough heading built from the commanded turn rate)
        self.heading = 0.0
        self.history = deque()
        self.turn_seen_at = None
        self.last_t = None

        self.t_mark = 0.0

    # ---------------- Called every frame ----------------
    def step(self, frame, t, angular_cmd, armed):
        """Returns None while we're not in control. Once the sequence starts, returns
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
            if armed:
                self.watch(frame, t, dt, angular_cmd)
            return None
        if self.state == 'SETTLE':
            return self.do_settle(t)
        if self.state == 'FORWARD':
            return self.do_forward(t)
        if self.state == 'TURN_LEFT':
            return self.do_turn_left(t)
        if self.state == 'HOLD':
            return self.do_hold(frame, t)
        if self.state == 'RETURN':
            return self.do_return(t)
        return None

    # ---------------- Watching for the turn, then a board ----------------
    def watch(self, frame, t, dt, angular_cmd):
        self.heading += angular_cmd * dt
        self.history.append((t, self.heading))
        while self.history and (t - self.history[0][0]) > TURN_WINDOW:
            self.history.popleft()

        # Step 1: wait for the right turn
        if self.turn_seen_at is None:
            change = self.heading - self.history[0][1]     # negative = turned right
            if change < -math.radians(RIGHT_TURN_DEG):
                self.turn_seen_at = t
                self.history.clear()
                self.log('Right turn detected, looking for a board')
            return

        # Step 3: a board in view means we start the sequence
        banner, board = extract_banner(frame, TRIGGER_MIN_AREA, min_aspect=0.3)
        if banner is not None:
            self.log('Board seen after the turn, starting third board sequence')
            self.state = 'SETTLE'
            self.t_mark = t
        elif t - self.turn_seen_at > BOARD_LOOK_TIME:
            # Fallback: the big turn happened but no board showed up. Stop watching; the controller treats a finished
            # tracker as "third board done" and starts the roundabout approach (result stays None, nothing submitted).
            self.log('No board seen after the big turn, giving up on the board and moving on')
            self.shut_down()

    # ---------------- The sequence ----------------
    def do_settle(self, t):
        if t - self.t_mark >= SETTLE_TIME:
            self.state = 'FORWARD'
            self.t_mark = t
        return (0.0, 0.0)

    def do_forward(self, t):
        if t - self.t_mark >= FORWARD_TIME:
            self.state = 'TURN_LEFT'
            self.t_mark = t
            return (0.0, 0.0)
        return (FORWARD_SPEED, 0.0)

    def left_turn_time(self):
        return math.radians(LEFT_TURN_DEG) / TURN_SPEED

    def do_turn_left(self, t):
        if t - self.t_mark >= self.left_turn_time():
            self.state = 'HOLD'
            self.t_mark = t
            return (0.0, 0.0)
        return (0.0, TURN_SPEED)             # positive = turn left

    def do_hold(self, frame, t):
        banner, board = extract_banner(frame, SCAN_MIN_AREA, min_aspect=0.8)
        reading = None
        if banner is not None:
            reading = self.reader.read(banner)
            self.voter.add(reading, t)
        describe_board('3rd board', banner, board, SCAN_MIN_AREA, reading, t)

        if t - self.t_mark >= HOLD_TIME:
            self.result = self.voter.best()
            self.log(f'Third board result: {self.result}')
            self.state = 'RETURN'
            self.t_mark = t

        import cv2
        from .board_detector import find_blue_frame_mask
        mask = find_blue_frame_mask(frame)
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            a = cv2.contourArea(c)
            if a > 100:
                x, y, w, h = cv2.boundingRect(c)
                ap = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
                print(f'blob area={a:.0f} aspect={w/h:.2f} rect={a/(w*h):.2f} corners={len(ap)} convex={cv2.isContourConvex(ap)} at x={x} y={y} w={w} h={h}')
        cv2.imwrite('/tmp/frame.png', frame)
        cv2.imwrite('/tmp/mask.png', mask)
        return (0.0, 0.0)

    def do_return(self, t):
        if t - self.t_mark >= self.left_turn_time():   # turn right for as long as we turned left
            self.shut_down()
            return (0.0, 0.0)
        return (0.0, -TURN_SPEED)

    # ---------------- Shutdown ----------------
    def shut_down(self):
        self.state = 'DONE'
        self.finished = True
        self.history.clear()
        self.log('Third board tracker finished')