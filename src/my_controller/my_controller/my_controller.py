import subprocess

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge

from .lane_follower import LaneFollower
from .driving_state_machine import DrivingStateMachine
from .detectors import isCrosswalkAhead
from .board_detector import extract_banner
from .char_reader import CharReader
from .board_voter import BoardVoter
from .second_board_tracker import SecondBoardTracker  
from .third_board_tracker import ThirdBoardTracker
from .dirt_follower import DirtFollower
from .dirt_board_tracker import DirtBoardTracker

# ---------------- Competition settings ----------------
TEAM = 'AandA'             # max 8 characters, no spaces
PASSWORD = 'password'      # max 8 characters, no spaces

START_DELAY = 2.0          # sim seconds after startup before the timer starts (needs at least 1)
ROUND_LENGTH = 230.0       # stop the timer after this many sim seconds (round is 4 minutes)
NUM_CLUES = 8

MIN_BOARD_AREA = 10000     # smallest board (pixels) worth reading
BOARD_TIMEOUT = 3.0        # seconds without a board before its vote is submitted

# Clue number the fourth board (the one read after the roundabout) is submitted under: 4 = WEAPON.
FOURTH_BOARD_CLUE_ID = 4

# Clue number the fifth board (the MOTIVE board read after the teleport) is submitted under, whatever was submitted before.
# The scorer numbers clues by their row in clues.csv: 1 SIZE, 2 CRIME, 3 PLACE, 4 WEAPON, 5 VICTIM, 6 TIME, 7 MOTIVE, 8 BANDIT.
FIFTH_BOARD_CLUE_ID = 7


SHOW_DEBUG = True          # show the debug video window

class MyController(Node):
    def __init__(self):
        super().__init__('my_controller')

        # Publishers and the camera subscription
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.score_pub = self.create_publisher(String, '/score_tracker', 1)
        self.create_subscription(Image, '/camera/image_raw',
                                 self.image_callback, qos_profile_sensor_data)

        # Vision tools (loading the CNN takes a few seconds, so this happens before the clock starts)
        self.bridge = CvBridge()
        self.follower = LaneFollower()
        # Decision layer: crosswalk, pedestrian, truck and roundabout logic. Shares the lane follower so the
        # pid.reset() calls after the board trackers hand control back also reset it.
        self.reader = CharReader()
        self.sm = DrivingStateMachine(crosswalk_detector=isCrosswalkAhead, nHits=4,
                                      follower=self.follower, reader=self.reader)
        
        self.voter = BoardVoter(timeout=BOARD_TIMEOUT)

        # Camera bookkeeping
        self.latest_msg = None
        self.frame_count = 0
        self.last_processed = 0

        # Run state
        self.state = 'WAIT'            # WAIT -> DRIVE -> FINISH -> DONE
        self.t_mark = 0.0
        self.run_start = 0.0
        self.submitted = {}            # clue_id -> value we sent
        self.last_reading = ''

        # Second board turn tracker system
        self.tracker = SecondBoardTracker(self.reader, log=self.get_logger().info)
        self.tracker_handled = False
        self.last_angular = 0.0

        # Third board turn tracker
        self.tracker3 = ThirdBoardTracker(self.reader, log=self.get_logger().info)
        self.tracker3_handled = False

        # Dirt PID system
        self.dirt = DirtFollower()
        self.dirt_tracker = DirtBoardTracker(self.reader, log=self.get_logger().info)
        self.dirt_tracker_handled = False
        self.on_dirt = False    # for testing from the dirt; False for a full run

        self.t0 = self.get_clock().now()
        self.timer = self.create_timer(0.1, self.tick)

    # ---------------- Small helpers ----------------
    def image_callback(self, msg):
        # Just store it. Converting every frame would waste time.
        self.latest_msg = msg
        self.frame_count += 1

    def elapsed(self):
        # How much time has passed since timer started
        return (self.get_clock().now() - self.t0).nanoseconds * 1e-9

    def send_score(self, plate, guess):
        msg = String()
        msg.data = f'{TEAM},{PASSWORD},{plate},{guess}'
        self.score_pub.publish(msg)

    def stop_robot(self):
        self.cmd_pub.publish(Twist())

    def teleport(self, xlocation, ylocation, angle, zlocation=0):
        """Development only: not for the competition run."""
        TELEPORT = '/home/fizzer/2026_competition_ws/src/tools/data_collection/teleport.sh'
        cmd = ['bash', TELEPORT, str(xlocation), str(ylocation), str(angle), str(zlocation)]
        self.teleport_proc = subprocess.Popen(cmd)

    # ---------------- State machine logic ----------------
    def tick(self):
        t = self.elapsed()
        if self.state == 'WAIT':
            self.do_wait(t)
        elif self.state == 'DRIVE':
            self.do_drive(t)
        elif self.state == 'FINISH':
            self.do_finish(t)

    def do_wait(self, t):
        if t > START_DELAY:
            self.send_score(0, 'NA')               # starts the competition timer
            self.run_start = t
            self.follower.pid.reset()
            self.state = 'DRIVE'
            self.get_logger().info('Timer started')

    def do_drive(self, t):
        # Done? (all clues submitted, or out of time)
        if len(self.submitted) >= NUM_CLUES or (t - self.run_start) > ROUND_LENGTH:
            self.submit_best()                     # don't lose a board we were still voting on
            self.state = 'FINISH'
            self.t_mark = t
            return

        # Only work on a new camera frame
        if self.latest_msg is None or self.frame_count == self.last_processed:
            return
        self.last_processed = self.frame_count
        frame = self.bridge.imgmsg_to_cv2(self.latest_msg, 'bgr8')

        if self.on_dirt:
            self.do_dirt(frame, t)
            return

        override = self.tracker.step(frame, t, self.last_angular)

        if self.sm.fourthResult:
            self.submit_value(self.sm.fourthResult, clue_id=FOURTH_BOARD_CLUE_ID)
            self.sm.fourthResult = None

        if self.sm.fifthResult:
            self.submit_value(self.sm.fifthResult, clue_id=FIFTH_BOARD_CLUE_ID)
            self.sm.fifthResult = None

        # third tracker starts watching for the big right turn once the second-board scan (started by right turn #2) is over,
        # not after N submissions: a missed board shifts the submission count and the big turn went by before it reached 2
        armed = self.tracker.finished
        override3 = self.tracker3.step(frame, t, self.last_angular, armed)

        # the big right turn alone is enough to arm the roundabout approach, whether or not the board is then seen/read
        if self.tracker3.turn_seen_at is not None:
            self.sm.onThirdBoardRead(t)          # only the first call counts

        if self.tracker3.finished and not self.tracker3_handled:
            self.tracker3_handled = True
            self.follower.pid.reset()
            self.sm.onThirdBoardRead(t)          # starts the timed approach to the roundabout
            if self.tracker3.result:
                self.submit_value(self.tracker3.result)

        if override3 is not None:
            cmd = Twist()
            cmd.linear.x = override3[0]
            cmd.angular.z = override3[1]
            self.cmd_pub.publish(cmd)
            self.show_debug(frame)
            return

        # Scan just ended: take control back and submit what it read
        if self.tracker.finished and not self.tracker_handled:
            self.tracker_handled = True
            self.follower.pid.reset()
            if self.tracker.result:
                self.submit_value(self.tracker.result)

        # While the scan is running, it drives
        if override is not None:
            cmd = Twist()
            cmd.linear.x = override[0]
            cmd.angular.z = override[1]
            self.cmd_pub.publish(cmd)
            self.show_debug(frame)
            return
        
        debug = self.drive(frame, t)
        self.look_for_board(frame, t, debug)
        if self.voter.is_finished(t):
            self.submit_best()
        self.show_debug(debug)

    def do_dirt(self, frame, t):
        override = self.dirt_tracker.step(frame, t, self.last_angular)

        if self.dirt_tracker.finished and not self.dirt_tracker_handled:
            self.dirt_tracker_handled = True
            self.dirt.reset()          # old line memory is wrong after the spin
            self.last_angular = 0.0
            if self.dirt_tracker.result:
                self.submit_value(self.dirt_tracker.result)

        if override is not None:
            cmd = Twist()
            cmd.linear.x, cmd.angular.z = float(override[0]), float(override[1])
            self.cmd_pub.publish(cmd)
            self.show_debug(frame)
            return

        linear, angular, debug = self.dirt.step(frame, t)
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = float(linear), float(angular)
        self.cmd_pub.publish(cmd)
        self.last_angular = angular
        self.look_for_board(frame, t, debug)
        if self.voter.is_finished(t):
            self.submit_best()
        self.show_debug(debug)

    def do_finish(self, t):
        self.stop_robot()
        if t - self.t_mark > 1.0:
            self.send_score(-1, 'NA')              # stops the competition timer
            self.state = 'DONE'
            self.timer.cancel()
            self.get_logger().info(f'Run finished. Submitted: {self.submitted}')

    # ---------------- Steps inside DRIVE ----------------
    def drive(self, frame, t):
        linear, angular = self.sm.step(frame, t)        # lane following, crosswalk, truck/roundabout decisions
        debug = self.sm.lastDebug if self.sm.lastDebug is not None else frame.copy()
        cmd = Twist()
        cmd.linear.x = linear
        cmd.angular.z = angular
        self.cmd_pub.publish(cmd)
        self.last_angular = angular
        return debug

    def look_for_board(self, frame, t, debug):
        banner, board = extract_banner(frame, MIN_BOARD_AREA)

        if SHOW_DEBUG and board is not None:
            x, y, w, h = board['bbox']
            cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(debug, self.last_reading, (x, max(15, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if banner is None:
            return                                  # no board big and clean enough to read

        value = self.reader.read(banner)
        self.voter.add(value, t)
        if value is not None:
            self.last_reading = value


    def submit_best(self):
        if self.voter.last_seen is None:
            return
        value = self.voter.best()
        read_time = self.voter.last_seen            # when the board was last in view (the voter only submits ~3 s later)
        self.voter.reset()
        if value is None:
            self.get_logger().info('Board left view, too few readings to submit')
            return
        self.submit_value(value, read_time)

    def submit_value(self, value, read_time=None, clue_id=None):
        # normally the next clue number in submission order; clue_id overrides it (used for the fifth board)
        if clue_id is None:
            clue_id = len(self.submitted) + 1
            if not self.sm.roundaboutDone:
                clue_id = min(clue_id, 3)       # before the roundabout, nothing can be past board 3, so a new reading replaces clue 3
        if clue_id > NUM_CLUES:
            return
        if value in self.submitted.values():
            return
        self.send_score(clue_id, value)
        self.submitted[clue_id] = value
        if clue_id == 3:
            # third board read by any route (tracker or normal reader): start the timed approach to the roundabout
            self.sm.onThirdBoardRead(self.elapsed(), read_time)
        self.get_logger().info(f'Submitted clue {clue_id}: {value}')

    def show_debug(self, debug):
        if SHOW_DEBUG:
            cv2.imshow('lane', debug)
            cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = MyController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop_robot()
        except Exception:
            pass                                    # the ROS context may already be shut down
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()