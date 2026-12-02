import cv2
import numpy as np


class DirtFollower:
    """Dirt driving: go straight unless a line is in the way.

    1. Warp the camera image to a top-down view, so lines have about the same width
       near and far.
    2. Mask the lines there.
    3. Remember line points for a while, because they drop out of the camera's view
       before the robot reaches them.
    4. Try several arcs. Take straight if it is clear, otherwise the gentlest clear one.

    Same step() interface as LaneFollower.
    """

    def __init__(self):
        # ---- Camera model (from the URDF) ----
        self.focal = 360 / np.tan(np.radians(30))   # pixels, 720 wide, 60 deg FOV
        self.cam_height = 0.095     # m
        self.cam_ahead = 0.15       # m, camera distance ahead of the wheel axle

        # ---- Top-down view: area of ground it covers (m, measured from the camera) ----
        self.x_half = 0.6
        self.z_near = 0.30
        self.z_far = 1.00
        self.ppm = 200              # top-down pixels per metre

        # ---- Line mask ----
        self.lower = np.array([10, 15, 110])
        self.upper = np.array([45, 100, 255])
        self.contrast = 16          # how much a line must stand out from nearby ground
        self.blur_size = 31         # neighbourhood (top-down pixels)
        self.min_length = 0.30      # m, shorter blobs are treated as gravel

        # ---- Path choice ----
        # Curvatures in 1/m, positive = right. Listed from most to least preferred:
        # straight, then right turns, then left turns (right first suits the first corner).
        self.curvatures = [0.0, 0.7, 1.5, 2.5, 4.0, -0.7, -1.5, -2.5, -4.0]
        self.half_width = 0.11      # m, half the robot width including a small margin
        self.lookahead = 0.65       # m, an arc is "clear" if no line is within this distance
        self.min_hits = 6           # line points needed to call an arc blocked
        self.side_margin = 0.10     # m, go left only if it has this much more room in total
        self.switch_margin = 0.15   # m, change sides only if the other is this much better
        self.memory_time = 6.0      # s, how long line points are remembered

        # ---- Speed ----
        self.speed = 0.30           # commanded linear.x (m/s)
        self.speed_scale = 0.4      # real speed / commanded speed (from the URDF, check it)
        self.max_turn = 2.0         # rad/s

        # Homography: camera image -> top-down view
        ground = [(-self.x_half, self.z_far), (self.x_half, self.z_far),
                  (self.x_half, self.z_near), (-self.x_half, self.z_near)]
        src = np.float32([(359.5 + self.focal * x / z,
                           240 + self.focal * self.cam_height / z) for x, z in ground])
        self.bev_w = int(2 * self.x_half * self.ppm)
        self.bev_h = int((self.z_far - self.z_near) * self.ppm)
        dst = np.float32([(0, 0), (self.bev_w, 0), (self.bev_w, self.bev_h), (0, self.bev_h)])
        self.H = cv2.getPerspectiveTransform(src, dst)
        # Pixels of the top-down view that the camera can really see (edges trimmed)
        seen = cv2.warpPerspective(np.full((480, 720), 255, np.uint8), self.H,
                                   (self.bev_w, self.bev_h), flags=cv2.INTER_NEAREST)
        self.valid = cv2.erode(seen, np.ones((7, 7), np.uint8),
                               borderType=cv2.BORDER_REPLICATE) > 0
        # Remembered points are only replaced well inside the view. Near the bottom edge
        # they are kept, so a line is not forgotten as it slides out of sight.
        self.refresh = self.valid.copy()
        self.refresh[-20:] = False

        self.net_turn = 0.0
        self.first_right_done = False

        self.reset()

    def reset(self):
        """Call this when switching onto the dirt."""
        self.memory = np.empty((0, 3))      # columns: forward, right (m from axle), time seen
        self.prev_t = None
        self.last_cmd = (0.0, 0.0)
        self.curve = 0.0
        self.side = 0               # +1 turning right, -1 turning left, 0 neither

    def line_mask(self, frame):
        """Top-down line mask: 255 = line."""
        size = (self.bev_w, self.bev_h)
        bev = cv2.warpPerspective(frame, self.H, size, borderMode=cv2.BORDER_REPLICATE)
        hsv = cv2.cvtColor(cv2.GaussianBlur(bev, (3, 3), 0), cv2.COLOR_BGR2HSV)
        score = hsv[..., 2].astype(np.float32) - 0.5 * hsv[..., 1]
        stands_out = score - cv2.blur(score, (self.blur_size, self.blur_size)) > self.contrast
        colour = cv2.inRange(hsv, self.lower, self.upper) > 0
        mask = np.where(stands_out & colour & self.valid, 255, 0).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        keep = np.zeros(count, bool)
        for i in range(1, count):
            pts = np.column_stack(np.nonzero(labels == i)).astype(np.float32)
            (_, _), (a, b), _ = cv2.minAreaRect(pts)      # length even if diagonal
            keep[i] = max(a, b) >= self.min_length * self.ppm
        return np.where(keep[labels], 255, 0).astype(np.uint8)

    def update_memory(self, mask, t):
        """Move old line points by how far the robot has driven, then add new ones."""
        dt = 0.0 if self.prev_t is None else t - self.prev_t
        self.prev_t = t
        if dt < 0 or dt > 1.0:
            self.memory = self.memory[:0]
            dt = 0.0
            self.net_turn += self.last_cmd[1] * dt      # negative = turned right
        if self.net_turn <= np.radians(-60):
            self.first_right_done = True
        if dt > 0 and len(self.memory):
            v = self.last_cmd[0] * self.speed_scale
            turn = -self.last_cmd[1] * dt           # heading change, positive = right
            fwd = self.memory[:, 0] - v * dt
            right = self.memory[:, 1]
            c, s = np.cos(turn), np.sin(turn)
            self.memory[:, 0], self.memory[:, 1] = c * fwd + s * right, -s * fwd + c * right
            self.memory = self.memory[t - self.memory[:, 2] < self.memory_time]

        # Ground the camera can see now is replaced by the new measurement
        if len(self.memory):
            col = ((self.memory[:, 1] + self.x_half) * self.ppm).astype(int)
            row = ((self.z_far - (self.memory[:, 0] - self.cam_ahead)) * self.ppm).astype(int)
            inside = (col >= 0) & (col < self.bev_w) & (row >= 0) & (row < self.bev_h)
            visible = np.zeros(len(self.memory), bool)
            visible[inside] = self.refresh[row[inside], col[inside]]
            self.memory = self.memory[~visible]

        rows, cols = np.nonzero(mask[::3, ::3])     # every 3rd pixel is plenty
        right = cols * 3 / self.ppm - self.x_half
        fwd = self.z_far - rows * 3 / self.ppm + self.cam_ahead
        new = np.column_stack([fwd, right, np.full(len(fwd), t)])
        memory = np.vstack([new, self.memory])
        # Keep one point per 2 cm square (the newest), so the memory stays small
        _, first = np.unique(np.round(memory[:, :2] / 0.02), axis=0, return_index=True)
        self.memory = memory[first]

    def clearance(self, k):
        """Distance (m) the robot can follow the arc with curvature k before a line."""
        s = np.arange(0.05, self.lookahead + 0.001, 0.02)
        if k == 0:
            path = np.column_stack([s, np.zeros_like(s)])
        else:
            path = np.column_stack([np.sin(k * s) / k, (1 - np.cos(k * s)) / k])
        if not len(self.memory):
            return self.lookahead
        diff = self.memory[None, :, :2] - path[:, None, :]
        hits = ((diff ** 2).sum(axis=2) < self.half_width ** 2).sum(axis=1)
        blocked = np.nonzero(hits >= self.min_hits)[0]
        return s[blocked[0]] if len(blocked) else self.lookahead

    def choose_curve(self, clear):
        """Straight if clear. Otherwise pick the roomier side and stick with it."""
        room = dict(zip(self.curvatures, clear))
        full = self.lookahead - 0.021
        if room[0.0] >= full:
            self.side = 0
            return 0.0

        right = [k for k in self.curvatures if k > 0]       # gentlest first
        left = [-k for k in right]
        if self.side == 0:
            difference = sum(room[k] for k in right) - sum(room[k] for k in left)
            self.side = 1 if difference >= -self.side_margin else -1

        arcs = right if self.side > 0 else left
        for k in arcs:
            if room[k] >= full:
                return k
        best = max(arcs, key=room.get)
        other = max(left if self.side > 0 else right, key=room.get)
        if room[other] > room[best] + self.switch_margin:   # chosen side is a dead end
            self.side = -self.side
            return other
        return best

    def step(self, frame, t):
        """frame: BGR image, t: time in seconds. Returns (linear_x, angular_z, debug_image)."""
        mask = self.line_mask(frame)
        self.update_memory(mask, t)
        clear = [self.clearance(k) for k in self.curvatures]

        best = self.choose_curve(clear)
        self.curve = best

        linear = self.speed
        # turn rate = curvature x real speed. Positive angular.z is LEFT.
        angular = float(np.clip(-best * linear * self.speed_scale, -self.max_turn, self.max_turn))
        self.last_cmd = (linear, angular)
        return linear, angular, self.draw_debug(frame, mask, best, angular)

    def draw_debug(self, frame, mask, best, angular):
        """Left: camera. Right: top-down view with red lines and the chosen path in yellow."""
        size = (self.bev_w, self.bev_h)
        bev = cv2.warpPerspective(frame, self.H, size)
        bev[mask > 0] = (0, 0, 255)
        # Extend downward to show the blind area and remembered points
        extra = int((self.z_near + self.cam_ahead) * self.ppm)
        view = cv2.copyMakeBorder(bev, 0, extra, 0, 0, cv2.BORDER_CONSTANT)

        def pixel(fwd, right):
            return (int((right + self.x_half) * self.ppm),
                    int((self.z_far + self.cam_ahead - fwd) * self.ppm))

        for fwd, right, _ in self.memory:
            if fwd - self.cam_ahead < self.z_near:
                cv2.circle(view, pixel(fwd, right), 1, (0, 140, 255), -1)
        s = np.linspace(0, self.lookahead, 25)
        pts = [pixel(a, 0) if best == 0 else
               pixel(np.sin(best * a) / best, (1 - np.cos(best * a)) / best) for a in s]
        cv2.polylines(view, [np.array(pts, np.int32)], False, (0, 255, 255), 2)

        view = cv2.resize(view, (int(view.shape[1] * 480 / view.shape[0]), 480))
        out = np.hstack([frame, view])
        text = f'curve {best:+.1f}  ang {angular:+.2f}'
        cv2.putText(out, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        return out