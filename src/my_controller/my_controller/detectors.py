# contains functions for detecting the crosswalk, the truck, and baby yoda 
import cv2
import rclpy
import time
import numpy as np
from cv_bridge import CvBridge


## ----------- crosswalk detection -------------

# Helper function
# using cv2.contourArea excludes stripes that are 1 pixel tall so we can't use that 
def pixel_area(c, shape):
    m = np.zeros(shape, np.uint8)
    cv2.drawContours(m, [c], -1, 255, thickness=cv2.FILLED)
    return cv2.countNonZero(m)

def crosswalkAngle(frame, thresholdLen=100, maxAspectRatio=1/3, maxSlope=20):
    """Signed tilt of the crosswalk stripes in the image, in degrees, or None if no stripe is found.
    0 = stripes perfectly horizontal. Positive = the stripes slope down to the right in the image (the right end is
    closer), which means the robot is yawed left of the crosswalk and must turn right. Averages the long thin red
    stripes, weighted by their length. Looser than isCrosswalkAhead so it still works while turning."""

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red_mask = (cv2.inRange(hsv, np.array([0, 120, 70]), np.array([10, 255, 255])) |
                cv2.inRange(hsv, np.array([170, 120, 70]), np.array([179, 255, 255])))
    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    angles, weights = [], []
    for c in contours:
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(c)      # tilted bounding box: long side / short side
        longSide, shortSide = max(rw, rh), min(rw, rh)
        if longSide < thresholdLen or shortSide > longSide * maxAspectRatio:
            continue                                     # not a long thin stripe
        vx, vy, _, _ = cv2.fitLine(c, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        if vx < 0:                                       # fitLine's direction can point either way: make it point right
            vx, vy = -vx, -vy
        angle = float(np.degrees(np.arctan2(vy, vx)))    # image y points down, so a positive angle slopes down to the right
        if abs(angle) <= maxSlope:
            angles.append(angle)
            weights.append(longSide)

    if not angles:
        return None
    return float(np.average(angles, weights=weights))


def isCrosswalkAhead(frame, thresholdLen=100, maxAspectRatio = 1/5, maxSlope = 10):  

    img = frame  # BGR numpy image (MyController.latest_frame is already converted)

    #convert to HSV for better colour processing
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)  

    #since red wraps around the HSV scale, we need to define lower and upper bounds for red (two ranges):
    # Lower red range (0 to 10)
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])

    # Upper red range (170 to 179)
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([179, 255, 255])

    # Create masks for both ranges and combine them
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(mask1, mask2)

    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) < 2:  # automatically skip if less than 2 strips detected
        return False

    # sort contours by num pixels, largest (closest) first
    contours = sorted(contours, key=lambda c: pixel_area(c, red_mask.shape), reverse=True)

    # keep only long thin strips 
    candidates = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w >= thresholdLen and h <= w * maxAspectRatio:
            candidates.append((c, (x, y, w, h)))

    # keep only the strips whose line of best fit is near-horizontal
    flatCandidates = []
    for c, rect in candidates:
        vx, vy, _, _ = cv2.fitLine(c, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        angle = abs(np.degrees(np.arctan2(vy, vx)))
        angle = min(angle, 180 - angle)  # fitLine's direction vector can point either way
        if angle <= maxSlope:
            flatCandidates.append(rect)

    if len(flatCandidates) < 2:  # need two near-horizontal strips
        return False

    #unpack the rectangle values from flatCandidates, taking the two largest only: 
    xClose, yClose, wClose, hClose = flatCandidates[0] 
    xFar, yFar, wFar, hFar = flatCandidates[1] 

    # validate that this is the crosswalk: the larger (closer) strip should have Xmax >= Xmax of the further strip
    # and yMax > yMax of the further strip (closer = lower in the image = larger y)
    xMaxClose, xMaxFar, yMaxClose, yMaxFar = xClose + wClose, xFar + wFar, yClose + hClose, yFar + hFar

    if (xMaxClose >= xMaxFar and yMaxClose > yMaxFar):
        return True

    return False 


# ----------- motion detection functions ---------------------------------
# frame pre-processing 
def preprocess(frame, kernelSize = 5):
    return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (kernelSize, kernelSize), 0)

def binarize(diff, thresh_val=50, kernelSize=9):
    _, bw = cv2.threshold(diff, thresh_val, 255, cv2.THRESH_BINARY)
    return cv2.GaussianBlur(bw, (kernelSize, kernelSize), 0)

# motion detection function. Only works if robot is stopped. --------------------------------
def motion_in_view(frame, prevFrame=None, minArea=100):             # (found, left-right position, size)

    found = False

    if prevFrame is None:
        return (found, None, None)

    gb = preprocess(frame) #apply Gaussian Blur to the current and previous frames 
    gb_prev = preprocess(prevFrame)
    diff = cv2.absdiff(gb_prev, gb)
    position, mask, area = motion_centroid(binarize(diff), minArea) # apply gb again and binarize before finding the centroid location 

    if position is not None: 

        found = True 
        return (found, position, area)

    else: 
        return (found, position, area) 

# centroid calculation/weighted centroid average identification 
def motion_centroid(absDiff, min_area=100):

    mask = cv2.dilate(absDiff, None, iterations=2)  # merge blobs
    # Mask is a binary image (a 2D array of 0s and 255s) where white pixels mark where 
    # motion was detected and black pixels mean no change

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # find the centroids and areas 
    centroids, areas = [], []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        M = cv2.moments(c)
        centroids.append((M["m10"] / M["m00"], M["m01"] / M["m00"]))
        areas.append(area)

    # find area-weighted average of centroids only if len(centroids) > 0
    if len(centroids) > 0:
        w = np.array(areas) / sum(areas)
        cx = sum(w[i] * centroids[i][0] for i in range(len(w)))
        cy = sum(w[i] * centroids[i][1] for i in range(len(w)))
        return (cx, cy), mask, sum(areas) #total area of (thresholded) motion detection 

    return None, mask, None


def resetPedestrianWait(state):
    # Forget what we saw at the last crosswalk.
    state.pedestrianSeenMoving = False
    state.pedestrianLastMotionTime = None
    state.pedestrianMotionStart = None    # when the current unbroken run of motion began
    state.pedestrianLastX = None          # where the pedestrian was last seen moving (0 = left edge of image, 1 = right edge)

def isCrosswalkClear(frame, prevFrame, state, t, stillSec=0.4, minArea=6000, leftFrac=None, minMotionSec=0.0, maxArea=25000):
    # True once the pedestrian has been seen moving and has then stayed still for stillSec seconds. Either side is fine.
    # If leftFrac is set (e.g. 0.5), it must also have stopped left of that fraction of the image width.
    # (It pauses ~2 s at each end of the crosswalk.) Only works if the robot is stopped.
    # The total moving area must be at least minArea and, if maxArea is given, less than maxArea (so a huge change in
    # the image, e.g. the whole scene shifting, is not mistaken for the pedestrian).

    found, position, area = motion_in_view(frame, prevFrame, minArea)
    if found and maxArea is not None and area >= maxArea:
        found = False                       # too much moving at once to be the pedestrian
    state.lastMotion = (found, position, area)       # kept for the debug print in the state machine

    if found:                               # pedestrian is moving right now: keep waiting
        # motion only counts as the pedestrian once it has lasted minMotionSec; a gap longer than stillSec starts a new run
        if state.pedestrianMotionStart is None or state.pedestrianLastMotionTime is None or t - state.pedestrianLastMotionTime > stillSec:
            state.pedestrianMotionStart = t
        if t - state.pedestrianMotionStart >= minMotionSec:
            state.pedestrianSeenMoving = True
        state.pedestrianLastMotionTime = t
        state.pedestrianLastX = position[0] / frame.shape[1]
        return False

    if not state.pedestrianSeenMoving:      # haven't seen it move yet: keep waiting
        return False

    if t - state.pedestrianLastMotionTime >= stillSec:    # it moved, and has now been still long enough: it has stopped
        if leftFrac is not None and state.pedestrianLastX is not None and state.pedestrianLastX >= leftFrac:
            return False                    # stopped on the right side: keep waiting until it has crossed to the left
        resetPedestrianWait(state)
        return True

    return False


## ----------- truck motion detection -------------

# helper functions ----------------------------

# calibration constants. The lap time comes from the truck's script (about 6.3 m loop at 0.5 m/s).
# The two "SEC_FROM" numbers are seconds until the truck reaches the robot's entry point
TRUCK_LAP_SEC = 12.7
TRUCK_SEC_FROM_RIGHT = 2.5 
TRUCK_SEC_FROM_LEFT = 8.0 + TRUCK_SEC_FROM_RIGHT #8.0 seconds is from when it initially appears in frame heading 
# around the far side until it exits the frame again. 


def isTruckNear(area, minAreaNear):
    return area is not None and area > minAreaNear


def truckTimeToEntry(position, frameWidth):
    """Estimated seconds until the truck reaches the robot's entry, from its left-right position in the image."""
    xFrac = position[0] / frameWidth                 
    return TRUCK_SEC_FROM_LEFT + (TRUCK_SEC_FROM_RIGHT - TRUCK_SEC_FROM_LEFT) * xFrac


def canGoBeforeTruckArrives(position, frameWidth, robotTime, bufferTimeSec):

    if robotTime is None:        
        return False
    return truckTimeToEntry(position, frameWidth) > robotTime + bufferTimeSec


# main function --------------------------------
def isRoundaboutOpen(frame, prevFrame, state, minAreaNear=8000, minAreaFar=100, robotTime=10, bufferTimeSec=2, goneFrames=5):

    # 3 possibilities:
    # 1) truck is not in frame --> wait
    # 2) truck is in frame and near the robot (area > minAreaNear): wait until truck exits the frame again, then go
    # 3) truck is in frame and on the far side (area > minAreaFar): go only if the time until the truck reaches
    #    the entry is greater than robotTime (the time the robot takes to circle) + bufferTimeSec

    found, position, area = motion_in_view(frame, prevFrame)
    state.lastMotion = (found, position, area)       # so the debug window can draw the centroid

    if not found:
        if state.truckWasNear:           # 2) it was close, and now looks gone...
            # ...but identical consecutive camera frames also give "no motion", so require goneFrames in a row
            state.truckGoneCount += 1
            if state.truckGoneCount >= goneFrames:
                state.truckWasNear = False
                state.truckGoneCount = 0
                return True              # it has really left the frame --> go
        return False                     # 1) haven't seen the truck --> wait

    state.truckGoneCount = 0             # motion seen again: restart the count

    if isTruckNear(area, minAreaNear):   # 2) Wait for truck to leave
        state.truckWasNear = True
        return False

    # 3) truck is far away: use timing. Do NOT clear truckWasNear here: a truck that was close and is now leaving the
    # frame also shrinks below minAreaNear for a few frames, which used to wipe the "it was near" memory so the go
    # signal never came. truckWasNear is only cleared when the go signal is returned (above).
    return canGoBeforeTruckArrives(position, frame.shape[1], robotTime, bufferTimeSec) 


# --- driving around the roundabout 
def leftBorderFraction(frame):
    # pre-process
    grayFrame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(grayFrame, 200, 255, cv2.THRESH_BINARY_INV)
    lines = cv2.bitwise_not(thresh)          # lines white (255), everything else 0

    # look at the left third of the image, in a band ahead of the robot
    h, w = lines.shape
    band = lines[int(0.6 * h):int(0.9 * h), :w // 3]

    # return the fraction of the region that is white line 
    return cv2.countNonZero(band) / band.size


def isLeftExitVisible(frame, gapFrac=0.02):
    # on the ring the outer border runs along the left, so the fraction is high.
    # at the exit the border breaks, so the fraction drops
    return leftBorderFraction(frame) < gapFrac

# --- approaching the roundabout entrance ("T" shape): turn left until the white border line is horizontal in the image
WHITE_THRESH = 200      # gray level above which a pixel counts as white line (same threshold as leftBorderFraction / CurbFollower)

def whiteLineInfo(frame, minLen=200, maxAspectRatio=1/4, maxSlope=25, topFrac=0.35, debug=None):
    """Finds the long thin, nearly flat white line(s) in the lower part of the image. Returns (angle, leftX):
      angle = signed tilt in degrees (0 = horizontal, positive = slopes down to the right, same as crosswalkAngle)
      leftX = x pixel of the left end of the leftmost such line (0 = left edge of the image)
    or (None, None) if no such line is visible. Lines steeper than maxSlope (e.g. the road's side lines) are ignored.
    topFrac = ignore the top part of the image (sky). If debug (a BGR image, drawn on in place) is given, the lines
    counted as 'flat' are drawn on it in green, with their left end marked by a yellow dot."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, white = cv2.threshold(gray, WHITE_THRESH, 255, cv2.THRESH_BINARY)
    white[:int(topFrac * white.shape[0]), :] = 0
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    angles, weights, leftXs = [], [], []
    for c in contours:
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(c)
        longSide, shortSide = max(rw, rh), min(rw, rh)
        if longSide < minLen or shortSide > longSide * maxAspectRatio:
            continue                                     # not a long thin line
        vx, vy, _, _ = cv2.fitLine(c, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        if vx < 0:                                       # fitLine's direction can point either way: make it point right
            vx, vy = -vx, -vy
        angle = float(np.degrees(np.arctan2(vy, vx)))
        if abs(angle) <= maxSlope:
            x0, y0, wb, hb = cv2.boundingRect(c)
            angles.append(angle)
            weights.append(longSide)
            leftXs.append(x0)
            if debug is not None:
                cv2.drawContours(debug, [c], -1, (0, 255, 0), 2)                    # the detected white line
                cv2.putText(debug, f"{angle:+.1f} deg", (x0, max(15, y0 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
                leftPt = c[c[:, 0, 0].argmin(), 0]                                  # the contour point furthest left
                cv2.circle(debug, (int(leftPt[0]), int(leftPt[1])), 6, (0, 255, 255), -1)

    if not angles:
        return None, None
    return float(np.average(angles, weights=weights)), int(min(leftXs))


def whiteLineAngle(frame, minLen=200, maxAspectRatio=1/4, maxSlope=25, topFrac=0.35, debug=None):
    """Just the tilt from whiteLineInfo (None if no flat white line is visible)."""
    return whiteLineInfo(frame, minLen, maxAspectRatio, maxSlope, topFrac, debug)[0]
