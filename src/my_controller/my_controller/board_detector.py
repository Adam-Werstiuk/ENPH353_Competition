import cv2
import numpy as np

# Default detector settings (the original ones). Every function below takes these as optional arguments, so a board with a
# lighter/different blue or an odd viewing angle can use its own values without touching the others.
DEFAULT_LOWER_BLUE = (100, 120, 40)    # HSV lower bound (OpenCV hue 0-179: blue is about 120; saturation, value)
DEFAULT_UPPER_BLUE = (135, 255, 255)   # HSV upper bound
DEFAULT_MIN_ASPECT = 1.3               # smallest width/height ratio of the board's bounding box
DEFAULT_MAX_ASPECT = 2.2               # largest width/height ratio


def find_blue_frame_mask(img, lower_blue=DEFAULT_LOWER_BLUE, upper_blue=DEFAULT_UPPER_BLUE):
    """Return a binary mask (255 = blue frame pixels) from a BGR image. lower_blue/upper_blue are the HSV bounds."""
    # Convert to HSV, where colour is easier to filter
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Keep only strongly saturated blue pixels (OpenCV hue: 0-179, blue is about 120)
    mask = cv2.inRange(hsv, np.array(lower_blue), np.array(upper_blue))

    closeKernel = np.ones((5, 5), np.uint8)  # bigger kernel --> more strong effect
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, closeKernel) # fills/closes missing target pixels (e.g. a single black in a bunch of blue)

    # Remove small specks
    openKernel = np.ones((3, 3), np.uint8)  # bigger kernel --> more strong effect
    #mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, openKernel) # removes/opens missing target background pixels (e.g. a single blue in a bunch of black)

    return mask

def find_board_candidates(img, lower_blue=DEFAULT_LOWER_BLUE, upper_blue=DEFAULT_UPPER_BLUE,
                          min_aspect=DEFAULT_MIN_ASPECT, max_aspect=DEFAULT_MAX_ASPECT):

    mask = find_blue_frame_mask(img, lower_blue, upper_blue)

    contours, hierarchy = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,  # only contours not contained within other contours (removes text)
        cv2.CHAIN_APPROX_SIMPLE # store only endpoints
    )

    boards = []

    for contour in contours:

        # Get contour area and bounding rectangle
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)

        # A: Minimum size
        if area < 200 or w < 20 or h < 12:
            continue
        # B: Aspect ratio
        aspect_ratio = w / h

        if not (min_aspect <= aspect_ratio <= max_aspect):
            continue

        # C: Rectangularity
        rectangularity = area / (w * h)

        if rectangularity < 0.6:
            continue

        # D: Approximate contour with a polygon
        perimeter = cv2.arcLength(contour, True)

        approx = cv2.approxPolyDP(  # simplifies a complex contour into a simple polygon with just vertices
            contour,
            0.02 * perimeter,
            True
        )

        # Require exactly four corners
        if len(approx) != 4:
            continue

        # Require a convex polygon
        if not cv2.isContourConvex(approx):
            continue

        # This is a potential board!
        boards.append({
            "contour": contour,
            "corners": approx,
            "bbox": (x, y, w, h),
            "area": area,
            "aspect_ratio": aspect_ratio
        })

    # Sort largest to smallest
    boards.sort(
        key=lambda board: board["area"],
        reverse=True
    )

    return mask, boards

def order_corners(corners): # needed in order to know how to apply perspective transform
    """
    Orders four corners as:
    top-left, top-right, bottom-right, bottom-left.
    """

    pts = corners.reshape(4, 2)

    ordered = np.zeros((4, 2), dtype=np.float32)

    # Sum of coordinates: x + y
    s = pts.sum(axis=1)

    # Difference of coordinates: y - x
    diff = np.diff(pts, axis=1).flatten()

    ordered[0] = pts[np.argmin(s)]       # Top-left
    ordered[2] = pts[np.argmax(s)]       # Bottom-right
    ordered[1] = pts[np.argmin(diff)]    # Top-right
    ordered[3] = pts[np.argmax(diff)]    # Bottom-left

    return ordered

def warp_largest_board(img, boards, output_size=(600, 400)):
    """
    Finds the largest board candidate and perspective transforms it.

    Args:
        img: Original BGR image.
        boards: List of board candidates from find_board_candidates().
        output_size: (width, height) of output image.

    Returns:
        warped: Perspective-transformed board.
        largest: Selected board candidate.
    """

    # Check that at least one candidate exists
    if len(boards) == 0:
        return None, None

    # 1. Select candidate with largest contour area
    largest = max(boards, key=lambda board: board["area"])

    # 2. Extract and order its corners
    corners = largest["corners"]
    src_points = order_corners(corners)

    # 3. Define destination corners
    width, height = output_size

    dst_points = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)

    # 4. Calculate perspective transformation matrix
    M = cv2.getPerspectiveTransform(src_points, dst_points)

    # 5. Apply transformation
    warped = cv2.warpPerspective(
        img,
        M,
        (width, height)
    )

    return warped, largest

def crop_board_interior_gray(warped, inset=5):
    """Crop a rectified board image to the gray panel inside the blue frame."""
    # 1. Convert to HSV
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)

    # 2. Gray = any hue, low saturation, medium brightness
    lower_gray = np.array([0, 0, 90])
    upper_gray = np.array([179, 60, 230])
    gray_mask = cv2.inRange(hsv, lower_gray, upper_gray)

    # 3. Close small gaps so the panel is one solid region
    kernel = np.ones((5, 5), np.uint8)
    gray_mask = cv2.morphologyEx(gray_mask, cv2.MORPH_CLOSE, kernel)

    # 4. Outer contours only (the text and logo are holes inside the panel)
    contours, hierarchy = cv2.findContours(gray_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # 5. The panel is the largest gray region
    panel = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(panel)

    # 6. Shrink slightly so no blue frame pixels are left at the edges
    x1 = x + inset
    y1 = y + inset
    x2 = x + w - inset
    y2 = y + h - inset
    if x2 <= x1 or y2 <= y1:
        return None

    return warped[y1:y2, x1:x2]

BANNER_SIZE = (600, 400)

def extract_banner(img, min_area=10000, lower_blue=DEFAULT_LOWER_BLUE, upper_blue=DEFAULT_UPPER_BLUE,
                   min_aspect=DEFAULT_MIN_ASPECT, max_aspect=DEFAULT_MAX_ASPECT):
    """Frame in, (banner, board) out. banner is None when there is no readable board.
    lower_blue/upper_blue = HSV bounds of the blue frame; min_aspect/max_aspect = allowed width/height of the board."""
    mask, boards = find_board_candidates(img, lower_blue, upper_blue, min_aspect, max_aspect)
    if len(boards) == 0:
        return None, None

    board = boards[0]                      # already sorted, largest first
    if board["area"] < min_area:
        return None, board                 # seen, but too small to read

    warped, _ = warp_largest_board(img, boards)
    panel = crop_board_interior_gray(warped)
    if panel is None:
        return None, board

    banner = cv2.resize(panel, BANNER_SIZE, interpolation=cv2.INTER_CUBIC)
    return banner, board

_last_print = {}

def describe_board(tag, banner, board, min_area, reading, t, every=0.5):
    """Print what the board detector sees (at most once per `every` seconds per tag)."""
    if t - _last_print.get(tag, -1e9) < every:
        return
    _last_print[tag] = t
    if board is None:
        print(f'[{tag}] no blue board found in the frame')
    elif banner is None:
        print(f'[{tag}] board found, area={board["area"]:.0f} (needs {min_area}), '
              f'but it is too small or the interior crop failed')
    else:
        print(f'[{tag}] board found, area={board["area"]:.0f} (needs {min_area}), reading={reading!r}')