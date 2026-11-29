import cv2
import numpy as np


def split_merged_boxes(boxes):
    """Split boxes that are several characters wide into equal slices.
    Boxes must already be sorted left to right and be in a single row."""
    if len(boxes) < 3:
        return boxes   # too few boxes to estimate the character spacing

    # Pitch = typical distance between the left edges of neighbouring boxes (character contour boxes, not crops)
    # recall bx[0] is the x value
    left_edges = [bx[0] for bx in boxes]
    diffs = np.diff(left_edges)
    middle_pitch = np.median(diffs)

    new_boxes = []
    for (x, y, w, h) in boxes:
        if w > 1.15 * middle_pitch:
            half = w // 2
            new_boxes.append((x, y, half, h))
            new_boxes.append((x + half, y, w - half, h))
        else:
            new_boxes.append((x, y, w, h))
    return new_boxes

def segment_characters(img, label, isTraining = True, size=64, pad=4):
    """Split a clue board image into individual character images using contours.
    Returns {index: {'image': size x size mask, 'letter': char}}, or None if the
    number of contours doesn't match the label (so you never train on a bad label)."""
    if isTraining:
      chars = label.replace(' ', '')  # remove any spaces if present
    else:
      chars = 'longcharactertexttoreplacelabel'
    # 1. Text mask: the text is pure blue in BGR, so use blue minus the average of green and red
    b, g, r = [channel.astype(np.int16) for channel in cv2.split(img)]  # split each channel and convert from 8 bit to 16 bit
    diff = np.clip(b - (g + r) // 2, 0, 255).astype(np.uint8)   # text that isn't more blue and (red green average) gets clamped (black)
    diff = cv2.GaussianBlur(diff, (3, 3), 0)            # damp the noise

    # ADJUSTMENT MADE: CHANGE THRESHOLD OF MASK TO BE STRICTER SO CHARACTERS DONT BLUR
    # Otsu tells us where it would put the cutoff (the first value it returns)
    otsu_value, _ = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Move the cutoff up toward the strongest blue in this image
    strongest = diff.max()
    strictness = 0.2     # 0 = same as Otsu, 1 = only the very strongest pixels
    strict_value = otsu_value + strictness * (strongest - otsu_value)

    # Keep only pixels above the stricter cutoff
    _, mask = cv2.threshold(diff, strict_value, 255, cv2.THRESH_BINARY)

    kernel = np.ones((2, 2), np.uint8)
    #mask = cv2.erode(mask, kernel, iterations=1) # remove specks by downscaling, then upscaling image

    # 2. Outer contours -> bounding boxes (x, y, w, h)
    contours, contourHeirarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) # RETR_EXTERNAL: only outermost contours, C_A_S: keep only corners of straight lines (more memory efficient)
    boxes = [cv2.boundingRect(c) for c in contours] # turn list of contours into smallest possible (x, y, w, h) rectangle
    if not boxes:
        return None
    max_h = max(bx[3] for bx in boxes)  # find max height of any character
    boxes = [bx for bx in boxes if bx[3] > 0.5 * max_h]  # delete any character boxes less than half height of max height

    # 3. Keep only the value row (the lower line of text), removing the clue type line
    cy = sorted(y + h / 2 for x, y, w, h in boxes)  # create list of center y values for each box and sort it (low y values are at top)
    gaps = np.diff(cy) # subtract each element from the next, so here would give [0, ..., 0, ~150, 0, ..., 0]
    if len(gaps) and gaps.max() > 0.5 * max_h:
        split = cy[int(gaps.argmax())] + gaps.max() / 2   # cy[...] is the center of the final top row character box, so add half the gap to the next row
        boxes = [bx for bx in boxes if bx[1] + bx[3] / 2 > split] # only keep boxes below (bigger y than) the split

    # 4. Left to right, and check the count
    boxes.sort(key=lambda bx: bx[0])  # sort the boxes by the result of the lambda function, the x value, so from left to right
    boxes = split_merged_boxes(boxes)
    if (isTraining): # if predicting, we don't know how many characters
      if len(boxes) != len(chars):  # make sure we got exactly the right number of character images
          return None

    # 5. Crop each character, pad to a square, resize to a fixed size
    out = {}
    for counter, ((x, y, w, h), ch) in enumerate(zip(boxes, chars)):  # for every box and character
        squareSize = max(w, h) + 2 * pad # width/height of a square canvas with pad on each side
        squareCanvas = np.zeros((squareSize, squareSize), np.uint8)
        oy, ox = (squareSize - h) // 2, (squareSize - w) // 2 # finding top left corner to start drawing mask on top of
        squareCanvas[oy:oy + h, ox:ox + w] = mask[y:y + h, x:x + w]
        out[counter] = {'image': cv2.resize(squareCanvas, (size, size), interpolation=cv2.INTER_AREA),
                  'letter': ch}
    return out