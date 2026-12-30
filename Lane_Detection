import cv2
import numpy as np
from scipy.interpolate import splprep, splev

TOPHAT_WIDTH = 41
TOPHAT_THRESH = 25 #was 40

def lane_mask(img):
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    hls = cv2.cvtColor(blur, cv2.COLOR_BGR2HLS)     # Picamera2 "RGB888" frames are actually BGR
    l_channel = hls[:, :, 1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (TOPHAT_WIDTH, 1))  # wide and flat: kills anything wider than a lane
    tophat = cv2.morphologyEx(l_channel, cv2.MORPH_TOPHAT, kernel)
    mask = np.zeros_like(l_channel, dtype=np.uint8)
    mask[tophat >= TOPHAT_THRESH] = 255
    return mask

sobel = lane_mask

#https://www.hackster.io/kemfic/simple-lane-detection-c3db2f#toc-3--region-of-interest-5
def roi(img):
    x = int(img.shape[1])
    y = int(img.shape[0])
    shape = np.array([[int(0), int(y)], [int(x), int(y)], [int(0.7*x), int(0.7*y)], [int(0.3*x), int(0.7*y)]])
    #define a numpy array with the dimensions of img, but comprised of zeros
    mask = np.zeros_like(img)
    #Uses 3 channels or 1 channel for color depending on input image
    if len(img.shape) > 2:
        channel_count = img.shape[2]
        ignore_mask_color = (255,) * channel_count
    else:
        ignore_mask_color = 255
    #creates a polygon with the mask color
    cv2.fillPoly(mask, np.int32([shape]), ignore_mask_color)
    #returns the image only where the mask pixels are not zero
    masked_image = cv2.bitwise_and(img, mask)
    return masked_image

def morph (img):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, k) #the image should be binary
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k)
    return closed

def connected_components(img):
    min_area = 40
    max_area = 15000
    min_aspect = 0.45
    output = cv2.connectedComponentsWithStats(img, connectivity=8) #8 treats diagonally connected components as adjacent
    (numLabels, labels, stats, centroids) = output
    #label = pixel IDs for the entire image
    keep = []
    for label in range(1, numLabels):  # label 0 is background
        x, y, w, h, area = stats[label]
        if area < min_area or area > max_area:
            continue
        aspect = h / float(w + 1e-6) #prevents division by 0 error
        if aspect < min_aspect:
            continue
        keep.append(label)
    #print ("Successful connected_components") #for testing
    return keep, labels, stats, centroids

def kept_mask(keep, labels):
    return (np.isin(labels, keep).astype(np.uint8)) * 255

def get_lanes (keep, labels, img_shape):
    spaces = 30
    horizontal_cutoff_ratio = 0.6 #ignore top 60% [top to bottom]
    h, w = img_shape[:2]
    horizontal_cutoff = int (h * horizontal_cutoff_ratio)
    center_x = w/2.0
    mask = np.isin (labels, keep) #boolean mask
    y, x = np.where(mask)
    valid = y >= horizontal_cutoff
    y, x = y[valid], x[valid]
    left_pts, right_pts = [], []
    if len(y) == 0:
        print ("Error. Kept labels is empty")
        return np.array(left_pts), np.array(right_pts)

    bands = np.linspace(horizontal_cutoff, h, spaces + 1) #30 spaces
    for i in range(spaces):
        band_lo, band_hi = bands[i], bands[i + 1]
        in_band = (y >= band_lo) & (y < band_hi) #boolean array
        if not np.any(in_band):
            continue
        band_xs, band_ys = x[in_band], y[in_band]
        left_side = band_xs < center_x
        right_side = ~left_side

        if np.any(left_side):
            left_pts.append((np.mean(band_xs[left_side]), np.mean(band_ys[left_side]))) #one single representative point
        if np.any(right_side):
            right_pts.append((np.mean(band_xs[right_side]), np.mean(band_ys[right_side])))
    #print ("Successful get_Lanes") #for testing purpose

    return np.array(left_pts), np.array(right_pts)

def spline (pts):
    if pts is None or len(pts) < 4:
        return None
    x = pts [:, 0]
    y = pts [:, 1]
    order = np.argsort(y) #ascending order, spline works best in sequence
    x, y = x[order], y[order]
    try:
        tck = splprep([x, y], s= 14, k= 3)[0] #takes only tck, not u
    except Exception:
        return None
    x_pts, y_pts = splev(np.linspace(0, 1, 60), tck) #u is a "percentage" btwn 0 and 1
    #print("Successful spline") #for testing purpose
    return np.stack([x_pts, y_pts], axis=1).astype(np.int32)


def draw_lanes (right_pts, left_pts, img, morphed_img):
    output_img = img.copy()
    color = (255, 0, 0) #blue
    thickness = 7
    spline_canvas = np.zeros_like(output_img)
    if left_pts is not None and len(left_pts) > 0:
        cv2.polylines(spline_canvas, [left_pts.reshape((-1, 1, 2))], isClosed=False, color=color, thickness=thickness)
    else:
        print ("Error: No left points from spline")

    if right_pts is not None and len(right_pts) > 0:
        cv2.polylines(spline_canvas, [right_pts.reshape((-1, 1, 2))], isClosed=False, color=color, thickness=thickness)
    else:
        print("Error: No right points from spline")

    if morphed_img is None:
        return output_img

    if len(morphed_img.shape) == 3: #3 color channels
        morphed_gray = cv2.cvtColor(morphed_img, cv2.COLOR_BGR2GRAY)
    else:
        morphed_gray = morphed_img

    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    paint = cv2.dilate(morphed_gray, grow) > 0
    line = spline_canvas.any(axis=2)
    sel = paint & line
    output_img[sel] = spline_canvas[sel]
    return output_img

def detect_lanes(frame):
    binary = lane_mask(frame)
    r = roi(binary)
    m = morph(r)
    keep, labels, stats, centroids = connected_components(m)
    kept = kept_mask(keep, labels)
    left_pts, right_pts = get_lanes(keep, labels, frame.shape)
    return spline(left_pts), spline(right_pts), kept
