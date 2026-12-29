import cv2
from Lane_Detection import draw_lanes
from Object_Detection import plot_bboxes

def overlay (frame, results, right_pts, left_pts, morphed_img):
    output = frame.copy()
    output_boxes = plot_bboxes(output, results)
    output_lanes = draw_lanes(right_pts, left_pts, output_boxes, morphed_img)
    return output_lanes