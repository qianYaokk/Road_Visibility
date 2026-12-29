import os

from ultralytics import YOLO
import numpy as np
import cv2

def get_model(): # prepare the model
    directory = "yolov8n_ncnn_model"
    if os.path.isdir(directory): #prevents export every time
        return YOLO (directory)
    model = YOLO('yolov8n.pt')
    model.fuse()  # combines layers
    exported = model.export(format = "ncnn", imgsz=320) #returns file path to the exported engine
    #smaller size - check if it works
    ncnn_model = YOLO(exported)
    return ncnn_model

#https://medium.com/@telega.slawomir.ai/yolo8-basics-plotting-bboxes-e50a8f3e5227
def plot_bboxes(frame, results):
    if results is None: return frame
    if results[0].boxes is None or len(results[0].boxes) == 0:
        return frame

    names = results[0].names
    scores = results[0].boxes.conf.cpu().numpy()
    classes = results[0].boxes.cls.cpu().numpy().astype(np.int32)
    boxes = results[0].boxes.xyxy.cpu().numpy().astype(np.int32)
    for score, cls, bbox in zip(scores, classes, boxes): # loop over all bboxes
        class_label = names[int(cls)] # class name
        label = f"{class_label} : {score:0.2f}" # bbox label
        lbl_margin = 2 #label margin
        frame = cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color=(0, 0, 255), thickness=1)
        (lbl_w, lbl_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        lbl_w += 2* lbl_margin # add margins on both sides
        lbl_h += 2*lbl_margin
        frame = cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[0]+lbl_w, bbox[1]-lbl_h), color=(0, 0, 255), thickness=-1) # thickness=-1 means filled rectangle
        cv2.putText(frame, label, (bbox[0]+ lbl_margin, bbox[1]-lbl_margin), fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale= 0.5, color=(255, 255, 255 ),
                    thickness=1)
    return frame


def detect(frame, model):
    results = model(frame, imgsz=320, verbose = False)
    return results

