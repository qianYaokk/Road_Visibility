from picamera2 import Picamera2
import cv2
def initialize_camera(): #assign this to a variable camera in main
    camera = Picamera2()
    camera.configure(camera.create_video_configuration (main={"size": (640, 480), "format": "RGB888"})) #returns BGR ?
    camera.start()
    return camera
def frame_handler (camera): #pass camera in main to this method
    frame = camera.capture_array()
    #rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    #return rgb_frame
    return frame

#no change yet