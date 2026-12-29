import threading, time
import cv2
from Camera_Frames import initialize_camera, frame_handler
from Object_Detection import get_model, detect
from Lane_Detection import detect_lanes
from Overlay import overlay
import Display

class Newest_Frame:
    def __init__ (self):
        self.slot = None
        self.version = 0
        self.lock = threading.Lock()
    def put (self, data):
        with self.lock:
            self.slot = data
            self.version += 1
    def get (self):
        with self.lock:
            return self.slot, self.version

event = threading.Event()


def camera_capture (camera, raw_frame):
    while not event.is_set(): #not false = true, not true = false
        raw_frame.put (frame_handler(camera))


def object_detection (model, raw_frame, detect_frame):
    last_version = -1
    while not event.is_set():
        frame, version = raw_frame.get ()
        if version == last_version or frame is None:
            time.sleep (0.002)
            continue
        last_version = version
        detect_frame.put(detect(frame, model))

def lane_detection (raw_frame, lane_data):
    last_version = -1
    while not event.is_set():
        frame, version = raw_frame.get ()
        if version == last_version or frame is None:
            time.sleep (0.002)
            continue
        last_version = version
        lane_data.put(detect_lanes(frame))


def main():
    camera = initialize_camera()
    model = get_model()
    cv2.setNumThreads(1)

    raw_frame = Newest_Frame()
    lane_data = Newest_Frame()
    detect_data = Newest_Frame()

    workers = [
        threading.Thread(target=camera_capture, args=(camera, raw_frame), daemon=True),
        threading.Thread(target=object_detection,  args=(model, raw_frame, detect_data), daemon=True),
        threading.Thread(target=lane_detection,    args=(raw_frame, lane_data), daemon=True),
    ]
    for thread in workers:
        thread.start()

    Display.init(fullscreen=True)
    try:
        while not event.is_set():
            frame, _ = raw_frame.get()
            if frame is None:
                cv2.waitKey(1)
                continue
            lane_results, _ = lane_data.get()
            detect_results, _ = detect_data.get()
            if lane_results is not None:
                left_pts, right_pts, morphed = lane_results
            else:
                left_pts, right_pts, morphed = None, None, None

            final = overlay(frame, detect_results, right_pts, left_pts, morphed) # one composited frame
            display_frame = cv2.cvtColor(final, cv2.COLOR_RGB2BGR)
            if not Display.show(display_frame):#defaults True
                event.set()
                break
    except Exception as e:
        print(f"Program error: {e}")

    finally:
        event.set()
        for t in workers:
            t.join(timeout=1.0)
        camera.stop() #built into PiCamera
        Display.close()

    if Display.shutdown_requested:
        Display.power_off_pi()

if __name__ == "__main__":
    main()





