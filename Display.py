import cv2
import subprocess

WINDOW = "Night Vision"
shutdown_requested = False

BTN_W = 160
BTN_H = 50
BTN_MARGIN = 10

button_top_left = (0, 0)
button_bottom_right = (0, 0)


def handle_touch(event, x, y, flags, param):
    global shutdown_requested

    if event == cv2.EVENT_LBUTTONDOWN:
        x1, y1 = button_top_left
        x2, y2 = button_bottom_right

        if x1 <= x <= x2 and y1 <= y <= y2:
            shutdown_requested = True


def init(fullscreen=True):
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    if fullscreen:
        cv2.setWindowProperty(
            WINDOW,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN
        )

    cv2.setMouseCallback(WINDOW, handle_touch)


def show(frame):
    global button_top_left, button_bottom_right

    output = frame.copy()

    h, w = output.shape[:2]

    # Calculate the OFF button position
    button_top_left = (w - BTN_W - BTN_MARGIN, BTN_MARGIN)
    button_bottom_right = (w - BTN_MARGIN, BTN_MARGIN + BTN_H)

    # Draw OFF button
    cv2.rectangle(
        output,
        button_top_left,
        button_bottom_right,
        (0, 0, 200),
        -1
    )

    # Draw OFF text
    cv2.putText(
        output,
        "OFF",
        (w - BTN_W + 45, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    cv2.imshow(WINDOW, output)
    cv2.waitKey(1)

    return not shutdown_requested


def close():
    cv2.destroyAllWindows()


def power_off_pi():
    print("Initiating Pi shutdown...")
    subprocess.run(["sudo", "shutdown", "-h", "now"])