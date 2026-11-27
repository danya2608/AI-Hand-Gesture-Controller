import cv2
import mediapipe as mp
import pyautogui
import math
import time

screen_w, screen_h = pyautogui.size()

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
Options = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = Options(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

landmarker = HandLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0)

last_click = 0
last_y = None

while camera.isOpened():

    success, frame = camera.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp = int(time.time() * 1000)
    result = landmarker.detect_for_video(image, timestamp)

    if result.hand_landmarks:

        hand = result.hand_landmarks[0]

        index = hand[8]
        thumb = hand[4]
        middle = hand[12]

        x = int(index.x * w)
        y = int(index.y * h)

        mouse_x = int(index.x * screen_w)
        mouse_y = int(index.y * screen_h)

        # Mouse Movement
        pyautogui.moveTo(mouse_x, mouse_y)

        # Pinch Click
        thumb_x = int(thumb.x * w)
        thumb_y = int(thumb.y * h)

        distance = math.hypot(x - thumb_x, y - thumb_y)

        if distance < 60 and time.time() - last_click > 1:
            pyautogui.click()
            last_click = time.time()

        # Scroll Gesture
        if last_y is not None:

            movement = last_y - middle.y

            if movement > 0.005:
              pyautogui.scroll(3)

            elif movement < -0.005:
             pyautogui.scroll(-3)
        last_y = middle.y

        cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)

        cv2.putText(
            frame,
            "HAND MOUSE ACTIVE",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    else:
        last_y = None

    cv2.imshow("AI Virtual Mouse", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
landmarker.close()
cv2.destroyAllWindows()