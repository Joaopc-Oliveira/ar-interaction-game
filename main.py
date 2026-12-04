import cv2
import mediapipe as mp
import time
import numpy as np


options = mp.tasks.vision.FaceDetectorOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="blaze_face_short_range.tflite"
    ),
    min_detection_confidence=0.5
)

face_detection = mp.tasks.vision.FaceDetector.create_from_options(options)


gesture_options = mp.tasks.vision.GestureRecognizerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="gesture_recognizer.task"
    ),
    num_hands=1
)

gesture_recognizer = mp.tasks.vision.GestureRecognizer.create_from_options(
    gesture_options
)


suzanne = cv2.imread("suzanne.png", cv2.IMREAD_UNCHANGED)

if suzanne is None:
    raise FileNotFoundError("suzanne.png not found")


def detect_face(frame):

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    results = face_detection.detect(mp_image)

    if results.detections:
        return results.detections[0].bounding_box

    return None


def detect_peace(frame):

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    results = gesture_recognizer.recognize(mp_image)

    if results.gestures and results.gestures[0]:

        gesture = results.gestures[0][0]

        if gesture.category_name == "Victory":
            if gesture.score > 0.6:
                return True

    return False


def overlay_suzanne(frame, x, y, w, h):

    img_h, img_w = suzanne.shape[:2]

    new_h = max(1, int(h * 1.3))
    new_w = max(1, int(new_h * img_w / img_h))

    resized = cv2.resize(suzanne, (new_w, new_h))

    x = x + (w - new_w) // 2
    y = y + (h - new_h) // 2

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(frame.shape[1], x + new_w)
    y2 = min(frame.shape[0], y + new_h)

    if x1 >= x2 or y1 >= y2:
        return

    resized = resized[
        y1-y:y2-y,
        x1-x:x2-x
    ]

    roi = frame[y1:y2, x1:x2]

    if resized.shape[2] == 4:

        alpha = resized[:, :, 3] / 255.0

        for c in range(3):
            roi[:, :, c] = (
                alpha * resized[:, :, c]
                + (1 - alpha) * roi[:, :, c]
            )

    else:
        frame[y1:y2, x1:x2] = resized


score = 0
time_limit = 8
game_finished = False
start_time = None
message = "Show the peace gesture!"
message_color = (255, 255, 255)
remaining_time = time_limit


cap = cv2.VideoCapture(0)


while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    if start_time is None:
        start_time = time.monotonic()

    face = detect_face(frame)
    peace = detect_peace(frame)

    if face is not None:

        x = face.origin_x
        y = face.origin_y
        w = face.width
        h = face.height

        overlay_suzanne(frame, x, y, w, h)

    if not game_finished:

        elapsed_time = time.monotonic() - start_time

        remaining_time = max(
            0, time_limit - elapsed_time
        )

        if remaining_time <= 0:

            message = "Time is up!"
            message_color = (0, 0, 255)
            game_finished = True

        elif peace:

            score += 10

            message = "Peace detected! +10 points"
            message_color = (0, 255, 0)
            game_finished = True

    cv2.putText(
        frame,
        f"Score: {score}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Time: {remaining_time:.1f}s",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        message,
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        message_color,
        2
    )

    if game_finished:

        cv2.putText(
            frame,
            "Press R to restart",
            (20, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

    cv2.imshow("AR Interaction Game", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key == ord('r'):

        score = 0
        remaining_time = time_limit
        start_time = None
        game_finished = False
        message = "Show the peace gesture!"
        message_color = (255, 255, 255)


cap.release()
face_detection.close()
gesture_recognizer.close()
cv2.destroyAllWindows()