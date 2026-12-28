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


def detect_ok(landmarks):

    points = np.array([
        [lm.x, lm.y, lm.z] for lm in landmarks
    ])

    palm_size = np.linalg.norm(points[0] - points[9])

    if palm_size == 0:
        return False

    thumb_index_distance = np.linalg.norm(
        points[4] - points[8]
    )

    def finger_extended(mcp, pip, tip):

        v1 = points[mcp] - points[pip]
        v2 = points[tip] - points[pip]

        denominator = np.linalg.norm(v1) * np.linalg.norm(v2)

        if denominator == 0:
            return False

        cosine = np.dot(v1, v2) / denominator

        angle = np.degrees(
            np.arccos(np.clip(cosine, -1.0, 1.0))
        )

        return angle > 150

    middle = finger_extended(9, 10, 12)
    ring = finger_extended(13, 14, 16)
    pinky = finger_extended(17, 18, 20)

    return (
        thumb_index_distance < palm_size * 0.25
        and middle
        and ring
        and pinky
    )


def detect_gesture(frame):

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    results = gesture_recognizer.recognize(mp_image)

    if results.hand_world_landmarks:

        landmarks = results.hand_world_landmarks[0]

        if detect_ok(landmarks):
            return "OK"

    if results.gestures and results.gestures[0]:

        gesture = results.gestures[0][0]

        if gesture.score > 0.6:
            return gesture.category_name

    return None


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


challenges = [
    ("Victory", "Show the peace gesture!", 10),
    ("Thumb_Up", "Show thumbs up!", 10),
    ("Open_Palm", "Show an open palm!", 10),
    ("Pointing_Up", "Point your index finger up!", 10),
    ("Closed_Fist", "Make a closed fist!", 10),
    ("OK", "Show the OK gesture!", 10)
]


score = 0
current_challenge = 0
time_limit = 8
remaining_time = time_limit

game_finished = False
challenge_finished = False

start_time = None
feedback_start = None
feedback_duration = 1

message = challenges[0][1]
message_color = (255, 255, 255)

max_score = sum(challenge[2] for challenge in challenges)


cap = cv2.VideoCapture(0)


while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    face = detect_face(frame)

    detected_gesture = None

    if not game_finished and not challenge_finished:
        detected_gesture = detect_gesture(frame)

    if face is not None:

        x = face.origin_x
        y = face.origin_y
        w = face.width
        h = face.height

        overlay_suzanne(frame, x, y, w, h)

    if not game_finished:

        if challenge_finished:

            if time.monotonic() - feedback_start >= feedback_duration:

                current_challenge += 1
                challenge_finished = False

                if current_challenge >= len(challenges):

                    game_finished = True
                    message = "Game finished!"
                    message_color = (0, 255, 0)
                    remaining_time = 0

                else:

                    start_time = None
                    remaining_time = time_limit

                    message = challenges[current_challenge][1]
                    message_color = (255, 255, 255)

        else:

            if start_time is None:
                start_time = time.monotonic()

            requested_gesture = challenges[current_challenge][0]
            challenge_points = challenges[current_challenge][2]

            elapsed_time = time.monotonic() - start_time

            remaining_time = max(
                0, time_limit - elapsed_time
            )

            if remaining_time <= 0:

                message = "Time is up!"
                message_color = (0, 0, 255)

                challenge_finished = True
                feedback_start = time.monotonic()

            elif detected_gesture == requested_gesture:

                score += challenge_points

                message = f"Correct! +{challenge_points} points"
                message_color = (0, 255, 0)

                challenge_finished = True
                feedback_start = time.monotonic()

    cv2.putText(
        frame,
        f"Score: {score}/{max_score}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    if not game_finished:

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
            f"Challenge: {current_challenge + 1}/{len(challenges)}",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

    cv2.putText(
        frame,
        message,
        (20, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        message_color,
        2
    )

    if game_finished:

        cv2.putText(
            frame,
            f"Final score: {score}/{max_score}",
            (20, 185),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Press R to restart",
            (20, 220),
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
        current_challenge = 0
        remaining_time = time_limit

        game_finished = False
        challenge_finished = False

        start_time = None
        feedback_start = None

        message = challenges[0][1]
        message_color = (255, 255, 255)


cap.release()
face_detection.close()
gesture_recognizer.close()
cv2.destroyAllWindows()