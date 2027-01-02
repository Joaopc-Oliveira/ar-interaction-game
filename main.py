import cv2
import mediapipe as mp
import time
import numpy as np
from ultralytics import YOLO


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


pose_options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="pose_landmarker_lite.task"
    ),
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5
)

pose_landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(
    pose_options
)


object_detector = YOLO("yolo11n.pt")


suzanne = cv2.imread("suzanne.png", cv2.IMREAD_UNCHANGED)

if suzanne is None:
    raise FileNotFoundError("suzanne.png not found")


def make_mp_image(frame):

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    return mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )


def detect_face(frame):

    results = face_detection.detect(make_mp_image(frame))

    if results.detections:
        return results.detections[0].bounding_box

    return None


def calculate_angle(a, b, c):

    v1 = a - b
    v2 = c - b

    denominator = np.linalg.norm(v1) * np.linalg.norm(v2)

    if denominator < 1e-8:
        return 0.0

    cosine = np.dot(v1, v2) / denominator

    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def detect_ok(landmarks):

    points = np.array([
        [lm.x, lm.y, lm.z] for lm in landmarks
    ])

    palm_size = np.linalg.norm(points[0] - points[9])

    if palm_size < 1e-8:
        return False

    thumb_index_distance = np.linalg.norm(points[4] - points[8])

    middle = calculate_angle(points[9], points[10], points[12]) > 150
    ring = calculate_angle(points[13], points[14], points[16]) > 150
    pinky = calculate_angle(points[17], points[18], points[20]) > 150

    return (
        thumb_index_distance < palm_size * 0.25
        and middle
        and ring
        and pinky
    )


def detect_gesture(frame):

    results = gesture_recognizer.recognize(make_mp_image(frame))

    if results.hand_world_landmarks:

        if detect_ok(results.hand_world_landmarks[0]):
            return "OK"

    if results.gestures and results.gestures[0]:

        gesture = results.gestures[0][0]

        if gesture.score > 0.6:
            return gesture.category_name

    return None


def landmarks_visible(landmarks, indices):

    return all(
        landmarks[i].visibility is not None
        and landmarks[i].visibility >= 0.6
        and 0 <= landmarks[i].x <= 1
        and 0 <= landmarks[i].y <= 1
        for i in indices
    )


def detect_body_gesture(frame, requested_gesture):

    results = pose_landmarker.detect(make_mp_image(frame))

    if not results.pose_landmarks or not results.pose_world_landmarks:
        return False

    landmarks = results.pose_landmarks[0]

    required = [11, 12, 23, 24]

    if requested_gesture == "Squat":
        required += [25, 26, 27, 28]
    else:
        required += [13, 14, 15, 16]

    if not landmarks_visible(landmarks, required):
        return False

    height, width = frame.shape[:2]

    points = np.array([
        [lm.x * width, lm.y * height] for lm in landmarks
    ])

    world = np.array([
        [lm.x, lm.y, lm.z]
        for lm in results.pose_world_landmarks[0]
    ])

    ls, rs = points[11], points[12]
    le, re = points[13], points[14]
    lw, rw = points[15], points[16]
    lh, rh = points[23], points[24]
    lk, rk = points[25], points[26]
    la, ra = points[27], points[28]

    shoulder_center = (ls + rs) / 2
    hip_center = (lh + rh) / 2
    torso = np.linalg.norm(shoulder_center - hip_center)

    if torso < 1e-8:
        return False

    if requested_gesture == "Squat":

        left_knee = calculate_angle(world[23], world[25], world[27])
        right_knee = calculate_angle(world[24], world[26], world[28])

        return (
            50 < left_knee < 135
            and 50 < right_knee < 135
            and abs(lk[1] - lh[1]) < torso * 0.65
            and abs(rk[1] - rh[1]) < torso * 0.65
            and la[1] > lk[1]
            and ra[1] > rk[1]
        )

    left_elbow = calculate_angle(world[11], world[13], world[15])
    right_elbow = calculate_angle(world[12], world[14], world[16])

    left_up = (
        lw[1] < ls[1] - torso * 0.35
        and le[1] < ls[1]
        and left_elbow > 140
    )

    right_up = (
        rw[1] < rs[1] - torso * 0.35
        and re[1] < rs[1]
        and right_elbow > 140
    )

    if requested_gesture == "One_Arm_Up":

        left_down = lw[1] > ls[1] + torso * 0.15
        right_down = rw[1] > rs[1] + torso * 0.15

        return (left_up and right_down) or (right_up and left_down)

    if requested_gesture == "Both_Arms_Up":

        return left_up and right_up

    shoulder_width = abs(ls[0] - rs[0])

    if shoulder_width < torso * 0.25:
        return False

    direction = 1 if ls[0] > rs[0] else -1

    left_wrist_out = (lw[0] - ls[0]) * direction
    right_wrist_out = (rs[0] - rw[0]) * direction

    left_elbow_out = (le[0] - ls[0]) * direction
    right_elbow_out = (rs[0] - re[0]) * direction

    if requested_gesture == "Arms_Crossed":

        left_cross = (lw[0] - shoulder_center[0]) * direction < -shoulder_width * 0.05
        right_cross = (shoulder_center[0] - rw[0]) * direction < -shoulder_width * 0.05

        chest_top = shoulder_center[1] - torso * 0.05
        chest_bottom = shoulder_center[1] + torso * 0.75

        return (
            left_cross
            and right_cross
            and chest_top < lw[1] < chest_bottom
            and chest_top < rw[1] < chest_bottom
            and le[1] > ls[1]
            and re[1] > rs[1]
            and 35 < left_elbow < 140
            and 35 < right_elbow < 140
        )

    if requested_gesture == "Arms_Horizontal":

        return (
            abs(lw[1] - ls[1]) < torso * 0.2
            and abs(rw[1] - rs[1]) < torso * 0.2
            and abs(le[1] - ls[1]) < torso * 0.2
            and abs(re[1] - rs[1]) < torso * 0.2
            and left_wrist_out > torso * 0.7
            and right_wrist_out > torso * 0.7
            and left_elbow > 155
            and right_elbow > 155
        )

    if requested_gesture == "Double_Biceps":

        return (
            abs(le[1] - ls[1]) < torso * 0.25
            and abs(re[1] - rs[1]) < torso * 0.25
            and left_elbow_out > torso * 0.25
            and right_elbow_out > torso * 0.25
            and lw[1] < le[1] - torso * 0.2
            and rw[1] < re[1] - torso * 0.2
            and 50 < left_elbow < 125
            and 50 < right_elbow < 125
        )

    return False


def detect_object(frame, requested_object):

    result = object_detector.predict(
        frame, conf=0.5, imgsz=416, verbose=False
    )[0]

    if result.boxes is None:
        return False

    for class_id in result.boxes.cls.tolist():

        if result.names[int(class_id)] == requested_object:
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

    resized = resized[y1-y:y2-y, x1-x:x2-x]

    roi = frame[y1:y2, x1:x2]

    if resized.ndim == 3 and resized.shape[2] == 4:

        alpha = resized[:, :, 3] / 255.0

        for c in range(3):
            roi[:, :, c] = (
                alpha * resized[:, :, c]
                + (1 - alpha) * roi[:, :, c]
            )

    else:

        if resized.ndim == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

        frame[y1:y2, x1:x2] = resized


challenges = [
    ("hand", "Victory", "Show the peace gesture!", 10),
    ("hand", "Thumb_Up", "Show thumbs up!", 10),
    ("hand", "Open_Palm", "Show an open palm!", 10),
    ("hand", "Pointing_Up", "Point your index finger up!", 10),
    ("hand", "Closed_Fist", "Make a closed fist!", 10),
    ("hand", "OK", "Show the OK gesture!", 10),
    ("body", "Squat", "Do a squat!", 20),
    ("body", "One_Arm_Up", "Raise one arm!", 10),
    ("body", "Both_Arms_Up", "Raise both arms!", 10),
    ("body", "Arms_Crossed", "Cross your arms over your chest!", 10),
    ("body", "Arms_Horizontal", "Extend your arms sideways!", 10),
    ("body", "Double_Biceps", "Flex both biceps!", 20),
    ("object", "bottle", "Show a bottle!", 10),
    ("object", "sports ball", "Show a ball!", 10),
    ("object", "cell phone", "Show a mobile phone!", 10),
    ("object", "laptop", "Show a laptop!", 20),
    ("object", "chair", "Show a chair!", 10)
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

message = challenges[0][2]
message_color = (255, 255, 255)

max_score = sum(challenge[3] for challenge in challenges)


cap = cv2.VideoCapture(0)

try:

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame_time = time.monotonic()
        face = detect_face(frame)
        correct_detection = False

        if (
            not game_finished
            and not challenge_finished
            and start_time is not None
            and frame_time - start_time < time_limit
        ):

            challenge_type, requested_gesture, _, challenge_points = (
                challenges[current_challenge]
            )

            if challenge_type == "hand":

                detected_gesture = detect_gesture(frame)
                correct_detection = detected_gesture == requested_gesture

            elif challenge_type == "body":

                correct_detection = detect_body_gesture(
                    frame, requested_gesture
                )

            elif challenge_type == "object":

                correct_detection = detect_object(
                    frame, requested_gesture
                )

        if face is not None:

            overlay_suzanne(
                frame,
                face.origin_x,
                face.origin_y,
                face.width,
                face.height
            )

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
                        message = challenges[current_challenge][2]
                        message_color = (255, 255, 255)

            elif start_time is not None:

                elapsed_time = time.monotonic() - start_time
                remaining_time = max(0, time_limit - elapsed_time)

                if correct_detection:

                    challenge_points = challenges[current_challenge][3]
                    score += challenge_points
                    message = f"Correct! +{challenge_points} points"
                    message_color = (0, 255, 0)
                    challenge_finished = True
                    feedback_start = time.monotonic()

                elif remaining_time <= 0:

                    message = "Time is up!"
                    message_color = (0, 0, 255)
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

        if not game_finished and not challenge_finished and start_time is None:
            start_time = time.monotonic()

        if key == ord('r'):

            score = 0
            current_challenge = 0
            remaining_time = time_limit

            game_finished = False
            challenge_finished = False

            start_time = None
            feedback_start = None

            message = challenges[0][2]
            message_color = (255, 255, 255)

finally:

    cap.release()
    face_detection.close()
    gesture_recognizer.close()
    pose_landmarker.close()
    cv2.destroyAllWindows()
