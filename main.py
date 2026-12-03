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

# Carregar a imagem da Suzanne
suzanne = cv2.imread("suzanne.png", cv2.IMREAD_UNCHANGED)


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



def overlay_suzanne(frame, x, y, w, h):

    # Dimensões originais da Suzanne
    img_h, img_w = suzanne.shape[:2]


    new_h = int(h * 1.3)
    new_w = int(new_h * img_w / img_h)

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


cap = cv2.VideoCapture(0)

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    face = detect_face(frame)

    if face is not None:

        x = face.origin_x
        y = face.origin_y
        w = face.width
        h = face.height

        overlay_suzanne(frame, x, y, w, h)

    cv2.imshow("Face Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
face_detection.close()
cv2.destroyAllWindows()