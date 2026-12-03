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


# Sobrepor a Suzanne à face
def overlay_suzanne(frame, x, y, w, h):

    # Garantir que a imagem fica dentro do frame
    x = max(0, x)
    y = max(0, y)

    w = min(w, frame.shape[1] - x)
    h = min(h, frame.shape[0] - y)

    if w <= 0 or h <= 0:
        return

    # Redimensionar a Suzanne
    resized = cv2.resize(suzanne, (w, h))

    # Região da face
    roi = frame[y:y+h, x:x+w]

    # Verificar se existe canal de transparência
    if resized.shape[2] == 4:

        alpha = resized[:, :, 3] / 255.0

        for c in range(3):
            roi[:, :, c] = (
                alpha * resized[:, :, c]
                + (1 - alpha) * roi[:, :, c]
            )

    else:
        frame[y:y+h, x:x+w] = resized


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