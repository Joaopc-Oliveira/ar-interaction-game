import cv2
import mediapipe as mp
import time
import numpy as np


mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.5)

# Função para verificar se um rosto está presente na imagem
def get_elapsed_time():
    global start_time
    return time.time() - start_time

def is_face_detected(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb)
    if results.detections:
        return True
    return False

frame_count = 0
display_message = False