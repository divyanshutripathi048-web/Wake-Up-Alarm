import cv2
import mediapipe as mp
import numpy as np
import time
import threading
import pygame

# ---------- Alarm ----------
pygame.mixer.init()

ALARM_FILE = "alarm.mp3.wav" # name of alram file and alarm file ko same folder mai rakhna hots hsi

alarm_playing = False


def start_alarm():
    global alarm_playing

    if not alarm_playing:
        alarm_playing = True
        pygame.mixer.music.load(ALARM_FILE)
        pygame.mixer.music.play(-1)


def stop_alarm():
    global alarm_playing

    if alarm_playing:
        pygame.mixer.music.stop()
        alarm_playing = False


# ---------- Eye Aspect Ratio ----------
def distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def eye_aspect_ratio(eye):
    vertical1 = distance(eye[1], eye[5])
    vertical2 = distance(eye[2], eye[4])
    horizontal = distance(eye[0], eye[3])

    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear


# ---------- MediaPipe ----------
mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

EAR_THRESHOLD = 0.20
CLOSED_TIME_REQUIRED = 3  # seconds

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot access webcam")
    exit()

closed_start_time = None

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = face_mesh.process(rgb)

        eye_status = "OPEN"

        if results.multi_face_landmarks:

            face_landmarks = results.multi_face_landmarks[0]

            h, w, _ = frame.shape

            left_eye = []
            right_eye = []

            for idx in LEFT_EYE:
                lm = face_landmarks.landmark[idx]
                left_eye.append((int(lm.x * w), int(lm.y * h)))

            for idx in RIGHT_EYE:
                lm = face_landmarks.landmark[idx]
                right_eye.append((int(lm.x * w), int(lm.y * h)))

            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)

            avg_ear = (left_ear + right_ear) / 2

            for point in left_eye + right_eye:
                cv2.circle(frame, point, 2, (0, 255, 0), -1)

            if avg_ear < EAR_THRESHOLD:
                print("EYES CLOSED")

                eye_status = "CLOSED"

                if closed_start_time is None:
                    closed_start_time = time.time()

                elapsed = time.time() - closed_start_time

                if elapsed >= CLOSED_TIME_REQUIRED:
                    print("ALARM SHOULD START")
                    start_alarm()

            else:
                closed_start_time = None
                stop_alarm()

        else:
            closed_start_time = None

        cv2.putText(
            frame,
            f"Eyes: {eye_status}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "D.T",
            (frame.shape[1] - 80, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

        cv2.imshow("Wake Up Alarm by D.T", frame)

        key = cv2.waitKey(1)

        if key == 27:  # ESC
            break

cap.release()
cv2.destroyAllWindows()
stop_alarm()