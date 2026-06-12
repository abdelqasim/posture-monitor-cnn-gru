import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from keras.api.models import load_model
import os


current_dir = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(current_dir, 'models', 'cnn_gru_20250505-204552.h5')
model = load_model(MODEL_PATH)

SEQUENCE_LENGTH = 30
NUM_FEATURES = 99
LABELS = ['Good', 'Bad', 'Leaning']


mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
sequence = []


cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("[ERROR] Webcam not opened.")
    exit()
print("[INFO] Webcam started. Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    image = cv2.flip(frame, 1)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_image)

    if results.pose_landmarks:
        keypoints = []
        landmarks = results.pose_landmarks.landmark
        for lm in landmarks:
            keypoints.extend([lm.x, lm.y, lm.z])
        sequence.append(keypoints)

        image_h, image_w, _ = image.shape
        def denorm(lm): return int(lm.x * image_w), int(lm.y * image_h)

        try:
            # Get key points
            left_shoulder = denorm(landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER])
            right_shoulder = denorm(landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER])
            left_hip = denorm(landmarks[mp_pose.PoseLandmark.LEFT_HIP])
            right_hip = denorm(landmarks[mp_pose.PoseLandmark.RIGHT_HIP])
            nose = denorm(landmarks[mp_pose.PoseLandmark.NOSE])

            # Midpoints
            mid_shoulder = ((left_shoulder[0] + right_shoulder[0]) // 2,
                            (left_shoulder[1] + right_shoulder[1]) // 2)
            mid_hip = ((left_hip[0] + right_hip[0]) // 2,
                       (left_hip[1] + right_hip[1]) // 2)

            # Draw shoulder line
            cv2.line(image, left_shoulder, right_shoulder, (0, 255, 0), 2)

            # Draw spine (mid-shoulder to mid-hip)
            spine_color = (0, 255, 255)  # yellow
            angle = np.arctan2(mid_hip[0] - mid_shoulder[0], mid_hip[1] - mid_shoulder[1])
            degrees = np.degrees(angle)
            if abs(degrees) > 10:  # tilted spine
                spine_color = (0, 0, 255)  # red
            cv2.line(image, mid_shoulder, mid_hip, spine_color, 3)

            # Arc effect between shoulders and hips
            cv2.ellipse(image, center=mid_hip, axes=(50, 100), angle=0, startAngle=0, endAngle=180,
                        color=(255, 150, 0), thickness=2)

            # Optional: Dot markers
            for pt in [left_shoulder, right_shoulder, mid_shoulder, mid_hip]:
                cv2.circle(image, pt, 5, (255, 255, 255), -1)

        except IndexError:
            pass

        if len(sequence) > SEQUENCE_LENGTH:
            sequence.pop(0)

        if len(sequence) == SEQUENCE_LENGTH:
            input_data = np.array(sequence).reshape(1, SEQUENCE_LENGTH, NUM_FEATURES)
            preds = model.predict(input_data, verbose=0)[0]
            label = LABELS[np.argmax(preds)]
            confidence = np.max(preds)

            # Display label
            cv2.putText(image, f"{label} ({confidence:.2f})", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("🧍 Posture Visualizer", image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()