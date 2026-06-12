import numpy as np
import cv2
import mediapipe as mp
import os

LABEL = "Bad"
SAVE_DIR = f"collected_data/{LABEL}"
os.makedirs(SAVE_DIR, exist_ok=True)

SEQUENCE_LENGTH = 30
NUM_FEATURES = 99
sequence = []
sample_count = 0

cap = cv2.VideoCapture(1)
pose = mp.solutions.pose.Pose()

print("[INFO] Collecting pose data. Press 's' to save sequence, 'q' to quit.")

while True:
    ret, frame = cap.read()
    image = cv2.flip(frame, 1)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_image)

    if results.pose_landmarks:
        keypoints = []
        for lm in results.pose_landmarks.landmark:
            keypoints.extend([lm.x, lm.y, lm.z])
        sequence.append(keypoints)

        if len(sequence) > SEQUENCE_LENGTH:
            sequence.pop(0)

        if len(sequence) == SEQUENCE_LENGTH:
            cv2.putText(image, f"[Ready] Press 's' to save", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Recording", image)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('s') and len(sequence) == SEQUENCE_LENGTH:
        np.save(os.path.join(SAVE_DIR, f"{LABEL}_{sample_count}.npy"), np.array(sequence))
        sample_count += 1
        print(f"[INFO] Saved sequence {sample_count}")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()