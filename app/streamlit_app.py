import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from keras.api.models import load_model
import time
import os
from pygame import mixer

# === Config ===
MODEL_PATH = "/Users/abood/PycharmProjects/DeepLearning-PostureMonitoring/scripts/models/cnn_gru_6.h5"
SOUND_PATH = os.path.abspath("app/Fix_posture.mp3")
SEQUENCE_LENGTH = 30
NUM_FEATURES = 99
LABELS = ['Good', 'Bad', 'Leaning']
ALERT_THRESHOLD_SECONDS = 30

# === Initialize mixer for audio alert ===
mixer.init()
if os.path.exists(SOUND_PATH):
    alert_sound = mixer.Sound(SOUND_PATH)
else:
    st.error(f"⚠️ Alert sound not found at: {SOUND_PATH}")
    st.stop()

# === Load model ===
try:
    model = load_model(MODEL_PATH)
except Exception as e:
    st.error(f"❌ Failed to load model: {e}")
    st.stop()

# === Initialize session state ===
if "stop_signal" not in st.session_state:
    st.session_state.stop_signal = False

st.set_page_config(page_title="Posture Monitor", layout="centered")
st.title("🪑 Real-Time Posture Monitor")

if not st.session_state.stop_signal:
    if st.button("🛑 Stop Monitoring", key="stop_button_fixed"):
        st.session_state.stop_signal = True
        st.success("✅ Monitoring stopped.")
        st.stop()

# === Webcam and Pose Init ===
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
sequence = []
bad_posture_start = None

# === Webcam Loop ===
cap = cv2.VideoCapture(1)
stframe = st.empty()

st.info("📸 Monitoring... Press 'Stop Monitoring' to end session.")

while cap.isOpened() and not st.session_state.stop_signal:
    ret, frame = cap.read()
    if not ret:
        st.error("❌ Failed to read from webcam.")
        break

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
            input_data = np.array(sequence).reshape(1, SEQUENCE_LENGTH, NUM_FEATURES)
            preds = model.predict(input_data, verbose=0)[0]
            label = LABELS[np.argmax(preds)]
            confidence = np.max(preds)


            cv2.putText(image, f"{label} ({confidence:.2f})", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Alert Logic
            if label != "Good":
                if bad_posture_start is None:
                    bad_posture_start = time.time()
                elif time.time() - bad_posture_start > ALERT_THRESHOLD_SECONDS:
                    alert_sound.play()
                    cv2.putText(image, "⚠️ Fix your posture!", (10, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            else:
                bad_posture_start = None


    stframe.image(image, channels="BGR", use_container_width=True)

cap.release()
cv2.destroyAllWindows()