import cv2
import dlib
import numpy as np
import pickle
import os
import time
from dotenv import load_dotenv, set_key

# ---------------------------
# Load environment variables
# ---------------------------
ENV_PATH = ".env"
load_dotenv(ENV_PATH)

CAMERA_URL = os.getenv("CAMERA_URL", 0)
SHAPE_PREDICTOR_PATH = os.getenv("SHAPE_PREDICTOR")
FACE_RECOG_MODEL_PATH = os.getenv("FACE_RECOGNITION_MODEL")

if not SHAPE_PREDICTOR_PATH or not os.path.exists(SHAPE_PREDICTOR_PATH):
    print(f"❌ Missing or invalid SHAPE_PREDICTOR path: {SHAPE_PREDICTOR_PATH}")
    exit()

if not FACE_RECOG_MODEL_PATH or not os.path.exists(FACE_RECOG_MODEL_PATH):
    print(f"❌ Missing or invalid FACE_RECOGNITION_MODEL path: {FACE_RECOG_MODEL_PATH}")
    exit()

# ---------------------------
# Load dlib models
# ---------------------------
print("🔄 Loading dlib models...")
shape_predictor = dlib.shape_predictor(SHAPE_PREDICTOR_PATH)
face_encoder = dlib.face_recognition_model_v1(FACE_RECOG_MODEL_PATH)
face_detector = dlib.get_frontal_face_detector()
print("✅ Models loaded successfully.")

# ---------------------------
# Load trained encodings
# ---------------------------
if not os.path.exists("encodings.pkl"):
    print("❌ No trained encodings found. Run train.py first.")
    exit()

with open("encodings.pkl", "rb") as f:
    data = pickle.load(f)

known_encodings = np.array(data["encodings"])
known_names = np.array(data["names"])

print(f"📂 Total known faces loaded: {len(known_names)}")

# ---------------------------
# Video stream
# ---------------------------
print(f"🎥 Opening video stream: {CAMERA_URL}")
video_capture = cv2.VideoCapture(CAMERA_URL)

if not video_capture.isOpened():
    print(f"❌ Error: Could not open video stream: {CAMERA_URL}")
    exit()

print("✅ CCTV Face Recognition started. Press 'q' to exit.")
print("🎛️ Use UP/DOWN arrows to adjust threshold in real-time.")

# ---------------------------
# Settings
# ---------------------------
ALERT_COOLDOWN = 60  # 1 minute
last_alert_time = {}
threshold = float(os.getenv("THRESHOLD", 0.6))  # Load from env if exists

# ---------------------------
# Helper: Safe face encoding
# ---------------------------
def safe_face_encodings(frame, face_locations):
    encodings = []
    for face in face_locations:
        shape = shape_predictor(frame, face)
        face_encoding = np.array(face_encoder.compute_face_descriptor(frame, shape, 1))
        encodings.append(face_encoding)
    return encodings

# ---------------------------
# Helper: Recognize face
# ---------------------------
def recognize_face(face_encoding, threshold):
    if len(known_encodings) == 0:
        return "Unknown", 0.0

    distances = np.linalg.norm(known_encodings - face_encoding, axis=1)
    min_index = np.argmin(distances)
    min_distance = distances[min_index]

    if min_distance <= threshold:
        name = known_names[min_index]
        confidence = max(0.0, (1 - min_distance / threshold)) * 100
        return name, confidence
    else:
        return "Unknown", 0.0

# ---------------------------
# Main loop
# ---------------------------
while True:
    ret, frame = video_capture.read()
    if not ret:
        print("❌ Failed to grab frame.")
        break

    # Resize for speed
    small_frame = cv2.resize(frame, (0, 0), fx=0.20, fy=0.20)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locations = face_detector(rgb_small_frame, 1)

    # Get encodings
    face_encodings = safe_face_encodings(rgb_small_frame, face_locations)

    results = []
    for face_encoding in face_encodings:
        name, confidence = recognize_face(face_encoding, threshold)
        results.append((name, confidence))

    # Draw results
    for face_rect, (name, confidence) in zip(face_locations, results):
        left, top, right, bottom = (face_rect.left()*5, face_rect.top()*5,
                                    face_rect.right()*5, face_rect.bottom()*5)
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)

        label = f"{name} ({confidence:.2f}%)" if name != "Unknown" else "Unknown"
        cv2.putText(frame, label, (left + 6, bottom - 6),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 1)

    # Cooldown alerts
    current_time = time.time()
    for (name, confidence) in results:
        last_time = last_alert_time.get(name, 0)
        if current_time - last_time > ALERT_COOLDOWN:
            from utils import send_notification, log_detection
            log_detection(f"{name} ({confidence:.2f}%)")
            send_notification(f"{name} ({confidence:.2f}%)", frame)
            last_alert_time[name] = current_time

    # Show live view
    display_frame = cv2.resize(frame, (640, 360))
    cv2.putText(display_frame, f"Threshold: {threshold:.2f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imshow("CCTV Face Recognition (press 'q' to exit)", display_frame)

    # Key controls
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        # Save threshold to .env before quitting
        set_key(ENV_PATH, "THRESHOLD", str(round(threshold, 2)))
        print(f"💾 Saved threshold {threshold:.2f} to {ENV_PATH}")
        break
    elif key == 82:  # UP arrow
        threshold = min(1.0, threshold + 0.05)
        print(f"⬆️ Threshold increased: {threshold:.2f}")
    elif key == 84:  # DOWN arrow
        threshold = max(0.3, threshold - 0.05)
        print(f"⬇️ Threshold decreased: {threshold:.2f}")

video_capture.release()
cv2.destroyAllWindows()
