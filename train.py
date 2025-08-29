import os
import cv2
import dlib
import pickle
import numpy as np
from dotenv import load_dotenv

# ---------------------------
# Load environment variables
# ---------------------------
load_dotenv()
SHAPE_PREDICTOR_PATH = os.getenv("SHAPE_PREDICTOR")
FACE_RECOG_MODEL_PATH = os.getenv("FACE_RECOGNITION_MODEL")

if not SHAPE_PREDICTOR_PATH or not os.path.exists(SHAPE_PREDICTOR_PATH):
    print(f"❌ Missing or invalid SHAPE_PREDICTOR path: {SHAPE_PREDICTOR_PATH}")
    exit()

if not FACE_RECOG_MODEL_PATH or not os.path.exists(FACE_RECOG_MODEL_PATH):
    print(f"❌ Missing or invalid FACE_RECOGNITION_MODEL path: {FACE_RECOG_MODEL_PATH}")
    exit()

# ---------------------------
# Load models
# ---------------------------
print("🔄 Loading dlib models...")
shape_predictor = dlib.shape_predictor(SHAPE_PREDICTOR_PATH)
face_encoder = dlib.face_recognition_model_v1(FACE_RECOG_MODEL_PATH)
face_detector = dlib.get_frontal_face_detector()
print("✅ Models loaded successfully.")

# ---------------------------
# Prepare dataset
# ---------------------------
DATASET_DIR = "known_faces"
encodings = []
names = []

print("📂 Scanning dataset...")
for person_name in os.listdir(DATASET_DIR):
    person_dir = os.path.join(DATASET_DIR, person_name)
    if not os.path.isdir(person_dir):
        continue

    print(f"➡ Processing {person_name}...")

    for filename in os.listdir(person_dir):
        filepath = os.path.join(person_dir, filename)
        img = cv2.imread(filepath)

        if img is None:
            print(f"⚠ Could not read {filepath}")
            continue

        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Detect faces
        detections = face_detector(rgb_img, 1)

        if len(detections) == 0:
            print(f"⚠ No face found in {filename}")
            continue

        for det in detections:
            shape = shape_predictor(rgb_img, det)

            # Multiple jitters → more robust encoding
            face_desc = face_encoder.compute_face_descriptor(rgb_img, shape, num_jitters=5)
            encoding = np.array(face_desc)

            encodings.append(encoding)
            names.append(person_name)

    print(f"✅ {person_name}: {names.count(person_name)} encodings saved")

# ---------------------------
# Save encodings
# ---------------------------
data = {"encodings": encodings, "names": names}

with open("encodings.pkl", "wb") as f:
    pickle.dump(data, f)

print(f"\n💾 Training complete. Saved {len(encodings)} encodings for {len(set(names))} people.")
print("✅ Encodings saved to encodings.pkl")