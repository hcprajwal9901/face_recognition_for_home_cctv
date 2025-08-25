import os
import face_recognition
import cv2
import pickle

DATASET_DIR = "known_faces"
ENCODINGS_PATH = "encodings.pkl"

def train_faces():
    known_encodings = []
    known_names = []

    for person_name in os.listdir(DATASET_DIR):
        person_folder = os.path.join(DATASET_DIR, person_name)
        if not os.path.isdir(person_folder):
            continue

        print(f"[INFO] Processing {person_name}...")
        for filename in os.listdir(person_folder):
            file_path = os.path.join(person_folder, filename)
            image = cv2.imread(file_path)
            if image is None:
                print(f"⚠️ Skipping {file_path}, not readable")
                continue

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            boxes = face_recognition.face_locations(rgb, model="hog")
            encodings = face_recognition.face_encodings(rgb, boxes)

            for encoding in encodings:
                known_encodings.append(encoding)
                known_names.append(person_name)

    # Save encodings to pickle file
    print(f"[INFO] Saving encodings to {ENCODINGS_PATH}...")
    data = {"encodings": known_encodings, "names": known_names}
    with open(ENCODINGS_PATH, "wb") as f:
        pickle.dump(data, f)

    print("✅ Training complete!")
if __name__ == "__main__":
    train_faces()
