import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis

KNOWN_FACES_DIR = os.path.join("Data", "KnownFaces")
EMBEDDINGS_PATH = os.path.join("Data", "face_embeddings.npz")
MODELS_DIR = os.path.join("Data", "insightface")  # Keeps models inside your project folder


def enroll_known_faces():
    if not os.path.exists(KNOWN_FACES_DIR):
        print(f"Error: Folder '{KNOWN_FACES_DIR}' does not exist.")
        return

    os.makedirs(MODELS_DIR, exist_ok=True)

    # root=MODELS_DIR saves models inside Data\insightface instead of C:\Users\nasee\.insightface
    app = FaceAnalysis(name="buffalo_l", root=MODELS_DIR, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))

    embeddings_dict = {}
    valid_exts = (".jpg", ".jpeg", ".png", ".webp")

    files = [f for f in os.listdir(KNOWN_FACES_DIR) if f.lower().endswith(valid_exts)]
    if not files:
        print(f"Error: No image files found in '{KNOWN_FACES_DIR}'.")
        return

    for filename in files:
        # Extract person's name from filename (e.g., "Naseer_1.jpg" -> "Naseer")
        raw_name = os.path.splitext(filename)[0]
        person_name = raw_name.split("_")[0].strip().capitalize()

        img_path = os.path.join(KNOWN_FACES_DIR, filename)
        img = cv2.imread(img_path)

        if img is None:
            print(f"[WARNING] Could not read image: {filename}")
            continue

        faces = app.get(img)

        if len(faces) == 0:
            print(f"[ERROR] No face detected in '{filename}'. Use a clearer front-facing photo.")
            continue
        if len(faces) > 1:
            print(f"[WARNING] Multiple faces found in '{filename}'. Using the largest face.")
            faces = sorted(
                faces,
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                reverse=True
            )

        # Normalize embedding for fast cosine similarity later
        embedding = faces[0].normed_embedding
        embeddings_dict.setdefault(person_name, []).append(embedding)
        print(f"[OK] Enrolled '{person_name}' from {filename}")

    if not embeddings_dict:
        print("Error: No valid faces were enrolled.")
        return

    # Average multiple photos per person into a single robust vector
    averaged_embeddings = {
        name: np.mean(vecs, axis=0) / np.linalg.norm(np.mean(vecs, axis=0))
        for name, vecs in embeddings_dict.items()
    }

    np.savez(EMBEDDINGS_PATH, **averaged_embeddings)
    print(f"\nSuccess! Saved {len(averaged_embeddings)} people to '{EMBEDDINGS_PATH}': {list(averaged_embeddings.keys())}")


if __name__ == "__main__":
    enroll_known_faces()
