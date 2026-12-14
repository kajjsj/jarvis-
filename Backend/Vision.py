import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import os
import cv2
import numpy as np
import time
from ultralytics import YOLO
from insightface.app import FaceAnalysis

EMBEDDINGS_PATH = os.path.join("Data", "face_embeddings.npz")
MODELS_DIR = os.path.join("Data", "insightface")
YOLO_WEIGHTS = os.path.join("Data", "yolov8s.pt")  # Upgraded from nano to small (~22MB) for better accuracy


# Lazy-loaded singletons (models only load into RAM when Vision is actually called)
_yolo_model = None
_face_app = None
_known_faces = None


def _load_models():
    global _yolo_model, _face_app, _known_faces

    if _yolo_model is None:
        _yolo_model = YOLO(YOLO_WEIGHTS)

    if _face_app is None:
        root_dir = MODELS_DIR if os.path.exists(MODELS_DIR) else os.path.expanduser("~/.insightface")
        _face_app = FaceAnalysis(name="buffalo_l", root=root_dir, providers=["CPUExecutionProvider"])
        _face_app.prepare(ctx_id=0, det_size=(640, 640))

    if _known_faces is None:
        if os.path.exists(EMBEDDINGS_PATH):
            data = np.load(EMBEDDINGS_PATH)
            _known_faces = {name: data[name] for name in data.files}
        else:
            _known_faces = {}


def _capture_webcam_frame(camera_index: int = 0):
    """Captures a single frame into volatile RAM after letting auto-exposure settle."""
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return None

    # Warm up sensor for ~0.5s (15 frames) so auto-exposure & white balance adjust
    frame = None
    for _ in range(15):
        ret, temp = cap.read()
        if ret:
            frame = temp
        time.sleep(0.03)

    cap.release()
    return frame


def analyze_scene(similarity_threshold: float = 0.45, camera_index: int = 0, debug: bool = False) -> str:
    _load_models()

    frame = _capture_webcam_frame(camera_index=camera_index)
    if frame is None:
        return f"Vision Error: Could not access webcam at index {camera_index}."

    try:
        # Check if camera returned a pitch-black frame (lens cover / wrong virtual camera)
        brightness = float(np.mean(frame))
        if debug:
            print(f"[DEBUG] Frame shape: {frame.shape}, Mean brightness: {brightness:.1f}/255")

        if brightness < 10.0:
            return f"Vision Warning: Camera {camera_index} captured a dark/blank frame (brightness {brightness:.1f}). Check lens cover or try camera_index=1."

        # 1. Detect Objects via YOLOv8 (lowered conf to 0.30 for indoor lighting)

        IGNORED_LABELS = {"person", "tv"}

        yolo_results = _yolo_model.predict(source=frame, conf=0.45, verbose=False)
        first_result = next(iter(yolo_results))
        detected_objects = {}

        for box in first_result.boxes:
            cls_id = int(box.cls.item())
            conf_score = float(box.conf.item())
            label = first_result.names.get(cls_id, "unknown")
            coords = [round(float(x), 1) for x in box.xyxy[0].tolist()]

            if debug:
                print(f"[DEBUG] Object: {label} (conf={conf_score:.2f}, box={coords})")

            if label in IGNORED_LABELS:
                continue
            detected_objects[label] = detected_objects.get(label, 0) + 1



        # 2. Detect & Identify Faces via InsightFace
        faces = _face_app.get(frame)
        if debug:
            print(f"[DEBUG] InsightFace raw faces found: {len(faces)}")

        identified_people = []
        unknown_count = 0

        for face in faces:
            query_emb = face.normed_embedding
            best_name = "Unknown"
            best_score = -1.0

            for name, saved_emb in _known_faces.items():
                score = float(np.dot(query_emb, saved_emb))
                if score > best_score:
                    best_score = score
                    best_name = name

            if debug:
                print(f"[DEBUG] Best match: {best_name} (score={best_score:.3f})")

            if best_score >= similarity_threshold:
                identified_people.append(f"{best_name} ({best_score:.0%})")
            else:
                unknown_count += 1

    finally:
        del frame

    summary_parts = []
    if identified_people:
        summary_parts.append("People recognized: " + ", ".join(identified_people))
    if unknown_count > 0:
        summary_parts.append(f"Unrecognized people: {unknown_count}")
    if detected_objects:
        obj_list = [f"{count}x {name}" for name, count in detected_objects.items()]
        summary_parts.append("Objects detected: " + ", ".join(obj_list))

    if not summary_parts:
        return "Nothing specific detected in front of the camera."

    return " | ".join(summary_parts)


if __name__ == "__main__":
    print("Testing on-demand webcam vision...")
    print(analyze_scene(camera_index=0, debug=True))
