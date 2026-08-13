# config.py  —  Central configuration for Smart Attendance System
# Edit this file to tune behaviour without touching core code.

CONFIG = {
    # ── Paths ─────────────────────────────────────────────────────────────────
    "known_faces_dir": "known_faces",       # folder containing registered faces
    "attendance_logs_dir": "attendance_logs",  # CSV output folder

    # ── Recognition Model ─────────────────────────────────────────────────────
    # Options: "Facenet512" (best balance), "VGG-Face", "ArcFace" (most accurate)
    "model_name": "Facenet512",

    # Options: "opencv" (fastest), "ssd", "mtcnn", "retinaface" (most accurate)
    "detector_backend": "opencv",

    # Options: "cosine" (recommended), "euclidean_l2"
    "distance_metric": "cosine",

    # Threshold: lower = stricter matching
    #   cosine:       good range 0.30 – 0.50  (default 0.40)
    #   euclidean_l2: good range 0.60 – 1.00
    "recognition_threshold": 0.40,

    # ── Performance ───────────────────────────────────────────────────────────
    # Seconds between DeepFace calls per tracked face (reduce CPU load)
    "recognition_interval": 2.0,

    # Downscale factor for face detection (0.5 = half resolution = 2× faster)
    "frame_scale": 0.5,

    # Max simultaneous faces to track
    "max_faces": 4,

    # ── Attendance Logic ──────────────────────────────────────────────────────
    # Seconds before the same person can be re-marked (prevents duplicates)
    "attendance_cooldown": 30,

    # Minimum confidence (%) required to mark attendance
    # Recognition results below this are treated as Unknown
    # (set in attendance_engine.py line: if name not in ... and conf >= 60.0)

    # ── Smoothing ─────────────────────────────────────────────────────────────
    # Number of frames to majority-vote for stable labels
    "smoothing_window": 5,
}
