"""
app.py — Flask web dashboard for Smart Attendance System
Run: python app.py
"""

import csv
import json
import sys
import threading
import time
import shutil
import logging
from datetime import date, datetime
from pathlib import Path
from collections import defaultdict

from flask import (Flask, render_template, request, jsonify,
                   redirect, url_for, send_from_directory, Response)
from werkzeug.utils import secure_filename

# ── Import engine (in-process) ────────────────────────────────────────────────
import attendance_engine as engine

# ── Config ────────────────────────────────────────────────────────────────────
KNOWN_FACES_DIR    = Path("known_faces")
ATTENDANCE_LOG_DIR = Path("attendance_logs")
ALLOWED_EXTS       = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = Flask(__name__)
app.secret_key = "sas-dashboard-2025"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Engine thread state ───────────────────────────────────────────────────────
_engine_thread: threading.Thread | None = None
_engine_lock   = threading.Lock()

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []

def get_today_records() -> list[dict]:
    p = ATTENDANCE_LOG_DIR / f"attendance_{date.today().isoformat()}.csv"
    return _load_csv(p)

def get_all_records() -> list[dict]:
    if not ATTENDANCE_LOG_DIR.exists():
        return []
    rows = []
    for f in sorted(ATTENDANCE_LOG_DIR.glob("attendance_*.csv")):
        rows.extend(_load_csv(f))
    return rows

def get_registered_people() -> list[dict]:
    if not KNOWN_FACES_DIR.exists():
        return []
    people = []
    for folder in sorted(KNOWN_FACES_DIR.iterdir()):
        if not folder.is_dir():
            continue
        imgs = [f for f in folder.iterdir() if f.suffix.lower() in ALLOWED_EXTS]
        thumb = imgs[0].name if imgs else None
        people.append({"name": folder.name, "count": len(imgs), "thumb": thumb})
    return people

def get_attendance_stats() -> dict:
    all_rows   = get_all_records()
    today_rows = get_today_records()
    freq: dict[str, int] = defaultdict(int)
    for r in all_rows:
        freq[r["Name"]] += 1
    dates: set[str] = set(r["Date"] for r in all_rows)
    return {
        "today_count":   len(today_rows),
        "total_records": len(all_rows),
        "unique_people": len(freq),
        "total_days":    len(dates),
        "top_attendees": sorted(freq.items(), key=lambda x: -x[1])[:5],
    }

def engine_running() -> bool:
    return engine.is_stream_running()

# ─────────────────────────────────────────────────────────────────────────────
# MJPEG generator
# ─────────────────────────────────────────────────────────────────────────────
def _mjpeg_generator():
    """Yield MJPEG frames from the shared engine buffer."""
    # Placeholder frame shown when engine is off
    import cv2, numpy as np
    placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(placeholder, "Engine not running", (140, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 80, 80), 2)
    _, ph_buf = cv2.imencode(".jpg", placeholder)
    ph_bytes  = ph_buf.tobytes()

    while True:
        frame = engine.get_latest_frame()
        data  = frame if frame is not None else ph_bytes
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + data + b"\r\n")
        time.sleep(0.04)   # ~25 fps cap for the stream

# ─────────────────────────────────────────────────────────────────────────────
# Routes — Pages
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    stats  = get_attendance_stats()
    today  = get_today_records()
    people = get_registered_people()
    return render_template("index.html",
                           stats=stats, today=today, people=people,
                           engine_running=engine_running(), now=datetime.now())

@app.route("/live")
def live():
    return render_template("live.html", engine_running=engine_running())

@app.route("/attendance")
def attendance():
    view        = request.args.get("view", "today")
    date_filter = request.args.get("date", date.today().isoformat())
    if view == "all":
        records = get_all_records()
        title   = "All Records"
    else:
        p       = ATTENDANCE_LOG_DIR / f"attendance_{date_filter}.csv"
        records = _load_csv(p)
        title   = f"Attendance — {date_filter}"
    dates = []
    if ATTENDANCE_LOG_DIR.exists():
        dates = sorted([
            f.stem.replace("attendance_", "")
            for f in ATTENDANCE_LOG_DIR.glob("attendance_*.csv")
        ], reverse=True)
    return render_template("attendance.html",
                           records=records, title=title,
                           view=view, date_filter=date_filter, dates=dates)

@app.route("/people")
def people():
    return render_template("people.html", people=get_registered_people())

@app.route("/settings")
def settings():
    cfg = {}
    cfg_path = Path("config.py")
    if cfg_path.exists():
        ns = {}
        try:
            exec(cfg_path.read_text(), ns)
            cfg = ns.get("CONFIG", {})
        except Exception:
            pass
    return render_template("settings.html", cfg=cfg)

# ─────────────────────────────────────────────────────────────────────────────
# Routes — Streaming
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/video_feed")
def video_feed():
    return Response(_mjpeg_generator(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/live_stats")
def api_live_stats():
    stats = engine.get_stream_stats()
    stats["recent_marks"] = stats.get("recent_marks", [])
    return jsonify(stats)

# ─────────────────────────────────────────────────────────────────────────────
# Routes — API
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/stats")
def api_stats():
    return jsonify(get_attendance_stats())

@app.route("/api/today")
def api_today():
    return jsonify(get_today_records())

@app.route("/api/engine/start", methods=["POST"])
def api_engine_start():
    global _engine_thread
    with _engine_lock:
        if engine_running():
            return jsonify({"ok": False, "msg": "Engine already running"})
        try:
            cam = int(request.json.get("cam", 0)) if request.json else 0
        except (ValueError, TypeError):
            cam = 0
        _engine_thread = engine.start_stream_thread(cam)
        # wait briefly for the engine to open the camera
        for _ in range(20):
            time.sleep(0.15)
            if engine_running():
                break
        return jsonify({"ok": True, "msg": f"Engine started (cam {cam})"})

@app.route("/api/engine/stop", methods=["POST"])
def api_engine_stop():
    if not engine_running():
        return jsonify({"ok": False, "msg": "Engine not running"})
    engine.stop_stream()
    for _ in range(30):
        time.sleep(0.2)
        if not engine_running():
            break
    return jsonify({"ok": True, "msg": "Engine stopped"})

@app.route("/api/engine/status")
def api_engine_status():
    stats = engine.get_stream_stats()
    return jsonify({"running": engine_running(), **stats})

@app.route("/api/register", methods=["POST"])
def api_register():
    name = request.form.get("name", "").strip()
    if not name:
        return jsonify({"ok": False, "msg": "Name is required"})
    files = request.files.getlist("images")
    if not files:
        return jsonify({"ok": False, "msg": "No images uploaded"})
    dest = KNOWN_FACES_DIR / name
    dest.mkdir(parents=True, exist_ok=True)
    saved = 0
    for f in files:
        ext = Path(f.filename).suffix.lower()
        if ext not in ALLOWED_EXTS:
            continue
        fname = secure_filename(f"{name}_{int(time.time()*1000)}{ext}")
        f.save(dest / fname)
        saved += 1
        time.sleep(0.001)
    for pkl in KNOWN_FACES_DIR.glob("*.pkl"):
        try: pkl.unlink()
        except Exception: pass
    return jsonify({"ok": True, "msg": f"Registered {name} with {saved} image(s)"})

@app.route("/api/remove/<name>", methods=["DELETE"])
def api_remove(name):
    folder = KNOWN_FACES_DIR / name
    if not folder.exists():
        return jsonify({"ok": False, "msg": "Person not found"})
    shutil.rmtree(folder)
    for pkl in KNOWN_FACES_DIR.glob("*.pkl"):
        try: pkl.unlink()
        except Exception: pass
    return jsonify({"ok": True, "msg": f"Removed {name}"})

@app.route("/api/export")
def api_export():
    rows = get_all_records()
    if not rows:
        return "No records", 404
    from io import StringIO
    import csv as _csv
    buf = StringIO()
    w = _csv.DictWriter(buf, fieldnames=["Name","Date","Time","Confidence%"])
    w.writeheader(); w.writerows(rows)
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition":
                             "attachment; filename=attendance_export.csv"})

@app.route("/api/config", methods=["POST"])
def api_config():
    data     = request.json or {}
    cfg_path = Path("config.py")
    if not cfg_path.exists():
        return jsonify({"ok": False, "msg": "config.py not found"})
    ns = {}
    exec(cfg_path.read_text(), ns)
    cfg = ns.get("CONFIG", {})
    type_map = {
        "recognition_threshold": float,
        "recognition_interval":  float,
        "frame_scale":           float,
        "attendance_cooldown":   int,
        "smoothing_window":      int,
        "max_faces":             int,
    }
    for k, cast in type_map.items():
        if k in data:
            try:
                cfg[k] = cast(data[k])
            except (ValueError, TypeError):
                pass
    lines = ["# config.py  —  Central configuration for Smart Attendance System\n",
             "CONFIG = {\n"]
    for k, v in cfg.items():
        lines.append(f'    "{k}": "{v}",\n' if isinstance(v, str)
                     else f'    "{k}": {v},\n')
    lines.append("}\n")
    cfg_path.write_text("".join(lines))
    return jsonify({"ok": True, "msg": "Config saved"})

@app.route("/faces/<name>/<filename>")
def face_image(name, filename):
    folder = KNOWN_FACES_DIR / secure_filename(name)
    return send_from_directory(str(folder), filename)

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    KNOWN_FACES_DIR.mkdir(exist_ok=True)
    ATTENDANCE_LOG_DIR.mkdir(exist_ok=True)
    print("\n  Smart Attendance Dashboard")
    print("  Open → http://localhost:5000\n")
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)
