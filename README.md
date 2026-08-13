# 🎓 Smart Attendance System — Facial Recognition + Web Dashboard

Real-time multi-face attendance system using **OpenCV** + **DeepFace** with a **Flask web dashboard**.  
Detects and recognises up to 4 people simultaneously, marks attendance to a daily CSV log,  
and provides a live web UI for managing people, viewing logs, and configuring the system.

---

## 📁 Project Structure

```
smart_attendance/
│
├── app.py                 ← Web dashboard (run this first)
├── attendance_engine.py   ← Recognition engine (launched from dashboard or CLI)
├── register_face.py       ← Enrol new people via CLI
├── view_attendance.py     ← View / export reports via CLI
├── config.py              ← All tunable parameters
├── requirements.txt
│
├── templates/             ← Flask HTML templates
│   ├── base.html          ← Shared layout + sidebar
│   ├── index.html         ← Dashboard page
│   ├── attendance.html    ← Attendance log page
│   ├── people.html        ← People management page
│   └── settings.html      ← Configuration page
│
├── known_faces/           ← Face database (auto-created)
│   ├── Alice/
│   │   ├── Alice_001.jpg
│   │   └── Alice_002.jpg
│   └── Bob/
│       └── Bob_001.jpg
│
├── registered_faces/      ← Source folder for batch import
│   └── (same structure as known_faces — put raw photos here)
│
├── attendance_logs/       ← CSV logs (auto-created)
│   ├── attendance_2025-06-01.csv
│   └── attendance_2025-06-02.csv
│
└── models/                ← DNN detector weights (auto-downloaded)
    ├── deploy.prototxt
    └── res10_300x300_ssd_iter_140000.caffemodel
```

---

## ⚡ Quick Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **First run note:** DeepFace auto-downloads **Facenet512** weights (~250 MB) on first use.

---

### 2. Register people

**Option A — Web dashboard** (easiest):
1. Start the dashboard (step 3)
2. Go to **People → Register Person**
3. Enter a name, drop in 3–5 photos, click Register

**Option B — Batch import via CLI** (recommended for many people):
```bash
# Put photos in registered_faces/<PersonName>/ then run:
python register_face.py --batch registered_faces/
```

**Option C — Webcam enrol:**
```bash
python register_face.py --name "Alice" --samples 5
```

**Option D — From an existing photo:**
```bash
python register_face.py --name "Bob" --image bob.jpg
```

---

### 3. Start the web dashboard

```bash
python app.py
```

Then open **http://localhost:5000** in your browser.

The dashboard lets you:
- ▶ **Start / stop** the recognition engine
- 👁 **Watch live attendance** (auto-refreshes every 15s)
- 📊 **Browse logs** by date or view all records
- 👤 **Register / remove** people
- ⚙ **Tune** all recognition parameters with live form

---

### 4. Run the recognition engine

**From the dashboard:** click **▶ Start Engine** in the sidebar — opens a webcam window.

**From CLI:**
```bash
python attendance_engine.py
```

**Live webcam controls:**
| Key | Action |
|-----|--------|
| `Q` | Quit   |
| `R` | Reload face gallery (add new people without restarting) |

---

## 🖥️ Dashboard Pages

| Page | URL | Description |
|------|-----|-------------|
| Dashboard | `/` | Stats overview, today's attendance, top attendees |
| Attendance | `/attendance` | Browse & filter logs by date, export CSV |
| People | `/people` | Register, view, and remove people |
| Settings | `/settings` | Tune recognition thresholds and performance |

---

## ⚙️ Configuration (`config.py` / Settings page)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `recognition_threshold` | `0.40` | Cosine distance cutoff for Unknown |
| `recognition_interval` | `2.0` s | Seconds between DeepFace calls per face |
| `attendance_cooldown` | `30` s | Min gap before re-marking the same person |
| `frame_scale` | `0.5` | Detection downscale (0.5 = 2× faster) |
| `smoothing_window` | `5` | Frames for majority-vote label smoothing |
| `max_faces` | `4` | Max simultaneous faces tracked |
| `model_name` | `Facenet512` | `VGG-Face` / `ArcFace` for higher accuracy |
| `detector_backend` | `opencv` | `retinaface` / `mtcnn` for harder lighting |

---

## 🔧 Troubleshooting

**Unknown shown for everyone (too strict)**
- Raise `recognition_threshold` to `0.50` in Settings

**Known people shown as wrong name (too loose)**
- Lower `recognition_threshold` to `0.30`–`0.35`

**Slow / high CPU usage**
- Increase `recognition_interval` to `3.0`–`5.0`
- Use `tensorflow-cpu` if you have no GPU

**Face not detected during registration**
- Move closer to camera, improve lighting, avoid backlight
- Try `detector_backend: "ssd"` or `"mtcnn"` in config.py

---

## 📝 CSV Log Format

```csv
Name,Date,Time,Confidence%
Alice,2025-06-01,09:02:14,87.3
Bob,2025-06-01,09:02:31,91.0
```
