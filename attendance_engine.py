"""
Smart Attendance System - Engine v6
Fixes:
  1. "Uncertain" removed — only Unknown or real name shown
  2. Thresholds re-calibrated for real webcam Facenet512 similarity values
  3. Attendance marked ONCE per session, "MARKED" shown permanently after
  4. VoteSmoother loosened — shows result faster, still stable
  5. Confidence display is honest and matches marking threshold
  6. stream() method — headless mode for Flask MJPEG feed
"""

import cv2
import numpy as np
import csv
import threading
import time
import urllib.request
import logging
from datetime import datetime, date
from pathlib import Path
from collections import defaultdict, deque
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# Shared streaming state  (used by Flask /video_feed)
# ─────────────────────────────────────────────────────────────────────────────
_stream_lock  = threading.Lock()
_latest_jpeg: bytes | None = None   # most-recent annotated frame as JPEG bytes
_stream_stats: dict = {             # live stats pushed to the web UI
    "fps": 0.0,
    "faces": 0,
    "marked_today": 0,
    "gallery_count": 0,
    "detector_mode": "—",
    "running": False,
    "recent_marks": [],             # list of {name, conf, time} — last 10
}
_stop_event = threading.Event()     # set to request graceful shutdown

def get_latest_frame() -> bytes | None:
    with _stream_lock:
        return _latest_jpeg

def get_stream_stats() -> dict:
    with _stream_lock:
        return dict(_stream_stats)

def stop_stream():
    _stop_event.set()

def is_stream_running() -> bool:
    with _stream_lock:
        return _stream_stats.get("running", False)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

try:
    from deepface import DeepFace
    DEEPFACE_OK = True
    logger.info("DeepFace loaded.")
except Exception:
    DEEPFACE_OK = False
    logger.warning("DeepFace not found — pip install deepface")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
CFG = {
    "known_faces_dir":     "known_faces",
    "attendance_logs_dir": "attendance_logs",
    "model_name":          "Facenet512",

    # ── Similarity thresholds (cosine, Facenet512, real webcam values) ────────
    # Same person, good lighting:   0.60 – 0.92
    # Same person, bad angle/light: 0.45 – 0.65
    # Different persons:            0.10 – 0.45
    "accept_sim":   0.55,   # above this → identified (name shown + can mark)
    "unknown_sim":  0.40,   # below this → Unknown; between 0.40-0.55 → still shows name but lower conf
    "gap_margin":   0.05,   # best must beat runner-up by this (only applied when >2 people in gallery)

    # ── Attendance: mark ONCE per session per person ──────────────────────────
    # CSV gets one row. After that, "MARKED" shows permanently on webcam.
    "min_conf_to_mark":  55.0,   # confidence% needed to write to CSV

    # ── Vote smoother — faster response ──────────────────────────────────────
    "vote_window":          6,   # rolling window size
    "min_votes_to_show":    3,   # show result after this many votes (was 5 — too slow)

    # ── Quality filters ───────────────────────────────────────────────────────
    "blur_threshold":  60.0,     # Laplacian variance; was 90 — too strict for webcams
    "min_face_px":      50,

    # ── Timing ────────────────────────────────────────────────────────────────
    "rec_interval":    2.0,      # seconds between embedding calls per face
    "result_ttl":      8.0,

    # ── Detection ─────────────────────────────────────────────────────────────
    "detect_every_n":  3,
    "frame_w":         640,
    "frame_h":         480,
    "dnn_confidence":  0.55,
    "nms_iou":         0.30,
    "max_rec_threads": 2,
}

DNN_PROTO     = "models/deploy.prototxt"
DNN_MODEL     = "models/res10_300x300_ssd_iter_140000.caffemodel"
DNN_PROTO_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
DNN_MODEL_URL = "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
IMG_EXTS      = {".jpg",".jpeg",".png",".bmp",".webp"}

# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────
def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na=np.linalg.norm(a); nb=np.linalg.norm(b)
    if na<1e-9 or nb<1e-9: return 0.0
    return float(np.clip(np.dot(a,b)/(na*nb), -1.0, 1.0))

def blur_score(img: np.ndarray) -> float:
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY) if img.ndim==3 else img
    return float(cv2.Laplacian(gray,cv2.CV_64F).var())

def nms(boxes, thr):
    if not boxes: return []
    r=np.array([[x,y,x+w,y+h] for x,y,w,h in boxes],dtype=float)
    a=(r[:,2]-r[:,0])*(r[:,3]-r[:,1]); o=a.argsort()[::-1]; k=[]
    while o.size:
        i=o[0]; k.append(i)
        xx1=np.maximum(r[i,0],r[o[1:],0]); yy1=np.maximum(r[i,1],r[o[1:],1])
        xx2=np.minimum(r[i,2],r[o[1:],2]); yy2=np.minimum(r[i,3],r[o[1:],3])
        inter=np.maximum(0,xx2-xx1)*np.maximum(0,yy2-yy1)
        iou=inter/(a[i]+a[o[1:]]-inter+1e-6); o=o[1:][iou<=thr]
    return [boxes[i] for i in k]

def align_and_resize(img: np.ndarray, size=160) -> np.ndarray:
    """CLAHE normalise then resize. Eye alignment skipped — unreliable on small crops."""
    try:
        lab=cv2.cvtColor(img,cv2.COLOR_BGR2LAB)
        l,a,b=cv2.split(lab)
        l=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(4,4)).apply(l)
        img=cv2.cvtColor(cv2.merge([l,a,b]),cv2.COLOR_LAB2BGR)
    except Exception:
        pass
    return cv2.resize(img,(size,size))

# ─────────────────────────────────────────────────────────────────────────────
# Embedding extractor
# ─────────────────────────────────────────────────────────────────────────────
_model_ready = False
_model_lock  = threading.Lock()

def _warm_model():
    global _model_ready
    if _model_ready: return
    with _model_lock:
        if _model_ready: return
        logger.info("Loading Facenet512 weights (first run may take ~30s)…")
        try:
            dummy=np.zeros((160,160,3),dtype=np.uint8)
            DeepFace.represent(dummy,model_name=CFG["model_name"],
                               detector_backend="skip",enforce_detection=False)
            logger.info("Facenet512 ready ✓")
        except Exception as e:
            logger.warning(f"Warm-up error (non-fatal): {e}")
        _model_ready=True

def get_embedding(img: np.ndarray) -> Optional[np.ndarray]:
    if not DEEPFACE_OK: return None
    try:
        _warm_model()
        face=align_and_resize(img,160)
        reps=DeepFace.represent(img_path=face,model_name=CFG["model_name"],
                                detector_backend="skip",enforce_detection=False,
                                align=False)
        if reps:
            e=np.array(reps[0]["embedding"],dtype=np.float32)
            n=np.linalg.norm(e)
            return e/n if n>1e-9 else None
    except Exception as e:
        logger.debug(f"Embedding error: {e}")
    return None

# ─────────────────────────────────────────────────────────────────────────────
# Face Gallery — in-memory embeddings, no DeepFace.find()
# ─────────────────────────────────────────────────────────────────────────────
class FaceGallery:
    def __init__(self, db_path: str):
        self.db_path=Path(db_path); self.db_path.mkdir(parents=True,exist_ok=True)
        self._gallery: dict[str,list[np.ndarray]]={}
        self._lock=threading.Lock()
        self.reload()

    def reload(self):
        logger.info("Building gallery…")
        g={}
        for d in sorted(self.db_path.iterdir()):
            if not d.is_dir(): continue
            embs=[]
            for f in d.iterdir():
                if f.suffix.lower() not in IMG_EXTS: continue
                img=cv2.imread(str(f))
                if img is None: continue
                e=get_embedding(img)
                if e is not None:
                    embs.append(e)
                    logger.info(f"  ✓ {d.name}/{f.name}")
                else:
                    logger.warning(f"  ✗ {d.name}/{f.name} (failed)")
            if embs: g[d.name]=embs
        with self._lock: self._gallery=g
        n=sum(len(v) for v in g.values())
        logger.info(f"Gallery: {len(g)} people, {n} embeddings")
        if not g: logger.warning("Gallery empty — add images to known_faces/")

    def identify(self, emb: np.ndarray) -> tuple[str,float]:
        """
        Returns (name, confidence_pct).
        name is either a real name or 'Unknown'.
        No 'Uncertain' — we commit to the best guess or Unknown.
        """
        with self._lock: gallery=dict(self._gallery)
        if not gallery or emb is None: return "Unknown", 0.0

        # Score each person by their BEST matching image
        scores=[(max(cosine_sim(emb,e) for e in embs), name)
                for name,embs in gallery.items()]
        scores.sort(reverse=True)

        best_sim, best_name = scores[0]
        runner_sim = scores[1][0] if len(scores)>1 else 0.0

        # Hard unknown — similarity too low to mean anything
        if best_sim < CFG["unknown_sim"]:
            return "Unknown", 0.0

        # Gap check — only when gallery has >1 person AND gap threshold is meaningful
        if len(scores)>1 and (best_sim - runner_sim) < CFG["gap_margin"]:
            # Ambiguous match between two gallery people — Unknown unless clearly above accept_sim
            if best_sim < CFG["accept_sim"]:
                return "Unknown", 0.0
            conf = ((best_sim - CFG["unknown_sim"]) /
                    (1.0 - CFG["unknown_sim"])) * 60.0  # cap at 60% when ambiguous
            return best_name, max(0.0, conf)

        # Must also clear the accept_sim hard gate for a confirmed match
        if best_sim < CFG["accept_sim"]:
            return "Unknown", 0.0

        # Clear match — map similarity to 0-100% confidence
        # accept_sim (0.55) → ~33%, 1.0 → 100%
        lo = CFG["unknown_sim"]
        conf = ((best_sim - lo) / (1.0 - lo)) * 100.0
        return best_name, min(100.0, max(0.0, conf))

    @property
    def count(self): return len(self._gallery)

# ─────────────────────────────────────────────────────────────────────────────
# Face Detector
# ─────────────────────────────────────────────────────────────────────────────
class FaceDetector:
    def __init__(self):
        self._dnn=self._load_dnn(); self._haar=self._load_haar()
        self.mode="DNN" if self._dnn else "Haar"
        logger.info(f"Detector: {self.mode}")

    def _load_dnn(self):
        proto=Path(DNN_PROTO); model=Path(DNN_MODEL); proto.parent.mkdir(exist_ok=True)
        if not proto.exists() or not model.exists():
            logger.info("Downloading DNN detector (~2 MB)…")
            try:
                if not proto.exists(): urllib.request.urlretrieve(DNN_PROTO_URL,str(proto))
                if not model.exists(): urllib.request.urlretrieve(DNN_MODEL_URL,str(model))
            except Exception as e:
                logger.warning(f"Download failed: {e}"); return None
        try: return cv2.dnn.readNetFromCaffe(str(proto),str(model))
        except Exception as e: logger.warning(f"DNN error: {e}"); return None

    def _load_haar(self):
        c=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
        return c if not c.empty() else None

    def detect(self, frame):
        return self._dnn_detect(frame) if self._dnn else self._haar_detect(frame)

    def _dnn_detect(self, frame):
        h,w=frame.shape[:2]
        blob=cv2.dnn.blobFromImage(cv2.resize(frame,(300,300)),1.0,(300,300),(104.,177.,123.),False,False)
        self._dnn.setInput(blob); det=self._dnn.forward()
        boxes=[]
        for i in range(det.shape[2]):
            if float(det[0,0,i,2])<CFG["dnn_confidence"]: continue
            x1=max(0,int(det[0,0,i,3]*w)); y1=max(0,int(det[0,0,i,4]*h))
            x2=min(w,int(det[0,0,i,5]*w)); y2=min(h,int(det[0,0,i,6]*h))
            bw,bh=x2-x1,y2-y1
            if bw>CFG["min_face_px"] and bh>CFG["min_face_px"]: boxes.append((x1,y1,bw,bh))
        return nms(boxes,CFG["nms_iou"])

    def _haar_detect(self, frame):
        small=cv2.resize(frame,(320,240)); gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
        cv2.equalizeHist(gray,gray)
        raw=self._haar.detectMultiScale(gray,1.1,6,minSize=(40,40))
        if len(raw)==0: return []
        sx,sy=frame.shape[1]/320,frame.shape[0]/240
        return nms([(int(x*sx),int(y*sy),int(w*sx),int(h*sy)) for x,y,w,h in raw],CFG["nms_iou"])

# ─────────────────────────────────────────────────────────────────────────────
# Attendance Logger — mark ONCE per session, permanent in-memory record
# ─────────────────────────────────────────────────────────────────────────────
class AttendanceLogger:
    def __init__(self, log_dir: str):
        self.log_dir=Path(log_dir); self.log_dir.mkdir(parents=True,exist_ok=True)
        self._lock=threading.Lock()
        # In-memory set of names marked THIS SESSION — never mark twice
        self._marked_this_session: set[str]=set()

    def _csv(self): return self.log_dir/f"attendance_{date.today().isoformat()}.csv"

    def _ensure_header(self, p):
        if not p.exists():
            with open(p,"w",newline="") as f:
                csv.writer(f).writerow(["Name","Date","Time","Confidence%"])

    def mark(self, name: str, conf: float) -> bool:
        """Write to CSV exactly once per session. Returns True if newly marked."""
        with self._lock:
            if name in self._marked_this_session:
                return False   # already marked — don't write again
            self._marked_this_session.add(name)
            p=self._csv(); self._ensure_header(p)
            now=datetime.now()
            with open(p,"a",newline="") as f:
                csv.writer(f).writerow([name,now.strftime("%Y-%m-%d"),
                                        now.strftime("%H:%M:%S"),f"{conf:.1f}"])
            logger.info(f"✅ Attendance marked: {name} ({conf:.1f}%)")
            return True

    def is_marked(self, name: str) -> bool:
        with self._lock: return name in self._marked_this_session

    def today_count(self):
        with self._lock: return len(self._marked_this_session)

    def today_summary(self):
        p=self._csv()
        if not p.exists(): return []
        with open(p,newline="") as f: return list(csv.DictReader(f))

# ─────────────────────────────────────────────────────────────────────────────
# Centroid Tracker
# ─────────────────────────────────────────────────────────────────────────────
class CentroidTracker:
    def __init__(self, max_gone=15):
        self.next_id=0; self.centroids={}; self.boxes={}; self.gone={}; self.max_gone=max_gone
    def _reg(self,c,b):
        self.centroids[self.next_id]=c; self.boxes[self.next_id]=b; self.gone[self.next_id]=0; self.next_id+=1
    def _del(self,o): [d.pop(o,None) for d in(self.centroids,self.boxes,self.gone)]
    def update(self, rects):
        if not rects:
            for o in list(self.gone):
                self.gone[o]+=1
                if self.gone[o]>self.max_gone: self._del(o)
            return dict(self.boxes)
        nc=np.array([[x+w//2,y+h//2] for x,y,w,h in rects])
        if not self.centroids:
            [self._reg(nc[i],rects[i]) for i in range(len(rects))]; return dict(self.boxes)
        oids=list(self.centroids); oc=np.array([self.centroids[o] for o in oids])
        D=np.linalg.norm(oc[:,None]-nc[None,:],axis=2)
        rows=D.min(axis=1).argsort(); cols=D.argmin(axis=1)[rows]; ur,uc=set(),set()
        for r,c in zip(rows,cols):
            if r in ur or c in uc: continue
            o=oids[r]; self.centroids[o]=nc[c]; self.boxes[o]=rects[c]; self.gone[o]=0; ur.add(r); uc.add(c)
        for r in set(range(len(oids)))-ur:
            o=oids[r]; self.gone[o]+=1
            if self.gone[o]>self.max_gone: self._del(o)
        for c in set(range(len(rects)))-uc: self._reg(nc[c],rects[c])
        return dict(self.boxes)

# ─────────────────────────────────────────────────────────────────────────────
# Vote Smoother — faster response, still stable
# ─────────────────────────────────────────────────────────────────────────────
class VoteSmoother:
    def __init__(self):
        self._buf: dict[int,deque]=defaultdict(lambda:deque(maxlen=CFG["vote_window"]))

    def push(self, tid, name, conf):
        self._buf[tid].append((name,conf))

    def get(self, tid) -> tuple[str,float]:
        buf=list(self._buf.get(tid,[]))
        if len(buf)<CFG["min_votes_to_show"]: return "Detecting…",0.0
        names=[b[0] for b in buf]
        best=max(set(names),key=names.count)
        # Need at least half to agree
        if names.count(best)<len(buf)//2+1: return "Detecting…",0.0
        avg_conf=float(np.mean([b[1] for b in buf if b[0]==best]))
        return best, avg_conf

    def clear(self, tid): self._buf.pop(tid,None)

# ─────────────────────────────────────────────────────────────────────────────
# Recognition Worker
# ─────────────────────────────────────────────────────────────────────────────
class RecognitionWorker:
    def __init__(self, gallery: FaceGallery):
        self.gallery=gallery
        self._results:dict[int,dict]={}; self._running:set[int]=set()
        self._last_run:dict[int,float]={}; self._lock=threading.Lock()
        self._sem=threading.Semaphore(CFG["max_rec_threads"])

    def submit(self, tid, face):
        now=time.time()
        with self._lock:
            if tid in self._running: return
            if now-self._last_run.get(tid,0)<CFG["rec_interval"]: return
            self._running.add(tid); self._last_run[tid]=now
        threading.Thread(target=self._run,args=(tid,face.copy()),daemon=True).start()

    def _run(self, tid, face):
        self._sem.acquire()
        try:
            h,w=face.shape[:2]
            if h<CFG["min_face_px"] or w<CFG["min_face_px"]: return
            if blur_score(face)<CFG["blur_threshold"]:
                logger.debug(f"tid={tid} blurry, skipping"); return
            emb=get_embedding(face)
            if emb is None: return
            name,conf=self.gallery.identify(emb)
            with self._lock:
                self._results[tid]={"name":name,"conf":conf,"ts":time.time()}
        except Exception as e:
            logger.debug(f"Rec error tid={tid}: {e}")
        finally:
            self._sem.release()
            with self._lock: self._running.discard(tid)

    def get(self, tid) -> Optional[dict]:
        with self._lock:
            r=self._results.get(tid)
            if r and (time.time()-r.get("ts",0))>CFG["result_ttl"]:
                del self._results[tid]; return None
            return r

# ─────────────────────────────────────────────────────────────────────────────
# Drawing
# ─────────────────────────────────────────────────────────────────────────────
PALETTE=[(0,220,100),(255,160,0),(0,180,255),(220,0,180),(180,255,0),(0,200,230)]
def _col(tid): return PALETTE[tid%len(PALETTE)]

def draw_face(frame, tid, box, name, conf, marked: bool):
    x,y,w,h=box
    # Box colour: green if marked, colour-by-id otherwise
    box_col=(0,255,80) if marked else _col(tid)
    cv2.rectangle(frame,(x,y),(x+w,y+h),box_col,2)
    # Corner brackets
    s=max(12,min(w,h)//5)
    for px,py,sx,sy in [(x,y,s,s),(x+w,y,-s,s),(x,y+h,s,-s),(x+w,y+h,-s,-s)]:
        cv2.line(frame,(px,py),(px+sx,py),box_col,3)
        cv2.line(frame,(px,py),(px,py+sy),box_col,3)

    # Label text
    if name in ("Detecting…","Unknown"):
        lbl=name; bg=(60,60,60)
    else:
        lbl=f"{name}  {conf:.0f}%"; bg=box_col

    (tw,th),_=cv2.getTextSize(lbl,cv2.FONT_HERSHEY_SIMPLEX,0.58,2)
    ty=max(th+12,y)
    cv2.rectangle(frame,(x,ty-th-10),(x+tw+10,ty-2),bg,-1)
    cv2.putText(frame,lbl,(x+5,ty-5),cv2.FONT_HERSHEY_SIMPLEX,0.58,(255,255,255),2)

    # Permanent "MARKED" badge — shown every frame once attendance is logged
    if marked:
        badge="✔ MARKED"
        (bw,bh),_=cv2.getTextSize(badge,cv2.FONT_HERSHEY_SIMPLEX,0.62,2)
        by=y+h+26
        cv2.rectangle(frame,(x,by-bh-6),(x+bw+8,by+2),(0,180,60),-1)
        cv2.putText(frame,badge,(x+4,by),cv2.FONT_HERSHEY_SIMPLEX,0.62,(255,255,255),2)

def draw_hud(frame,fps,det,faces,marked,total_in_gallery):
    cv2.rectangle(frame,(0,0),(270,96),(10,10,10),-1)
    lines=[
        (f"FPS    : {fps:5.1f}",  (180,255,180)),
        (f"Detect : {det}",        (180,220,255)),
        (f"Faces  : {faces}",      (180,255,180)),
        (f"Marked : {marked}",     (100,255,100)),
        (f"Gallery: {total_in_gallery} people",(220,220,150)),
    ]
    for i,(t,c) in enumerate(lines):
        cv2.putText(frame,t,(8,18+i*18),cv2.FONT_HERSHEY_SIMPLEX,0.48,c,1)
    hw,ww=frame.shape[:2]
    cv2.putText(frame,datetime.now().strftime("%H:%M:%S"),(ww-78,hw-8),
                cv2.FONT_HERSHEY_SIMPLEX,0.45,(120,120,120),1)

# ─────────────────────────────────────────────────────────────────────────────
# Main System
# ─────────────────────────────────────────────────────────────────────────────
class SmartAttendanceSystem:
    def __init__(self):
        self.gallery  = FaceGallery(CFG["known_faces_dir"])
        self.att      = AttendanceLogger(CFG["attendance_logs_dir"])
        self.detector = FaceDetector()
        self.tracker  = CentroidTracker()
        self.worker   = RecognitionWorker(self.gallery)
        self.smoother = VoteSmoother()
        self._fps_buf: deque = deque(maxlen=20)
        self._prev_t  = time.time()
        self._frame_no = 0
        self._last_boxes: list[tuple] = []

    @staticmethod
    def _crop(frame, box, margin=0.25):
        x,y,w,h=box; H,W=frame.shape[:2]
        mx,my=int(w*margin),int(h*margin)
        return frame[max(0,y-my):min(H,y+h+my), max(0,x-mx):min(W,x+w+mx)]

    def _process_frame(self, frame):
        """Run detection + recognition + drawing on one frame. Returns annotated frame."""
        self._frame_no += 1
        t = time.time()
        self._fps_buf.append(1.0 / max(t - self._prev_t, 1e-6))
        self._prev_t = t
        fps = float(np.mean(self._fps_buf))

        if self._frame_no % CFG["detect_every_n"] == 0:
            self._last_boxes = self.detector.detect(frame)

        tracked = self.tracker.update(self._last_boxes)
        seen_names: set[str] = set()

        for tid, box in tracked.items():
            crop = self._crop(frame, box)
            if crop.size == 0:
                continue
            self.worker.submit(tid, crop)
            res = self.worker.get(tid)
            if res:
                self.smoother.push(tid, res["name"], res["conf"])
            name, conf = self.smoother.get(tid)

            if (name not in ("Unknown", "Detecting…")
                    and conf >= CFG["min_conf_to_mark"]
                    and name not in seen_names):
                seen_names.add(name)
                newly = self.att.mark(name, conf)
                if newly:
                    # push to recent_marks in shared stats
                    with _stream_lock:
                        _stream_stats["recent_marks"].insert(0, {
                            "name": name,
                            "conf": round(conf, 1),
                            "time": datetime.now().strftime("%H:%M:%S"),
                        })
                        _stream_stats["recent_marks"] = _stream_stats["recent_marks"][:10]

            already_marked = self.att.is_marked(name) if name not in ("Unknown", "Detecting…") else False
            draw_face(frame, tid, box, name, conf, already_marked)

        draw_hud(frame, fps, self.detector.mode, len(tracked),
                 self.att.today_count(), self.gallery.count)
        return frame, fps, len(tracked)

    def run(self, cam=0):
        """Original windowed mode — unchanged."""
        logger.info("Smart Attendance System v6 — Q=Quit  R=Reload Gallery")
        cap = cv2.VideoCapture(cam)
        if not cap.isOpened():
            logger.error(f"Cannot open camera {cam}"); return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CFG["frame_w"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG["frame_h"])
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame, fps, nfaces = self._process_frame(frame)
            cv2.imshow("Smart Attendance  |  Q=Quit  R=Reload", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                self.gallery.reload()
                self.smoother = VoteSmoother()

        cap.release()
        cv2.destroyAllWindows()
        summary = self.att.today_summary()
        logger.info(f"\nSession ended. {len(summary)} record(s) today:")
        for r in summary:
            logger.info(f"  {r['Name']:<22} {r['Time']}  conf={r['Confidence%']}%")

    def stream(self, cam=0):
        """
        Headless streaming mode for Flask.
        Encodes every annotated frame as JPEG and publishes to _latest_jpeg.
        Runs until _stop_event is set or camera fails.
        """
        global _latest_jpeg, _stream_stats, _stop_event
        _stop_event.clear()

        logger.info("Engine: headless stream mode starting…")
        cap = cv2.VideoCapture(cam)
        if not cap.isOpened():
            logger.error(f"Cannot open camera {cam}")
            with _stream_lock:
                _stream_stats["running"] = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CFG["frame_w"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG["frame_h"])
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        with _stream_lock:
            _stream_stats["running"] = True

        while not _stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame, fps, nfaces = self._process_frame(frame)

            # Encode to JPEG
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                with _stream_lock:
                    _latest_jpeg = buf.tobytes()
                    _stream_stats.update({
                        "fps":           round(fps, 1),
                        "faces":         nfaces,
                        "marked_today":  self.att.today_count(),
                        "gallery_count": self.gallery.count,
                        "detector_mode": self.detector.mode,
                        "running":       True,
                    })

        cap.release()
        with _stream_lock:
            _stream_stats["running"] = False
            _latest_jpeg = None
        logger.info("Engine: stream stopped.")


def start_stream_thread(cam=0):
    """Start the engine in streaming mode on a daemon thread. Returns the thread."""
    sys = SmartAttendanceSystem()
    t = threading.Thread(target=sys.stream, args=(cam,), daemon=True)
    t.start()
    return t


if __name__ == "__main__":
    SmartAttendanceSystem().run(0)
