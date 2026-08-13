"""
register_face.py  —  Face registration tool for Smart Attendance System v5

Modes
─────
  Batch import (your use case):
    python register_face.py --batch registered_faces
      Reads:  registered_faces/<PersonName>/*.jpg  (or png/bmp/webp)
      Writes: known_faces/<PersonName>/*.jpg   (face-cropped, validated)

  Single webcam enrol:
    python register_face.py --name "Alice" --samples 5

  Single image:
    python register_face.py --name "Bob" --image bob.jpg

  List registered people:
    python register_face.py --list

  Remove a person:
    python register_face.py --remove "Alice"
"""

import cv2
import argparse
import sys
import time
import shutil
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Directories ───────────────────────────────────────────────────────────────
KNOWN_FACES_DIR    = "known_faces"       # destination (used by attendance engine)
DEFAULT_BATCH_SRC  = "registered_faces"  # your source folder

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ── DNN face detector (same as engine — ensures consistency) ──────────────────
DNN_PROTO     = "models/deploy.prototxt"
DNN_MODEL     = "models/res10_300x300_ssd_iter_140000.caffemodel"
DNN_PROTO_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
DNN_MODEL_URL = "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

CASCADE_PATH  = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


# ─────────────────────────────────────────────────────────────────────────────
# Face Detector (reuses same DNN as the engine for consistency)
# ─────────────────────────────────────────────────────────────────────────────
class _Detector:
    def __init__(self):
        self._net  = self._load_dnn()
        self._haar = cv2.CascadeClassifier(CASCADE_PATH)
        mode = "DNN" if self._net else "Haar"
        logger.info(f"Detector: {mode}")

    def _load_dnn(self):
        import urllib.request
        proto = Path(DNN_PROTO); model = Path(DNN_MODEL)
        proto.parent.mkdir(exist_ok=True)
        if not proto.exists() or not model.exists():
            logger.info("Downloading face detector model (~2 MB)…")
            try:
                if not proto.exists(): urllib.request.urlretrieve(DNN_PROTO_URL, str(proto))
                if not model.exists(): urllib.request.urlretrieve(DNN_MODEL_URL, str(model))
            except Exception as e:
                logger.warning(f"Download failed ({e}), using Haar fallback.")
                return None
        try:
            return cv2.dnn.readNetFromCaffe(str(proto), str(model))
        except Exception:
            return None

    def largest_face(self, img: "np.ndarray", conf_thresh=0.50):
        """
        Returns (x,y,w,h) of the largest detected face, or None.
        Confidence threshold is lower here (0.50) so batch photos still pass.
        """
        import numpy as np
        h, w = img.shape[:2]
        if self._net:
            blob = cv2.dnn.blobFromImage(cv2.resize(img,(300,300)), 1.0, (300,300),
                                         (104.,177.,123.), False, False)
            self._net.setInput(blob); det = self._net.forward()
            best, best_box = 0.0, None
            for i in range(det.shape[2]):
                c = float(det[0,0,i,2])
                if c < conf_thresh: continue
                x1=max(0,int(det[0,0,i,3]*w)); y1=max(0,int(det[0,0,i,4]*h))
                x2=min(w,int(det[0,0,i,5]*w)); y2=min(h,int(det[0,0,i,6]*h))
                bw,bh = x2-x1, y2-y1
                if bw>20 and bh>20 and c>best:
                    best=c; best_box=(x1,y1,bw,bh)
            return best_box
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = self._haar.detectMultiScale(gray,1.1,5,minSize=(60,60))
            if len(faces)==0: return None
            return tuple(max(faces, key=lambda f: f[2]*f[3]))


_detector = None
def get_detector():
    global _detector
    if _detector is None:
        _detector = _Detector()
    return _detector


# ─────────────────────────────────────────────────────────────────────────────
# Core helpers
# ─────────────────────────────────────────────────────────────────────────────
def _dest_dir(name: str) -> Path:
    p = Path(KNOWN_FACES_DIR) / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def _is_image(f: Path) -> bool:
    return f.suffix.lower() in IMG_EXTS


def _crop_face(img, box, margin=0.25):
    """Crop face with generous margin for better embeddings."""
    x, y, w, h = box
    H, W = img.shape[:2]
    mx, my = int(w*margin), int(h*margin)
    x1,y1 = max(0,x-mx), max(0,y-my)
    x2,y2 = min(W,x+w+mx), min(H,y+h+my)
    return img[y1:y2, x1:x2]


def _delete_stale_pkl():
    """Remove DeepFace embedding cache so engine rebuilds on next start."""
    for pkl in Path(KNOWN_FACES_DIR).glob("*.pkl"):
        try: pkl.unlink(); logger.debug(f"Removed cache: {pkl.name}")
        except Exception: pass


# ─────────────────────────────────────────────────────────────────────────────
# BATCH IMPORT  ← main feature
# ─────────────────────────────────────────────────────────────────────────────
def batch_import(src_root: str, overwrite: bool = False):
    """
    Import from:
        <src_root>/
            Alice/
                photo1.jpg
                photo2.jpg
            Bob/
                img_001.png
            ...

    For each image:
      1. Detect face with DNN detector
      2. Crop + save to known_faces/<Name>/
      3. Skip if no face found (with warning)
      4. Skip duplicates unless --overwrite
    """
    root = Path(src_root)
    if not root.exists():
        logger.error(f"Source folder not found: {src_root}")
        logger.error(f"Expected: {src_root}/<PersonName>/<images>")
        sys.exit(1)

    person_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    if not person_dirs:
        logger.error(f"No person sub-folders found inside '{src_root}'")
        logger.error("Structure should be:  registered_faces/Alice/photo.jpg")
        sys.exit(1)

    det = get_detector()

    total_people  = 0
    total_ok      = 0
    total_skipped = 0
    total_no_face = 0

    print()
    print("═"*55)
    print(f"  BATCH IMPORT from: {root.resolve()}")
    print(f"  Destination:       {Path(KNOWN_FACES_DIR).resolve()}")
    print(f"  People found:      {len(person_dirs)}")
    print("═"*55)

    for person_dir in person_dirs:
        name   = person_dir.name
        images = sorted([f for f in person_dir.iterdir() if _is_image(f)])

        if not images:
            logger.warning(f"  [{name}] No images found — skipping")
            continue

        dest_dir = _dest_dir(name)
        ok = skipped = no_face = 0

        print(f"\n  👤 {name}  ({len(images)} image(s))")

        for img_path in images:
            dest = dest_dir / img_path.name

            # Skip existing unless --overwrite
            if dest.exists() and not overwrite:
                skipped += 1
                print(f"     ⏭  {img_path.name}  (already registered, use --overwrite to replace)")
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                logger.warning(f"     ✗  {img_path.name}  (cannot read file)")
                no_face += 1
                continue

            box = det.largest_face(img)
            if box is None:
                no_face += 1
                print(f"     ✗  {img_path.name}  ← NO FACE DETECTED (check lighting/angle)")
                continue

            face = _crop_face(img, box, margin=0.25)
            cv2.imwrite(str(dest), face)
            ok += 1
            print(f"     ✓  {img_path.name}  → {dest.name}")

        total_ok      += ok
        total_skipped += skipped
        total_no_face += no_face
        if ok > 0:
            total_people += 1
            print(f"     → {ok} saved, {skipped} skipped, {no_face} no-face")
        else:
            print(f"     ⚠  No usable images saved for {name}")

    _delete_stale_pkl()

    print()
    print("═"*55)
    print(f"  ✅  BATCH IMPORT COMPLETE")
    print(f"  People registered : {total_people}")
    print(f"  Images saved      : {total_ok}")
    print(f"  Already existed   : {total_skipped}")
    print(f"  No face detected  : {total_no_face}")
    print("═"*55)
    print()

    if total_no_face > 0:
        print("  Tip: For images where no face was detected, try:")
        print("    • Better lighting (avoid backlighting)")
        print("    • Face looking more toward the camera")
        print("    • Larger face in frame (not too distant)")
        print()

    if total_ok > 0:
        print("  ✅ Run the attendance system — gallery will auto-rebuild.")
        print()


# ─────────────────────────────────────────────────────────────────────────────
# WEBCAM ENROL
# ─────────────────────────────────────────────────────────────────────────────
def register_webcam(name: str, num_samples: int = 5, camera: int = 0):
    det  = get_detector()
    cap  = cv2.VideoCapture(camera)
    if not cap.isOpened():
        logger.error("Cannot open webcam."); sys.exit(1)

    dest_dir     = _dest_dir(name)
    saved        = 0
    last_capture = 0.0
    INTERVAL     = 1.5   # seconds between auto-captures

    logger.info(f"Enrolling '{name}' — target {num_samples} samples")
    print("  SPACE = capture now   |   Q = quit   |   auto-captures every 1.5s")

    while saved < num_samples:
        ret, frame = cap.read()
        if not ret: break
        display = frame.copy()
        box     = det.largest_face(frame)
        now     = time.time()

        if box:
            x,y,w,h = box
            cv2.rectangle(display,(x,y),(x+w,y+h),(0,220,80),2)
            s=max(10,min(w,h)//5)
            for px,py,sx,sy in [(x,y,s,s),(x+w,y,-s,s),(x,y+h,s,-s),(x+w,y+h,-s,-s)]:
                cv2.line(display,(px,py),(px+sx,py),(0,220,80),3)
                cv2.line(display,(px,py),(px,py+sy),(0,220,80),3)
        else:
            cv2.putText(display,"No face detected",(10,100),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,80,255),2)

        # Progress bar
        pct = int((saved/num_samples)*220)
        cv2.rectangle(display,(10,display.shape[0]-25),(230,display.shape[0]-10),(40,40,40),-1)
        cv2.rectangle(display,(10,display.shape[0]-25),(10+pct,display.shape[0]-10),(0,220,80),-1)
        cv2.putText(display,f"Enrolling: {name}  [{saved}/{num_samples}]",
                    (10,30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,200,0),2)

        cv2.imshow("Register Face  |  SPACE=Capture  Q=Quit", display)
        key = cv2.waitKey(1) & 0xFF

        do_capture = box is not None and (key==ord(" ") or (now-last_capture)>=INTERVAL)
        if do_capture:
            face = _crop_face(frame, box)
            ts   = int(time.time()*1000)
            path = dest_dir / f"{name}_{ts}.jpg"
            cv2.imwrite(str(path), face)
            saved += 1; last_capture = now
            logger.info(f"  [{saved}/{num_samples}] Saved {path.name}")
            # Flash
            flash = display.copy()
            cv2.rectangle(flash,(0,0),(frame.shape[1],frame.shape[0]),(0,255,100),12)
            cv2.imshow("Register Face  |  SPACE=Capture  Q=Quit", flash)
            cv2.waitKey(150)
        elif key==ord("q"):
            break

    cap.release(); cv2.destroyAllWindows()
    _delete_stale_pkl()
    if saved:
        logger.info(f"✅ Enrolled '{name}' — {saved} image(s) saved to {dest_dir}")
    else:
        logger.warning("No images saved.")


# ─────────────────────────────────────────────────────────────────────────────
# SINGLE IMAGE
# ─────────────────────────────────────────────────────────────────────────────
def register_image(name: str, image_path: str):
    img = cv2.imread(image_path)
    if img is None:
        logger.error(f"Cannot read: {image_path}"); sys.exit(1)

    det  = get_detector()
    box  = det.largest_face(img)
    dest = _dest_dir(name) / Path(image_path).name

    if box:
        face = _crop_face(img, box)
        cv2.imwrite(str(dest), face)
        logger.info(f"✅ '{name}' registered from {image_path} (face cropped)")
    else:
        shutil.copy2(image_path, dest)
        logger.warning(f"No face detected in image — saved as-is. Check photo quality.")

    _delete_stale_pkl()


# ─────────────────────────────────────────────────────────────────────────────
# LIST
# ─────────────────────────────────────────────────────────────────────────────
def list_registered():
    db = Path(KNOWN_FACES_DIR)
    if not db.exists() or not any(db.iterdir()):
        print("No people registered yet."); return
    print()
    print("─"*45)
    print(f"  {'Name':<25} {'Images':>6}")
    print("─"*45)
    total_imgs = 0
    for folder in sorted(db.iterdir()):
        if folder.is_dir():
            imgs = len([f for f in folder.iterdir() if _is_image(f)])
            print(f"  {folder.name:<25} {imgs:>6}")
            total_imgs += imgs
    print("─"*45)
    print(f"  {'Total images':<25} {total_imgs:>6}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# REMOVE
# ─────────────────────────────────────────────────────────────────────────────
def remove_person(name: str):
    folder = Path(KNOWN_FACES_DIR) / name
    if not folder.exists():
        logger.error(f"'{name}' not found in known_faces."); return
    confirm = input(f"Delete all data for '{name}'? [y/N] ").strip().lower()
    if confirm == "y":
        shutil.rmtree(folder)
        _delete_stale_pkl()
        logger.info(f"✅ Removed '{name}'")
    else:
        logger.info("Cancelled.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Face registration tool for Smart Attendance System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Batch import from registered_faces/ folder (default path)
  python register_face.py --batch

  # Batch import from a custom folder path
  python register_face.py --batch /path/to/registered_faces

  # Webcam enrol
  python register_face.py --name "Alice" --samples 5

  # From existing photo
  python register_face.py --name "Bob" --image bob.jpg

  # List everyone registered
  python register_face.py --list

  # Remove a person
  python register_face.py --remove "Alice"
        """
    )

    parser.add_argument("--batch",    "-b",  nargs="?", const=DEFAULT_BATCH_SRC, metavar="FOLDER",
                        help=f"Batch import from folder (default: '{DEFAULT_BATCH_SRC}')")
    parser.add_argument("--name",     "-n",  help="Person name (webcam/image mode)")
    parser.add_argument("--image",    "-i",  help="Path to image file")
    parser.add_argument("--samples",  "-s",  type=int, default=5, help="Webcam samples (default 5)")
    parser.add_argument("--camera",   "-c",  type=int, default=0, help="Camera index (default 0)")
    parser.add_argument("--overwrite","-o",  action="store_true",
                        help="Overwrite images that already exist in known_faces")
    parser.add_argument("--list",     "-l",  action="store_true", help="List registered people")
    parser.add_argument("--remove",   "-r",  metavar="NAME",      help="Remove a registered person")

    args = parser.parse_args()

    if args.list:
        list_registered()

    elif args.remove:
        remove_person(args.remove)

    elif args.batch is not None:
        batch_import(args.batch, overwrite=args.overwrite)

    elif args.name:
        if args.image:
            register_image(args.name, args.image)
        else:
            register_webcam(args.name, args.samples, args.camera)

    else:
        # No args given → default to batch import from registered_faces/
        src = Path(DEFAULT_BATCH_SRC)
        if src.exists():
            print(f"No arguments given — running batch import from '{DEFAULT_BATCH_SRC}/'")
            batch_import(str(src))
        else:
            parser.print_help()
            print(f"\nTip: Put your images in '{DEFAULT_BATCH_SRC}/<PersonName>/' and run:")
            print(f"     python register_face.py --batch")
