"""Build a football-specific player detector without hand labelling.

A big, slow "teacher" model looks at each frame whole and in four zoomed tiles, so it finds small
and half-hidden players the stock model misses. Its boxes are kept only if the player's feet are on
the playing field (using the yard-line map), which teaches the new model to ignore benches, chain
crews and fans. A smaller, fast "student" model is then trained on those boxes.

The labels are machine-made, not hand-checked: scores against them say how well the student copies
the teacher, not how right it is.

  python scripts/make_detector.py label   # write data/detector/{images,labels}
  python scripts/make_detector.py train   # fine-tune, weights land in models/football_players.pt
"""
import argparse, json, random, shutil, sys, zlib
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "src")
from playbook_cv import field as F

ROOT = Path("data/detector")
SOURCES = [("data/clips/hs_wide_tight", "hs"), ("data/clips/all22_osu_texas", "college"), ("data/clips", "college")]


def field_map(frame):
    """Homography from full-resolution pixels to field yards for one frame, or None."""
    h = frame.shape[0]
    sc = min(1.0, 720.0 / h)
    small = frame if sc == 1.0 else cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    A, wsize, view = F.estimate_rectification(small, None)
    if view in ("endzone", "unreadable", "no lines", "degenerate"):
        return None
    work = cv2.warpAffine(small, A[:2], wsize) if A is not None else small
    det = F.detect(work, np.zeros(work.shape[:2], np.uint8), np.zeros((0, 4)), seed=0)
    F.label_anchor(det, work.shape[:2])
    H, _ = F.solve(det, work.shape[:2])
    if H is None:
        return None
    S = np.diag([sc, sc, 1.0])
    return H @ (A @ S if A is not None else S)


def teacher_boxes(model, frame, device):
    import torch, torchvision
    h, w = frame.shape[:2]
    out = []

    def run(img, ox, oy, inner):
        r = model.predict(img, classes=[0], imgsz=1600, conf=0.25, iou=0.6, device=device, verbose=False)[0]
        if r.boxes is None:
            return
        for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            ih, iw = img.shape[:2]
            # a box cut off by an inner tile edge is half a player: let the neighbouring tile have it
            if inner and ((x1 < 3 and ox > 0) or (y1 < 3 and oy > 0) or (x2 > iw - 3 and ox + iw < w) or (y2 > ih - 3 and oy + ih < h)):
                continue
            out.append([x1 + ox, y1 + oy, x2 + ox, y2 + oy, c])

    run(frame, 0, 0, False)
    tw, th = int(w * 0.6), int(h * 0.6)
    for ox in (0, w - tw):
        for oy in (0, h - th):
            run(frame[oy:oy + th, ox:ox + tw], ox, oy, True)
    if not out:
        return np.zeros((0, 5))
    b = torch.tensor(np.array(out), dtype=torch.float32)
    keep = torchvision.ops.nms(b[:, :4], b[:, 4], 0.55)
    return b[keep].numpy()


def label(a):
    from ultralytics import YOLO
    model = YOLO(a.teacher)
    random.seed(0)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    stats = {"frames": 0, "kept": 0, "no_field": 0, "boxes": 0, "dropped_off_field": 0}
    for folder, profile in SOURCES:
        F.set_profile(profile)
        for clip in sorted(Path(folder).glob("*.mp4")):
            cap = cv2.VideoCapture(str(clip))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            split = "val" if (zlib.crc32(clip.stem.encode()) % 6 == 0) else "train"  # whole clips held out, never single frames
            for fi in range(5, n, a.step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, frame = cap.read()
                if not ok:
                    break
                stats["frames"] += 1
                H = field_map(frame)
                if H is None:
                    stats["no_field"] += 1
                    if fi == 5:
                        break  # not a wide field view: skip the whole clip
                    continue
                boxes = teacher_boxes(model, frame, a.device)
                if not len(boxes):
                    continue
                feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], 1)
                y = F.project(H, feet)[:, 1]
                on = (y > -0.5) & (y < 160 / 3 + 0.5)
                stats["dropped_off_field"] += int((~on).sum())
                boxes = boxes[on]
                if len(boxes) < 8:
                    continue
                h, w = frame.shape[:2]
                name = f"{clip.stem}_{fi:04d}"
                cv2.imwrite(str(ROOT / "images" / split / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                lines = [f"0 {(b[0] + b[2]) / 2 / w:.6f} {(b[1] + b[3]) / 2 / h:.6f} {(b[2] - b[0]) / w:.6f} {(b[3] - b[1]) / h:.6f}"
                         for b in boxes]
                (ROOT / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
                stats["kept"] += 1
                stats["boxes"] += len(boxes)
            cap.release()
            print(clip.name, stats, flush=True)
    (ROOT / "data.yaml").write_text(f"path: {ROOT.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: player\n")
    (ROOT / "label_stats.json").write_text(json.dumps(stats, indent=1))


def train(a):
    from ultralytics import YOLO
    model = YOLO(a.student)
    model.train(data=str(ROOT / "data.yaml"), imgsz=960, epochs=a.epochs, batch=2, device=a.device, workers=2,
                project="runs", name="football_players", exist_ok=True, patience=8, mosaic=0.5, fliplr=0.5, plots=False)
    Path("models").mkdir(exist_ok=True)
    shutil.copy("runs/detect/runs/football_players/weights/best.pt", "models/football_players.pt")
    print("saved models/football_players.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["label", "train"])
    ap.add_argument("--teacher", default="yolo11x.pt")
    ap.add_argument("--student", default="yolo11m.pt")
    ap.add_argument("--step", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    label(a) if a.cmd == "label" else train(a)
