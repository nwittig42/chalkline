"""Draw what the field finder sees on one frame of a clip, the way the pipeline's first frame does.
  python scripts/debug_anchor.py <clip> <seconds> <out.jpg> [hs|college|nfl]"""
import sys, cv2, numpy as np
sys.path.insert(0, "src")
from playbook_cv import field as F
clip, t, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
F.set_profile(sys.argv[4] if len(sys.argv) > 4 else "hs")
cap = cv2.VideoCapture(clip); n = int(cap.get(7)); fps = cap.get(5)
sc = min(1.0, 720.0 / cap.get(4))
small = lambda im: im if sc == 1 else cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
frames = []
for i in np.linspace(0, n - 1, 14).astype(int):
    cap.set(1, int(i)); ok, f = cap.read()
    if ok: frames.append(small(f))
ign = F.static_overlay_mask(frames)
cap.set(1, int(t * fps)); ok, f = cap.read(); full = (f.shape[1], f.shape[0])
from ultralytics import YOLO
boxes = YOLO("yolo11m.pt").predict(f, classes=[0], imgsz=1600, conf=0.2, iou=0.6, device="cpu", verbose=False)[0].boxes.xyxy.cpu().numpy()
f = small(f)
A, wsize, view = F.estimate_rectification(f, ign)
work, wign = f, ign
if A is not None:
    work = cv2.warpAffine(f, A[:2], wsize); wign = cv2.warpAffine(ign, A[:2], wsize)
to_work = (A if A is not None else np.eye(3)) @ np.diag([sc, sc, 1.0])
ok_feet = F.feet_in_view(boxes, full[1])
fb = boxes[ok_feet]
feet = np.stack([(fb[:, 0] + fb[:, 2]) / 2, fb[:, 3]], 1) @ to_work[:2, :2].T + to_work[:2, 2]
people = F.people_mask(boxes, to_work, (work.shape[1], work.shape[0]))
det = F.detect(work, cv2.bitwise_or(wign, people), None)
found = F.label_anchor_search(det, work.shape[:2], np.linalg.inv(to_work), full, work, feet, single_row=A is not None)
if not found:
    F.label_anchor(det, work.shape[:2])
print("search", found)
H0 = det.anchor_H if found else F.solve(det, work.shape[:2])[0]
if H0 is not None:
    print("bench on field:", F.bench_inside(F.project(H0, feet)))
    for x, y in feet.astype(int):
        cv2.circle(work, (x, y), 5, (0, 0, 255), -1)
H, npts = F.solve(det, work.shape[:2])
if found and (H is None or F.disagreement(H, det.anchor_H, work.shape[:2]) > 1.5):
    H = det.anchor_H; print('kept search answer')
cx = work.shape[1] / 2
print("view", view, "| lines", [(l.index, round(l.x_at(work.shape[0] * .45))) for l in det.lines], "| rows", [(r.kind, r.n, round(r.y_at(cx))) for r in det.rows],
      "| sides", [round(s.y_at(cx)) for s in det.sidelines], "| pts", npts, "| H", H is not None)
dbg = F.draw_debug(work, det, H)
if H is not None:  # the fitted field, drawn back onto the picture: sidelines red, hash rows white, yard lines cyan
    Hi = np.linalg.inv(H)
    xs = [5.0 * l.index for l in det.lines if l.index is not None]
    x0, x1 = min(xs) - 10, max(xs) + 10
    for y, col in ((0, (0, 0, 255)), (F.HASH_FAR, (255, 255, 255)), (F.HASH_NEAR, (255, 255, 255)), (F.FIELD_WIDTH, (0, 0, 255))):
        q = F.project(Hi, np.array([[x0, y], [x1, y]])).astype(int)
        cv2.line(dbg, tuple(q[0]), tuple(q[1]), col, 3, cv2.LINE_AA)
    for x in np.arange(x0, x1 + 1, 5):
        q = F.project(Hi, np.array([[x, 0], [x, F.FIELD_WIDTH]])).astype(int)
        cv2.line(dbg, tuple(q[0]), tuple(q[1]), (255, 255, 0), 1, cv2.LINE_AA)
cv2.imwrite(out, dbg); cv2.imwrite(out.replace(".jpg", "_w.png"), det.white)
