import sys, cv2, numpy as np
sys.path.insert(0, "src")
from playbook_cv import field as F
clip, t = sys.argv[1], float(sys.argv[2])
cap = cv2.VideoCapture(clip); n = int(cap.get(7)); fps = cap.get(5)
frames = []
for i in np.linspace(0, n - 1, 12).astype(int):
    cap.set(1, int(i)); ok, f = cap.read(); frames.append(f)
ign = F.static_overlay_mask(frames)
cap.set(1, int(t * fps)); ok, f = cap.read()
det = F.detect(f, ign)
F.label_anchor(det, f.shape[:2])
H, npts = F.solve(det)
print("lines", len(det.lines), "rows", [(r.kind, r.n, round(r.y_at(640))) for r in det.rows], "sides", [round(s.y_at(640)) for s in det.sidelines], "pts", npts)
dbg = F.draw_debug(f, det, H)
vis = np.hstack([dbg, cv2.cvtColor(det.white, cv2.COLOR_GRAY2BGR)])
cv2.imwrite(sys.argv[3], vis)
cv2.imwrite(sys.argv[3].replace(".jpg", "_ign.jpg"), ign)
