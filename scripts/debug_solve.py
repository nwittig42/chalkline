import sys, cv2, numpy as np
sys.path.insert(0, "src")
from playbook_cv import field as F
from ultralytics import YOLO
clip, fi, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
cap=cv2.VideoCapture(clip); n=int(cap.get(7))
fr=[]
for i in np.linspace(0,n-1,14).astype(int):
    cap.set(1,int(i)); fr.append(cap.read()[1])
ign=F.static_overlay_mask(fr)
cap.set(1,fi); f=cap.read()[1]; h,w=f.shape[:2]
res=YOLO("yolo11m.pt").predict(f,classes=[0],imgsz=1280,conf=0.15,device="mps",verbose=False)[0]
det=F.detect(f,ign,res.boxes.xyxy.cpu().numpy())
F.label_anchor(det,(h,w))
print("idx:",[(l.index,round(l.x_at(h*.45))) for l in det.lines])
print("rows:",[(r.kind,r.n,round(r.y_at(w/2)),round(r.m,3)) for r in det.rows], "sides", [(round(s.y_at(w/2)),round(s.m,3)) for s in det.sidelines])
H,npt=F.solve(det,(h,w)); print("n",npt)
img=f.copy()
if H is not None:
    Hi=np.linalg.inv(H)
    for l in det.lines:
        cv2.line(img,(int(l.x_at(l.y0)),int(l.y0)),(int(l.x_at(l.y1)),int(l.y1)),(0,255,255),3)
    for k in range(-3,12):
        p=F.project(Hi,np.array([[5*k,0],[5*k,F.FIELD_WIDTH]])).astype(int)
        cv2.line(img,tuple(p[0]),tuple(p[1]),(0,0,255),1)
    for y in (0,20,F.HASH_NEAR,F.FIELD_WIDTH):
        p=F.project(Hi,np.array([[-15,y],[55,y]])).astype(int)
        cv2.line(img,tuple(p[0]),tuple(p[1]),(255,0,255),1)
cv2.imwrite(out,img)
