"""Fine-tune the player detector on public, human-labelled American football frames.

Data: data/football_det (merged from two CC BY 4.0 Roboflow Universe sets: school-lxm26/nfl_dataset v3
and fh-technikum-wien-m15r2/american-football-player-detection v3). Classes: 0 player, 1 official.
Weights land in models/football_public.pt.
"""
import shutil, sys
from pathlib import Path
from ultralytics import YOLO

epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 20
model = YOLO(sys.argv[2] if len(sys.argv) > 2 else "yolo11m.pt")
r = model.train(data="data/football_det/data.yaml", imgsz=1024, epochs=epochs, batch=2, device="mps", workers=2,
                project=str(Path("runs").resolve()), name="football_public", exist_ok=True, patience=6,
                mosaic=0.3, fliplr=0.5, plots=False)
Path("models").mkdir(exist_ok=True)
shutil.copy(Path(r.save_dir) / "weights" / "best.pt", "models/football_public.pt")
print("saved models/football_public.pt")
