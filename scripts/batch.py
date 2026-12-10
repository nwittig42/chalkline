"""Milestone A harness: cut a film into shots, run the pipeline on each, record what happened."""
import argparse, json, subprocess, sys, time, traceback
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "src")
from scenedetect import detect, ContentDetector
from playbook_cv import field as F, pipeline as P
from playbook_cv.simplify import simplify_play

ap = argparse.ArgumentParser()
ap.add_argument("film", type=Path)
ap.add_argument("--field", default="college")
ap.add_argument("--max-shots", type=int, default=12)
ap.add_argument("--max-seconds", type=float, default=7.0)
ap.add_argument("--skip", type=int, default=0)
ap.add_argument("--fps", type=int, default=15)
ap.add_argument("--height", type=int, default=1080, help="cap clip height; players are detected at this size")
ap.add_argument("--imgsz", type=int, default=1600)
ap.add_argument("--tracker", default="field", choices=["field", "bytetrack"])
ap.add_argument("--resume", action="store_true", help="keep shots already in results.json and carry on after them")
ap.add_argument("--no-debug-video", action="store_true", help="skip the side-by-side tracking video (saves time)")
a = ap.parse_args()
F.set_profile(a.field)
name = a.film.stem
clips = Path("data/clips") / name; clips.mkdir(parents=True, exist_ok=True)
out = Path("outputs") / name; out.mkdir(parents=True, exist_ok=True)
cache = out / "scenes.json"  # cutting a full game into shots takes minutes; do it once
if cache.exists():
    scenes = json.loads(cache.read_text())
else:
    scenes = [(s.seconds, e.seconds) for s, e in detect(str(a.film), ContentDetector(threshold=27), show_progress=False)]
    cache.write_text(json.dumps(scenes))
scenes = [(s, e) for s, e in scenes if e - s >= 4.0][a.skip:a.skip + a.max_shots]
results = []
if a.resume and (out / "results.json").exists():
    results = json.loads((out / "results.json").read_text())
done = {r["clip"] for r in results}
for i, (s, e) in enumerate(scenes):
    cid = f"{name}_{i + a.skip:03d}"
    if cid in done:
        continue
    t0 = time.time()
    clip = clips / f"{cid}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{s + 0.15:.2f}", "-t", f"{min(e - s - 0.3, a.max_seconds):.2f}",
                    "-i", str(a.film), "-an", "-r", str(a.fps), "-vf", f"scale=-2:'min(ih,{a.height})'", "-c:v", "libx264", "-crf", "17", str(clip)], check=True)
    r = {"clip": cid, "start": round(s, 1), "dur": round(e - s, 1)}
    try:
        records, fps, _, stats = P.run_tracking(clip, 0.0, None, "yolo11m.pt", a.imgsz, "mps", tracker=a.tracker)
        r["field"] = stats
        locked = stats.get("lines", 0) + stats.get("anchor", 0)
        r["locked_frames"] = locked
        r["kept_frames"] = len(records)
        if locked >= 20:
            tracks = P.build_tracks(records, fps)
            P.assign_teams(tracks)
            los = P.line_of_scrimmage(tracks)
            r["tracks"] = len(tracks)
            if tracks:
                if not a.no_debug_video:
                    P.render(clip, records, tracks, los, fps, out, cid)
                summary = {"clip": str(clip), "frames": len(records), "fps": fps, "field_source_counts": stats,
                           "line_of_scrimmage_x": los, "hash_far": F.HASH_FAR,
                           "tracks": {str(t): {"team": v["team"], "start_frame": int(v["frames"][0]), "n": int(len(v["frames"])),
                                               "frames": v["frames"].tolist(),
                                               "xy_rel_los": (v["xy"] - np.array([los, 0])).round(2).tolist()} for t, v in tracks.items()}}
                (out / f"{cid}_tracks.json").write_text(json.dumps(summary))
                # pixel-to-field mapping for every kept frame, so later steps (yard numbers) need no re-tracking
                np.save(out / f"{cid}_H.npy", np.array([rec["H"] if rec["H"] is not None else np.full((3, 3), np.nan) for rec in records]))
                try:
                    r["simple"] = simplify_play(out / f"{cid}_tracks.json", out / f"{cid}_simple.png")
                    # where this play sits in the film, and a short clip of it around the snap
                    pj = out / f"{cid}_play.json"
                    play = json.loads(pj.read_text())
                    snap_t = s + 0.15 + r["simple"]["snap_frame"] / fps
                    sf = r["simple"]["snap_frame"]
                    plain, tracked = P.render_tracked(clip, records, tracks, fps, out, cid, sf - int(2.5 * fps), sf + int(7 * fps))
                    first_lock = next((k for k, rec in enumerate(records) if rec["H"] is not None), 0)
                    # the formation is only known if the field was found while the teams were still set
                    play["late_lock"] = bool(first_lock > 0 and sf - first_lock < 0.5 * fps)
                    play.update(film=a.film.name, film_time_s=round(snap_t, 1),
                                film_time=f"{int(snap_t // 60)}:{int(snap_t % 60):02d}", clip_file=plain, tracked_file=tracked)
                    pj.write_text(json.dumps(play, indent=1))
                except Exception as ex:
                    r["simple_error"] = repr(ex)
    except Exception as ex:
        r["error"] = repr(ex); traceback.print_exc()
    r["seconds_taken"] = round(time.time() - t0, 1)
    results.append(r)
    print(json.dumps(r), flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=1))
