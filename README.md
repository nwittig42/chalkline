# Chalkline

Computer vision that turns football game film into a top-down play map: it works out where the
camera is pointing, finds and tracks the players, and redraws each play from above with the
formation and run or pass tagged.

![Tracking drawn on game film: each ring is a player the system found, coloured by team](docs/tracked.gif)

![One play as the camera saw it, and the same play from above](docs/hero.jpg)

This is a research prototype and a portfolio piece, not a product. It was scored against a whole
game, and the numbers are below. See [PRD.md](PRD.md) for the plan, the status log and what failed.

## Measured results

One full high school game from a single press-box camera (152 shots), run from one command in
168 minutes on a laptop. The answer key was labelled by eye from still frames, not by a coach.

| Measure | Result |
|---|---|
| Real plays mapped end to end (first 70 shots, 49 real plays) | 9 of 49, 18% |
| Formation name right, on the charted plays that could be named | 1 of 20, 5% |
| Run or pass right, on the charted plays that could be judged | 13 of 17, 76% |
| Kicks wrongly charted as plays | 3 |

The first limit is the field map: 86 of the 152 shots never got one, because this camera sits low
and swings to steep corner angles. The second is position accuracy: a yard of error is enough to
change a formation name.

## Footage and licence

The clip at the top is one play from a public YouTube video of a high school game, with the
tool's tracking drawn on. It is the only footage here; the other pictures are drawn from the
tool's own tracking data. Bring your own film. Player detection uses [Ultralytics](https://github.com/ultralytics/ultralytics)
YOLO, which is AGPL-3.0; keep that in mind before building anything hosted on top of this.

## Run it

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
PYTHONPATH=src .venv/bin/python -m playbook_cv.pipeline path/to/one_play.mp4
```

Outputs land in `outputs/`: `<clip>.mp4` (side-by-side video), `<clip>_diagram.png` (raw routes),
`<clip>_simple.png` (clean coach-style diagram), `<clip>_tracks.json`.

![Simplified play diagram](docs/demo_simple.png)

To redraw only the simplified diagram from saved tracks:

```bash
PYTHONPATH=src .venv/bin/python -m playbook_cv.simplify outputs/play_c_tracks.json
```

Options: `--start` and `--end` (seconds), `--model` (default `yolo11m.pt`), `--device` (default `mps`; use `cpu` or `0`).

## A whole film

```bash
PYTHONPATH=src .venv/bin/python scripts/batch.py data/raw/game.mp4 --field hs --max-shots 40
PYTHONPATH=src .venv/bin/python -m playbook_cv.playbook outputs/game --title "Opponent playbook"
```

`batch.py` cuts the film into shots and charts each one. `playbook` groups the named plays into
`outputs/game/playbook.html`. `--field` is `hs`, `college` or `nfl` (the hash marks differ).

A full game takes hours on a laptop. `--resume` carries on after the shots already in
`results.json`, and `--no-debug-video` skips the side-by-side video for each shot.

```bash
PYTHONPATH=src .venv/bin/python -m playbook_cv.fieldpos outputs/game        # yard line of each snap, yards gained
PYTHONPATH=src .venv/bin/python -m playbook_cv.playbook outputs/game --pdf  # page with tendency tables, plus playbook.pdf
PYTHONPATH=src .venv/bin/python scripts/score.py template outputs/game      # answer key to fill in by hand
PYTHONPATH=src .venv/bin/python scripts/score.py score outputs/game         # the four numbers in PRD section 6c
```

`fieldpos` reads the painted yard numbers (easyocr, on the CPU). Yards gained is the next snap's
yard line minus this one, so it is blank when the next shot was not charted, and a penalty between
two snaps is counted in the gain.

## Layout

- `src/playbook_cv/field.py`: yard lines, hash rows, pixel-to-yard homography, camera motion.
- `src/playbook_cv/pipeline.py`: detection, tracking, teams, rendering, CLI.
- `src/playbook_cv/simplify.py`: snap detection, track stitching, offense/defense, simplified routes.
- `src/playbook_cv/football.py`: roles, formation name, run or pass, route names, pass concept.
- `src/playbook_cv/playbook.py`: groups named plays into a playbook page.
- `src/playbook_cv/fieldpos.py`: painted yard numbers, absolute field position, yards gained.
- `scripts/batch.py`: runs a whole film shot by shot.
- `scripts/score.py`: scores a run against a hand-checked answer key.
- `scripts/debug_anchor.py`: draws the fitted field grid on one frame, to check a field lock by eye.
- `scripts/debug_field.py`, `scripts/debug_solve.py`: draw what the field detector sees on one frame.

Clips, model weights and rendered videos are not committed. Bring your own footage: a single play
from a wide sideline camera works best.
