# Playbook CV: product requirements (v2)

Feed in a full game of football film. Get back that team's playbook: every play mapped, grouped and
named in real football terms. Analytics come after, built on the same data.

- **Version 1 (done):** one wide-angle play in, one diagram out.
- **This document:** what it takes to go from one play to a whole game, and from dots on a field to
  "Gun Trips Right, Smash".

## 1. Goal

A coach uploads an opponent's game. Within an hour, with no manual tagging, they get:

1. **Every play mapped.** A clean diagram per play: formation at the snap, each player's route.
2. **Every play named.** Formation, personnel, motion, play type, routes and concept, in standard
   terminology.
3. **A playbook.** Repeated plays grouped together, with how often each was called and in what
   situations.

Later, on the same data: tendency analytics (what they call on 3rd and long, by hash, by formation).

## 2. Who it is for

Staffs with no analysts: high school, D3, NAIA and junior college. They already film every game
and tag it by hand each week.

This decides the most important technical choice in the document, the input footage.

## 3. Input footage

| Source | What it shows | Verdict |
|---|---|---|
| Coaches film (press-box wide shot, one clip per play) | All 22 players for the whole play | **Primary target.** It is what the customers have. Untested so far. |
| All-22 (college and pro) | All 22 players, high and wide | Supported. Same shape as coaches film, better quality. |
| TV broadcast | Tight on the ball. Wide receivers and safeties are often off screen at the snap. Replays, graphics and commercials mixed in. | **Development and demo only.** A playbook built from it will be incomplete. |

Version 1 was built on broadcast because that is what was freely available. The first job in v2 is
to prove the pipeline on coaches film (milestone A).

## 4. Pipeline

```
full game film
   -> A. split into plays            (one clip per snap, replays removed, game situation attached)
   -> B. track each play             (22 players in yards, every frame)
   -> C. football understanding      (who is who, formation, routes, play type, names)
   -> D. playbook                    (group repeats, name them, count them)
   -> E. analytics                   (tendencies; later)
```

### Stage A: split the game into plays

| Need | Approach |
|---|---|
| Find each play | Coaches film is usually already one clip per play. For continuous film: detect camera cuts, keep shots where the field grid locks, find the snap. |
| Find the snap | The moment a set formation starts moving together. Version 1 has a first pass at this. |
| Find the whistle | Motion dies down, or the shot ends. |
| Drop replays (broadcast only) | Slow motion, or a game clock that has not advanced. |
| Game situation | Down, distance, quarter, clock, score, field position. Read from the scorebug on broadcast. On coaches film, import the play list the staff already keeps (Hudl exports one), or infer field position from where the ball is spotted play to play. |
| Which team has the ball | Jersey colour of the side lined up as the offense, carried across a drive. |

Output per play: a trimmed clip from two seconds before the snap to the whistle, plus a situation
record.

### Stage B: track each play (harden version 1)

Version 1 works on one wide broadcast play. It has to work on thousands.

| Problem today | Fix |
|---|---|
| Stock detector only knows "person". Misses players in piles, picks up sideline staff. | Fine-tune YOLO on football footage with classes for player, referee and ball. Label a few hundred frames of coaches film ourselves. |
| Track IDs break in pile-ups (35 fragments for 22 players). | Stitching already exists in the simplified diagram. Move it into the tracker, add an appearance check, enforce 11 per side. |
| Field lock tuned on one stadium and one zoom. Tighter zooms name the hash rows wrong. | Use the sideline itself as a reference. Read the painted yard numbers to anchor position. Check every solution against the known field shape. Carry the lock through the whole play with camera motion. |
| Positions are relative to the line of scrimmage. | Read yard numbers so every play has an absolute field position. |
| Different field markings. | Support high school, college and pro hash widths (they differ). Take it as a setting, then detect it. |
| No ball. | Add ball detection where visible. Infer the ball carrier from who the defense converges on. |
| Speed: about 90 seconds for a 5-second clip on an M1 laptop. | A game is roughly 130 to 170 plays, so about 4 hours today. Target under 1 hour: smaller model, half frame rate away from the snap, GPU. |
| Officials sometimes coloured as players. | Dedicated referee class from the fine-tuned detector. |

Output per play: 22 tracks in yards, each with team, plus a confidence score for the play as a
whole. Low-confidence plays are flagged, not silently included.

### Stage C: football understanding

This is the new work and the part that makes it a product. Each step uses the one before.

**C1. Set the scene.** Offense and defense, direction of attack, line of scrimmage, ball spot,
which hash, field side and boundary side.

**C2. Give every player a role from where he lines up.**

- Offense: five interior linemen, quarterback, running backs, tight ends (attached or off the
  line), wide receivers (outside or slot).
- Defense: down linemen, linebackers, corners, safeties.
- Roles come from alignment, not from who the player is. A tight end split wide counts as a
  receiver. That is how a coach reads film without a roster, and it is the honest limit of tracking
  without jersey numbers.

**C3. Name the formation.**

| Part | Vocabulary |
|---|---|
| Quarterback | under center, shotgun, pistol |
| Backfield | empty, single back (offset strong or weak), two backs (I, split, offset) |
| Receivers | doubles (2x2), trips (3x1), twins, pro, empty (3x2), bunch, stack, tight |
| Strength | left or right, field or boundary |
| Personnel | 10, 11, 12, 20, 21 and so on (backs then tight ends), estimated from alignment |
| Motion | none, shift, jet, orbit, short motion, with direction |

Example output: `Gun Trips Right, back offset weak, 11 personnel, jet motion left`.

**C4. Name the defense before the snap.** Front (down linemen and box count, so 4-2-5, 3-4 and so
on), number of high safeties (one-high or two-high), corner depth (press or off).

**C5. Classify the play type.** Run or pass first: does the quarterback drop back, do the linemen
fire forward or set back, does the ball carrier cross the line. Then: play action, screen, draw,
quarterback run.

**C6. Name each route.** For every eligible receiver on a pass, from his simplified path: how deep
he goes before breaking, which way he breaks (in or out, relative to the ball), and at what angle.

Route vocabulary: hitch, slant, out, in (dig), curl, comeback, corner, post, go (fade), flat,
drag (shallow), wheel, seam, swing, bubble, whip.

**C7. Name the pass concept.** From the set of routes on each side of the formation.

Concept vocabulary to start: four verticals, smash, flood (sail), mesh, stick, slant-flat,
curl-flat, levels, drive, dagger, spacing, snag, Y-cross, screen.

**C8. Name the run concept.** Inside zone, outside zone, power, counter, duo, sweep, draw, option.
This depends on reading the offensive line (which way they step, who pulls). It is the hardest
naming task and comes last. Until then runs are named by direction and gap: `run left, off tackle`.

**C9. Name the coverage after the snap.** Man or zone, then Cover 0, 1, 2, 3, 4. Hard, and only
possible when the safeties stay in frame. Later.

**How the naming gets built:** rules first (a slant is a slant by geometry), then a trained model
once there are enough labelled plays. Terminology differs between programs, so every name comes
from a vocabulary file a coach can edit.

**How the naming gets tested without waiting for our own tracking to be perfect:** the NFL's Big
Data Bowl releases real tracking data with labels for formation, receiver alignment, route run and
coverage. Build and score stage C on that clean data, then point it at our own tracks. (From
memory; the exact labels and the licence terms need checking before relying on it. It may be
limited to non-commercial use.)

### Stage D: the playbook

- **Group repeats.** Two plays are the same call if formation, motion and concept match, allowing
  for mirror images (trips right smash and trips left smash are one play, flipped).
- **One page per play:** name, a clean canonical diagram, how many times it was called, the
  situations it was called in, average gain, and links to every clip of it.
- **Whole-game views:** formation list with counts, run/pass split per formation, most-used
  concepts.
- **Formats:** a web page and a printable PDF. JSON underneath.
- **Corrections.** A coach can fix a wrong name in one click. Fixes are saved as training data.

### Stage E: analytics (after the playbook is trustworthy)

Tendencies by down and distance, field position, hash, personnel and formation. Self-scout (your
own tendencies). Multi-game opponent reports. Not designed in detail yet, on purpose: it is only as
good as stages A to D.

## 5. Quality bar

Measured on a hand-checked test set, not by eye.

| Measure | Target |
|---|---|
| Plays found in a game | 95% of real snaps, under 3% false plays |
| Field position error | within 1 yard |
| Players tracked at the snap | 21 of 22 on average (coaches film) |
| Players with one unbroken track through the play | 90% |
| Offense/defense and team assignment | 98% |
| Formation named correctly | 90% |
| Run or pass | 95% |
| Route named correctly | 85% |
| Pass concept named correctly | 75% |
| Plays flagged low-confidence | under 15%, and the flag is right |
| Processing time for a full game | under 1 hour |

**Test set:** three full games from three different programs and stadiums, hand-charted. Building
it is tedious and essential. Nothing above can be claimed without it.

## 6. Milestones

Each one ends with something you can run and look at.

| # | Milestone | Done when |
|---|---|---|
| 1 | One wide broadcast play end to end | **Done.** Diagram, simplified diagram, tracks file. |
| A | **Prove it on coaches film** | 20 plays of real press-box film processed. A pass or fail for each, and a written list of what broke. This decides how much of stage B is needed. |
| B | Robust tracking | Fine-tuned detector, stitched tracks, 11 per side, absolute yard lines. Meets the tracking targets on the test set. |
| C | Full game in, plays out | A whole game splits into plays automatically with the situation attached. |
| D | Formation and play type | Every play gets a formation name, personnel, motion, and run or pass. |
| E | Routes and pass concepts | Every pass play gets route names and a concept name. |
| F | Playbook v1 | One game in, a grouped and named playbook out, as a web page and PDF. |
| G | Run concepts and coverages | The hard naming: blocking schemes, post-snap coverage. |
| H | Analytics | Tendency reports, multi-game. |

Milestones D and E can start in parallel with B, using the Big Data Bowl tracking data, so the
naming layer does not wait on the vision work.

## 6a. Status log

**9 Dec 2026, milestone A first pass (small samples, judged by eye, no hand-checked test set yet).**

| Film | Shots tried | Field locked | Notes |
|---|---|---|---|
| High school sample (wide and tight copies alternate) | 16 | 6 | The 8 tight close-ups cannot be charted, as expected. 6 of the 8 wide shots locked, with the grid sitting on the painted lines. One of the six is a kickoff. |
| College All-22 cutup, before angle handling | 10 | 3 | Corner-of-the-press-box angle put the hash rows on a diagonal. Tight end-zone shots locked onto nonsense. |

What this showed:

- **Field detection carries over to school film.** That was the biggest unknown.
- **Still cameras broke the graphics mask.** Fixed: the mask now only applies when the camera moved.
- **Camera angle matters.** Added a step that straightens corner views and rejects end-zone views.
- **Formations at the snap look plausible; routes do not.** On school film the stock detector and
  tracker lose players after a second or two, so routes are unreliable. This is now the main gap and
  is what the fine-tuned detector and better tracker in milestone B are for.
- **Linemen are the weakest tracks,** so personnel counts ("4 backs") are often wrong.
- **Kicks** are now recognised and set aside.

Built ahead of plan, in first-draft form: roles, formation names, run or pass, route names, pass
concepts (stage C), and the grouped playbook page (stage D). They run end to end but are unscored.

Checked: the NFL Big Data Bowl 2025 data has formation, receiver alignment and coverage labels.
Route labels and licence terms are not confirmed.

**9 Dec 2026 (evening), first full game, scored against a hand-checked key.**

Film: a high school press-box game from YouTube, id `nYi2rqP3M0o` (1080p, 38 minutes, one camera).
Development material only; no footage or frames from it are committed. The answer key was labelled
by Claude from still frames, not by a coach, and several formation labels are marked low confidence.

| Measure | Result | Target |
|---|---|---|
| Shots in the game (4 s or longer) | 152 | |
| Time for the whole game, one command, laptop GPU | 168 minutes (about 66 s a shot) | |
| Shots charted | 26 | |
| Coverage: real plays charted, first 70 shots (49 real plays) | 9 of 49, 18.4% | 80% |
| Formation name right, charted plays I could name | 1 of 20, 5% | 85% |
| Run or pass right, charted plays I could judge | 13 of 17, 76.5% | 90% |
| Kicks wrongly charted as plays | 3 (two punts, one extra point) | 0 |

Why shots were not charted (all 152): no field map 86, shot starts after the snap 16, no set line
found 10, field found only after the snap 5, tracking or naming error 8, too few players 2,
view rejected 1.

What this showed:

- **The field map is the first limit on this film.** The camera is low and swings to steep corner
  angles, a big midfield logo covers the hash marks, and both benches crowd the sidelines. More than
  half the shots never get a map.
- **Formation names are not usable.** Names like "Gun 6x0" and "Gun 3x3" appear, which means
  defenders or sideline people are being counted as receivers. This matches the earlier note that
  position accuracy, not naming rules, is the limit.
- **Run or pass is closest to its target** but 4 of the 17 were returned as "unclear" or wrong.
- **Not done:** the same shots were not run twice to measure run-to-run stability. Defense names
  were not checked against film. Coverage was hand-checked on the first 70 shots only.

Built this session: a field lock that tests row names against camera geometry, a check that rejects
a map when a bench sits inside a sideline, goal-line angles no longer thrown out as end-zone views,
"could not read this play" for unreadable shots, tendency tables, PDF export, resumable batch runs,
painted yard-number reading (49 of 57 named plays placed on a yard line; 11 with yards gained,
none of those checked against film), and `scripts/score.py` coverage on a checked stretch.

**Player detection dataset search.** No public labelled American-football player dataset with a
licence usable for a product was verified. The best fit (MOTAF/AFMOT, about 11,000 frames) is gated,
non-commercial and needs an academic email. The NFL helmet sets are competition-only. Several
Roboflow sets could not be opened without an account. Nothing was downloaded or trained in this
session. The smallest useful hand-labelling job would be about 300 line-of-scrimmage frames from
our own film.

A second session on the same machine did obtain a player/official dataset (`data/football_det`,
git-ignored) and started a training run (`scripts/train_public.py`, `runs/football_public`). Its
source and licence were not checked here, and its results are not in the numbers above. That run
overlapped the full-game run on the GPU, so the 168-minute timing may be slower than normal.

**Decision, 9 Dec 2026: this is a portfolio piece, not a product.** The owner decided to put
building time into Offerloop. Context: PlayVision (YC Fall 2025) started on automatic film tagging
for coaches and appears to have moved to fan analytics and then prediction markets within a year.
The product milestones below are kept as a record, not a plan.

## 6b. Next products (after the playbook is accurate)

None of these start until the core numbers in section 5 are met on real coaches film. Each one
is only as good as the tracking underneath it.

### N0. Play-art diagram style (owner request, 9 Dec 2026)

**Owner direction: loose inspiration only.** Borrow the feel of the reference cards (dark field,
clean routes, coverage shapes, usage on the card). Do not match them closely; the look is our own.

The current diagram (sideways field, thin routes, red X for defenders with pursuit arrows) is a
debugging view. The product diagram should read like the play art in football video games and
coaching software, in our own colours and drawing style, not a copy of any one game's art:

- **Offense attacks up the page.** Line of scrimmage across the lower third, offense below it.
- **Offense:** each player a clear marker with position letter; routes as thick, smooth,
  colour-coded lines with arrowheads; blocking shown as a short T; the primary read highlighted.
- **Defense is drawn as its assignment, not where defenders ran:**
  - zone coverage as shaded areas (deep thirds, halves, quarters, hook, curl, flat),
  - man coverage as a line from the defender to the receiver he has,
  - rush and blitz as arrows into the backfield.
- **Header:** formation, play name, coverage name (for example "Cover 3", "Cover 1 man").
- Dark field background so routes and zones stand out.

Reference stills from recent Madden gameplay videos are in `data/reference/madden/`
(git-ignored, reference only). What they show, as conventions to follow in our own style:

- **Card layout.** Plays shown as a row of dark cards. Each card: a small diagram on a dark
  field with faint yard lines and numbers, a coloured tag (pass, run, blitz, match), the play
  name in bold, the formation underneath, and usage on the card ("7 calls | 9.3 avg yds").
  That last item is exactly our tendency data.
- **Offense card.** Linemen as small squares on the line; routes as thin bright lines with
  arrowheads; one route in a second colour as the primary read; blocks as short red stubs.
- **Defense card.** Deep zones as one colour of flat ellipse across the top, underneath zones
  as other colours (hook/curl, flat), each joined by a line to the defender who owns it; rushers
  as short red arrows into the line; a blitz card is mostly red arrows with no zones.
- **On-field view.** The same zones painted on the turf with their names ("hook curl",
  "hard flat", "deep zone").

What this needs that is not built: telling zone from man and naming the coverage from how the
secondary moves after the snap, and assigning each defender a zone or a man. Until that exists,
only the offensive half can be drawn in this style; the defense stays as alignment markers with
the shell (1-high, 2-high).

### N1. Play grades and feedback (premium tier)

The chess idea: every move gets a rating and a note. For football, every play gets a grade and
one line of feedback.

- **What the grade is.** How much the play changed the offense's expected points, compared with
  an average play from the same down, distance and field position. This is the standard
  "expected points added" measure. A 6-yard gain on 3rd and 5 grades high; the same 6 yards on
  3rd and 10 grades low.
- **What the feedback says.** Plain sentences tied to what the system saw, for example: "Ran
  into 8 in the box; they had 6 blockers", "Trips side was uncovered, ball went away from it",
  "This call averages 2.1 yards in 7 tries this game".
- **Game review page.** Plays in order with grades, best and worst five, and a per-call summary.
- **Needs, none built yet:** field position (read the yard numbers), down and distance (from
  the coach's play list or the scoreboard), the result of the play (where the ball carrier went
  down), and an expected-points table. Public tables exist for NFL and college; none is known for
  high school, so the first version uses a college table and says so.
- **Limit to state plainly.** Chess has a known best move. Football does not. The grade says how
  the play turned out against average, and the feedback points at mismatches. It does not say what
  the perfect call was.

### N2. Player stats

- **From tracking alone:** top speed, distance covered, routes run, snaps, alignment, separation
  from the nearest defender.
- **Needs jersey-number reading** to attach any of it to a named player. Not built.
- **Needs ball tracking** for catches, yards, tackles. Not built.
- Second buyer: recruiting services.

### N3. Basketball

Same engine: find the court, track players, name the set, group repeats. Easier in some ways
(10 players, bigger numbers, one camera covers the half court) and harder in others (constant
motion with no snap to mark where a play starts, heavy screening). More competitors than
football. Start only after football has paying users.

## 6c. When to start the product UI

Start wrapping a real interface around this when all four are true on one full game of real
coaches film (not the 4-minute sample):

1. **Coverage:** at least 80% of the game's wide-angle scrimmage plays come out charted.
2. **Formation:** at least 85% of charted plays have the right formation name, checked by hand
   on 50 plays.
3. **Run or pass:** at least 90% right on the same 50.
4. **Hands-off:** the whole game runs from one command with no manual fixes.

Routes and pass concepts are not on this list on purpose. They can ship later as "beta" inside
the same UI.

Status on 9 Dec 2026, measured on one full game (see 6a; labelled by Claude, not a coach):

1. Coverage 18.4% (9 of 49). Short by 61.6 points.
2. Formation 5% (1 of 20). Short by 80 points, and on 20 plays, not 50.
3. Run or pass 76.5% (13 of 17). Short by 13.5 points.
4. Hands-off: met. The game ran from one command with `--resume`, 168 minutes.

The gate is not met. Three of four numbers are short, the first two by a wide margin.

Known open defects:
- One steep-angle shot finds only two or three yard lines after straightening and loses the field
  once player boxes are masked out.
- Linemen in the pile are often missed or merged, which skews back and tight-end counts.
- Routes are unreliable.

## 7. Risks

- **Coaches film may break the pipeline.** Lower resolution, shaky camera, faded lines, no hash
  marks on some fields. This is the biggest unknown, which is why milestone A comes first.
- **Getting film.** Coaches film is private. Need a few programs willing to share games, or public
  uploads to develop on.
- **Footage rights.** Broadcast clips are copyrighted. Clips and rendered videos stay out of the
  repository. One broadcast frame is currently committed in `docs/`.
- **Naming is partly judgement.** Coaches disagree on names. The editable vocabulary and one-click
  corrections are the answer, not a claim of one right name.
- **Run concepts and coverages may not reach a useful accuracy** from one camera. They are last for
  that reason.
- **Hudl owns the film library** for this market and already sells human tagging.
- **Licences.** Ultralytics is AGPL-3.0, which is a problem for a closed commercial product: budget
  for their licence or a different detector. Big Data Bowl data terms need checking.

## 8. Not in scope

Player identity and jersey numbers. Live, in-game use. Sports other than 11-a-side football.
Special teams (kicks and punts are detected and set aside).
