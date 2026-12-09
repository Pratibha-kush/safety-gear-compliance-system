# Safety Gear Compliance System

A lightweight, CCTV-style demo that checks workers entering a work zone
for the three required safety items — **helmet, high-vis safety vest and
safety gloves** — and raises an on-screen alert (plus an audible alarm)
when something is missing.

Built for the Guardex AI Computer Vision & AI assignment (Task 1).

## How it works

- **Model:** YOLOv8 small (YOLOv8s), fine-tuned for PPE detection —
  "buildvision-hazards v0.3" by Constructelligence
  (https://huggingface.co/constructelligence/construction-site-safety-hazards).
  Only ~11 million parameters / 22 MB, so it runs in real time on a
  normal laptop CPU and fits on a small edge device inside a factory.
  14 classes, including `person`, `hardhat`, `no-hardhat`,
  `safety vest`, `no-safety vest`, `gloves` and `no-gloves` — it detects
  people as well as both worn gear and missing gear, which is what makes
  the per-person compliance decision possible.
- **Pipeline** (`src/safety_gear_system.py`): for each person, the helmet
  is checked around the head area, the vest over the body, and gloves
  near the hands. A single frame is noisy, so the system tracks each
  person across frames and keeps the last 5 frames of readings per item:
  an item counts as OK if it read OK in at least 2 of the last 5 frames,
  or once with no MISSING reading at all; MISSING only if it read
  MISSING in at least 4 of the last 5 and never OK. A person is only
  shown once seen in at least 2 frames, so a one-frame false detection
  never raises an alert.
- **Decision per person:**
  - **NON-COMPLIANT** — at least one item is MISSING. Red box, red alert
    banner naming the missing items, and the alarm sounds.
  - **COMPLIANT** — helmet and vest are both OK and gloves are not
    MISSING. Green box.
  - **UNCERTAIN** — nothing is MISSING, but helmet or vest has not been
    confirmed yet. Amber box, no alarm. Items the camera cannot see are
    marked UNKNOWN, never guessed.
- **Feed drop:** if the camera feed drops, the system shows a
  "feed lost" message instead of crashing and carries on when the feed
  returns.
- Every frame carries the on-screen timestamp, the camera name
  ("CAM 01 — WORK ZONE ENTRANCE") and the per-person gear status.

## Files

| File | What it is |
|---|---|
| `src/safety_gear_system.py` | The main pipeline: detection, per-person compliance check, overlays (timestamp, boxes, per-gear status, COMPLIANT / NON-COMPLIANT, red alert banner) |
| `src/build_demo.py` | Builds the demo video: title card, both scenarios, simulated feed drop, closing card, alarm beeps |
| `requirements.txt` | Python packages needed |

The model weights (`model/buildvision_v03_yolov8s.pt`, 22 MB) are not in
this repo. Download them from
https://huggingface.co/constructelligence/construction-site-safety-hazards
and place the file at `model/buildvision_v03_yolov8s.pt`. The demo video
and the footage clips are also not in this repo.

## How to run it

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
./venv/bin/python src/safety_gear_system.py \
    --input <your-video.mp4> \
    --output output/test.mp4 \
    --weights model/buildvision_v03_yolov8s.pt
```

Rebuild the demo video (needs the footage clips in `footage/` and
`ffmpeg` on PATH):

```bash
./venv/bin/python src/build_demo.py
# -> output/safety_gear_demo.mp4
```

## The demo video (62 seconds, 960x540, CCTV-style)

| Time | What happens |
|---|---|
| 0:00–0:05 | Title card |
| 0:05–0:22 | **Scenario A — NON-COMPLIANT.** A man walks down a corridor in a plain dark jacket — no hard hat, no hi-vis vest. The system boxes him, marks HELMET: MISSING and VEST: MISSING, shows NON-COMPLIANT, a red alert banner and a pulsing alarm beep. |
| 0:22–0:27 | **Simulated feed drop.** Black frames with "CAMERA FEED LOST — RECONNECTING…" then "FEED RESTORED". The system does not crash; it resumes. |
| 0:27–0:36 | **Scenario B — COMPLIANT (real CCTV).** Two workers in hard hats and hi-vis vests walk along a fenced site path. Both are boxed in green, HELMET: OK, VEST: OK, COMPLIANT. (Real construction-site CCTV clip; only its first 9 s close-up part is used — after that the camera zooms out wide and people stop being detected.) |
| 0:36–0:57 | **Scenario B, second angle — COMPLIANT.** One worker, hard hat + hi-vis vest, walking away from the camera. |
| 0:57–1:02 | Closing card with the summary and the model used. |

## Tested on real CCTV

The system was also run on two real CCTV clips outside the demo:

- **Construction-site clip, 16 s** (two workers in white hard hats +
  hi-vis vests, close to camera): 870 person readings — 731 compliant,
  0 non-compliant, 139 uncertain, no alarms. Correct: both workers are
  genuinely compliant.
- **Factory-floor clip, 17 s** (high-angle CCTV, workers small and far
  away): 423 person readings, all uncertain — the model finds the
  people but cannot confirm helmet/vest at that distance, so it says
  UNCERTAIN instead of guessing.

## Known limitations (stated honestly)

1. **Gloves are the weak point.** On CCTV, hands are small and often out
   of frame. In the demo footage the workers' hands are not clearly
   visible, so gloves show as UNKNOWN ("?") rather than OK — the system
   says what it cannot see instead of guessing.
2. **Distance is the real limit.** On real high-angle CCTV the workers
   are too small and far away for the model to confirm gear, and once
   the camera zooms out wide, people stop being detected at all.
3. **The model is not perfect.** It can miss a small or partly hidden
   person, and "NO-" (missing gear) classes are weaker than the worn-gear
   classes. Detection uses a 0.30 confidence threshold, chosen so the
   output does not flicker between frames.
4. **The feed drop is simulated** — a 5-second black segment inserted
   between the two scenarios to show the "feed lost / reconnecting"
   behaviour.

## Licence

The model weights are AGPL-3.0; the Ultralytics YOLOv8 code is AGPL-3.0
too. This is a hiring-assignment demo, not a product.
