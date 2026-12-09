"""
Safety Gear Compliance System — Guardex AI, Task 1
===================================================
A small, lightweight CCTV-style demo: watches a work-zone entrance camera
and checks every person in frame for the three required safety items —
helmet, high-vis safety vest and safety gloves.

Model
-----
YOLOv8 small (YOLOv8s), fine-tuned for PPE detection —
"buildvision-hazards v0.3" by Constructelligence, on Hugging Face
(https://huggingface.co/constructelligence/construction-site-safety-hazards).
The weights file is ~22 MB (11.1M parameters), so it still runs in real
time on a CPU and fits on an edge device inside a factory — exactly what
Guardex asks for (small, lightweight models only, no large
state-of-the-art models). In the author's own head-to-head test of 10
public construction-safety detectors it ranked #1, with core PPE
mAP@50 0.642 on held-out images it had never seen.

Why this model and not the first one I tried: I first tested a YOLOv8
nano PPE model (SafetyVision v1, 6 MB), but its "Person" class never
fired on our footage, so the per-person compliance check could not run.
This small (not nano) model detects people reliably (confidence 0.7-0.9
on our test frames) as well as the gear, so it is the one the demo uses.

The model has 14 classes. The ones this script uses:

    person, hardhat, no-hardhat, safety vest, no-safety vest,
    gloves, no-gloves

Note the "no-" classes: the model detects missing gear directly
(a bare head is "no-hardhat", a plain jacket is "no-safety vest"),
which is what makes the compliance decision possible.

How compliance is decided (per person)
----------------------------------------
Each frame gives a raw reading per item:

* HELMET  — OK if a hardhat box overlaps the person's head area,
            MISSING if a no-hardhat box does, else UNKNOWN.
* VEST    — OK if a safety-vest box overlaps the person's body,
            MISSING if a no-safety-vest box does, else UNKNOWN.
* GLOVES  — OK if a gloves box is found near the person,
            MISSING if a no-gloves box is, else UNKNOWN.
            (Hands are small on CCTV and often out of frame, so when
            neither fires we say UNKNOWN instead of guessing.)

A single frame is noisy — a vest can flicker in and out as a person
walks — so the script does not judge on one frame alone. It tracks
each person across frames (matching boxes by overlap) and keeps the
last 5 frames of readings per item:

* an item is OK if it read OK in at least 2 of the last 5 frames,
  or once with no MISSING reading at all;
* else MISSING if it read MISSING in at least 4 of the last 5 frames
  and never OK (a single MISSING reading never condemns a person —
  the bar for raising an alarm is deliberately higher);
* else UNKNOWN. (A real "worn" detection beats a "missing" one.)

Then, per person:

* NON-COMPLIANT — at least one item is MISSING. Red box, red alert
  banner naming the missing items, and the alarm sounds.
* COMPLIANT — helmet and vest are both OK and gloves are not MISSING.
  Green box. (Gloves UNKNOWN does not fail a person on its own: on
  CCTV the hands are often out of frame, and we show UNKNOWN honestly
  instead of guessing.)
* UNCERTAIN — nothing is MISSING, but helmet or vest has not been
  confirmed yet. Amber box, no alarm. The operator can see exactly
  what the camera could and could not check.

A person is only shown once they have been seen in at least 2 frames,
so a one-frame false detection never raises an alert.

Other cases handled
-------------------
* More than one person at a time — every person is tracked and checked
  separately.
* Partially visible people — only the gear that is actually visible is
  judged; the rest is UNKNOWN, never guessed.
* Camera feed drop — the demo includes a short simulated blackout; the
  script draws a "FEED LOST — reconnecting" frame instead of crashing,
  and resumes normally when the feed comes back.

Usage
-----
    python safety_gear_system.py \
        --input  ../footage/compliant_workers.mp4 \
        --output ../output/compliant_demo.mp4 \
        --weights ../model/buildvision_v03_yolov8s.pt

Or run the ready-made demo builder:

    python build_demo.py

That script stitches the title card, both scenarios, the simulated
feed drop and the closing card into the final 1-2 minute demo video
with alarm audio (see README.md).
"""

import argparse
import math
import os

import cv2
import numpy as np
from ultralytics import YOLO

# --- Model classes (Constructelligence buildvision-hazards v0.3, YOLOv8s) ---
CLASS_NAMES = {
    0: "person",
    1: "hardhat",
    2: "no-hardhat",
    3: "safety vest",
    4: "no-safety vest",
    5: "no-mask",
    6: "gloves",
    7: "safety shoes",
    8: "excavator",
    9: "wheel loader",
    10: "dump truck",
    11: "goggles",
    12: "no-goggles",
    13: "no-gloves",
}

# Colours (B, G, R) for OpenCV
GREEN = (0, 200, 0)
RED = (0, 0, 255)
AMBER = (0, 180, 255)
WHITE = (255, 255, 255)

# Smoothing: how many recent frames to remember per tracked person.
HISTORY = 5
# An item counts as worn if it read OK in at least this many of the
# last HISTORY frames (or once, with no "missing" reading at all).
OK_HITS = 2
# An item counts as missing only if it read MISSING in at least this
# many of the last HISTORY frames, and never OK. The bar is higher
# than for OK, because a false "missing" raises an alarm.
MISS_HITS = 4


def box_overlap(a, b):
    """Intersection-over-area of box a, relative to the smaller box.

    a, b are (x1, y1, x2, y2). Returns 0..1. Using the smaller box as
    the denominator means a small helmet box fully inside a big person
    box scores 1.0, which is what we want for "does this gear belong
    to this person".
    """
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / min(area_a, area_b)


def box_iou(a, b):
    """Plain intersection-over-union, for matching a person across frames."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def centre_distance(a, b):
    """Distance between box centres, normalised by the person's size."""
    ax = (a[0] + a[2]) / 2
    ay = (a[1] + a[3]) / 2
    bx = (b[0] + b[2]) / 2
    by = (b[1] + b[3]) / 2
    w = max(a[2] - a[0], 1)
    h = max(a[3] - a[1], 1)
    return math.hypot((ax - bx) / w, (ay - by) / h)


def read_items(person_box, gear_boxes):
    """One frame's raw reading of helmet / vest / gloves for a person.

    gear_boxes: list of (class_name, box, confidence).
    Returns {"helmet": ..., "vest": ..., "gloves": ...} with values
    "OK", "MISSING" or "UNKNOWN".
    """
    x1, y1, x2, y2 = person_box
    head = (x1, y1, x2, y1 + (y2 - y1) * 0.30)   # top 30% = head area
    body = (x1, y1 + (y2 - y1) * 0.20, x2, y2)   # torso and below

    status = {"helmet": "UNKNOWN", "vest": "UNKNOWN", "gloves": "UNKNOWN"}
    for name, box, conf in gear_boxes:
        if name == "hardhat" and box_overlap(head, box) > 0.25:
            status["helmet"] = "OK"
        elif name == "no-hardhat" and box_overlap(head, box) > 0.25:
            if status["helmet"] != "OK":
                status["helmet"] = "MISSING"
        elif name == "safety vest" and box_overlap(body, box) > 0.25:
            status["vest"] = "OK"
        elif name == "no-safety vest" and box_overlap(body, box) > 0.25:
            if status["vest"] != "OK":
                status["vest"] = "MISSING"
        elif name == "gloves" and centre_distance(person_box, box) < 0.9:
            status["gloves"] = "OK"
        elif name == "no-gloves" and centre_distance(person_box, box) < 0.9:
            if status["gloves"] != "OK":
                status["gloves"] = "MISSING"
    return status


def smooth_status(history):
    """Combine the last few raw readings into one steady status.

    history: list of recent raw values ("OK"/"MISSING"/"UNKNOWN").
    A "worn" reading is stronger evidence than a "missing" one, so:
    OK if seen at least twice, or once with no "missing" reading at
    all; MISSING only if seen at least four times and never OK; else
    UNKNOWN. A single "missing" reading never condemns a person.
    """
    ok = history.count("OK")
    miss = history.count("MISSING")
    if ok >= OK_HITS:
        return "OK"
    if miss >= MISS_HITS and ok == 0:
        return "MISSING"
    if ok == 1 and miss == 0:
        return "OK"
    return "UNKNOWN"


class PersonTrack:
    """One person followed across frames, with a short reading history."""

    def __init__(self, box, status):
        self.box = box
        self.history = {k: [v] for k, v in status.items()}
        self.seen = 1          # frames this person has been matched in
        self.missed = 0        # consecutive frames without a match

    def update(self, box, status):
        self.box = box
        for k, v in status.items():
            self.history[k].append(v)
            self.history[k] = self.history[k][-HISTORY:]
        self.seen += 1
        self.missed = 0

    def smoothed(self):
        return {k: smooth_status(v) for k, v in self.history.items()}

    def decision(self):
        """(decision, missing_items) from the smoothed statuses."""
        s = self.smoothed()
        missing = [k for k, v in s.items() if v == "MISSING"]
        if missing:
            return "NON-COMPLIANT", missing
        if s["helmet"] == "OK" and s["vest"] == "OK" \
                and s["gloves"] != "MISSING":
            return "COMPLIANT", []
        return "UNCERTAIN", []


def status_colour(value):
    return {"OK": GREEN, "MISSING": RED, "UNKNOWN": AMBER}[value]


def draw_person(frame, box, status, decision):
    """Draw one person's box + gear status block on the frame."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    colour = {"COMPLIANT": GREEN, "NON-COMPLIANT": RED,
              "UNCERTAIN": AMBER}[decision]
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)

    lines = [
        ("HELMET  " + ("OK" if status["helmet"] == "OK" else
                        "MISSING" if status["helmet"] == "MISSING" else "?"),
         status_colour(status["helmet"])),
        ("VEST    " + ("OK" if status["vest"] == "OK" else
                        "MISSING" if status["vest"] == "MISSING" else "?"),
         status_colour(status["vest"])),
        ("GLOVES  " + ("OK" if status["gloves"] == "OK" else
                        "MISSING" if status["gloves"] == "MISSING" else "?"),
         status_colour(status["gloves"])),
        (decision, colour),
    ]
    # Status block: above the box when there is room, otherwise pinned
    # below the header/alert banner (y=70) so it is always on screen
    # and never hidden behind the banner.
    block_h = len(lines) * 20 + 8
    top = y1 - block_h - 4
    if top < 70:
        top = 70
    if top + block_h > h - 4:
        top = h - block_h - 4
    cv2.rectangle(frame, (x1, top), (x1 + 190, top + block_h), (0, 0, 0), -1)
    cv2.rectangle(frame, (x1, top), (x1 + 190, top + block_h), colour, 1)
    for i, (text, col) in enumerate(lines):
        cv2.putText(frame, text, (x1 + 6, top + 18 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return frame


def draw_header(frame, text_left, text_right, alert=None):
    """Top bar: camera name + timestamp, plus an alert banner."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 34), (0, 0, 0), -1)
    cv2.putText(frame, text_left, (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
    tw = cv2.getTextSize(text_right, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
    cv2.putText(frame, text_right, (w - tw - 10, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
    if alert:
        cv2.rectangle(frame, (0, 34), (w, 66), (0, 0, 200), -1)
        cv2.putText(frame, alert, (10, 57),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 2, cv2.LINE_AA)
        # flashing red border so the alert is visible at a glance
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 4)
    return frame


def process_video(input_path, output_path, weights, conf=0.30,
                  camera_name="CAM 01 - WORK ZONE ENTRANCE",
                  start_time="09:41:07", fps_out=24, show_all_boxes=False,
                  skip_seconds=0.0):
    """Run the compliance check over a video and write the annotated copy.

    Returns (alarm_intervals, stats) where alarm_intervals is a list of
    (start_sec, end_sec) during which at least one person was
    non-compliant, and stats counts people/frames seen.
    """
    model = YOLO(weights)
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open input video: {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # CCTV look: downscale to 960x540 (not 4K), keep it readable.
    out_w, out_h = 960, 540
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps_out, (out_w, out_h))

    if skip_seconds:
        # Skip the first seconds of the clip (e.g. people still
        # walking into frame, or a stray object at the edge).
        cap.set(cv2.CAP_PROP_POS_FRAMES,
                int(skip_seconds * (cap.get(cv2.CAP_PROP_FPS) or 25)))

    tracks = []
    alarm = False
    alarm_start = None
    alarm_intervals = []
    stats = {"frames": 0, "people": 0, "compliant": 0,
             "non_compliant": 0, "uncertain": 0}
    frame_no = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        stats["frames"] += 1
        frame = cv2.resize(frame, (out_w, out_h))

        results = model(frame, imgsz=640, conf=conf, verbose=False)[0]
        people, gear = [], []
        for box in results.boxes:
            name = CLASS_NAMES[int(box.cls[0])]
            xyxy = [float(v) for v in box.xyxy[0]]
            c = float(box.conf[0])
            if name == "person":
                people.append(xyxy)
            elif name in ("hardhat", "no-hardhat", "safety vest",
                          "no-safety vest", "gloves", "no-gloves"):
                gear.append((name, xyxy, c))

        # Match this frame's people to the tracks from previous frames.
        used = set()
        for track in tracks:
            best, best_iou = None, 0.3
            for i, person in enumerate(people):
                if i in used:
                    continue
                iou = box_iou(track.box, person)
                if iou > best_iou:
                    best, best_iou = i, iou
            if best is not None:
                used.add(best)
                track.update(people[best],
                             read_items(people[best], gear))
            else:
                track.missed += 1
        for i, person in enumerate(people):
            if i not in used:
                tracks.append(PersonTrack(person, read_items(person, gear)))
        # Drop tracks that have not been seen for a while.
        tracks = [t for t in tracks if t.missed <= 5]

        any_non_compliant = False
        missing_all = []
        for track in tracks:
            # Only show a person once they have been seen in 2 frames,
            # so a one-frame false detection never raises an alert.
            if track.seen < 2:
                continue
            status = track.smoothed()
            decision, missing = track.decision()
            stats["people"] += 1
            if decision == "COMPLIANT":
                stats["compliant"] += 1
            elif decision == "NON-COMPLIANT":
                stats["non_compliant"] += 1
                any_non_compliant = True
                missing_all += missing
            else:
                stats["uncertain"] += 1
            draw_person(frame, track.box, status, decision)

        if show_all_boxes:
            for name, box, c in gear:
                x1, y1, x2, y2 = [int(v) for v in box]
                cv2.rectangle(frame, (x1, y1), (x2, y2), AMBER, 1)
                cv2.putText(frame, f"{name} {c:.2f}", (x1, max(y1 - 4, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, AMBER, 1,
                            cv2.LINE_AA)

        # On-screen timestamp: fixed start time + elapsed video time,
        # like a real CCTV overlay.
        elapsed = frame_no / fps_out
        h0, m0, s0 = (int(v) for v in start_time.split(":"))
        total_s = h0 * 3600 + m0 * 60 + s0 + int(elapsed)
        ts = (f"{total_s // 3600:02d}:{(total_s % 3600) // 60:02d}:"
              f"{total_s % 60:02d}")
        alert = None
        if any_non_compliant:
            seen = sorted(set(missing_all))
            alert = "ALERT - MISSING GEAR: " + ", ".join(seen).upper() \
                + "  |  SOUNDING ALARM"

        draw_header(frame, "GUARDEX  |  " + camera_name,
                    f"2026-12-09 {ts}", alert)
        out.write(frame)

        # Track alarm on/off so the audio beep can be added later.
        t = frame_no / fps_out
        if any_non_compliant and not alarm:
            alarm, alarm_start = True, t
        elif not any_non_compliant and alarm:
            alarm_intervals.append((alarm_start, t))
            alarm = False
        if frame_no % 100 == 0:
            print(f"  ... frame {frame_no}/{total}")

    if alarm:
        alarm_intervals.append((alarm_start, frame_no / fps_out))

    cap.release()
    out.release()
    print(f"Done: {stats['frames']} frames, {stats['people']} person "
          f"readings ({stats['compliant']} compliant, "
          f"{stats['non_compliant']} non-compliant, "
          f"{stats['uncertain']} uncertain).")
    print(f"Alarm intervals (s): {alarm_intervals}")
    return alarm_intervals, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", required=True, help="Input video file")
    parser.add_argument("--output", required=True, help="Annotated output video")
    parser.add_argument("--weights", default="buildvision_v03_yolov8s.pt",
                        help="Path to the YOLOv8 PPE weights (.pt)")
    parser.add_argument("--conf", type=float, default=0.30,
                        help="Detection confidence threshold (default 0.30)")
    parser.add_argument("--camera", default="CAM 01 - WORK ZONE ENTRANCE")
    parser.add_argument("--start-time", default="09:41:07",
                        help="Clock time shown on the first frame (HH:MM:SS)")
    parser.add_argument("--show-all-boxes", action="store_true",
                        help="Also draw the raw gear detections")
    parser.add_argument("--skip-seconds", type=float, default=0.0,
                        help="Skip this many seconds at the start of the clip")
    args = parser.parse_args()

    if not os.path.exists(args.weights):
        raise SystemExit(f"Weights file not found: {args.weights}")
    process_video(args.input, args.output, args.weights, conf=args.conf,
                  camera_name=args.camera, start_time=args.start_time,
                  show_all_boxes=args.show_all_boxes,
                  skip_seconds=args.skip_seconds)


if __name__ == "__main__":
    main()
