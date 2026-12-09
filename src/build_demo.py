"""
build_demo.py — stitch the Guardex Task 1 demo video
=====================================================
Runs the safety-gear pipeline over the two scenario clips, inserts a
short simulated camera-feed blackout, and adds title / closing cards
plus an audible alarm beep while a non-compliant person is on screen.

Final video layout (about 75 seconds):

    0:00-0:05  Title card
    0:05-0:22  Scenario A — worker WITHOUT helmet/vest (alarm sounds)
    0:22-0:27  Simulated feed drop ("FEED LOST — reconnecting")
    0:27-0:36  Scenario B — real CCTV: workers WITH helmet + vest
               (compliant; close-up part of the clip only)
    0:36-0:57  Scenario B (second angle, one worker, compliant)
    0:57-1:02  Closing card (model + summary)

Run:  python build_demo.py
Needs: ffmpeg on PATH, and the venv from README.md.
"""

import json
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FOOTAGE = os.path.join(ROOT, "footage")
OUTPUT = os.path.join(ROOT, "output")
MODEL = os.path.join(ROOT, "model", "buildvision_v03_yolov8s.pt")

W, H = 960, 540
FPS = 24

sys.path.insert(0, HERE)
from safety_gear_system import process_video  # noqa: E402


def make_card(lines, path, seconds=5, bg=(18, 18, 18), fg=(255, 255, 255),
              accent=(0, 200, 0)):
    """Write a simple full-screen text card as a silent mp4 clip."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, FPS, (W, H))
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    frame[:] = bg
    cv2.rectangle(frame, (0, 0), (W, 8), accent, -1)
    cv2.rectangle(frame, (0, H - 8), (W, H), accent, -1)
    y = H // 2 - (len(lines) - 1) * 28
    for i, (text, scale, colour) in enumerate(lines):
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0]
        cv2.putText(frame, text, ((W - size[0]) // 2, y + i * 56),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA)
    for _ in range(int(seconds * FPS)):
        out.write(frame)
    out.release()


def make_feed_drop(path, seconds=5):
    """Black frames with a FEED LOST message, then FEED RESTORED."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, FPS, (W, H))
    half = int(seconds * FPS / 2)
    for i in range(int(seconds * FPS)):
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        if i < half:
            msg, col = "CAMERA FEED LOST - RECONNECTING ...", (0, 0, 255)
        else:
            msg, col = "FEED RESTORED", (0, 200, 0)
        size = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.putText(frame, msg, ((W - size[0]) // 2, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
        cv2.putText(frame, "GUARDEX  |  CAM 01 - WORK ZONE ENTRANCE",
                    (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        out.write(frame)
    out.release()


def make_alarm_wav(path, alarm_intervals, total_duration, sr=44100):
    """Build a WAV file: silence everywhere, pulsing 880 Hz beeps
    only during the alarm intervals. Written with numpy, so the
    timing is exact and does not depend on ffmpeg expressions."""
    n = int(total_duration * sr)
    audio = np.zeros(n, dtype=np.float32)
    t = np.arange(n) / sr
    for a, b in alarm_intervals:
        i0 = max(0, int(a * sr))
        i1 = min(n, int(b * sr))
        if i1 <= i0:
            continue
        # 880 Hz tone, pulsing on/off twice a second like an alarm.
        pulse = (np.sin(2 * np.pi * 2 * t[i0:i1]) > 0).astype(np.float32)
        tone = np.sin(2 * np.pi * 880 * t[i0:i1])
        audio[i0:i1] = 0.25 * pulse * tone
    stereo = np.stack([audio, audio], axis=1)
    import wave
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(stereo, -1, 1) * 32767).astype(np.int16)
                       .tobytes())


def add_beeps(video_in, video_out, alarm_intervals, total_duration):
    """Mix the alarm beep track into the video, only where needed."""
    if not alarm_intervals:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video_in,
                        "-c", "copy", video_out], check=True)
        return
    wav = os.path.join(os.path.dirname(video_out), "_alarm.wav")
    make_alarm_wav(wav, alarm_intervals, total_duration)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video_in,
                    "-i", wav,
                    "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-shortest",
                    video_out], check=True)


def main():
    os.makedirs(OUTPUT, exist_ok=True)
    tmp = os.path.join(OUTPUT, "_parts")
    os.makedirs(tmp, exist_ok=True)

    print("== 1/6 title card")
    make_card([
        ("GUARDEX AI  -  SAFETY GEAR COMPLIANCE", 0.8, (255, 255, 255)),
        ("Task 1 demo  |  Work Zone Entrance Camera", 0.6, (180, 180, 180)),
        ("YOLOv8 small PPE detector  -  runs on the edge", 0.55, (0, 200, 0)),
    ], os.path.join(tmp, "01_title.mp4"), seconds=5)

    print("== 2/6 scenario A: worker WITHOUT gear (alarm)")
    a_out = os.path.join(tmp, "02_scenarioA.mp4")
    intervals_a, _ = process_video(
        os.path.join(FOOTAGE, "nc_corridor.mp4"), a_out, MODEL,
        camera_name="CAM 01 - WORK ZONE ENTRANCE", start_time="09:41:07")

    print("== 3/6 simulated feed drop")
    make_feed_drop(os.path.join(tmp, "03_feeddrop.mp4"), seconds=5)

    print("== 4/6 scenario B: real CCTV, workers WITH gear (compliant)")
    b1_out = os.path.join(tmp, "04_scenarioB1.mp4")
    # Real construction-site CCTV clip (first 9 s, close-up part only;
    # the clip zooms out wide after that and people stop being detected).
    # fps_out=30 matches the clip's own frame rate, so it plays real-time.
    process_video(os.path.join(FOOTAGE, "site_real_cctv.mp4"), b1_out,
                  MODEL, camera_name="CAM 01 - WORK ZONE ENTRANCE",
                  start_time="09:41:34", fps_out=30)

    print("== 5/6 scenario B, second angle (compliant)")
    b2_out = os.path.join(tmp, "05_scenarioB2.mp4")
    process_video(os.path.join(FOOTAGE, "compliant_backview.mp4"), b2_out,
                  MODEL, camera_name="CAM 01 - WORK ZONE ENTRANCE",
                  start_time="09:41:55")

    print("== 6/6 closing card")
    make_card([
        ("DEMO SUMMARY", 0.8, (255, 255, 255)),
        ("Scenario A: missing helmet + vest  ->  ALERT + alarm", 0.55,
         (0, 0, 255)),
        ("Scenario B: helmet + vest worn  ->  COMPLIANT", 0.55, (0, 200, 0)),
        ("Model: YOLOv8s PPE detector (22 MB) - CPU + edge ready", 0.55,
         (180, 180, 180)),
    ], os.path.join(tmp, "06_closing.mp4"), seconds=5)

    # Stitch the parts (all 960x540, 24 fps, mp4v) into one silent video.
    parts = ["01_title.mp4", "02_scenarioA.mp4", "03_feeddrop.mp4",
             "04_scenarioB1.mp4", "05_scenarioB2.mp4", "06_closing.mp4"]
    concat_list = os.path.join(tmp, "concat.txt")
    with open(concat_list, "w") as f:
        for p in parts:
            f.write(f"file '{os.path.join(tmp, p)}'\n")

    # Durations of each part, to place the alarm beeps correctly.
    def duration(path):
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "json", path], capture_output=True, text=True, check=True)
        return float(json.loads(r.stdout)["format"]["duration"])

    durs = [duration(os.path.join(tmp, p)) for p in parts]
    # Scenario A starts after the title card.
    offset_a = durs[0]
    alarm_final = [(offset_a + a, offset_a + b) for a, b in intervals_a]
    total = sum(durs)
    print(f"Part durations: {[round(d, 1) for d in durs]}  total={total:.1f}s")
    print(f"Alarm intervals in final video: {alarm_final}")

    silent = os.path.join(OUTPUT, "demo_silent.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat",
                    "-safe", "0", "-i", concat_list, "-c", "copy", silent],
                   check=True)

    final = os.path.join(OUTPUT, "safety_gear_demo.mp4")
    add_beeps(silent, final, alarm_final, total)
    print(f"\nDONE -> {final}")
    print(f"Length: {total:.1f}s  (target 60-120s)")


if __name__ == "__main__":
    main()
