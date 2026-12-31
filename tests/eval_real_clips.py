import glob
import os
import sys

sys.path.insert(0, ".")
import cv2

from evaluation.make_multishot import build_multishot
from scene_detection.histogram_cut import detect_cuts

folder = sys.argv[1]
clips = sorted(glob.glob(os.path.join(folder, "*.mp4")) + glob.glob(os.path.join(folder, "*.mov")))
print("clips found:", len(clips))
os.makedirs("cache", exist_ok=True)
out = "cache/real_multishot.mp4"
gt = build_multishot([c + ":0" for c in clips], out, n=90)
print("true cuts:", gt)

cap = cv2.VideoCapture(out)
frames = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)

tol = 3
for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
    pred, flashes = detect_cuts(frames, hard_thr=thr)
    hits = [c for c in gt if any(abs(c - p) <= tol for p in pred)]
    false = [p for p in pred if not any(abs(c - p) <= tol for c in gt)]
    print(f"threshold {thr}: found {len(hits)}/{len(gt)} cuts, {len(false)} false alarms {false}")
