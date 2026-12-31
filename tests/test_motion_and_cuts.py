import sys
sys.path.insert(0, ".")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from motion.optical_flow import compute_flow, flow_to_color
from scene_detection.histogram_cut import SceneCutDetector

video_path = sys.argv[1]
cap = cv2.VideoCapture(video_path)
detector = SceneCutDetector(threshold=0.5)

prev = None
distances, cuts = [], []
saved_flow = False
i = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.resize(frame, (224, 224))
    is_cut = detector.update(frame)
    distances.append(detector.last_distance)
    if is_cut:
        cuts.append(i)
    if prev is not None and not saved_flow and i == 10:
        flow = compute_flow(prev, frame)
        cv2.imwrite("results/flow_demo.png", cv2.hconcat([prev, frame, flow_to_color(flow)]))
        saved_flow = True
    prev = frame
    i += 1

print(f"Frames read: {i}")
print(f"Detected cuts at frames: {cuts}")

plt.plot(distances)
plt.axhline(0.5, color="r", linestyle="--", label="threshold")
plt.xlabel("frame"); plt.ylabel("histogram distance"); plt.legend()
plt.savefig("results/cut_distances.png")
print("Saved results/flow_demo.png and results/cut_distances.png")
