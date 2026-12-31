import sys
sys.path.insert(0, ".")
import cv2
from scene_detection.histogram_cut import SceneCutDetector

thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
cap = cv2.VideoCapture(sys.argv[1])
det = SceneCutDetector(threshold=thr)
cuts, dist = [], []
while True:
    ok, f = cap.read()
    if not ok:
        break
    f = cv2.resize(f, (224, 224))
    if det.update(f):
        cuts.append(len(dist))
    dist.append(det.last_distance)

print("threshold:", thr)
print("flagged as cuts:", cuts)
print("TRUE hard cut at 60        -> distance:", round(dist[60], 3))
print("flash at 90 / back at 92   -> distance:", round(dist[90], 3), "/", round(dist[92], 3), " (should NOT be cuts)")
print("dissolve 120-130, max step -> distance:", round(max(dist[120:131]), 3), " (should be ONE cut near 125)")
print("max distance in pans       -> ", round(max(dist[1:60]), 3))
