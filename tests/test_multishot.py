import sys
sys.path.insert(0, ".")
import cv2
from evaluation.make_multishot import build_multishot
from scene_detection.histogram_cut import detect_cuts

specs = ["test.mp4:0", "hard_test.mp4:60", "test.mp4:120"]    # blue, green, red scenes
gt = build_multishot(specs, "multishot_demo.mp4", n=60)

cap = cv2.VideoCapture("multishot_demo.mp4")
frames = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)

pred, _ = detect_cuts(frames)
tol = 3
hits = [c for c in gt if any(abs(c - p) <= tol for p in pred)]
false = [p for p in pred if not any(abs(c - p) <= tol for c in gt)]
print("ground truth cuts:", gt)
print("detected cuts    :", pred)
print(f"recall    : {len(hits)}/{len(gt)}")
print(f"false cuts: {len(false)}  {false}")
