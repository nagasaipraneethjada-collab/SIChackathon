import sys
sys.path.insert(0, ".")
import cv2
from scene_detection.histogram_cut import detect_cuts

cap = cv2.VideoCapture(sys.argv[1])
frames = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(cv2.resize(f, (224, 224)))

cuts, flashes = detect_cuts(frames)
print("cuts   :", cuts)
print("flashes:", flashes)
print("EXPECTED: cuts [60, one value in ~124-130], flashes [90, 91], and 90/92 NOT in cuts")
