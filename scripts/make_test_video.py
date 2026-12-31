import cv2, numpy as np
out = cv2.VideoWriter("test.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
bgs = [(200, 60, 60), (60, 200, 60), (60, 60, 200)]   # blue, green, red scenes
for i in range(180):
    scene = i // 60
    frame = np.full((240, 320, 3), bgs[scene], dtype=np.uint8)
    x = 20 + (i % 60) * 4
    cv2.rectangle(frame, (x, 100), (x + 40, 140), (255, 255, 255), -1)
    out.write(frame)
out.release()
print("made test.mp4")
