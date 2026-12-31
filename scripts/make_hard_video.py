import cv2, numpy as np

def make_scene(seed, tint):
    r = np.random.default_rng(seed)
    img = r.integers(0, 255, (240, 640, 3)).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 8)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    return (img * np.array(tint)).astype(np.uint8)

A = make_scene(1, (1.0, 0.4, 0.4))
B = make_scene(2, (0.4, 1.0, 0.4))
C = make_scene(3, (0.4, 0.4, 1.0))

out = cv2.VideoWriter("hard_test.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
for i in range(180):
    if i < 60:
        f = A[:, i * 4: i * 4 + 320]
    elif i < 120:
        o = (i - 60) * 5
        f = B[:, o: o + 320]
    elif i < 130:
        a = (i - 120) / 10.0
        f = ((1 - a) * B[:, 295:615] + a * C[:, 0:320]).astype(np.uint8)
    else:
        o = (i - 130) * 4
        f = C[:, o: o + 320]
    if i in (90, 91):
        f = np.full((240, 320, 3), 255, np.uint8)
    out.write(np.ascontiguousarray(f))
out.release()
print("made hard_test.mp4")
