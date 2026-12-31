import cv2


def frame_histogram(frame):
    """HSV histogram (hue + saturation), normalised."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def histogram_distance(frame_a, frame_b):
    """0 = identical colours, 1 = completely different (Bhattacharyya)."""
    return cv2.compareHist(frame_histogram(frame_a), frame_histogram(frame_b),
                           cv2.HISTCMP_BHATTACHARYYA)


class SceneCutDetector:
    """Feed frames one at a time. update() returns True if this frame starts a new scene.
    Use that flag to reset the ConvGRU hidden state."""

    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.prev_frame = None
        self.last_distance = 0.0

    def update(self, frame):
        is_cut = False
        if self.prev_frame is not None:
            self.last_distance = histogram_distance(self.prev_frame, frame)
            is_cut = self.last_distance > self.threshold
        self.prev_frame = frame
        return is_cut

    def reset(self):
        self.prev_frame = None

def detect_cuts(frames, hard_thr=0.5, flash_return_thr=0.3, max_flash=3,
                dissolve_gap=10, dissolve_thr=0.5):
    """Offline detector for whole clips. Returns (cut_indices, flash_indices).
    - hard cut: big jump between consecutive frames
    - flash: a hard-looking jump that returns to the previous scene within max_flash frames
    - dissolve: frame i differs a lot from frame i-dissolve_gap (and no cut/flash inside)
    """
    hists = [frame_histogram(f) for f in frames]
    n = len(hists)

    def d(i, j):
        return cv2.compareHist(hists[i], hists[j], cv2.HISTCMP_BHATTACHARYYA)

    cuts, flashes = [], []
    i = 1
    while i < n:
        if d(i - 1, i) > hard_thr:
            back = None
            for k in range(i + 1, min(n, i + max_flash + 1)):
                if d(i - 1, k) < flash_return_thr:
                    back = k
                    break
            if back is not None:
                flashes.extend(range(i, back))
                i = back + 1
                continue
            cuts.append(i)
        i += 1

    dissolves = []
    i = dissolve_gap
    while i < n:
        lo = i - dissolve_gap
        blocked = any(lo < c <= i for c in cuts) or any(lo <= f <= i for f in flashes)
        if not blocked and d(lo, i) > dissolve_thr:
            dissolves.append(i)
            i += 2 * dissolve_gap
        else:
            i += 1
    return sorted(cuts + dissolves), flashes

