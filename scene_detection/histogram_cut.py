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