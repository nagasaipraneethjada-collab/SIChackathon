import os
import re

import cv2
import numpy as np
from torch.utils.data import Dataset


class DHF1KClips(Dataset):
    """Short clips from DHF1K, in the format training/train_temporal.py expects.

    root      : folder containing video/ and annotation/ (e.g. data/DHF1K)
    video_ids : list of ints, e.g. [1, 2, 3]  (video 1 -> video/001.AVI, annotation/0001/)
    T         : frames per clip
    stride    : gap between clip starts (default T = no overlap)

    __getitem__(i) -> (frames, gt)
      frames : uint8 (T, size, size, 3), RGB
      gt     : float32 (T, 1, size, size) in [0, 1]  (continuous saliency map)
    The same index always returns the same clip (needed for the flow cache).
    """

    def __init__(self, root, video_ids, T=8, size=224, stride=None):
        self.root, self.T, self.size = root, T, size
        self.hw = (size, size) if isinstance(size, int) else tuple(size)   # (height, width)
        stride = stride or T
        self.items = []
        self.frame_counts = {}
        for vid in video_ids:
            n = self._usable_frames(vid)
            self.frame_counts[vid] = n
            for start in range(0, n - T + 1, stride):
                self.items.append((vid, start))

    def _video_path(self, vid):
        return os.path.join(self.root, "video", f"{vid:03d}.AVI")

    def _maps_dir(self, vid):
        return os.path.join(self.root, "annotation", f"{vid:04d}", "maps")

    def _usable_frames(self, vid):
        cap = cv2.VideoCapture(self._video_path(vid))
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        names = [f for f in os.listdir(self._maps_dir(vid)) if re.fullmatch(r"\d+\.png", f)]
        return min(n_video, len(names))

    def __len__(self):
        return len(self.items)

    def _read_map(self, vid, frame_no):
        path = os.path.join(self._maps_dir(vid), f"{frame_no:04d}.png")   # maps are 1-based
        m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(path)
        m = cv2.resize(m, (self.hw[1], self.hw[0]), interpolation=cv2.INTER_AREA)
        return m.astype(np.float32)[None] / 255.0

    def __getitem__(self, i):
        vid, start = self.items[i]
        cap = cv2.VideoCapture(self._video_path(vid))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frames, gts = [], []
        for t in range(self.T):
            ok, f = cap.read()
            if not ok:
                cap.release()
                raise RuntimeError(f"could not read frame {start + t} of video {vid}")
            f = cv2.resize(f, (self.hw[1], self.hw[0]), interpolation=cv2.INTER_AREA)
            frames.append(f[..., ::-1])
            gts.append(self._read_map(vid, start + t + 1))
        cap.release()
        return np.ascontiguousarray(np.stack(frames)), np.stack(gts)
