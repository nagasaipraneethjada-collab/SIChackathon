import json
import sys

import cv2


def read_segment(path, start, n, size):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, size))
    cap.release()
    return frames


def split_spec(spec):
    """'video.mp4:120' -> ('video.mp4', 120). Windows paths like C:\\x.mp4 are fine."""
    head, sep, tail = spec.rpartition(":")
    if sep and tail.isdigit():
        return head, int(tail)
    return spec, 0


def build_multishot(specs, out_path, n=60, size=(224, 224), fps=30):
    """Stitch n frames from each spec; returns the list of cut frame indices
    (the index of the first frame of every shot after the first) and writes out_path + '.json'."""
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    cuts, total = [], 0
    for k, spec in enumerate(specs):
        path, start = split_spec(spec)
        frames = read_segment(path, start, n, size)
        if k > 0:
            cuts.append(total)
        for f in frames:
            out.write(f)
        total += len(frames)
    out.release()
    with open(out_path + ".json", "w") as fh:
        json.dump({"cuts": cuts, "sources": list(specs), "frames_per_clip": n}, fh, indent=2)
    return cuts


if __name__ == "__main__":
    # python evaluation\make_multishot.py out.mp4 clipA.mp4:0 clipB.mp4:60 ...
    print("cuts at:", build_multishot(sys.argv[2:], sys.argv[1]))
