from pathlib import Path
import subprocess
import tempfile
import cv2
import numpy as np
import imageio_ffmpeg

root = Path(__file__).resolve().parents[1]

original = root / "demo_video/Saliency_demo.mp4"
demos = root / "docs/reframe_optimization/demos"

output = root / "demo_video/Saliency_demo_Round2_Final.mp4"

width, height = 642, 952
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

def card(lines, path):
    image = np.full((height, width, 3), (35, 28, 19), dtype=np.uint8)

    cv2.rectangle(image, (0, 0), (width, 12), (150, 180, 25), -1)

    for text, y, scale, color in lines:
        size = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2
        )[0]

        x = max(12, (width - size[0]) // 2)

        cv2.putText(
            image, text, (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale, color, 2, cv2.LINE_AA
        )

    assert cv2.imwrite(str(path), image)

white = (240, 240, 240)
teal = (190, 210, 40)
muted = (190, 190, 190)

with tempfile.TemporaryDirectory() as folder:

    intro = Path(folder) / "intro.png"
    summary = Path(folder) / "summary.png"

    card([
        ("Correcting crop localization", 325, 0.95, white),
        ("80:20 spatial-temporal fusion", 415, 0.75, teal),
        ("Linear centroid + cut-aware EMA", 475, 0.65, muted),
        ("Same models. No retraining.", 560, 0.65, white),
    ], intro)

    card([
        ("REFRAMING VALIDATION", 110, 1.0, teal),
        ("47 additional videos", 200, 0.85, white),
        ("11,280 frames | seed 0", 245, 0.65, muted),
        ("CROP JITTER (px/frame)", 355, 0.75, white),
        ("Spatial 8.25 | Temporal 1.91", 425, 0.65, muted),
        ("Fusion: 0.97", 505, 1.25, teal),
        ("FIXATION COVERAGE", 615, 0.75, white),
        ("82.05% temporal | 81.96% fusion", 675, 0.65, white),
        ("Coverage regressed on video 603.", 765, 0.58, muted),
        ("Downstream correction, not retraining.", 850, 0.58, muted),
    ], summary)

    cmd = [
        ffmpeg, "-y",
        "-i", str(original),
        "-loop", "1", "-framerate", "30", "-t", "2", "-i", str(intro),
        "-i", str(demos / "corrected_601.mp4"),
        "-i", str(demos / "corrected_608.mp4"),
        "-loop", "1", "-framerate", "30", "-t", "5", "-i", str(summary),
    ]

    filters = []

    for i in range(5):
        filters.append(
            f"[{i}:v]fps=30,"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
            f"setsar=1,format=yuv420p[v{i}]"
        )

    filters.append(
        "".join(f"[v{i}]" for i in range(5))
        + "concat=n=5:v=1:a=0[v]"
    )

    cmd.extend([
        "-filter_complex", ";".join(filters),
        "-map", "[v]",
        "-c:v", "libx264",
        "-crf", "20",
        "-preset", "fast",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
    ])

    probe = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(original)],
        capture_output=True, text=True
    )

    if "Audio:" in probe.stderr:
        cmd.extend([
            "-map", "0:a:0",
            "-af", "atrim=duration=95.966667,apad",
            "-c:a", "aac",
            "-shortest"
        ])
    else:
        cmd.append("-an")

    cmd.append(str(output))
    subprocess.run(cmd, check=True)

cap = cv2.VideoCapture(str(output))
assert cap.isOpened()

fps = cap.get(cv2.CAP_PROP_FPS)
frames = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frames += 1

cap.release()

duration = frames / fps

assert duration <= 120, "Video exceeds two minutes"

print("FINAL DEMO VERIFIED")
print("Frames:", frames)
print("Duration:", duration, "seconds")
print("Size:", round(output.stat().st_size / 1024**2, 2), "MB")
print("Saved:", output)
