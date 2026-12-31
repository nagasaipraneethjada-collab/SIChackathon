"""Periodic recurrent-state reset policy."""


def validate_reset_interval(value):
    """Accept None or a strictly positive integer."""

    if value is None:
        return None

    if type(value) is not int or value < 1:
        raise ValueError(
            "reset_every_frames must be null "
            "or a positive integer."
        )

    return value


class RecurrentResetPolicy:
    """Limit recurrent history without changing motion contracts."""

    def __init__(self, reset_every_frames=None):

        self.reset_every_frames = validate_reset_interval(
            reset_every_frames
        )

        self.reset()

    def reset(self):
        """Clear scheduling state and run-level counters."""

        self.frames_since_reset = 0
        self.video_start_resets = 0
        self.scene_cut_resets = 0
        self.periodic_resets = 0
        self.periodic_resets_per_video = {}
        self.periodic_reset_frames = {}

    def reason(self, frame):
        """Determine reset reason before processing a frame."""

        if frame.is_first_frame:
            return "video_start"

        if frame.is_scene_cut:
            return "scene_cut"

        if (
            self.reset_every_frames is not None
            and self.frames_since_reset
            >= self.reset_every_frames
        ):
            return "periodic"

        return None

    def observe(self, frame, reason):
        """Commit scheduling state after successful inference."""

        expected = self.reason(frame)

        if reason != expected:
            raise ValueError("Unexpected recurrent reset reason.")

        if reason is not None:
            self.frames_since_reset = 0

        if reason == "video_start":
            self.video_start_resets += 1

        elif reason == "scene_cut":
            self.scene_cut_resets += 1

        elif reason == "periodic":
            self.periodic_resets += 1

            video_id = frame.video_id

            self.periodic_reset_frames.setdefault(
                video_id, []
            ).append(frame.frame_index)

            self.periodic_resets_per_video[video_id] = (
                self.periodic_resets_per_video.get(video_id, 0)
                + 1
            )

        self.frames_since_reset += 1

    def metadata(self):
        """Return serializable reset policy metadata."""

        return {
            "reset_every_frames": self.reset_every_frames,
            "strategy": (
                "continuous"
                if self.reset_every_frames is None
                else "periodic"
            ),
            "schedule": "frames_since_last_reset",
            "video_start_resets": self.video_start_resets,
            "scene_cut_resets": self.scene_cut_resets,
            "periodic_resets": self.periodic_resets,
            "periodic_resets_per_video": dict(
                self.periodic_resets_per_video
            ),
            "periodic_reset_frames": {
                video_id: list(indices)
                for video_id, indices
                in self.periodic_reset_frames.items()
            },
            "total_resets": (
                self.video_start_resets
                + self.scene_cut_resets
                + self.periodic_resets
            ),
        }
