"""
Compact cross-video fixation sampling.

Coordinates are stored in normalized pixel-center
form to support variable annotation resolutions.
"""

import numpy as np

from evaluation.video.contracts import FrameSample

from evaluation.video.fixation_metrics import (
    classify_fixation_map
)


class InsufficientNegativeCandidates(ValueError):
    """Not enough eligible negative fixation entries."""


class VideoFixationPool:

    def __init__(self):

        self._chunks = {}
        self._seen_frames = set()
        self._video_ranges = {}
        self._pool = None

    @property
    def finalized(self):

        return self._pool is not None

    @property
    def frame_count(self):

        return len(self._seen_frames)

    @property
    def video_count(self):

        if self.finalized:
            return len(self._video_ranges)

        return len(self._chunks)

    @property
    def total_points(self):

        if self.finalized:
            return len(self._pool)

        return sum(
            len(chunk)
            for chunks in self._chunks.values()
            for chunk in chunks
        )

    @property
    def memory_bytes(self):

        if self.finalized:
            return self._pool.nbytes

        return sum(
            chunk.nbytes
            for chunks in self._chunks.values()
            for chunk in chunks
        )

    def add_frame(self, frame):
        """
        Register a frame's unique fixation pixels.

        Missing, empty and all-positive maps are
        not added to the negative candidate pool.

        Returns True if the frame contributes
        fixation entries, otherwise False.
        """

        if self.finalized:
            raise RuntimeError(
                "Cannot add frames after finalizing."
            )

        if not isinstance(frame, FrameSample):
            raise ValueError(
                "Expected a FrameSample."
            )

        frame.validate()

        key = (
            frame.video_id,
            frame.frame_index
        )

        if key in self._seen_frames:
            raise ValueError(
                f"Duplicate frame: {frame.frame_id}"
            )

        quality = classify_fixation_map(
            frame.fixation_map
        )

        self._seen_frames.add(key)

        if quality != "valid":
            return False

        height, width = frame.original_size

        y, x = np.nonzero(
            frame.fixation_map
        )

        coordinates = np.empty(
            (len(x), 2),
            dtype=np.float32
        )

        coordinates[:, 0] = (
            x + 0.5
        ) / width

        coordinates[:, 1] = (
            y + 0.5
        ) / height

        self._chunks.setdefault(
            frame.video_id, []
        ).append(coordinates)

        return True

    def finalize(self):
        """
        Combine coordinate chunks into one array.

        Entries belonging to each video occupy
        a contiguous range.
        """

        if self.finalized:
            return self

        total = self.total_points

        pool = np.empty(
            (total, 2),
            dtype=np.float32
        )

        offset = 0

        for video_id in sorted(self._chunks):

            start = offset

            for chunk in self._chunks[video_id]:

                end = offset + len(chunk)

                pool[offset:end] = chunk

                offset = end

            self._video_ranges[video_id] = (
                start, offset
            )

        pool.setflags(write=False)

        self._pool = pool

        self._chunks.clear()

        return self

    @staticmethod
    def _project(coordinates, resolution):
        """
        Convert normalized coordinates to flattened
        pixel indices at the requested resolution.
        """

        height, width = resolution

        x = np.floor(
            coordinates[:, 0].astype(np.float64)
            * width
        ).astype(np.int64)

        y = np.floor(
            coordinates[:, 1].astype(np.float64)
            * height
        ).astype(np.int64)

        x = np.clip(x, 0, width - 1)
        y = np.clip(y, 0, height - 1)

        return y * width + x

    def sample_negatives(
        self,
        frame,
        count,
        rng
    ):
        """
        Sample negative fixation entries.

        Returns flattened pixel indices in the
        current frame's annotation resolution.

        Sampling is without replacement by pool
        entry, not by projected pixel location.
        """

        if not self.finalized:
            raise RuntimeError(
                "Finalize the pool before sampling."
            )

        if not isinstance(frame, FrameSample):
            raise ValueError(
                "Expected a FrameSample."
            )

        frame.validate()

        if type(count) is not int or count <= 0:
            raise ValueError(
                "Sample count must be a positive integer."
            )

        if not isinstance(
            rng, np.random.Generator
        ):
            raise ValueError(
                "Expected a NumPy random generator."
            )

        quality = classify_fixation_map(
            frame.fixation_map
        )

        if quality != "valid":
            raise ValueError(
                "Current frame requires valid fixations."
            )

        start, end = self._video_ranges.get(
            frame.video_id,
            (0, 0)
        )

        excluded = end - start

        available = len(self._pool) - excluded

        if available < count:
            raise InsufficientNegativeCandidates(
                "Not enough cross-video fixation entries."
            )

        positive_mask = (
            frame.fixation_map.reshape(-1)
            .astype(bool)
        )

        selected_positions = set()
        selected_pixels = []

        # Fast path: sample candidate positions
        # without constructing the entire eligible pool.

        for _ in range(64):

            remaining = count - len(selected_pixels)

            if remaining == 0:
                break

            positions = rng.integers(
                0,
                available,
                size=max(remaining * 2, 32)
            )

            positions += (
                positions >= start
            ) * excluded

            pixels = self._project(
                self._pool[positions],
                frame.original_size
            )

            valid = ~positive_mask[pixels]

            for position, pixel in zip(
                positions[valid],
                pixels[valid]
            ):

                position = int(position)

                if position in selected_positions:
                    continue

                selected_positions.add(position)

                selected_pixels.append(int(pixel))

                if len(selected_pixels) == count:
                    break

        # Exact fallback: distinguish insufficient
        # candidates from unsuccessful random retries.

        remaining = count - len(selected_pixels)

        if remaining > 0:

            eligible_chunks = []

            block_size = 65536

            selected_array = np.asarray(
                sorted(selected_positions),
                dtype=np.int64
            )

            for lo in range(
                0, len(self._pool), block_size
            ):

                hi = min(
                    lo + block_size,
                    len(self._pool)
                )

                positions = np.arange(
                    lo, hi,
                    dtype=np.int64
                )

                positions = positions[
                    (positions < start)
                    | (positions >= end)
                ]

                if len(positions) == 0:
                    continue

                pixels = self._project(
                    self._pool[positions],
                    frame.original_size
                )

                valid = ~positive_mask[pixels]

                if len(selected_array):

                    valid &= ~np.isin(
                        positions,
                        selected_array
                    )

                eligible = positions[valid]

                if len(eligible):
                    eligible_chunks.append(eligible)

            eligible_count = sum(
                len(chunk)
                for chunk in eligible_chunks
            )

            if eligible_count < remaining:

                raise InsufficientNegativeCandidates(
                    "Not enough negatives after "
                    "positive-pixel exclusion."
                )

            candidates = np.concatenate(
                eligible_chunks
            )

            positions = rng.choice(
                candidates,
                size=remaining,
                replace=False
            )

            pixels = self._project(
                self._pool[positions],
                frame.original_size
            )

            selected_pixels.extend(
                pixels.tolist()
            )

        return np.asarray(
            selected_pixels,
            dtype=np.int64
        )
