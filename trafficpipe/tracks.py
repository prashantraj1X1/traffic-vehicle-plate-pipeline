"""Pure track bookkeeping: no model or video code, so it is easy to unit test.

One Track = one unique vehicle. We vote on the class over all frames the
track was seen in, and keep the first frame to compute first_seen_seconds.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .plates import normalise_plate, vote_plate

# COCO class ids used by Ultralytics YOLO models -> our four output classes.
COCO_TO_CLASS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
VALID_CLASSES = ("car", "motorcycle", "bus", "truck")


def frame_to_seconds(frame_idx: int, fps: float) -> float:
    if fps <= 0:
        raise ValueError("fps must be positive")
    return frame_idx / fps


@dataclass
class Track:
    track_id: int
    first_frame: int
    last_frame: int
    class_votes: dict = field(default_factory=lambda: defaultdict(float))
    n_frames: int = 0
    plate_attempts: int = 0
    plate_candidates: list = field(default_factory=list)  # (text, confidence) reads

    def final_class(self) -> str:
        # Highest total confidence wins; ties broken alphabetically for determinism.
        return sorted(self.class_votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


class TrackAggregator:
    def __init__(self, fps: float, min_frames: int = 3):
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.fps = fps
        self.min_frames = min_frames
        self.tracks: dict[int, Track] = {}

    def update(self, frame_idx: int, track_id: int, cls_name: str, conf: float) -> None:
        if cls_name not in VALID_CLASSES:
            return
        t = self.tracks.get(track_id)
        if t is None:
            t = Track(track_id=track_id, first_frame=frame_idx, last_frame=frame_idx)
            self.tracks[track_id] = t
        t.first_frame = min(t.first_frame, frame_idx)
        t.last_frame = max(t.last_frame, frame_idx)
        t.class_votes[cls_name] += conf
        t.n_frames += 1

    def add_plate_read(self, track_id: int, text: str, conf: float) -> None:
        t = self.tracks.get(track_id)
        if t is not None:
            t.plate_candidates.append((text, conf))

    def finalize(self) -> list[dict]:
        """One row per unique vehicle. Tracks seen for fewer than min_frames
        frames are dropped as likely false positives / flicker. A plate string
        is given to only one vehicle: the track that read it with the most
        total confidence. Other tracks that ended on the same string get ""."""
        kept = [t for t in sorted(self.tracks.values(), key=lambda t: (t.first_frame, t.track_id))
                if t.n_frames >= self.min_frames]
        plates = {t.track_id: vote_plate(t.plate_candidates) for t in kept}
        owner: dict[str, tuple[float, int]] = {}
        for t in kept:
            pl = plates[t.track_id]
            if pl:
                strength = sum(c for txt, c in t.plate_candidates if normalise_plate(txt) == pl)
                if pl not in owner or strength > owner[pl][0]:
                    owner[pl] = (strength, t.track_id)
        rows = []
        for t in kept:
            pl = plates[t.track_id]
            if pl and owner[pl][1] != t.track_id:
                pl = ""
            rows.append(
                {
                    "vehicle_class": t.final_class(),
                    "plate_text": pl,
                    "first_seen_seconds": round(frame_to_seconds(t.first_frame, self.fps), 3),
                }
            )
        return rows

    def counts(self) -> dict[str, int]:
        out = {c: 0 for c in VALID_CLASSES}
        for r in self.finalize():
            out[r["vehicle_class"]] += 1
        return out
