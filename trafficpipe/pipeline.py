"""Detection + tracking over a video, producing results.csv.

Step 1: vehicle detection (YOLO, COCO weights) + ByteTrack. Plates come in step 2.
"""
from __future__ import annotations

import time
from pathlib import Path

from .output import write_results_csv
from .plates import PlateReader
from .tracks import COCO_TO_CLASS, TrackAggregator


def video_fps(video_path: str) -> float:
    import cv2

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not fps or fps <= 0:
        raise RuntimeError(f"Could not read FPS from {video_path}")
    return float(fps)


def run(
    video_path: str,
    out_csv: str = "outputs/results.csv",
    weights: str = "yolov8s.pt",
    conf: float = 0.3,
    imgsz: int = 960,
    min_frames: int = 3,
    read_plates: bool = True,
    plate_every: int = 3,
    max_plate_reads: int = 8,
    min_vehicle_h: int = 110,
    verbose: bool = True,
) -> dict:
    from ultralytics import YOLO

    fps = video_fps(video_path)
    agg = TrackAggregator(fps=fps, min_frames=min_frames)
    model = YOLO(weights)
    reader = PlateReader() if read_plates else None

    t0 = time.time()
    frame_idx = 0
    stream = model.track(
        source=video_path,
        stream=True,
        persist=True,
        tracker="bytetrack.yaml",
        classes=list(COCO_TO_CLASS.keys()),
        conf=conf,
        imgsz=imgsz,
        agnostic_nms=True,  # one box per object even if classes disagree
        verbose=False,
    )
    for result in stream:
        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            ids = boxes.id.int().tolist()
            clss = boxes.cls.int().tolist()
            confs = boxes.conf.tolist()
            xyxy = boxes.xyxy.int().tolist()
            for tid, c, p, (x1, y1, x2, y2) in zip(ids, clss, confs, xyxy):
                agg.update(frame_idx, tid, COCO_TO_CLASS[c], p)
                # Read plates only every few frames, only on big (near) vehicles,
                # and at most max_plate_reads times per vehicle, to save time.
                tr = agg.tracks[tid]
                if (reader is not None and frame_idx % plate_every == 0
                        and tr.plate_attempts < max_plate_reads and (y2 - y1) >= min_vehicle_h):
                    tr.plate_attempts += 1
                    crop = result.orig_img[max(y1, 0):y2, max(x1, 0):x2]
                    got = reader.read(crop) if crop.size else None
                    if got is not None:
                        agg.add_plate_read(tid, got[0], got[1])
        frame_idx += 1
        if verbose and frame_idx % 200 == 0:
            print(f"[{frame_idx} frames, {time.time() - t0:.0f}s]", flush=True)

    rows = agg.finalize()
    out = write_results_csv(rows, out_csv)
    summary = {"frames": frame_idx, "fps": fps, "counts": agg.counts(), "csv": str(out)}
    if verbose:
        print(summary)
    return summary
