"""Plate reading: normalise OCR text, vote across frames, and wrap the two models.

Models (both MIT licence, ONNX, downloaded automatically on first use):
  - open-image-models: YOLOv9-tiny licence-plate detector
  - fast-plate-ocr:    CCT-XS global plate OCR
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

MIN_PLATE_LEN = 6          # shorter strings are treated as noise
MIN_VOTES = 2              # a plate must be read the same way at least this many times
MIN_MEAN_CONF = 0.60       # below this the plate is left empty (empty beats wrong)


def normalise_plate(text: str) -> str:
    """Uppercase letters and digits only, no spaces or dashes."""
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def vote_plate(candidates: list[tuple[str, float]],
               min_len: int = MIN_PLATE_LEN,
               min_conf: float = MIN_MEAN_CONF,
               min_votes: int = MIN_VOTES) -> str:
    """Pick one plate from several noisy reads of the same vehicle.

    Each candidate is (text, confidence). Texts are normalised, then each
    distinct string gets the sum of its confidences. The best string wins only
    if its average confidence is at least min_conf, otherwise we return ""
    because the brief says empty is better than a wrong guess. The winner must
    also be read the same way at least min_votes times.
    """
    score: dict[str, float] = defaultdict(float)
    count: dict[str, int] = defaultdict(int)
    for text, conf in candidates:
        t = normalise_plate(text)
        if len(t) < min_len:
            continue
        score[t] += conf
        count[t] += 1
    if not score:
        return ""
    best = sorted(score, key=lambda t: (-score[t], t))[0]
    if count[best] < min_votes or score[best] / count[best] < min_conf:
        return ""
    return best


def stack_two_line(crop: np.ndarray, squareish: float = 0.45) -> np.ndarray:
    """Motorcycle plates often have two lines. If the crop is tall (height/width
    above `squareish`), cut it in half and place the halves side by side so a
    single-line OCR model can read it as one line."""
    h, w = crop.shape[:2]
    if w == 0 or h / w <= squareish:
        return crop
    top, bottom = crop[: h // 2], crop[h // 2 :]
    th = min(top.shape[0], bottom.shape[0])
    return np.hstack([top[:th], bottom[:th]])


class PlateReader:
    """Find a plate inside a vehicle crop and read it. Models load on first use."""

    def __init__(self, det_model: str = "yolo-v9-t-384-license-plate-end2end",
                 ocr_model: str = "cct-xs-v1-global-model", device: str = "auto"):
        self.det_model, self.ocr_model, self.device = det_model, ocr_model, device
        self._det = None
        self._ocr = None

    def _load(self):
        if self._det is None:
            from open_image_models import create_detector
            from fast_plate_ocr import LicensePlateRecognizer
            self._det = create_detector(self.det_model)
            self._ocr = LicensePlateRecognizer(self.ocr_model, device=self.device)

    def read(self, vehicle_crop_bgr: np.ndarray, min_det_conf: float = 0.4):
        """Return (text, confidence, plate_height_px) or None."""
        self._load()
        dets = self._det.predict(vehicle_crop_bgr)
        dets = [d for d in dets if d.confidence >= min_det_conf]
        if not dets:
            return None
        d = max(dets, key=lambda d: d.confidence)
        bb = d.bounding_box
        plate = vehicle_crop_bgr[max(bb.y1, 0): bb.y2, max(bb.x1, 0): bb.x2]
        if plate.size == 0:
            return None
        plate = stack_two_line(plate)
        pred = self._ocr.run(plate, return_confidence=True)[0]
        text = normalise_plate(pred.plate)
        if not text:
            return None
        conf = float(np.mean(pred.char_probs)) if pred.char_probs is not None else 0.0
        return text, conf, int(bb.y2 - bb.y1)
