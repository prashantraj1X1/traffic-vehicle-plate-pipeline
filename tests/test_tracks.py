import csv

import pytest

from trafficpipe.output import COLUMNS, write_results_csv
from trafficpipe.tracks import TrackAggregator


def test_class_voting_uses_total_confidence():
    a = TrackAggregator(fps=10, min_frames=1)
    a.update(0, 1, "car", 0.9)
    a.update(1, 1, "truck", 0.4)
    a.update(2, 1, "truck", 0.4)
    # car 0.9 vs truck 0.8 -> car
    assert a.finalize()[0]["vehicle_class"] == "car"


def test_first_seen_seconds():
    a = TrackAggregator(fps=25, min_frames=1)
    a.update(50, 7, "bus", 0.8)
    a.update(60, 7, "bus", 0.8)
    assert a.finalize()[0]["first_seen_seconds"] == 2.0


def test_short_tracks_dropped():
    a = TrackAggregator(fps=30, min_frames=3)
    a.update(0, 1, "car", 0.9)
    a.update(1, 1, "car", 0.9)
    assert a.finalize() == []


def test_unknown_class_ignored():
    a = TrackAggregator(fps=30, min_frames=1)
    a.update(0, 1, "person", 0.9)
    assert a.finalize() == []


def test_counts_per_class():
    a = TrackAggregator(fps=30, min_frames=1)
    for tid, cls in [(1, "car"), (2, "car"), (3, "motorcycle")]:
        a.update(0, tid, cls, 0.9)
    assert a.counts() == {"car": 2, "motorcycle": 1, "bus": 0, "truck": 0}


def test_rows_sorted_by_first_seen():
    a = TrackAggregator(fps=10, min_frames=1)
    a.update(20, 2, "car", 0.9)
    a.update(5, 1, "bus", 0.9)
    assert [r["first_seen_seconds"] for r in a.finalize()] == [0.5, 2.0]


def test_invalid_fps():
    with pytest.raises(ValueError):
        TrackAggregator(fps=0)


def test_csv_columns_and_content(tmp_path):
    rows = [{"vehicle_class": "car", "plate_text": "", "first_seen_seconds": 1.5}]
    p = write_results_csv(rows, tmp_path / "sub" / "results.csv")
    with p.open() as f:
        r = list(csv.DictReader(f))
    assert list(r[0].keys()) == COLUMNS
    assert r[0]["vehicle_class"] == "car"
