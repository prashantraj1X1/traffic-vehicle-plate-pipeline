import numpy as np

from evaluate import char_accuracy, edit_distance, evaluate, match_rows
from trafficpipe.plates import normalise_plate, stack_two_line, vote_plate
from trafficpipe.tracks import TrackAggregator


def test_normalise_plate():
    assert normalise_plate("ka-01 ab 1234") == "KA01AB1234"
    assert normalise_plate(None) == ""


def test_vote_picks_most_supported_plate():
    reads = [("KA01AB1234", 0.9), ("KA01AB1234", 0.8), ("KA01A81234", 0.7)]
    assert vote_plate(reads) == "KA01AB1234"


def test_vote_empty_when_low_confidence():
    assert vote_plate([("KA01AB1234", 0.3), ("KA01AB1234", 0.4)]) == ""


def test_vote_ignores_short_noise():
    assert vote_plate([("AB", 0.99), ("12", 0.99)]) == ""


def test_stack_two_line_makes_wide_crop():
    tall = np.zeros((60, 100, 3), np.uint8)
    out = stack_two_line(tall)
    assert out.shape[1] == 200 and out.shape[0] == 30


def test_stack_two_line_leaves_wide_crop():
    wide = np.zeros((30, 150, 3), np.uint8)
    assert stack_two_line(wide).shape == wide.shape


def test_aggregator_uses_plate_vote():
    a = TrackAggregator(fps=25, min_frames=1)
    a.update(0, 1, "car", 0.9)
    a.add_plate_read(1, "KA01AB1234", 0.9)
    a.add_plate_read(1, "KA01AB1234", 0.8)
    assert a.finalize()[0]["plate_text"] == "KA01AB1234"


def test_edit_distance_and_char_accuracy():
    assert edit_distance("KITTEN", "SITTING") == 3
    assert char_accuracy("ABCD", "ABCD") == 1.0
    assert 0 < char_accuracy("ABXD", "ABCD") < 1


def test_match_rows_requires_same_class_and_time():
    pred = [{"vehicle_class": "car", "plate_text": "", "first_seen_seconds": 1.0}]
    gt = [{"vehicle_class": "bus", "plate_text": "", "first_seen_seconds": 1.0}]
    assert match_rows(pred, gt) == []


def test_evaluate_counts_and_plates():
    gt = [
        {"vehicle_class": "car", "plate_text": "KA01AB1234", "first_seen_seconds": 1.0},
        {"vehicle_class": "motorcycle", "plate_text": "", "first_seen_seconds": 3.0},
    ]
    pred = [
        {"vehicle_class": "car", "plate_text": "KA01AB1234", "first_seen_seconds": 1.2},
        {"vehicle_class": "car", "plate_text": "", "first_seen_seconds": 9.0},
    ]
    res = evaluate(pred, gt)
    assert res["counts"]["car"] == {"pred": 2, "gt": 1, "abs_err": 1}
    assert res["counts"]["motorcycle"]["abs_err"] == 1
    assert res["plate_exact_match"] == 1.0


def test_vote_needs_two_reads():
    assert vote_plate([("KA01AB1234", 0.99)]) == ""


def test_same_plate_goes_to_one_vehicle_only():
    a = TrackAggregator(fps=25, min_frames=1)
    a.update(0, 1, "car", 0.9)
    a.update(0, 2, "truck", 0.9)
    for _ in range(3):
        a.add_plate_read(1, "KA01AB1234", 0.9)
    for _ in range(2):
        a.add_plate_read(2, "KA01AB1234", 0.8)
    rows = a.finalize()
    assert [r["plate_text"] for r in rows] == ["KA01AB1234", ""]
