import pytest

from trafficpipe.tracks import frame_to_seconds


def test_frame_to_seconds_converts_frames():
    assert frame_to_seconds(50, 25) == 2.0


def test_frame_to_seconds_rejects_zero_fps():
    with pytest.raises(ValueError):
        frame_to_seconds(50, 0)
