def frame_to_seconds(frame_idx, fps):
    """Convert a frame index to a time in seconds at the given frame rate."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    return frame_idx / fps
