"""Execution limits independent of the optimizer's original schedule budget."""


def training_frame_limit(config):
    schedule_frames = int(config["total_frames"])
    limit = int(config.get("stop_after_frames", schedule_frames))
    if not 0 < limit <= schedule_frames:
        raise ValueError("stop_after_frames must be positive and no greater than total_frames")
    return limit
