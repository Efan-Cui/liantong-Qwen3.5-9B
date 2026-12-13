"""Decode videos into sampled RGB frames and source timestamps for Qwen3.5."""

import math
from pathlib import Path


def _format_frame(frame, max_side):
    scale = min(1.0, max_side / max(frame.width, frame.height))
    rgb = frame.reformat(
        width=max(1, round(frame.width * scale)),
        height=max(1, round(frame.height * scale)),
        format='rgb24',
    )
    return rgb.to_ndarray()


def _decode_with_seek(container, track, target_indices, fps, max_side):
    time_base = float(track.time_base)
    start_pts = track.start_time or 0
    frames, sampled = [], []
    # Only seek when the next target is sufficiently far ahead to avoid re-decoding the same GOP.
    seek_gap = max(24, int(round(fps * 1.2)))
    decoder = None
    last_decoded_idx = -10**9

    for target_idx in target_indices:
        need_seek = decoder is None or (target_idx - last_decoded_idx) > seek_gap
        if need_seek:
            target_pts = start_pts + int(round((target_idx / fps) / time_base))
            container.seek(max(0, target_pts), backward=True, any_frame=False, stream=track)
            decoder = container.decode(track)
            last_decoded_idx = -10**9

        picked = None
        picked_idx = target_idx
        for frame in decoder:
            if frame.pts is None:
                continue
            est_idx = int(round((frame.pts - start_pts) * time_base * fps))
            last_decoded_idx = est_idx
            if est_idx >= target_idx:
                picked = _format_frame(frame, max_side)
                picked_idx = est_idx
                break
        if picked is not None:
            frames.append(picked)
            sampled.append(max(0, picked_idx))
    return frames, sampled


def _decode_sequential(container, track, target_set, total_frames, max_side):
    frames, sampled = [], []
    for index, frame in enumerate(container.decode(track)):
        if index in target_set:
            frames.append(_format_frame(frame, max_side))
            sampled.append(index)
        if index >= total_frames - 1:
            break
    return frames, sampled


def load_video(path, max_frames=32, max_side=768):
    import av
    import numpy as np

    video_path = Path(path)
    try:
        with video_path.open('rb') as stream:
            try:
                container = av.open(stream)
            except av.FFmpegError:
                stream.seek(0)
                container = av.open(stream, format='mov')
            with container:
                if not container.streams.video:
                    raise ValueError('Video has no picture stream')
                track = container.streams.video[0]
                try:
                    track.thread_type = 'AUTO'
                except Exception:
                    pass
                fps = float(track.average_rate or track.guessed_rate or 0)
                duration = float(track.duration * track.time_base) if track.duration is not None else 0.0
                if duration <= 0 and container.duration is not None:
                    duration = float(container.duration / av.time_base)
                total_frames = track.frames or round(fps * duration)
                if fps <= 0 or total_frames <= 0:
                    raise ValueError('Video is missing frame rate or duration information')

                count = min(total_frames, max_frames, max(4, math.ceil(total_frames / fps * 2)))
                target_indices = sorted(set(np.linspace(0, total_frames - 1, count).round().astype(int).tolist()))

                frames, sampled = [], []
                can_seek = (
                    total_frames > count * 4
                    and track.time_base is not None
                    and duration > 0
                )
                if can_seek:
                    try:
                        frames, sampled = _decode_with_seek(container, track, target_indices, fps, max_side)
                    except av.FFmpegError:
                        frames, sampled = [], []

                if len(frames) < max(2, len(target_indices) // 2):
                    # Fallback to sequential decode for videos lacking reliable keyframe indices or PTS.
                    container.seek(0)
                    frames, sampled = _decode_sequential(
                        container, track, set(target_indices), total_frames, max_side
                    )

                if not frames:
                    raise ValueError('Video has no decodable frames')
                if len(frames) == 1:
                    frames.append(frames[0])
                    sampled.append(sampled[0])
                return np.stack(frames), {
                    'fps': fps,
                    'total_num_frames': total_frames,
                    'frames_indices': sampled,
                }
    except (av.FFmpegError, OSError) as exc:
        raise ValueError('Cannot decode the video file') from exc
