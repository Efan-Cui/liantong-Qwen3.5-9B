"""Inference defaults shared by the Python API and the HTTP server."""
from dataclasses import dataclass
from pathlib import Path

MEMORY_PROFILES = {
    '32g': {
        'max_batch_size': 64,
        'max_image_batch_size': 64,
        'max_video_batch_size': 16,
        'batch_buckets': '1,2,4,8,16,32,48,64',
        'max_cached_graphs': 8,
        'max_graph_cache_gb': 11.0,
        'vision_chunk_tokens': 16384,
        'max_batch_tokens': 65536,
    },
    '64g': {
        'max_batch_size': 96,
        'max_image_batch_size': 96,
        'max_video_batch_size': 32,
        'batch_buckets': '1,2,4,8,16,32,48,64,96',
        'max_cached_graphs': 10,
        'max_graph_cache_gb': 20.0,
        'vision_chunk_tokens': 24576,
        'max_batch_tokens': 98304,
    },
}


def parse_batch_buckets(spec: str | tuple[int, ...] | list[int] | None) -> tuple[int, ...] | None:
    if not spec:
        return None
    if isinstance(spec, (tuple, list)):
        values = [int(v) for v in spec if int(v) > 0]
    else:
        values = [int(part.strip()) for part in str(spec).split(',') if part.strip()]
    return tuple(sorted(set(v for v in values if v > 0))) or None


def apply_memory_profile(options):
    if options.memory_profile not in MEMORY_PROFILES:
        raise ValueError("memory_profile must be '32g' or '64g'")
    for name, value in MEMORY_PROFILES[options.memory_profile].items():
        if getattr(options, name, None) is None:
            setattr(options, name, value)


@dataclass
class InferenceConfig:
    model: str | Path
    adapter: str | Path | None
    device: str = 'npu:0'
    memory_profile: str = '32g'
    memory_limit_gb: float | None = None
    max_new_tokens: int = 512
    min_pixels: int = 16384
    max_pixels: int = 458752
    video_max_frames: int = 32
    video_max_side: int = 768
    attention: str = 'sdpa'
    ascend_gdn: bool = True
    ascend_decode_graph: bool = True
    warmup: bool = True

    def __post_init__(self):
        if self.max_new_tokens < 1:
            raise ValueError('max_new_tokens must be positive')
        apply_memory_profile(self)
