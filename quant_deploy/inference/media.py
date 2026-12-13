"""Build Qwen multimodal inputs from local files or uploaded image bytes."""
from pathlib import Path

from .video import load_video

VIDEO_EXTENSIONS = ('.mp4', '.mov', '.mkv', '.avi', '.webm')
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.webp')


def load_image(source):
    from PIL import Image

    try:
        with Image.open(source) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError('Image exceeds the 40 megapixel limit')
            return image.convert('RGB')
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Cannot decode the image') from exc


def media_messages(prompt, *, image=None, video=None, max_frames=32, max_side=768):
    if (image is None) == (video is None):
        raise ValueError('Provide exactly one of image_path or video_path')
    video_kwargs = {}
    if video is not None:
        path = Path(video)
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError('Unsupported video format; expected MP4/MOV/MKV/AVI/WEBM')
        frames, metadata = load_video(path, max_frames=max_frames, max_side=max_side)
        media = {'type': 'video', 'video': frames}
        video_kwargs = {
            'do_sample_frames': False,
            'video_metadata': [metadata],
            'size': {'shortest_edge': 4096, 'longest_edge': 3_145_728},
        }
    else:
        media = {'type': 'image', 'image': load_image(image)}
    content = [media, {'type': 'text', 'text': prompt}]
    return [{'role': 'user', 'content': content}], video_kwargs
