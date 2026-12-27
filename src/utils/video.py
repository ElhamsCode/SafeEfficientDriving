"""Episode recording utilities using Pillow (GIF) and optional imageio (MP4)."""

from pathlib import Path
from typing import List
import numpy as np
from PIL import Image


def save_gif(frames: List[np.ndarray], output_path: Path, fps: int = 10) -> Path:
    """Save a sequence of RGB frames as an animated GIF."""
    if not frames:
        raise ValueError("Cannot save GIF from an empty frame list.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [Image.fromarray(frame.astype(np.uint8)) for frame in frames]
    duration_ms = max(1, int(1000 / fps))
    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return output_path
