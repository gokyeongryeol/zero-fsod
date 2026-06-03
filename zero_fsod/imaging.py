"""Image I/O and basic image ops, with no dependency on the detector package.

These helpers replace the small set of detector-side utilities the pipeline
used to import (``read_image``, ``crop_bboxes``). They operate on plain
``numpy`` arrays / PIL images so the client can run anywhere.
"""
from __future__ import annotations

import base64
import io
import mimetypes
from pathlib import Path
from typing import List, Sequence, Union

import numpy as np
import requests
from PIL import Image

ImageLike = Union[str, bytes, np.ndarray, Image.Image]


def read_image(image: ImageLike) -> np.ndarray:
    """Load any supported image representation into an ``HxWx3`` uint8 RGB array.

    Accepts: numpy array (returned as-is), ``data:image/...;base64,...`` URIs,
    ``http(s)`` URLs, local file paths, raw ``bytes``, or a PIL ``Image``.
    """
    if isinstance(image, np.ndarray):
        return image

    if isinstance(image, str):
        if image.startswith("data:image"):
            payload = base64.b64decode(image.split(",", 1)[1])
            image = Image.open(io.BytesIO(payload))
        elif image.startswith(("http://", "https://")):
            response = requests.get(image)
            response.raise_for_status()
            image = Image.open(io.BytesIO(response.content))
        else:
            image = Image.open(image)
    elif isinstance(image, bytes):
        image = Image.open(io.BytesIO(image))
    elif isinstance(image, Image.Image):
        pass
    else:
        raise ValueError(f"Unsupported image type {type(image)}")

    return np.array(image.convert("RGB"))


def to_pil(image: ImageLike) -> Image.Image:
    """Coerce any supported image representation into a RGB PIL image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image.astype(np.uint8)).convert("RGB")
    return Image.fromarray(read_image(image).astype(np.uint8)).convert("RGB")


def encode_image_arg(image: ImageLike) -> str:
    """Return a value the detector API accepts as an image.

    URLs and existing data URIs pass through unchanged. Local file paths are
    read and wrapped as base64 data URIs (so the server needs no shared
    filesystem). numpy arrays / PIL images are PNG-encoded into a data URI.
    """
    if isinstance(image, str):
        if image.startswith(("http://", "https://", "data:")):
            return image
        path = Path(image)
        if path.is_file():
            mime = mimetypes.guess_type(path.name)[0] or "image/png"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            return f"data:{mime};base64,{encoded}"
        # Not a local file — assume the server can resolve it (e.g. a path the
        # server shares) and forward it verbatim.
        return image

    pil = to_pil(image)
    buffer = io.BytesIO()
    pil.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def crop_bboxes(
    image: np.ndarray,
    bboxes: Sequence[Sequence[float]],
    margin_ratio: float = 0.0,
) -> List[np.ndarray]:
    """Crop ``[x, y, w, h]`` boxes out of an ``HxWx3`` array.

    With ``margin_ratio > 0`` a random margin (per side, scaled by the box
    size) is added before cropping. Crops are clipped to the image bounds.
    """
    cropped_images: List[np.ndarray] = []
    height, width = image.shape[0], image.shape[1]
    for x, y, w, h in bboxes:
        if margin_ratio > 0.0:
            margin_w = w * margin_ratio
            margin_h = h * margin_ratio
            x1 = int(x - np.random.uniform(0, margin_w))
            y1 = int(y - np.random.uniform(0, margin_h))
            x2 = int(x + w + np.random.uniform(0, margin_w))
            y2 = int(y + h + np.random.uniform(0, margin_h))
        else:
            x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)

        x_start = max(0, x1)
        y_start = max(0, y1)
        x_end = min(width, x2)
        y_end = min(height, y2)
        cropped_images.append(image[y_start:y_end, x_start:x_end, :])
    return cropped_images
