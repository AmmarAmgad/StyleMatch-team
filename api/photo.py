"""Turn an uploaded file into an upright RGB image, or explain what is wrong with it."""
from io import BytesIO

import numpy as np
from fastapi import HTTPException
from PIL import Image, ImageOps

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 50_000_000  # a 50-megapixel phone photo still fits
MIN_SIDE = 32
MAX_RATIO = 10           # longer side / shorter side
FORMATS = ("JPEG", "PNG", "WEBP")


def read_photo(data, rotate):
    """The photo as an RGB array, after the EXIF orientation and `rotate` degrees clockwise."""
    if not data:
        raise HTTPException(415, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 10 MB.")
    try:
        photo = Image.open(BytesIO(data), formats=FORMATS)  # reads only the header, so the size is checked first
    except Image.DecompressionBombError:
        raise HTTPException(413, "The photo has too many pixels (limit: 50 million).")
    except Exception:
        raise HTTPException(415, "The file is not a readable JPEG, PNG or WebP image.")

    width, height = photo.size
    if width * height > MAX_PIXELS:
        raise HTTPException(413, "The photo has too many pixels (limit: 50 million).")
    if min(width, height) < MIN_SIDE or max(width, height) > MAX_RATIO * min(width, height):
        raise HTTPException(422, f"The photo is too small or too narrow: each side needs {MIN_SIDE} pixels, "
                                 f"and one side may be at most {MAX_RATIO} times the other.")
    try:
        photo = ImageOps.exif_transpose(photo)  # phones store "turn me" in EXIF instead of turning the pixels
        if photo.has_transparency_data:         # show transparent parts as white, not black
            photo = photo.convert("RGBA")
            photo = Image.alpha_composite(Image.new("RGBA", photo.size, "white"), photo)
        image = np.array(photo.convert("RGB"))
    except Exception:
        raise HTTPException(415, "The image file is damaged.")
    return np.ascontiguousarray(np.rot90(image, -rotate // 90))  # rot90 turns anticlockwise, so minus
