"""Label-preserving photo corruptions that simulate a new camera on the inspection line.

"camera" mixes the two that hurt the champion most (measured on 30 fixed test boards):

    condition      mAP50   recall
    clean          0.977   0.973
    blur (σ=3)     0.817   0.595     out-of-focus lens
    noise (σ=30)   0.847   0.805     cheap sensor / low light
    dark, low contrast: mAP50 >= 0.956, so enhance_image already copes with them

Only pixel values change, never geometry, so the DeepPCB boxes stay valid.
"""

import random

import numpy as np
from PIL import Image, ImageFilter


def camera(image, rng):
    """Blur, sensor noise, or both, with a random strength per photo."""
    kind = rng.choice(("blur", "noise", "both"))
    if kind in ("blur", "both"):
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(1.8, 3.2)))
    if kind in ("noise", "both"):
        pixels = np.asarray(image, dtype=np.float32)
        noise = np.random.default_rng(rng.randrange(2**32)).normal(0, rng.uniform(18, 32), pixels.shape)
        image = Image.fromarray(np.clip(pixels + noise, 0, 255).astype(np.uint8))
    return image


CORRUPTIONS = {"camera": camera}


def corrupt(image, kind, seed):
    """Deterministic: the same (kind, seed) always gives the same photo."""
    return CORRUPTIONS[kind](image.convert("RGB"), random.Random(seed))
