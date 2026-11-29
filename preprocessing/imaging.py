"""Dataset constants and the photo enhancement used before detection.

Kept free of torch so the ONNX serving path (Vercel) can import it; preprocessing.dataset re-exports
everything here for the training code.
"""

from pathlib import Path

from PIL import ImageEnhance, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data/raw/DeepPCB/PCBData"
CLASS_NAMES = {
    1: "Open", 2: "Short", 3: "Mousebite",
    4: "Spur", 5: "Copper", 6: "Pin hole",
}


# I tried to use the original image but the visualization was too dark, so I applied a contrast enhancement to make the defects more visible.
def enhance_image(image):
    # better visualization without changing the orgianal image
    image = ImageEnhance.Contrast(image).enhance(1.25)
    image = ImageEnhance.Sharpness(image).enhance(1.4)
    image = image.filter(ImageFilter.UnsharpMask(radius=1, percent=80, threshold=3))
    return image
