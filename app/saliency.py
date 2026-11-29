"""Saliency helpers that need only numpy + Pillow (shared by LayerCAM and the ONNX path).

LayerCAM (app/explain.py) needs gradients, so it only runs with PyTorch. The ONNX detector
(app/onnx_inference.py), used where PyTorch is too large to ship (Vercel), explains with
Eigen-CAM instead: the first principal component of the FPN feature map, which needs one
forward pass and no gradients. Both are scaled to each detection's own peak and drawn the same way.
"""

import base64
import io

import numpy as np
from PIL import Image

EIGEN_CAM_METHOD = ("Eigen-CAM: projection of the FPN feature map (stride 4) onto its first principal "
                    "component, scaled around each detection")

# Colormap stops (position, R, G, B): dark blue -> cyan -> yellow -> red.
_STOPS = np.array([[0.0, 30, 60, 200], [0.35, 0, 200, 230], [0.65, 250, 220, 40], [1.0, 230, 40, 40]])


def eigen_cam(feature, content_size, padded_size, original_size):
    """feature: (C, h, w) activations of the padded network input.

    content_size: (height, width) of the photo inside the padded input; padded_size: the input's
    (height, width); original_size: the photo's (height, width). Returns raw heat at photo size.
    """
    channels = feature.shape[0]
    activations = feature.reshape(channels, -1).T.astype(np.float64)  # (h*w, C)
    gram = activations.T @ activations
    _, vectors = np.linalg.eigh(gram)
    projection = activations @ vectors[:, -1]
    if projection.sum() < 0:  # an eigenvector's sign is arbitrary: make activations positive
        projection = -projection
    cam = np.maximum(projection, 0).reshape(feature.shape[1:]).astype(np.float32)
    cam = resize(cam, padded_size)[:content_size[0], :content_size[1]]
    cam = resize(cam, original_size)
    return blur(cam, sigma=max(2.0, max(original_size) / 200))


def resize(array, size):
    """Bilinear resize of a float (H, W) array to size=(height, width)."""
    return np.asarray(Image.fromarray(np.ascontiguousarray(array, dtype=np.float32), mode="F")
                      .resize((int(size[1]), int(size[0])), Image.BILINEAR))


def blur(image, sigma):
    """Separable Gaussian blur (replicate border) so evidence reads as a soft glow."""
    radius = int(3 * sigma)
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(x ** 2) / (2 * sigma ** 2))
    kernel /= kernel.sum()
    padded = np.pad(image, ((0, 0), (radius, radius)), mode="edge")
    image = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="valid"), 1, padded)
    padded = np.pad(image, ((radius, radius), (0, 0)), mode="edge")
    return np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="valid"), 0, padded).astype(np.float32)


def normalise_per_box(raw, boxes, margin=0.3, floor_percentile=None, focus=False):
    """Scale the heat around each detection (photo-pixel boxes) to that detection's own peak.

    floor_percentile: subtract that percentile of the region first. Eigen-CAM needs it, because
    its principal component also responds to plain board texture, which would otherwise light up
    the whole region evenly.
    focus: weight the region with a soft window centred on the box (flat inside it, fading over
    the margin). Eigen-CAM does not know which detection it explains, so without this nearby
    copper edges can outshine the defect itself.
    """
    height, width = raw.shape
    heat = np.zeros_like(raw, dtype=np.float32)
    for x1, y1, x2, y2 in boxes:
        pad_x, pad_y = (x2 - x1) * margin + 4, (y2 - y1) * margin + 4
        left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
        right, bottom = min(width, int(x2 + pad_x) + 1), min(height, int(y2 + pad_y) + 1)
        region = raw[top:bottom, left:right]
        if not region.size:
            continue
        if floor_percentile is not None:
            region = np.maximum(region - np.percentile(region, floor_percentile), 0)
        if focus:
            region = region * _box_window(top, bottom, left, right, (x1, y1, x2, y2), pad_x, pad_y)
        peak = region.max()
        if peak > 0:
            heat[top:bottom, left:right] = np.maximum(heat[top:bottom, left:right], region / peak)
    return heat


def _box_window(top, bottom, left, right, box, pad_x, pad_y):
    """1 inside the box, falling off smoothly (Gaussian) to about 0.1 at the edge of the margin."""
    x1, y1, x2, y2 = box
    ys = np.arange(top, bottom, dtype=np.float32)[:, None]
    xs = np.arange(left, right, dtype=np.float32)[None, :]
    dy = np.maximum(np.maximum(y1 - ys, ys - y2), 0) / max(pad_y, 1)
    dx = np.maximum(np.maximum(x1 - xs, xs - x2), 0) / max(pad_x, 1)
    return np.exp(-1.15 * (dx ** 2 + dy ** 2) * 2)


def colorize(heat):
    """heat in [0, 1] (H, W) -> RGBA uint8 whose opacity follows the intensity."""
    rgb = np.stack([np.interp(heat, _STOPS[:, 0], _STOPS[:, c]) for c in (1, 2, 3)], axis=-1)
    alpha = np.clip((heat - 0.1) / 0.9, 0, 1) ** 0.7 * 215
    return np.concatenate([rgb, alpha[..., None]], axis=-1).astype(np.uint8)


def png_data_url(rgba):
    buffer = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def describe(heat, detections, method):
    """Package the heat map for the API: an overlay PNG and, per detection, where the model looked."""
    height, width = heat.shape
    for item in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in item["box"])
        x1, y1 = min(max(0, x1), width - 1), min(max(0, y1), height - 1)
        x2, y2 = min(width, max(x2, x1 + 1)), min(height, max(y2, y1 + 1))
        region = heat[y1:y2, x1:x2]
        peak_y, peak_x = np.unravel_index(int(region.argmax()), region.shape)
        item["saliency"] = {
            # Share of the box the model relied on (heat at least half of its peak), 0-100.
            "evidence_area": round(float((region >= 0.5).mean()) * 100),
            "peak": [x1 + int(peak_x), y1 + int(peak_y)],
        }
    return {"method": method, "overlay_png": png_data_url(colorize(heat)), "width": width, "height": height}
