"""Module 1 explanations: LayerCAM saliency maps for the Faster R-CNN detector.

Detection runs as usual (no gradients). Then, for every returned box, the box
head scores that box again from the FPN feature maps, and we backpropagate the
log-probability of its predicted class to those maps. LayerCAM keeps, at each
position, the activations that raised the score: relu(sum_c relu(grad) * feature).
Bright areas are the pixels that pushed the model towards "this is that defect".

The box head only reads features inside its box, so one backward pass explains
every detection at once, and each region is scaled to its own peak so a very
confident defect does not wash out the others. Only the small box head runs
with gradients, so explaining adds little to the detection time.
"""

import numpy as np
import torch
import torch.nn.functional as F

from app import saliency

METHOD = ("LayerCAM: gradient of each detection's class log-probability with respect to the "
          "FPN feature maps, through the box head")


def detect_and_explain(model, tensor, keep):
    """Run the detector on one image tensor and explain the detections picked by `keep(scores)`.

    Returns (output, heat): the model's usual output (boxes/labels/scores in
    photo pixels) and an (H, W) array in [0, 1] at the photo size, or None
    when nothing is kept.
    """
    original_size = tuple(tensor.shape[-2:])
    with torch.inference_mode():
        images, _ = model.transform([tensor])
        features = model.backbone(images.tensors)
        proposals, _ = model.rpn(images, features)
        detections, _ = model.roi_heads(features, proposals, images.image_sizes)
    # Boxes are still in the resized image's pixels here, which is what the box head expects.
    boxes, labels = detections[0]["boxes"], detections[0]["labels"]
    kept = keep(detections[0]["scores"])

    heat = None
    if kept.numel():
        leaves = {name: value.clone().requires_grad_(True) for name, value in features.items() if name != "pool"}
        heads = model.roi_heads
        with torch.enable_grad():
            pooled = heads.box_roi_pool(leaves, [boxes[kept].clone()], images.image_sizes)
            class_logits, _ = heads.box_predictor(heads.box_head(pooled))
            log_probs = F.log_softmax(class_logits, dim=-1)
            target = log_probs[torch.arange(len(kept)), labels[kept]].sum()
            # Gradients for the feature maps only: the model's own weights are left untouched.
            grads = torch.autograd.grad(target, list(leaves.values()), allow_unused=True)
        raw = _layer_cam(leaves.values(), grads, images, original_size)
        scale = torch.tensor([original_size[1] / images.image_sizes[0][1], original_size[0] / images.image_sizes[0][0]])
        heat = _normalise_per_box(raw, boxes[kept] * scale.repeat(2))

    output = model.transform.postprocess(detections, images.image_sizes, [original_size])[0]
    return output, heat


def _layer_cam(features, grads, images, original_size):
    height, width = images.image_sizes[0]
    padded = tuple(images.tensors.shape[-2:])
    total = torch.zeros(original_size)
    for feature, grad in zip(features, grads):
        if grad is None:  # level not used by any of the explained boxes
            continue
        cam = F.relu((F.relu(grad) * feature.detach()).sum(dim=1, keepdim=True))
        # Feature maps cover the padded batch: resize to it, crop the real image, then go back to photo size.
        cam = F.interpolate(cam, size=padded, mode="bilinear", align_corners=False)[..., :height, :width]
        total += F.interpolate(cam, size=original_size, mode="bilinear", align_corners=False)[0, 0].cpu()
    return _blur(total, sigma=max(2.0, max(original_size) / 200))


def _blur(image, sigma):
    """Gaussian blur so the evidence reads as a soft glow rather than single pixels."""
    radius = int(3 * sigma)
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    image = image[None, None]
    image = F.conv2d(F.pad(image, (radius, radius, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1))
    image = F.conv2d(F.pad(image, (0, 0, radius, radius), mode="replicate"), kernel.view(1, 1, -1, 1))
    return image[0, 0]


def _normalise_per_box(raw, boxes, margin=0.3):
    """Scale the heat around each detection to that detection's own peak."""
    height, width = raw.shape
    heat = torch.zeros_like(raw)
    for x1, y1, x2, y2 in boxes.tolist():
        pad_x, pad_y = (x2 - x1) * margin + 4, (y2 - y1) * margin + 4
        left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
        right, bottom = min(width, int(x2 + pad_x) + 1), min(height, int(y2 + pad_y) + 1)
        region = raw[top:bottom, left:right]
        peak = region.max() if region.numel() else 0
        if peak > 0:
            heat[top:bottom, left:right] = torch.maximum(heat[top:bottom, left:right], region / peak)
    return heat.numpy().astype(np.float32)


def describe(heat, detections):
    """Package the heat map for the API: an overlay PNG and, per detection, where the model looked."""
    return saliency.describe(heat, detections, METHOD)
