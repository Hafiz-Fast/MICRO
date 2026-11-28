from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from preprocessing.dataset import CLASS_NAMES

# name -> (builder, COCO weights, MLflow/config label)
ARCHITECTURES = {
    "mobilenet_320": (fasterrcnn_mobilenet_v3_large_320_fpn,
                      FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
                      "fasterrcnn_mobilenet_v3_large_320_fpn"),
    "mobilenet": (fasterrcnn_mobilenet_v3_large_fpn,
                  FasterRCNN_MobileNet_V3_Large_FPN_Weights,
                  "fasterrcnn_mobilenet_v3_large_fpn"),
    "resnet50_v2": (fasterrcnn_resnet50_fpn_v2,
                    FasterRCNN_ResNet50_FPN_V2_Weights,
                    "fasterrcnn_resnet50_fpn_v2"),
}
DEFAULT_ARCH = "mobilenet_320"


def architecture_label(arch=DEFAULT_ARCH):
    return ARCHITECTURES[arch][2]


def build_detector(pretrained=True, image_size=640, arch=DEFAULT_ARCH):
    if image_size < 64:
        raise ValueError("image_size must be at least 64")
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {arch!r}; choose from {sorted(ARCHITECTURES)}")
    builder, weights_enum, _ = ARCHITECTURES[arch]
    model = builder(
        weights=weights_enum.DEFAULT if pretrained else None,
        weights_backbone=None,
        min_size=image_size,
        max_size=image_size,
        # Keep low-confidence candidates so AP and threshold sweeps see the full curve.
        box_score_thresh=0.001,
        box_detections_per_img=100,
    )
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, len(CLASS_NAMES) + 1)
    return model
