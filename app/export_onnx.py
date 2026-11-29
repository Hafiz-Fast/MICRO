"""Export the served PyTorch detector to ONNX for PyTorch-free serving (Vercel).

    python -m app.export_onnx                        # models/serving/detector.pt -> models/serving/detector.onnx
    python -m app.export_onnx --check 5              # also compare ONNX vs PyTorch on 5 test boards

The graph takes one normalised, zero-padded image (1, 3, S, S) with S = the model's image_size
(640) and returns boxes (N, 4) in input pixels, scores (N,), labels (N,) and the stride-4 FPN map
(1, 256, S/4, S/4) used for Eigen-CAM. Resizing, normalising and padding happen in numpy
(app/onnx_inference.py), mirroring torchvision's GeneralizedRCNNTransform, so the fixed input
shape keeps the export simple and exact for square DeepPCB scans. Metadata (classes, threshold,
registry source) is stored in the ONNX file, so the serving side needs nothing else.
"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torchvision.models.detection.image_list import ImageList

from app.export_model import DEFAULT_WEIGHTS_PATH
from models.detector import build_detector

DEFAULT_ONNX_PATH = DEFAULT_WEIGHTS_PATH.with_suffix(".onnx")


class ExportWrapper(nn.Module):
    def __init__(self, model, size):
        super().__init__()
        self.model, self.size = model, size

    def forward(self, images):
        image_list = ImageList(images, [(self.size, self.size)])
        features = self.model.backbone(images)
        proposals, _ = self.model.rpn(image_list, features)
        detections, _ = self.model.roi_heads(features, proposals, image_list.image_sizes)
        return detections[0]["boxes"], detections[0]["scores"], detections[0]["labels"], features["0"]


def export(weights=DEFAULT_WEIGHTS_PATH, output=DEFAULT_ONNX_PATH, opset=17):
    import onnx

    payload = torch.load(weights, map_location="cpu", weights_only=True)
    model = build_detector(pretrained=False, image_size=payload["image_size"], arch=payload["arch"])
    model.load_state_dict(payload["model"])
    model.eval()
    size = payload["image_size"]
    wrapper = ExportWrapper(model, size).eval()
    dummy = torch.zeros(1, 3, size, size)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(wrapper, (dummy,), str(output), opset_version=opset, dynamo=False,
                          input_names=["image"], output_names=["boxes", "scores", "labels", "feature"],
                          do_constant_folding=True)
    graph = onnx.load(str(output))
    transform = model.transform
    meta = {key: value for key, value in payload.items() if key != "model"}
    meta.update({"image_mean": list(transform.image_mean), "image_std": list(transform.image_std),
                 "size_divisible": transform.size_divisible, "input_size": size, "feature_stride": 4})
    graph.metadata_props.clear()
    entry = graph.metadata_props.add()
    entry.key, entry.value = "micro", json.dumps(meta)
    onnx.save(graph, str(output))
    print(f"wrote {output} ({output.stat().st_size / 1e6:.1f} MB)")
    return output


def check(weights, onnx_path, count):
    """Max box/score difference between PyTorch and ONNX on the first `count` gate boards."""
    from app.inference import Detector
    from app.onnx_inference import OnnxDetector
    from evaluation.eval_gate import gate_set

    torch_detector, onnx_detector = Detector(weights, device="cpu"), OnnxDetector(onnx_path)
    for image_path, _ in gate_set()[:count]:
        data = Path(image_path).read_bytes()
        a = torch_detector.predict(data, 0.5)["detections"]
        b = onnx_detector.predict(data, 0.5)["detections"]
        box_diff = max((max(abs(p - q) for p, q in zip(x["box"], y["box"])) for x, y in zip(a, b)), default=0)
        score_diff = max((abs(x["score"] - y["score"]) for x, y in zip(a, b)), default=0)
        same = [x["class_id"] for x in a] == [y["class_id"] for y in b]
        print(f"{Path(image_path).name}: torch {len(a)} / onnx {len(b)} detections, same classes {same}, "
              f"max box diff {box_diff:.2f} px, max score diff {score_diff:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS_PATH))
    parser.add_argument("--output", default=str(DEFAULT_ONNX_PATH))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--check", type=int, default=0, metavar="N", help="compare with PyTorch on N boards")
    args = parser.parse_args()
    export(args.weights, args.output, args.opset)
    if args.check:
        check(args.weights, args.output, args.check)


if __name__ == "__main__":
    main()
