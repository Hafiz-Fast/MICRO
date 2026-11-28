"""Object-detection metrics for DeepPCB.

Reported per class and overall:

* AP50 / mAP50: all-points interpolated average precision at IoU 0.5 (VOC style).
* AP50:95 / mAP50:95: AP averaged over IoU 0.50, 0.55, ..., 0.95 (COCO style).
* Precision, recall, F1, TP, FP, FN at a fixed confidence threshold and IoU 0.5.
* The confidence threshold that maximises overall F1 (the deployment operating point).

Accuracy is deliberately absent: detection has no countable true negatives, so
accuracy is undefined, and every DeepPCB image contains defects, so image-level
accuracy would be trivially 100%.
"""

import torch
from torchvision.ops import box_iou

from preprocessing.dataset import CLASS_NAMES

IOU_THRESHOLDS = [round(0.5 + 0.05 * step, 2) for step in range(10)]
SWEEP_THRESHOLDS = [round(0.05 * step, 2) for step in range(1, 20)]


def _match_class(predictions, targets, class_id, iou_threshold):
    """Greedy, score-ordered one-to-one matching of one class within each image.

    Returns (scores, is_true_positive, ground_truth_count). A prediction is a true
    positive when its highest-IoU ground-truth box clears the threshold and has not
    already been claimed by a higher-scoring prediction.
    """
    scores, hits, total = [], [], 0
    for prediction, target in zip(predictions, targets):
        gt_boxes = target["boxes"][target["labels"] == class_id].cpu()
        total += len(gt_boxes)
        mask = prediction["labels"] == class_id
        pred_scores = prediction["scores"][mask].cpu()
        if not len(pred_scores):
            continue
        order = pred_scores.argsort(descending=True)
        pred_scores = pred_scores[order]
        if len(gt_boxes):
            best_iou, best_gt = box_iou(prediction["boxes"][mask].cpu()[order], gt_boxes).max(dim=1)
        claimed = set()
        for position, score in enumerate(pred_scores.tolist()):
            hit = False
            if len(gt_boxes) and float(best_iou[position]) >= iou_threshold:
                gt_index = int(best_gt[position])
                if gt_index not in claimed:
                    claimed.add(gt_index)
                    hit = True
            scores.append(score)
            hits.append(hit)
    return scores, hits, total


def _average_precision(scores, hits, total):
    if not total:
        return None
    if not scores:
        return 0.0
    order = torch.tensor(scores, dtype=torch.float64).argsort(descending=True)
    tp = torch.tensor(hits, dtype=torch.float64)[order]
    true_positives = tp.cumsum(0)
    false_positives = (1 - tp).cumsum(0)
    recall = true_positives / total
    precision = true_positives / (true_positives + false_positives).clamp(min=1)
    recall = torch.cat((torch.tensor([0.0], dtype=torch.float64), recall, torch.tensor([1.0], dtype=torch.float64)))
    precision = torch.cat((torch.tensor([0.0], dtype=torch.float64), precision, torch.tensor([0.0], dtype=torch.float64)))
    precision = precision.flip(0).cummax(0).values.flip(0)
    return float(((recall[1:] - recall[:-1]) * precision[1:]).sum())


def _counts_at(scores, hits, total, score_threshold):
    tp = sum(1 for score, hit in zip(scores, hits) if hit and score >= score_threshold)
    fp = sum(1 for score, hit in zip(scores, hits) if not hit and score >= score_threshold)
    return tp, fp, total - tp


def precision_recall_f1(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else 0.0


def detection_metrics(predictions, targets, iou_threshold=0.5, score_threshold=0.5):
    if len(predictions) != len(targets):
        raise ValueError("Each prediction must have a matching target")
    per_class = {}
    matches50 = {}
    for class_id, name in CLASS_NAMES.items():
        scores, hits, total = _match_class(predictions, targets, class_id, iou_threshold)
        matches50[name] = (scores, hits, total)
        ap50 = _average_precision(scores, hits, total)
        ap_range = [_average_precision(*_match_class(predictions, targets, class_id, iou))
                    for iou in IOU_THRESHOLDS]
        tp, fp, fn = _counts_at(scores, hits, total, score_threshold)
        precision, recall, f1 = precision_recall_f1(tp, fp, fn)
        per_class[name] = {
            "ap50": ap50,
            "ap50_95": None if ap50 is None else _mean(ap_range),
            "precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn,
            "ground_truth": total, "predictions": len(scores),
        }

    def overall_at(threshold):
        counts = [_counts_at(*matches50[name], threshold) for name in per_class]
        tp, fp, fn = (sum(column) for column in zip(*counts))
        return (tp, fp, fn, *precision_recall_f1(tp, fp, fn))

    tp, fp, fn, precision, recall, f1 = overall_at(score_threshold)
    sweep = [(threshold, *overall_at(threshold)[3:]) for threshold in SWEEP_THRESHOLDS]
    best = max(sweep, key=lambda row: (row[3], row[0]))
    return {
        "map50": _mean(item["ap50"] for item in per_class.values()),
        "map50_95": _mean(item["ap50_95"] for item in per_class.values()),
        "images": len(targets),
        "iou_threshold": iou_threshold,
        "score_threshold": score_threshold,
        "precision": precision, "recall": recall, "f1": f1,
        "tp": tp, "fp": fp, "fn": fn,
        "best_f1": best[3], "best_f1_threshold": best[0],
        "best_f1_precision": best[1], "best_f1_recall": best[2],
        "per_class": per_class,
    }


@torch.inference_mode()
def evaluate(model, loader, device, score_threshold=0.5):
    model.eval()
    predictions, targets = [], []
    for index, (images, batch_targets) in enumerate(loader, 1):
        outputs = model([image.to(device) for image in images])
        predictions.extend({key: value.cpu() for key, value in output.items()}
                           for output in outputs)
        targets.extend(batch_targets)
        if index % 25 == 0:
            print(f"  validation batch {index}/{len(loader)}", flush=True)
    return detection_metrics(predictions, targets, score_threshold=score_threshold)
