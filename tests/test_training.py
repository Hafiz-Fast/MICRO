"""Check group separation, detection scoring, and the seven-class head."""

import unittest

import torch
from evaluation.metrics import detection_metrics
from models.detector import build_detector
from preprocessing.splits import grouped_indices
from baselines.difference_detector import box_iou, evaluate_predictions


class SplitTests(unittest.TestCase):
    def test_groups_disjoint_and_all_samples_used(self):
        groups = ["a"] * 60 + ["b"] * 20 + ["c"] * 10 + ["d"] * 10
        train, val = grouped_indices(groups, val_fraction=0.2, seed=42)
        self.assertEqual(len(val), 20)
        self.assertEqual(sorted(train + val), list(range(100)))
        self.assertFalse({groups[i] for i in train} & {groups[i] for i in val})
        self.assertEqual((train, val), grouped_indices(groups, 0.2, 42))

    def test_nearest_whole_group_size(self):
        train, val = grouped_indices(["a"] * 9 + ["b"] * 3)
        self.assertEqual((len(train), len(val)), (9, 3))
        with self.assertRaises(ValueError):
            grouped_indices(["a"] * 3)


class MetricTests(unittest.TestCase):
    def target(self, boxes, labels):
        return {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                "labels": torch.tensor(labels, dtype=torch.int64)}

    def prediction(self, boxes, labels, scores):
        return {**self.target(boxes, labels), "scores": torch.tensor(scores)}

    def test_perfect_and_wrong_class(self):
        target = self.target([[0, 0, 10, 10]], [1])
        correct = self.prediction([[0, 0, 10, 10]], [1], [0.9])
        self.assertEqual(detection_metrics([correct], [target])["map50"], 1.0)
        wrong = self.prediction([[0, 0, 10, 10]], [2], [0.9])
        self.assertEqual(detection_metrics([wrong], [target])["map50"], 0.0)

    def test_duplicate_is_false_positive(self):
        target = self.target([[0, 0, 10, 10], [20, 20, 30, 30]], [1, 1])
        pred = self.prediction([[0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 30, 30]],
                               [1, 1, 1], [0.9, 0.8, 0.7])
        self.assertAlmostEqual(detection_metrics([pred], [target])["map50"], 5 / 6)

    def test_missed_detections_and_empty_images(self):
        empty = self.prediction([], [], [])
        target = self.target([[0, 0, 10, 10]], [1])
        self.assertEqual(detection_metrics([empty], [target])["map50"], 0.0)
        self.assertEqual(detection_metrics([empty], [self.target([], [])])["map50"], 0.0)


    def test_precision_recall_f1_at_threshold(self):
        target = self.target([[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]], [1, 1, 1])
        pred = self.prediction([[0, 0, 10, 10], [20, 20, 30, 30], [60, 60, 70, 70]],
                               [1, 1, 1], [0.9, 0.3, 0.8])
        metrics = detection_metrics([pred], [target], score_threshold=0.5)
        # At 0.5: one hit, one false box, two missed ground truths.
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (1, 1, 2))
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 1 / 3)
        self.assertAlmostEqual(metrics["f1"], 0.4)
        self.assertEqual(metrics["per_class"]["Open"]["tp"], 1)
        # Lowering the threshold to keep the 0.3 hit gives the best F1 (2/3 precision and recall).
        self.assertAlmostEqual(metrics["best_f1"], 2 / 3)
        self.assertLessEqual(metrics["best_f1_threshold"], 0.3)

    def test_map50_95_rewards_tight_boxes(self):
        target = self.target([[0, 0, 100, 100]], [1])
        exact = detection_metrics([self.prediction([[0, 0, 100, 100]], [1], [0.9])], [target])
        self.assertAlmostEqual(exact["map50_95"], 1.0)
        loose = detection_metrics([self.prediction([[0, 0, 100, 140]], [1], [0.9])], [target])
        self.assertEqual(loose["map50"], 1.0)  # IoU 0.71 passes 0.5 ...
        self.assertAlmostEqual(loose["map50_95"], 0.5)  # ... but fails 0.75 and above


class AugmentationTests(unittest.TestCase):
    def check_box_follows_pixels(self, transform):
        image = torch.zeros(3, 8, 8)
        image[:, 1:3, 4:7] = 1.0  # rows y=1..2, columns x=4..6 -> box [4, 1, 7, 3]
        boxes = torch.tensor([[4.0, 1.0, 7.0, 3.0]])
        new_image, new_boxes = transform(image, boxes)
        ys, xs = torch.where(new_image[0] > 0)
        expected = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
        self.assertEqual(new_boxes[0].tolist(), expected)

    def test_flips_and_rotation_keep_boxes_on_the_defect(self):
        from preprocessing.augment import hflip, rot90, vflip
        for transform in (hflip, vflip, rot90):
            with self.subTest(transform=transform.__name__):
                self.check_box_follows_pixels(transform)


class DetectorTests(unittest.TestCase):
    def test_custom_classes_and_image_size_without_download(self):
        model = build_detector(pretrained=False, image_size=320)
        self.assertEqual(model.roi_heads.box_predictor.cls_score.out_features, 7)
        self.assertEqual(model.roi_heads.box_predictor.bbox_pred.out_features, 28)
        self.assertEqual(model.transform.min_size, (320,))


class BaselineTests(unittest.TestCase):
    def test_box_iou(self):
        self.assertEqual(box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertEqual(box_iou([0, 0, 10, 10], [10, 10, 20, 20]), 0.0)

    def test_class_agnostic_matching_counts(self):
        predictions = [{"boxes": [[0, 0, 10, 10], [20, 20, 30, 30]],
                        "scores": [0.9, 0.8]}]
        targets = [[[0, 0, 10, 10], [20, 20, 30, 30]]]
        metrics = evaluate_predictions(predictions, targets)
        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 0)
        self.assertEqual(metrics["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
