"""Geometric training augmentation that keeps boxes consistent with the image.

PCB defects have no canonical orientation, so horizontal/vertical flips and
90-degree rotations produce realistic new samples. Only exact pixel permutations
are used, so boxes stay pixel-aligned and no interpolation blurs thin traces.
Apply this to the training subset only; validation and test images stay untouched.
"""

import random

import torch
from torch.utils.data import Dataset


def hflip(image, boxes):
    width = image.shape[-1]
    boxes = boxes.clone()
    boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
    return image.flip(-1), boxes


def vflip(image, boxes):
    height = image.shape[-2]
    boxes = boxes.clone()
    boxes[:, [1, 3]] = height - boxes[:, [3, 1]]
    return image.flip(-2), boxes


def rot90(image, boxes):
    """Rotate 90 degrees counter-clockwise: pixel (x, y) moves to (y, W - x)."""
    width = image.shape[-1]
    rotated = torch.rot90(image, 1, dims=(-2, -1))
    x1, y1, x2, y2 = boxes.unbind(-1)
    return rotated, torch.stack((y1, width - x2, y2, width - x1), dim=-1)


class AugmentedDataset(Dataset):
    """Wraps a detection dataset and applies random flips/rotations per sample."""

    def __init__(self, dataset, flip_prob=0.5, rotate=True, seed=None):
        self.dataset = dataset
        self.flip_prob = flip_prob
        self.rotate = rotate
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, target = self.dataset[index]
        boxes = target["boxes"]
        if self.rng.random() < self.flip_prob:
            image, boxes = hflip(image, boxes)
        if self.rng.random() < self.flip_prob:
            image, boxes = vflip(image, boxes)
        if self.rotate and image.shape[-1] == image.shape[-2]:
            for _ in range(self.rng.randrange(4)):
                image, boxes = rot90(image, boxes)
        return image, {**target, "boxes": boxes}
