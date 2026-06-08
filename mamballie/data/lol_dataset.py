"""LOL (Low-Light) dataset loader for LOL-v1 and LOL-v2."""

import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class LOLDataset(Dataset):
    """Dataset for LOL-v1, LOL-v2-real, and LOL-v2-synthetic.

    Auto-detects dataset version from directory structure:
      LOL-v1:          our485/low, our485/high, eval15/low, eval15/high
      LOL-v2-real:     Train/Low, Train/Normal, Test/Low, Test/Normal
      LOL-v2-synthetic: same as LOL-v2-real
    """

    def __init__(self, root, split='train', patch_size=256):
        super().__init__()
        self.root = root
        self.split = split
        self.patch_size = patch_size

        self.lq_paths, self.gt_paths = self._scan_pairs()
        assert len(self.lq_paths) == len(self.gt_paths), (
            f"Mismatch: {len(self.lq_paths)} low-light vs {len(self.gt_paths)} ground-truth"
        )
        assert len(self.lq_paths) > 0, f"No image pairs found in {root} for split={split}"

    def _scan_pairs(self):
        """Detect dataset layout and return sorted (lq, gt) path lists."""
        # Try LOL-v1 layout
        if split_is_train := (self.split == 'train'):
            v1_lq = os.path.join(self.root, 'our485', 'low')
            v1_gt = os.path.join(self.root, 'our485', 'high')
        else:
            v1_lq = os.path.join(self.root, 'eval15', 'low')
            v1_gt = os.path.join(self.root, 'eval15', 'high')

        if os.path.isdir(v1_lq) and os.path.isdir(v1_gt):
            return self._list_images(v1_lq, v1_gt)

        # Try LOL-v2 layout
        subset = 'Train' if split_is_train else 'Test'
        v2_lq = os.path.join(self.root, subset, 'Low')
        v2_gt = os.path.join(self.root, subset, 'Normal')

        if os.path.isdir(v2_lq) and os.path.isdir(v2_gt):
            return self._list_images(v2_lq, v2_gt)

        raise FileNotFoundError(
            f"Cannot detect LOL dataset layout in {self.root}. "
            f"Expected LOL-v1 (our485/eval15) or LOL-v2 (Train/Test with Low/Normal)."
        )

    @staticmethod
    def _list_images(lq_dir, gt_dir):
        """List and match image files from lq and gt directories."""
        exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
        lq_files = sorted(
            f for f in os.listdir(lq_dir)
            if os.path.splitext(f)[1].lower() in exts
        )
        gt_files = sorted(
            f for f in os.listdir(gt_dir)
            if os.path.splitext(f)[1].lower() in exts
        )
        lq_paths = [os.path.join(lq_dir, f) for f in lq_files]
        gt_paths = [os.path.join(gt_dir, f) for f in gt_files]
        return lq_paths, gt_paths

    def __len__(self):
        return len(self.lq_paths)

    def __getitem__(self, idx):
        # Load images as float32 RGB in [0, 1]
        lq = self._load_image(self.lq_paths[idx])
        gt = self._load_image(self.gt_paths[idx])

        if self.split == 'train':
            lq, gt = self._random_crop(lq, gt)
            lq, gt = self._augment(lq, gt)

        # HWC → CHW tensor
        lq = torch.from_numpy(lq.transpose(2, 0, 1).copy()).float()
        gt = torch.from_numpy(gt.transpose(2, 0, 1).copy()).float()

        filename = os.path.splitext(os.path.basename(self.lq_paths[idx]))[0]
        return {'lq': lq, 'gt': gt, 'filename': filename}

    @staticmethod
    def _load_image(path):
        """Load image as float32 RGB in [0, 1]."""
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Failed to load image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img.astype(np.float32) / 255.0

    def _random_crop(self, lq, gt):
        """Random crop to patch_size x patch_size."""
        h, w, _ = lq.shape
        ps = self.patch_size

        if h < ps or w < ps:
            # Pad if image is smaller than patch size
            lq = cv2.resize(lq, (max(w, ps), max(h, ps)))
            gt = cv2.resize(gt, (max(w, ps), max(h, ps)))
            h, w = lq.shape[:2]

        top = random.randint(0, h - ps)
        left = random.randint(0, w - ps)
        lq = lq[top:top + ps, left:left + ps]
        gt = gt[top:top + ps, left:left + ps]
        return lq, gt

    @staticmethod
    def _augment(lq, gt):
        """Random horizontal/vertical flip and rotation (90/180/270)."""
        # Horizontal flip
        if random.random() > 0.5:
            lq = np.flip(lq, axis=1)
            gt = np.flip(gt, axis=1)

        # Vertical flip
        if random.random() > 0.5:
            lq = np.flip(lq, axis=0)
            gt = np.flip(gt, axis=0)

        # Random rotation: 0, 90, 180, 270
        k = random.randint(0, 3)
        if k > 0:
            lq = np.rot90(lq, k)
            gt = np.rot90(gt, k)

        return lq, gt
