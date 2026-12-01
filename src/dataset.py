"""NWPU VHR-10 dataset loader, transforms.v2 pipeline, and reproducible split."""

import os
import cv2
import torch
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import tv_tensors

NWPU_CLASSES = [
    "Airplane",
    "Ship",
    "Storage Tank",
    "Baseball Diamond",
    "Tennis Court",
    "Basketball Court",
    "Ground Track Field",
    "Harbor",
    "Bridge",
    "Vehicle",
]


def get_train_transforms():
    """Unified Semester 7 augmentation recipe."""
    return T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.3),
        T.RandomPhotometricDistort(p=0.5),
        T.ClampBoundingBoxes(),
        T.SanitizeBoundingBoxes(),
    ])


class NWPU_VHR10_Dataset(Dataset):
    """PyTorch Dataset for NWPU VHR-10 positive image set (650 images, 10 classes)."""

    def __init__(self, root_dir, transforms=None):
        self.img_dir = os.path.join(root_dir, "positive image set")
        self.ann_dir = os.path.join(root_dir, "ground truth")
        self.transforms = transforms
        self.imgs = sorted(f for f in os.listdir(self.img_dir) if f.endswith(".jpg"))

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.imgs[idx])
        img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        ann_path = os.path.join(self.ann_dir, self.imgs[idx].replace(".jpg", ".txt"))

        boxes, labels = [], []
        if os.path.exists(ann_path):
            with open(ann_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.replace("(", "").replace(")", "").strip().split(",")
                    if len(parts) >= 5:
                        boxes.append([float(x) for x in parts[:4]])
                        labels.append(int(parts[4]) - 1)

        if boxes:
            boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
            labels_t = torch.as_tensor(labels, dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)

        img_t = torch.as_tensor(img, dtype=torch.float32).permute(2, 0, 1) / 255.0
        target = {
            "boxes": tv_tensors.BoundingBoxes(boxes_t, format="XYXY", canvas_size=(img_t.shape[1], img_t.shape[2])),
            "labels": labels_t,
            "image_id": torch.tensor([idx]),
        }
        img_t = tv_tensors.Image(img_t)
        if self.transforms is not None:
            img_t, target = self.transforms(img_t, target)
        return img_t, target

    def __len__(self):
        return len(self.imgs)


def collate_fn(batch):
    return tuple(zip(*batch))


def create_train_test_loaders(dataset_dir, batch_size=4, seed=42, test_size=100, num_workers=2):
    """Build deterministic 550 train / 100 test DataLoaders matching all reported runs."""
    train_full = NWPU_VHR10_Dataset(dataset_dir, transforms=get_train_transforms())
    test_full = NWPU_VHR10_Dataset(dataset_dir)
    torch.manual_seed(seed)
    perm = torch.randperm(len(train_full)).tolist()
    train_loader = DataLoader(
        Subset(train_full, perm[:-test_size]),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        Subset(test_full, perm[-test_size:]),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader
