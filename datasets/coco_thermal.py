# datasets/coco_thermal.py
import os
import json
import torch
from PIL import Image
from torch.utils.data import Dataset

class COCOThermalDataset(Dataset):
    def __init__(self, img_dir, ann_dir, transforms=None):
        self.img_dir = img_dir
        self.ann_dir = ann_dir
        self.transforms = transforms

        self.ids = []
        for name in os.listdir(img_dir):
            if name.lower().endswith((".jpg", ".png")):
                base = os.path.splitext(name)[0]
                ann_path = os.path.join(ann_dir, base + ".json")
                if os.path.exists(ann_path):
                    self.ids.append(base)

        self.ids.sort()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        base = self.ids[idx]

        # load image
        img_path = os.path.join(self.img_dir, base + ".jpg")
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        # load annotation
        ann_path = os.path.join(self.ann_dir, base + ".json")
        with open(ann_path, "r") as f:
            data = json.load(f)

        boxes = []
        labels = []

        for obj in data["objects"]:
            x = obj["x"]
            y = obj["y"]
            bw = obj["width"]
            bh = obj["height"]

            cx = x + bw / 2
            cy = y + bh / 2

            # normalize
            cx /= w
            cy /= h
            bw /= w
            bh /= h

            boxes.append([cx, cy, bw, bh])
            labels.append(0)  # person only → class 0

        target = {}
        target["boxes"] = torch.tensor(boxes, dtype=torch.float32)
        target["labels"] = torch.tensor(labels, dtype=torch.long)
        target["orig_size"] = torch.tensor([h, w])

        if self.transforms:
            img, target = self.transforms(img, target)

        return img, target
