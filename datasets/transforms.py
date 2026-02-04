# datasets/transforms.py
import torch
import torchvision.transforms.functional as F
from torchvision import transforms

class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img, target):
        for t in self.transforms:
            img, target = t(img, target)
        return img, target


class Resize:
    def __init__(self, size):
        self.size = size

    def __call__(self, img, target):
        img = F.resize(img, (self.size, self.size))
        return img, target


class ToTensor:
    def __call__(self, img, target):
        return F.to_tensor(img), target


class Normalize:
    def __call__(self, img, target):
        img = F.normalize(img, [0.485, 0.456, 0.406],
                              [0.229, 0.224, 0.225])
        return img, target


def make_transforms(image_size=448, train=True):
    return Compose([
        Resize(image_size),
        ToTensor(),
        Normalize()
    ])
