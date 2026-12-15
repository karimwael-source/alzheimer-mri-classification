"""Dataset, transforms and model builder shared by the deep-learning scripts."""
import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

import config as C
from common import load_gray

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# Training-only augmentation: small, anatomically plausible changes.
# No flips (hemispheric asymmetry is not assumed irrelevant), no elastic warps, no crops that
# could remove brain tissue.
TRAIN_TF = T.Compose([
    T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    T.ColorJitter(brightness=0.1, contrast=0.1),
    T.Resize((C.CNN_INPUT, C.CNN_INPUT), antialias=True),
    T.Grayscale(num_output_channels=3),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
EVAL_TF = T.Compose([
    T.Resize((C.CNN_INPUT, C.CNN_INPUT), antialias=True),
    T.Grayscale(num_output_channels=3),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class MRIDataset(Dataset):
    def __init__(self, df, tf):
        self.imgs = [load_gray(p) for p in df.path]      # cached in memory (6400 x 16 KB)
        self.y = df.y.values.astype(np.int64)
        self.tf = tf

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.tf(Image.fromarray(self.imgs[i])), self.y[i]


def build_resnet18(n_classes=3, pretrained=True):
    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.resnet18(weights=w)
    m.fc = torch.nn.Linear(m.fc.in_features, n_classes)
    return m
