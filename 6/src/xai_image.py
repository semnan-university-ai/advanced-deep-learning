import numpy as np
import torch
from torch import nn
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor

CHECKPOINT = "experiments/lecture_01/cifar10-full-42/latest.pt"


def load_classifier(device):
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d(4),
        nn.Flatten(),
        nn.Linear(1024, 10),
    ).to(device)
    model.load_state_dict(
        torch.load(CHECKPOINT, weights_only=True, map_location="cpu")["model"]
    )
    return model.eval()


def load_images(train=False):
    data = CIFAR10(
        "datasets/torchvision", train=train, download=False, transform=ToTensor()
    )
    assert len(data) == (50000 if train else 10000)
    image, label = data[0]
    assert image.shape == (3, 32, 32) and 0 <= label < 10
    return data


def select_indices(length, count, seed):
    return np.random.default_rng(seed).permutation(length)[:count].tolist()


def probabilities(model, device, images, batch_size=32):
    result = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for start in range(0, len(images), batch_size):
            block = np.asarray(images[start : start + batch_size], dtype=np.float32)
            tensor = torch.from_numpy(block).permute(0, 3, 1, 2).to(device)
            result.append(model(tensor).float().softmax(dim=-1).cpu().numpy())
    return np.concatenate(result)
