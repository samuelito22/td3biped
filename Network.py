import torch.nn as nn


def mlp(sizes: list[int], outputActivation=nn.Identity) -> nn.Sequential:
    """Fully connected net: ReLU between hidden layers, `outputActivation` at the end."""
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        layers.append(nn.ReLU() if i < len(sizes) - 2 else outputActivation())
    return nn.Sequential(*layers)
