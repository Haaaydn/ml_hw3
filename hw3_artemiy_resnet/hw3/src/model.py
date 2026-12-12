"""Архитектура: простая CNN из четырёх свёрточных блоков без остаточных связей."""
from torch import nn


def conv_block(in_channels, out_channels):
    """Conv3x3 -> BatchNorm -> ReLU -> MaxPool (разрешение уменьшается вдвое)."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class SimpleCNN(nn.Module):
    """conv_block x len(widths) -> GlobalAvgPool -> Dropout -> Linear."""

    def __init__(self, num_classes, in_channels=3, widths=(32, 64, 128, 256), head_dropout=0.3):
        super().__init__()
        blocks, current = [], in_channels
        for width in widths:
            blocks.append(conv_block(current, width))
            current = width
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(head_dropout), nn.Linear(current, num_classes))

    def forward(self, images):
        return self.head(self.pool(self.features(images)))


def build_model(cfg, num_classes):
    params = dict(cfg["model"])
    params["widths"] = tuple(params["widths"])
    return SimpleCNN(num_classes=num_classes, **params)
