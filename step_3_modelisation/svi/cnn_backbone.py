"""
cnn_backbone.py
"""

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file) 
 
class BasicBlock(nn.Module):
    """2x conv3x3 per block, no bottleneck - used by ResNet18/34."""
    expansion = 1
 
    def __init__(self, in_channels, mid_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
 
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)
 
 
class Bottleneck(nn.Module):
    """1x1 reduce -> 3x3 -> 1x1 expand(x4) - used by ResNet50/101/152."""
    expansion = 4
 
    def __init__(self, in_channels, mid_channels, stride=1, downsample=None):
        super().__init__()
        out_channels = mid_channels * self.expansion
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
 
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)
 
 
class _ResNet(nn.Module):
    """
    Shared ResNet skeleton, parametrized by block type and per-stage block
    counts (ResNet18 = BasicBlock [2,2,2,2], ResNet50 = Bottleneck [3,4,6,3]).
    Resizes any input to 224x224 before the stem, regardless of native
    resolution - both the 64x64 aerial patches and the 512x512 Panoramax
    photos this project uses would otherwise either collapse to a near-empty
    feature map (64x64, after the stem's stride-32 total downsampling) or
    waste depth on redundant detail (512x512) - 224x224 is the standard
    ResNet input scale and keeps both branches on the same effective
    receptive field.
    """
    def __init__(self, block, layer_blocks, in_channels=3, out_dim=128, base_width=64):
        super().__init__()
        self.in_channels = base_width
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_width, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(block, base_width, layer_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, base_width * 2, layer_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, base_width * 4, layer_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, base_width * 8, layer_blocks[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(base_width * 8 * block.expansion, out_dim)

        
    def _make_layer(self, block, mid_channels, n_blocks, stride):
        out_channels = mid_channels * block.expansion
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        layers = [block(self.in_channels, mid_channels, stride=stride, downsample=downsample)]
        self.in_channels = out_channels
        for _ in range(1, n_blocks):
            layers.append(block(self.in_channels, mid_channels))
        return nn.Sequential(*layers)
 
    def forward(self, x):
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).flatten(1)
        return self.proj(x)
 
 
class ResNet18(_ResNet):
    def __init__(self, in_channels=3, out_dim=128, base_width=64):
        super().__init__(BasicBlock, [2, 2, 2, 2], in_channels=in_channels, out_dim=out_dim, base_width=base_width)

 
class ResNet50(_ResNet):
    def __init__(self, in_channels=3, out_dim=128):
        super().__init__(Bottleneck, [3, 4, 6, 3], in_channels=in_channels, out_dim=out_dim)

class ResNet18Backbone(nn.Module):
    """Backbone CNN from scratch"""
    def __init__(self, base_width: int = 64):
        super().__init__()
        self.embedding_dim = 128
        self.model = ResNet18(in_channels=3, out_dim=128, base_width=base_width)

    def forward(self, images: Tensor) -> Tensor:
        return self.model(images)
    