import torch
import torch.nn as nn

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, groups=in_channels, dilation=dilation
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class CustomNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # C1
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=0),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 24, 3, padding=0),
            nn.BatchNorm2d(24),
            nn.ReLU()
        )
        # C2 (Depthwise + Stride 2)
        self.conv2 = nn.Sequential(
            DepthwiseSeparableConv(24, 32, 3, padding=2, dilation=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 40, 3, stride=2, padding=1),
            nn.BatchNorm2d(40),
            nn.ReLU()
        )
        # C3 (Dilated + Stride 2)
        self.conv3 = nn.Sequential(
            nn.Conv2d(40, 64, 3, padding=4, dilation=4),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 80, 3, stride=2, padding=1),
            nn.BatchNorm2d(80),
            nn.ReLU()
        )
        # C4
        self.conv4 = nn.Sequential(
            nn.Conv2d(80, 96, 3, padding=3, dilation=3),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.Conv2d(96, 64, 1)
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)
