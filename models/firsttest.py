"""The first MSE policy: 2 conv layers. Train with models/train.py:

  .venv/bin/python -m models.train models.firsttest:CNN --name <name>

The trainer calls model.loss(images, labels): a scalar tensor, the mean loss over the batch.
"""

import torch
from torch import nn

IMG_WIDTH = 96
IMG_HEIGHT = 96

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_layers = nn.Sequential(
            # in: 96x96x3
            nn.Conv2d(in_channels=3, out_channels=16, stride=2, kernel_size=3, padding=1),
            # 48x48x16
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 24x24x16

            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            # 24x24x32
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
            #12x12x32
        )

        self.linear_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(12*12*32, 512),
            nn.ReLU(),
            nn.Linear(512, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.linear_head(x)
        return x

    def loss(self, images, labels):
        return nn.MSELoss()(self.forward(images), labels)