import torch
from torch import nn


class Decoder(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.image_size = config["image_size"]
        self.patch_size = config["patch_size"]
        self.hidden_size = config["hidden_size"]
        self.num_channels = config["num_channels"]

        self.num_patches = (
            self.image_size // self.patch_size
        ) ** 2

        # Project each token into pixel values
        self.projection = nn.Linear(
            self.hidden_size,
            self.patch_size * self.patch_size * self.num_channels
        )

    def forward(self, x):

        batch_size = x.shape[0]

        # (B, N, hidden_size) -> (B, N, patch_pixels)
        x = self.projection(x)

        # (B, N, P*P*C)
        x = x.reshape(
            batch_size,
            self.image_size // self.patch_size,
            self.image_size // self.patch_size,
            self.num_channels,
            self.patch_size,
            self.patch_size
        )

        # Rearrange patches into image
        x = x.permute(0, 3, 1, 4, 2, 5)

        x = x.reshape(
            batch_size,
            self.num_channels,
            self.image_size,
            self.image_size
        )

        return x
