import torch
import torch.nn as nn


class MSELoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.mse = nn.MSELoss()

    def forward(self, predicted, target):

        # Check dimensions
        assert predicted.shape == target.shape, (
            f"Shape mismatch: {predicted.shape} vs {target.shape}"
        )

        loss = self.mse(predicted, target)

        return loss
