"""
pose_model.py
─────────────
Lightweight fully-connected network for binary pose-interestingness
classification.  Input is a 24-dimensional feature vector extracted
from 33 MediaPipe pose landmarks.
"""

import torch
import torch.nn as nn


class PoseInterestingnessNet(nn.Module):
    """Binary classifier:  36 features → P(interesting)."""

    def __init__(self, in_features: int = 36):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3),

            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw logit (use sigmoid for probability)."""
        return self.net(x).squeeze(-1)
