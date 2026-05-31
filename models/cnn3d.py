"""3D-CNN with cross-attention for video classification.

A 3D convolutional backbone extracts spatio-temporal features. Three attention
modules then act on those features:

- ``spatial_attention`` attends over the spatial (H x W) positions within each
  frame, producing a per-frame spatial summary.
- ``temporal_attention`` attends over the temporal (frame) axis, producing a
  per-position temporal summary.
- ``cross_attention`` integrates the spatial and temporal streams, where the
  temporal summary queries the spatial summary. Faults in either stream
  propagate through this layer, which the paper identifies as the critical
  failure point during spatial-temporal integration.

Each attention module genuinely affects the output, so perturbing it changes the
loss and its Hessian. The module names match the diagnostic keywords.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttention(nn.Module):
    """Attention pooling over spatial positions, per frame."""

    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, feat):
        # feat: (B, T, HW, C) -> spatial summary (B, T, C)
        scores = self.score(feat)  # (B, T, HW, 1)
        weights = F.softmax(scores, dim=2)
        return torch.sum(feat * weights, dim=2)


class TemporalAttention(nn.Module):
    """Attention pooling over the temporal axis, per spatial position."""

    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, feat):
        # feat: (B, T, HW, C) -> temporal summary (B, HW, C)
        feat_t = feat.transpose(1, 2)  # (B, HW, T, C)
        scores = self.score(feat_t)  # (B, HW, T, 1)
        weights = F.softmax(scores, dim=2)
        return torch.sum(feat_t * weights, dim=2)


class CrossAttention(nn.Module):
    """Temporal summary attends over the spatial summary to fuse the streams."""

    def __init__(self, dim):
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.scale = dim**0.5

    def forward(self, spatial_summary, temporal_summary):
        # spatial_summary: (B, T, C) keys/values
        # temporal_summary: (B, HW, C) queries
        q = self.q(temporal_summary)
        k = self.k(spatial_summary)
        v = self.v(spatial_summary)
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale  # (B, HW, T)
        weights = F.softmax(scores, dim=-1)
        fused = torch.matmul(weights, v)  # (B, HW, C)
        return fused.mean(dim=1)  # (B, C)


class CNN3D(nn.Module):
    def __init__(self, num_classes, dim=32):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv3d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, dim, kernel_size=3, padding=1),
            nn.BatchNorm3d(dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((4, 7, 7)),
        )
        self.spatial_attention = SpatialAttention(dim)
        self.temporal_attention = TemporalAttention(dim)
        self.cross_attention = CrossAttention(dim)
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, x):
        # x: (B, C, T, H, W)
        feat = self.backbone(x)  # (B, dim, T', H', W')
        b, c, t, h, w = feat.shape
        feat = feat.view(b, c, t, h * w).permute(0, 2, 3, 1)  # (B, T, HW, C)

        spatial_summary = self.spatial_attention(feat)  # (B, T, C)
        temporal_summary = self.temporal_attention(feat)  # (B, HW, C)
        fused = self.cross_attention(spatial_summary, temporal_summary)  # (B, C)
        return self.classifier(fused)
