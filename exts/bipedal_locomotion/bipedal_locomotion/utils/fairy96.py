"""Deterministic Fairy96 observation compression shared by SFYG tasks."""

from __future__ import annotations

import torch


FAIRY96_CHANNELS = 96
FAIRY96_HORIZONTAL_SAMPLES = 360
COMPACT_VERTICAL_INDICES = (0, 2, 4, 7, 9, 11, 13, 15, 17, 20, 22, 24, 26, 28, 30, 33)
# The raw azimuth order is -180..179 degrees, so index 180 points forward.
# Keep the front hemisphere at 5-degree resolution instead of sparse 360-degree coverage.
COMPACT_HORIZONTAL_INDICES = tuple(range(90, 270, 5))
COMPACT_LIDAR_DIM = len(COMPACT_VERTICAL_INDICES) * len(COMPACT_HORIZONTAL_INDICES)


def compact_fairy96_height_values(height_values: torch.Tensor) -> torch.Tensor:
    """Select 16 downward channels and 36 forward azimuths from a Fairy96 scan."""
    expected_dim = FAIRY96_CHANNELS * FAIRY96_HORIZONTAL_SAMPLES
    if height_values.ndim != 2 or height_values.shape[-1] != expected_dim:
        raise ValueError(f"expected height scan shape (batch, {expected_dim}), got {tuple(height_values.shape)}")
    scan = height_values.reshape(height_values.shape[0], FAIRY96_CHANNELS, FAIRY96_HORIZONTAL_SAMPLES)
    compact = scan[:, COMPACT_VERTICAL_INDICES][:, :, COMPACT_HORIZONTAL_INDICES]
    return compact.reshape(height_values.shape[0], COMPACT_LIDAR_DIM)
