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


def mask_height_values_outside_corridor(
    height_values: torch.Tensor,
    ray_hits_w: torch.Tensor,
    centerline_y: torch.Tensor,
    half_width: float = 1.5,
    invalid_value: float = 2.0,
) -> torch.Tensor:
    """Replace invalid or out-of-corridor ray values without changing their shape."""
    if height_values.shape != ray_hits_w.shape[:-1]:
        raise ValueError(
            f"height values {tuple(height_values.shape)} do not match ray hits {tuple(ray_hits_w.shape)}"
        )
    if centerline_y.ndim != 1 or centerline_y.shape[0] != height_values.shape[0]:
        raise ValueError(
            f"expected one centerline per environment, got {tuple(centerline_y.shape)}"
        )
    finite_hit = torch.isfinite(ray_hits_w).all(dim=-1)
    inside_corridor = torch.abs(ray_hits_w[..., 1] - centerline_y.unsqueeze(1)) <= half_width
    keep = finite_hit & inside_corridor
    return torch.where(keep, height_values, torch.full_like(height_values, invalid_value))


def compact_fairy96_height_values(height_values: torch.Tensor) -> torch.Tensor:
    """Select 16 downward channels and 36 forward azimuths from a Fairy96 scan."""
    expected_dim = FAIRY96_CHANNELS * FAIRY96_HORIZONTAL_SAMPLES
    if height_values.ndim != 2 or height_values.shape[-1] != expected_dim:
        raise ValueError(f"expected height scan shape (batch, {expected_dim}), got {tuple(height_values.shape)}")
    scan = height_values.reshape(height_values.shape[0], FAIRY96_CHANNELS, FAIRY96_HORIZONTAL_SAMPLES)
    compact = scan[:, COMPACT_VERTICAL_INDICES][:, :, COMPACT_HORIZONTAL_INDICES]
    return compact.reshape(height_values.shape[0], COMPACT_LIDAR_DIM)
