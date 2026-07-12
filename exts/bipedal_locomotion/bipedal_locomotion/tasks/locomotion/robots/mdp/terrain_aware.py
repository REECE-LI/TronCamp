"""Pure tensor helpers for terrain-aware locomotion rewards."""

import torch


def terrain_aware_swing_height_target(
    forward_height_delta: torch.Tensor,
    *,
    nominal_height: float,
    min_height: float,
    max_height: float,
    deadband: float,
) -> torch.Tensor:
    """Map forward terrain elevation to a safe desired swing clearance."""
    delta = torch.where(
        forward_height_delta.abs() <= deadband,
        torch.zeros_like(forward_height_delta),
        forward_height_delta,
    )
    return torch.clamp(nominal_height + delta, min=min_height, max=max_height)
