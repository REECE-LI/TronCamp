"""Pure tensor helpers for terrain-aware locomotion rewards."""

import torch


def relative_com_height_excess_l2(
    moving_height: torch.Tensor,
    reference_height: torch.Tensor,
    max_relative_height: float,
) -> torch.Tensor:
    """Return a squared soft-limit penalty above a relative COM height."""
    excess = torch.clamp(moving_height - reference_height - max_relative_height, min=0.0)
    return torch.square(excess)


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


def terrain_level_move_masks(
    distance: torch.Tensor,
    valid_start: torch.Tensor,
    command_speed: torch.Tensor,
    *,
    terrain_length: float,
    max_episode_length_s: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return curriculum up/down masks while ignoring episodes without a spawn baseline."""
    move_up = valid_start & (distance > terrain_length / 2)
    expected_distance = command_speed * max_episode_length_s * 0.5
    move_down = valid_start & ~move_up & (distance < expected_distance)
    return move_up, move_down
