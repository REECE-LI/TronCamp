"""Pure tensor helpers for terrain-aware locomotion rewards."""

import torch


TERRAIN_FEATURE_FLAT = 0
TERRAIN_FEATURE_GULLY = 1
TERRAIN_FEATURE_DOWN_STAIR = 2
TERRAIN_FEATURE_UP_PLATFORM = 3


def sparse_event_reward_rate(event_reward: torch.Tensor, step_dt: float) -> torch.Tensor:
    """Convert a one-shot event value into a rate for Isaac Lab's reward manager.

    Isaac Lab multiplies every reward term by ``dt``.  Dense rewards are rates,
    so that behavior is desirable for them.  A touchdown value is already the
    intended one-shot episode contribution and must be divided by ``dt`` here
    to avoid being reduced to two percent of its configured weight.
    """
    dt = float(step_dt)
    if dt <= 0.0:
        raise ValueError(f"step_dt must be positive, got {dt}")
    return event_reward / dt


def update_feature_encounter_gate(
    consumed: torch.Tensor,
    clear_updates: torch.Tensor,
    current_feature: torch.Tensor,
    rearm_clear_updates: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Re-arm consumed terrain features after consecutive clear profile updates."""
    if consumed.ndim != 2 or consumed.dtype != torch.bool:
        raise ValueError("consumed must be a bool tensor with shape [env, feature]")
    if clear_updates.shape != consumed.shape:
        raise ValueError("clear_updates must match consumed shape")
    if current_feature.shape != (consumed.shape[0],):
        raise ValueError("current_feature must have shape [env]")
    required = int(rearm_clear_updates)
    if required < 1:
        raise ValueError("rearm_clear_updates must be at least 1")

    feature_ids = torch.arange(1, consumed.shape[1] + 1, device=consumed.device)
    present = current_feature.unsqueeze(1) == feature_ids.unsqueeze(0)
    next_clear_updates = torch.where(
        present,
        torch.zeros_like(clear_updates),
        torch.clamp(clear_updates + 1, max=required),
    )
    next_consumed = consumed & (next_clear_updates < required)
    return next_consumed, next_clear_updates


def feature_encounter_available(consumed: torch.Tensor, current_feature: torch.Tensor) -> torch.Tensor:
    """Return whether the currently classified feature can start one planned step."""
    if consumed.ndim != 2 or consumed.dtype != torch.bool:
        raise ValueError("consumed must be a bool tensor with shape [env, feature]")
    if current_feature.shape != (consumed.shape[0],):
        raise ValueError("current_feature must have shape [env]")
    valid = (current_feature > 0) & (current_feature <= consumed.shape[1])
    feature_index = (current_feature - 1).clamp(min=0, max=consumed.shape[1] - 1)
    return valid & ~consumed.gather(1, feature_index.unsqueeze(1)).squeeze(1)


def classify_forward_height_profile(
    heights: torch.Tensor,
    valid: torch.Tensor,
    distances: torch.Tensor,
    support_height: torch.Tensor,
    *,
    gully_drop: float = 0.12,
    recovery_tolerance: float = 0.06,
    step_drop_range: tuple[float, float] = (0.07, 0.22),
    platform_rise_range: tuple[float, float] = (0.10, 0.45),
    plateau_tolerance: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Classify a sparse forward LiDAR profile and return a safe landing interval.

    Feature ids are ``flat=0``, ``gully=1``, ``down stair=2`` and
    ``up platform=3``.  Landing interval values are distances forward from
    the profile origin.  Ambiguous or incomplete profiles remain flat.
    """
    if heights.ndim != 2 or valid.shape != heights.shape:
        raise ValueError("heights and valid must have matching [env, sample] shapes")
    if distances.ndim != 1 or distances.shape[0] != heights.shape[1]:
        raise ValueError("distances must contain one value per profile sample")

    num_envs, num_samples = heights.shape
    relative = heights - support_height.unsqueeze(1)
    actionable = distances.to(device=heights.device) <= 0.75
    adjacent_plateau = torch.zeros_like(valid)
    if num_samples > 1:
        adjacent_plateau[:, :-1] = (
            valid[:, :-1]
            & valid[:, 1:]
            & ((heights[:, 1:] - heights[:, :-1]).abs() <= plateau_tolerance)
        )

    # A gully is a low region followed by a return to the support surface.
    low = valid & (relative <= -gully_drop)
    recovered = valid & (relative.abs() <= recovery_tolerance) & actionable.unsqueeze(0)
    sample_index = torch.arange(num_samples, device=heights.device)
    ordered_pairs = sample_index.view(1, -1, 1) < sample_index.view(1, 1, -1)
    gully_pairs = low.unsqueeze(2) & recovered.unsqueeze(1) & ordered_pairs
    pair_score = (
        sample_index.view(1, -1, 1) * num_samples + sample_index.view(1, 1, -1)
    ).expand(num_envs, -1, -1)
    invalid_score = num_samples * num_samples
    first_pair = pair_score.masked_fill(~gully_pairs, invalid_score).flatten(1).min(dim=1).values
    has_gully = first_pair < invalid_score
    recovery_index = torch.remainder(first_pair, num_samples).clamp(max=num_samples - 1)

    # Stairs/platforms require a second sample on the same surface.  This
    # rejects isolated noisy hits and most obstacle edges.
    down_min, down_max = step_drop_range
    down_candidate = (
        valid
        & adjacent_plateau
        & actionable.unsqueeze(0)
        & (relative <= -down_min)
        & (relative >= -down_max)
    )
    up_min, up_max = platform_rise_range
    up_candidate = (
        valid
        & adjacent_plateau
        & actionable.unsqueeze(0)
        & (relative >= up_min)
        & (relative <= up_max)
    )
    has_down = down_candidate.any(dim=1)
    has_up = up_candidate.any(dim=1)
    down_index = down_candidate.to(torch.int64).argmax(dim=1)
    up_index = up_candidate.to(torch.int64).argmax(dim=1)

    feature = torch.full(
        (num_envs,), TERRAIN_FEATURE_FLAT, dtype=torch.long, device=heights.device
    )
    # Priority: a recovered depression is a gully, not a down step.
    feature = torch.where(has_down, TERRAIN_FEATURE_DOWN_STAIR, feature)
    feature = torch.where(has_up, TERRAIN_FEATURE_UP_PLATFORM, feature)
    feature = torch.where(has_gully, TERRAIN_FEATURE_GULLY, feature)

    selected_index = torch.where(
        has_gully,
        recovery_index,
        torch.where(has_up, up_index, down_index),
    )
    selected_distance = distances.to(device=heights.device, dtype=heights.dtype)[selected_index]
    landing_min = selected_distance.clone()
    landing_max = selected_distance.clone()
    landing_min = torch.where(has_gully, selected_distance + 0.08, landing_min)
    landing_max = torch.where(has_gully, selected_distance + 0.26, landing_max)
    landing_min = torch.where(has_up & ~has_gully, selected_distance + 0.05, landing_min)
    landing_max = torch.where(has_up & ~has_gully, selected_distance + 0.25, landing_max)
    landing_min = torch.where(has_down & ~has_up & ~has_gully, selected_distance - 0.05, landing_min)
    landing_max = torch.where(has_down & ~has_up & ~has_gully, selected_distance + 0.12, landing_max)
    landing_min = torch.where(feature == TERRAIN_FEATURE_FLAT, torch.zeros_like(landing_min), landing_min)
    landing_max = torch.where(feature == TERRAIN_FEATURE_FLAT, torch.zeros_like(landing_max), landing_max)
    return feature, landing_min, landing_max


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


def masked_backward_foot_velocity_l2(
    foot_velocity_w: torch.Tensor,
    forward_xy: torch.Tensor,
    swing_mask: torch.Tensor,
    *,
    backward_tolerance: float = 0.05,
) -> torch.Tensor:
    """Penalize backward world-frame foot velocity during commanded swing only."""
    if foot_velocity_w.ndim != 3 or foot_velocity_w.shape[-1] < 2:
        raise ValueError("foot_velocity_w must have shape [env, foot, xyz]")
    if forward_xy.shape != (foot_velocity_w.shape[0], 2):
        raise ValueError("forward_xy must have shape [env, 2]")
    if swing_mask.shape != foot_velocity_w.shape[:2]:
        raise ValueError("swing_mask must have shape [env, foot]")

    forward_velocity = torch.sum(
        foot_velocity_w[..., :2] * forward_xy.unsqueeze(1), dim=-1
    )
    backward_speed = torch.clamp(
        -forward_velocity - float(backward_tolerance), min=0.0
    )
    penalty = backward_speed.square() * swing_mask
    return penalty.sum(dim=1) / swing_mask.sum(dim=1).clamp_min(1)


def terrain_level_move_masks(
    distance: torch.Tensor,
    valid_start: torch.Tensor,
    goal_reached: torch.Tensor,
    expected_distance: torch.Tensor,
    sampled_standing: torch.Tensor,
    *,
    downgrade_fraction: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Promote finishers and demote episodes far behind integrated commands."""
    eligible = valid_start & ~sampled_standing
    move_up = eligible & goal_reached
    move_down = eligible & ~move_up & (distance < expected_distance * downgrade_fraction)
    return move_up, move_down
