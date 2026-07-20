"""Goal-directed velocity commands for locomotion playback."""

from __future__ import annotations

import torch


def x_in_finish_range(root_pos_w: torch.Tensor, finish_x_range_w: torch.Tensor) -> torch.Tensor:
    """Return whether each robot's world x is inside its inclusive finish zone.

    Lateral position is deliberately ignored: TronCamp completion is defined by
    progress along the course, not distance to one particular point in the zone.
    """
    root_x = root_pos_w[:, 0]
    return (root_x >= finish_x_range_w[:, 0]) & (root_x <= finish_x_range_w[:, 1])


def in_finish_corridor(
    root_pos_w: torch.Tensor,
    finish_x_range_w: torch.Tensor,
    centerline_y: torch.Tensor,
    half_width: float = 1.5,
) -> torch.Tensor:
    """Require both finish-line progress and a valid lateral corridor position."""
    reached_x = x_in_finish_range(root_pos_w, finish_x_range_w)
    reached_y = torch.abs(root_pos_w[:, 1] - centerline_y) <= half_width
    return reached_x & reached_y


def goal_velocity_pd_command(
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    root_ang_vel_w: torch.Tensor,
    goal_xy: torch.Tensor,
    *,
    forward_speed: float | torch.Tensor = 0.6,
    heading_kp: float = 1.5,
    yaw_rate_kd: float = 0.15,
    max_yaw_rate: float = 0.6,
    stop_radius: float = 0.5,
) -> torch.Tensor:
    """Build a forward-only SE(2) command with PD steering toward ``goal_xy``.

    Isaac Lab stores root quaternions in ``(w, x, y, z)`` order. Forward
    speed is reduced while the robot is badly misaligned, but never reversed.
    """
    delta_xy = goal_xy - root_pos_w[:, :2]
    distance = torch.linalg.vector_norm(delta_xy, dim=1)
    desired_yaw = torch.atan2(delta_xy[:, 1], delta_xy[:, 0])

    w, x, y, z = root_quat_w.unbind(dim=1)
    current_yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))
    heading_error = torch.atan2(
        torch.sin(desired_yaw - current_yaw),
        torch.cos(desired_yaw - current_yaw),
    )

    yaw_rate = root_ang_vel_w[:, 2]
    yaw_command = (heading_kp * heading_error - yaw_rate_kd * yaw_rate).clamp(
        min=-max_yaw_rate, max=max_yaw_rate
    )
    forward_speed_tensor = torch.as_tensor(forward_speed, device=root_pos_w.device, dtype=root_pos_w.dtype)
    forward_command = forward_speed_tensor * torch.cos(heading_error).clamp(min=0.0, max=1.0)

    stopped = distance <= stop_radius
    command = torch.zeros(root_pos_w.shape[0], 3, device=root_pos_w.device, dtype=root_pos_w.dtype)
    command[:, 0] = torch.where(stopped, 0.0, forward_command)
    command[:, 2] = torch.where(stopped, 0.0, yaw_command)
    return command
