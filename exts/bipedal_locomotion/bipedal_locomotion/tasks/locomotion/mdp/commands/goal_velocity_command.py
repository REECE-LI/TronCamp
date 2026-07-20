"""Goal-directed velocity command used by TronCamp training."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand

from bipedal_locomotion.utils.goal_velocity import goal_velocity_pd_command, in_finish_corridor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg


class GoalDirectedVelocityCommand(UniformVelocityCommand):
    """Sample forward speed while steering every step toward the terrain finish."""

    heading_kp = 1.5
    yaw_rate_kd = 0.15
    max_yaw_rate = 0.6
    stop_radius = 0.5
    fallback_goal_distance = 100.0

    def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._sampled_forward_speed = self.vel_command_b[:, 0].clone()
        self._sampled_standing_env = self.is_standing_env.clone()
        self.goal_reached = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.expected_distance = torch.zeros(self.num_envs, device=self.device)

        self._terrain = env.scene.terrain
        terrain_generator = getattr(self._terrain, "terrain_generator", None)
        goal_offsets = getattr(terrain_generator, "terrain_goal_offsets", None)
        self._goal_offsets = (
            torch.as_tensor(goal_offsets, device=self.device, dtype=self.vel_command_b.dtype)
            if goal_offsets is not None
            else None
        )
        finish_x_ranges = getattr(terrain_generator, "terrain_finish_x_ranges", None)
        self._finish_x_ranges = (
            torch.as_tensor(finish_x_ranges, device=self.device, dtype=self.vel_command_b.dtype)
            if finish_x_ranges is not None
            else None
        )

    @property
    def sampled_standing_env(self) -> torch.Tensor:
        """Standing environments sampled for training, excluding finish stops."""
        return self._sampled_standing_env

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        extras = super().reset(env_ids)
        resolved_env_ids = slice(None) if env_ids is None else env_ids
        self.goal_reached[resolved_env_ids] = False
        self.expected_distance[resolved_env_ids] = 0.0
        # CommandManager.reset() normally only resamples. Resolve the PD
        # command immediately so the first post-reset observation is aligned.
        self._update_command(integrate_expected=False)
        return extras

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        self._sampled_forward_speed[env_ids] = self.vel_command_b[env_ids, 0]
        self._sampled_standing_env[env_ids] = self.is_standing_env[env_ids]

    def _goal_xy(self) -> torch.Tensor:
        if (
            self._goal_offsets is not None
            and hasattr(self._terrain, "terrain_levels")
            and hasattr(self._terrain, "terrain_types")
        ):
            offsets = self._goal_offsets[self._terrain.terrain_levels, self._terrain.terrain_types]
            return self._terrain.env_origins[:, :2] + offsets

        goal_xy = self._terrain.env_origins[:, :2].clone()
        goal_xy[:, 0] += self.fallback_goal_distance
        return goal_xy

    def _finish_x_range_w(self, goal_xy: torch.Tensor) -> torch.Tensor:
        if (
            self._finish_x_ranges is not None
            and hasattr(self._terrain, "terrain_levels")
            and hasattr(self._terrain, "terrain_types")
        ):
            offsets = self._finish_x_ranges[self._terrain.terrain_levels, self._terrain.terrain_types]
            return self._terrain.env_origins[:, 0:1] + offsets

        return torch.stack(
            (goal_xy[:, 0] - self.stop_radius, goal_xy[:, 0] + self.stop_radius), dim=1
        )

    def _update_command(self, integrate_expected: bool = True):
        goal_xy = self._goal_xy()
        finish_x_range_w = self._finish_x_range_w(goal_xy)
        self.goal_reached |= in_finish_corridor(
            self.robot.data.root_pos_w,
            finish_x_range_w,
            goal_xy[:, 1],
            half_width=1.5,
        )
        self.is_standing_env[:] = self._sampled_standing_env | self.goal_reached

        command = goal_velocity_pd_command(
            self.robot.data.root_pos_w,
            self.robot.data.root_quat_w,
            self.robot.data.root_ang_vel_w,
            goal_xy,
            forward_speed=self._sampled_forward_speed,
            heading_kp=self.heading_kp,
            yaw_rate_kd=self.yaw_rate_kd,
            max_yaw_rate=self.max_yaw_rate,
            stop_radius=self.stop_radius,
        )
        self.vel_command_b[:] = command
        self.vel_command_b[self.is_standing_env] = 0.0
        if integrate_expected:
            self.expected_distance += torch.linalg.vector_norm(self.vel_command_b[:, :2], dim=1) * self._env.step_dt
