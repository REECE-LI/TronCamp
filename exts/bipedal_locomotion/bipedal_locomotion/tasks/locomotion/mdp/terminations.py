"""Task-specific termination conditions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def command_goal_reached(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Terminate environments whose goal-directed command reached the finish."""
    command_term = env.command_manager.get_term(command_name)
    if not hasattr(command_term, "goal_reached"):
        raise RuntimeError(f"Command term '{command_name}' does not expose goal_reached.")
    return command_term.goal_reached


def lateral_corridor_out_of_bounds(
    env: ManagerBasedRLEnv,
    half_width: float = 1.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate when the robot base leaves the scored corridor."""
    asset: Articulation = env.scene[asset_cfg.name]
    centerline_y = env.scene.terrain.env_origins[:, 1]
    return torch.abs(asset.data.root_pos_w[:, 1] - centerline_y) > half_width
