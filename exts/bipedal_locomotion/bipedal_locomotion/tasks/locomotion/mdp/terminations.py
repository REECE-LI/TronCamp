"""Task-specific termination conditions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def command_goal_reached(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Terminate environments whose goal-directed command reached the finish."""
    command_term = env.command_manager.get_term(command_name)
    if not hasattr(command_term, "goal_reached"):
        raise RuntimeError(f"Command term '{command_name}' does not expose goal_reached.")
    return command_term.goal_reached
