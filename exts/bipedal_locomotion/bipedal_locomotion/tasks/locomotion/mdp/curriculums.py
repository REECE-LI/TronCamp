from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporter

from bipedal_locomotion.tasks.locomotion.mdp.terrain_aware import terrain_level_move_masks

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def tron_camp_terrain_levels_vel(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    downgrade_fraction: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Promote finishers and compare failures with integrated commanded travel."""
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain

    if not hasattr(env, "_terrain_episode_start_xy"):
        env._terrain_episode_start_xy = torch.zeros(env.num_envs, 2, device=asset.device)
        env._terrain_episode_start_valid = torch.zeros(env.num_envs, dtype=torch.bool, device=asset.device)
        return torch.mean(terrain.terrain_levels.float())

    valid = env._terrain_episode_start_valid[env_ids]
    distance = torch.linalg.vector_norm(
        asset.data.root_pos_w[env_ids, :2] - env._terrain_episode_start_xy[env_ids], dim=1
    )
    command_term = env.command_manager.get_term("base_velocity")
    if not all(hasattr(command_term, name) for name in ("goal_reached", "expected_distance", "sampled_standing_env")):
        raise RuntimeError("TronCamp terrain curriculum requires GoalDirectedVelocityCommand.")
    move_up, move_down = terrain_level_move_masks(
        distance,
        valid,
        command_term.goal_reached[env_ids],
        command_term.expected_distance[env_ids],
        command_term.sampled_standing_env[env_ids],
        downgrade_fraction=downgrade_fraction,
    )
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def modify_event_parameter(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    term_name: str,
    param_name: str,
    value: Any | SceneEntityCfg,
    num_steps: int,
) -> torch.Tensor:
    """Curriculum that modifies a parameter of an event at a given number of steps.

    Args:
        env: The learning environment.
        env_ids: Not used since all environments are affected.
        term_name: The name of the event term.
        param_name: The name of the event term parameter.
        value: The new value for the event term parameter.
        num_steps: The number of steps after which the change should be applied.

    Returns:
        torch.Tensor: Whether the parameter has already been modified or not.
    """
    if env.common_step_counter > num_steps:
        # obtain term settings
        term_cfg = env.event_manager.get_term_cfg(term_name)
        # update term settings
        term_cfg.params[param_name] = value
        env.event_manager.set_term_cfg(term_name, term_cfg)
        return torch.ones(1)
    return torch.zeros(1)


def disable_termination(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    term_name: str,
    num_steps: int,
) -> torch.Tensor:
    """Curriculum that modifies the push velocity range at a given number of steps.

    Args:
        env: The learning environment.
        env_ids: Not used since all environments are affected.
        term_name: The name of the termination term.
        num_steps: The number of steps after which the change should be applied.

    Returns:
        torch.Tensor: Whether the parameter has already been modified or not.
    """
    env.command_manager.num_envs
    if env.common_step_counter > num_steps:
        # obtain term settings
        term_cfg = env.termination_manager.get_term_cfg(term_name)
        # Remove term settings
        term_cfg.params = dict()
        term_cfg.func = lambda env: torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        env.termination_manager.set_term_cfg(term_name, term_cfg)
        return torch.ones(1)
    return torch.zeros(1)
