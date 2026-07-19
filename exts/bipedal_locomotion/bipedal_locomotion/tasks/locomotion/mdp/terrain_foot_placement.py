"""Stateful LiDAR foot-placement planning for TronCamp rewards."""

from __future__ import annotations

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
import isaaclab.utils.math as math_utils

from .fairy96_ground import get_fairy96_ground_estimator
from .terrain_aware import (
    TERRAIN_FEATURE_DOWN_STAIR,
    TERRAIN_FEATURE_GULLY,
    TERRAIN_FEATURE_UP_PLATFORM,
    classify_forward_height_profile,
    feature_encounter_available,
    update_feature_encounter_gate,
)


FEATURE_NAME_TO_ID = {
    "gully": TERRAIN_FEATURE_GULLY,
    "down_stair": TERRAIN_FEATURE_DOWN_STAIR,
    "up_platform": TERRAIN_FEATURE_UP_PLATFORM,
}
FEATURE_ID_TO_NAME = ("flat", "gully", "down_stair", "up_platform")


class Fairy96FootPlacementPlanner:
    """Latch LiDAR landing zones at lift-off and score progress/touchdown."""

    def __init__(
        self,
        env,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        contact_sensor_cfg: SceneEntityCfg,
        *,
        profile_distances: tuple[float, ...],
        profile_query_radius: float,
        nearest_k: int,
        base_target_height: float,
        cache_frames: int,
        channels: int,
        horizontal_points: int,
        downward_channels: int,
        forward_azimuth_deg: float,
        azimuth_samples: int,
        rearm_clear_updates: int,
    ):
        self.env = env
        self.asset: Articulation = env.scene[asset_cfg.name]
        self.asset_cfg = asset_cfg
        self.contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
        self.contact_sensor_cfg = contact_sensor_cfg
        self.profile_distances = torch.tensor(profile_distances, device=env.device)
        self.profile_query_radius = float(profile_query_radius)
        self.nearest_k = int(nearest_k)
        self.base_target_height = float(base_target_height)
        self.rearm_clear_updates = int(rearm_clear_updates)
        if self.rearm_clear_updates < 1:
            raise ValueError("rearm_clear_updates must be at least 1")
        self.estimator = get_fairy96_ground_estimator(
            env,
            sensor_cfg.name,
            cache_frames=int(cache_frames),
            channels=int(channels),
            horizontal_points=int(horizontal_points),
            downward_channels=int(downward_channels),
            forward_azimuth_deg=float(forward_azimuth_deg),
            azimuth_samples=int(azimuth_samples),
        )

        num_feet = len(asset_cfg.body_ids)
        shape = (env.num_envs, num_feet)
        self.active = torch.zeros(shape, dtype=torch.bool, device=env.device)
        self.mode = torch.zeros(shape, dtype=torch.long, device=env.device)
        self.liftoff_xy = torch.zeros((*shape, 2), device=env.device)
        self.forward_xy = torch.zeros((*shape, 2), device=env.device)
        self.target_min = torch.zeros(shape, device=env.device)
        self.target_max = torch.zeros(shape, device=env.device)
        self.previous_error = torch.zeros(shape, device=env.device)
        self.previous_contacts = torch.ones(shape, dtype=torch.bool, device=env.device)
        self.components = torch.zeros((env.num_envs, 3), device=env.device)
        self.current_feature = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.current_landing_min = torch.zeros(env.num_envs, device=env.device)
        self.current_landing_max = torch.zeros(env.num_envs, device=env.device)
        self.last_required_step = torch.zeros(env.num_envs, device=env.device)
        self.last_actual_step = torch.zeros(env.num_envs, device=env.device)
        self.last_success = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.encounter_consumed = torch.zeros((env.num_envs, 3), dtype=torch.bool, device=env.device)
        self.feature_clear_updates = torch.zeros((env.num_envs, 3), dtype=torch.long, device=env.device)
        self._last_update_step = -1
        self._last_profile_step = -1

    def reset(self, env_ids=None):
        resolved = slice(None) if env_ids is None else env_ids
        self.active[resolved] = False
        self.mode[resolved] = 0
        self.previous_contacts[resolved] = True
        self.components[resolved] = 0.0
        self.current_feature[resolved] = 0
        self.last_required_step[resolved] = 0.0
        self.last_actual_step[resolved] = 0.0
        self.last_success[resolved] = False
        self.encounter_consumed[resolved] = False
        self.feature_clear_updates[resolved] = 0

    @staticmethod
    def _interval_error(progress: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
        return torch.where(
            progress < lower,
            lower - progress,
            torch.where(progress > upper, progress - upper, torch.zeros_like(progress)),
        )

    def _contacts(self) -> torch.Tensor:
        forces = self.contact_sensor.data.net_forces_w[:, self.contact_sensor_cfg.body_ids]
        contacts = torch.linalg.vector_norm(forces, dim=-1) > 1.0
        history = self.contact_sensor.data.net_forces_w_history[:, :, self.contact_sensor_cfg.body_ids]
        recent_contacts = torch.linalg.vector_norm(history, dim=-1).amax(dim=1) > 1.0
        return contacts | recent_contacts

    def _refresh_profile(self, root_pos: torch.Tensor, forward_xy: torch.Tensor):
        query_xy = root_pos[:, None, :2] + forward_xy[:, None, :] * self.profile_distances[None, :, None]
        predicted_ground = (root_pos[:, 2] - self.base_target_height).unsqueeze(1)
        predicted_ground = predicted_ground.expand(-1, self.profile_distances.numel())
        heights, valid = self.estimator.query(
            query_xy,
            predicted_ground,
            radius=self.profile_query_radius,
            nearest_k=self.nearest_k,
        )
        feature, landing_min, landing_max = classify_forward_height_profile(
            heights,
            valid,
            self.profile_distances,
            root_pos[:, 2] - self.base_target_height,
        )
        self.encounter_consumed, self.feature_clear_updates = update_feature_encounter_gate(
            self.encounter_consumed,
            self.feature_clear_updates,
            feature,
            self.rearm_clear_updates,
        )
        self.current_feature.copy_(feature)
        self.current_landing_min.copy_(landing_min)
        self.current_landing_max.copy_(landing_max)

    def update(self):
        step = int(self.env.common_step_counter)
        if step == self._last_update_step:
            return
        self._last_update_step = step
        self.components.zero_()

        root_pos = self.asset.data.root_pos_w
        heading_quat = math_utils.yaw_quat(self.asset.data.root_quat_w)
        forward_axis = torch.zeros((self.env.num_envs, 3), device=self.env.device, dtype=root_pos.dtype)
        forward_axis[:, 0] = 1.0
        forward_xy = math_utils.quat_apply(heading_quat, forward_axis)[:, :2]

        feet_xy = self.asset.data.body_pos_w[:, self.asset_cfg.body_ids, :2]
        contacts = self._contacts()
        first_air = self.previous_contacts & ~contacts
        first_contact = ~self.previous_contacts & contacts
        if (
            self._last_profile_step < 0
            or step - self._last_profile_step >= self.estimator.update_stride
        ):
            self._refresh_profile(root_pos, forward_xy)
            self._last_profile_step = step
        feature = self.current_feature
        landing_min = self.current_landing_min
        landing_max = self.current_landing_max
        encounter_available = feature_encounter_available(self.encounter_consumed, feature)

        for foot_index in range(feet_xy.shape[1]):
            latch = (
                first_air[:, foot_index]
                & ~self.active[:, foot_index]
                & ~self.active.any(dim=1)
                & encounter_available
                & (self.env.episode_length_buf > 2)
            )
            root_to_foot = torch.sum(
                (root_pos[:, :2] - feet_xy[:, foot_index]) * forward_xy, dim=1
            )
            self.active[latch, foot_index] = True
            self.mode[latch, foot_index] = feature[latch]
            self.liftoff_xy[latch, foot_index] = feet_xy[latch, foot_index]
            self.forward_xy[latch, foot_index] = forward_xy[latch]
            self.target_min[latch, foot_index] = root_to_foot[latch] + landing_min[latch]
            self.target_max[latch, foot_index] = root_to_foot[latch] + landing_max[latch]
            self.previous_error[latch, foot_index] = self.target_min[latch, foot_index].clamp_min(0.0)

        progress = torch.sum((feet_xy - self.liftoff_xy) * self.forward_xy, dim=-1)
        error = self._interval_error(progress, self.target_min, self.target_max)
        airborne_active = self.active & ~contacts
        shaping = (self.previous_error - error).clamp(min=-0.15, max=0.15) * airborne_active
        self.previous_error = torch.where(airborne_active, error, self.previous_error)

        touchdown_active = self.active & first_contact
        success = touchdown_active & (progress >= self.target_min) & (progress <= self.target_max)
        touchdown_reward = torch.where(success, 1.0, -0.5) * touchdown_active

        for component_index, feature_id in enumerate(
            (TERRAIN_FEATURE_GULLY, TERRAIN_FEATURE_DOWN_STAIR, TERRAIN_FEATURE_UP_PLATFORM)
        ):
            feature_mask = self.mode == feature_id
            self.components[:, component_index] = ((shaping + touchdown_reward) * feature_mask).sum(dim=1)
            completed = (touchdown_active & feature_mask).any(dim=1)
            self.encounter_consumed[completed, component_index] = True

        landed = touchdown_active.any(dim=1)
        landed_foot = touchdown_active.to(torch.int64).argmax(dim=1)
        selected_progress = progress.gather(1, landed_foot.unsqueeze(1)).squeeze(1)
        selected_required = self.target_min.gather(1, landed_foot.unsqueeze(1)).squeeze(1)
        self.last_actual_step[landed] = selected_progress[landed]
        self.last_required_step[landed] = selected_required[landed]
        self.last_success[landed] = success.any(dim=1)[landed]

        self.active[touchdown_active] = False
        self.mode[touchdown_active] = 0
        self.previous_contacts.copy_(contacts)

    def component(self, mode: str) -> torch.Tensor:
        self.update()
        return self.components[:, FEATURE_NAME_TO_ID[mode] - 1]

    def debug_description(self, env_id: int = 0) -> str:
        feature_id = int(self.current_feature[env_id])
        return (
            f"terrain={FEATURE_ID_TO_NAME[feature_id]} "
            f"landing={float(self.current_landing_min[env_id]):.2f}.."
            f"{float(self.current_landing_max[env_id]):.2f}m "
            f"last_step={float(self.last_actual_step[env_id]):.2f}/"
            f"{float(self.last_required_step[env_id]):.2f}m "
            f"success={bool(self.last_success[env_id])}"
        )


def get_fairy96_foot_placement_planner(env, **kwargs) -> Fairy96FootPlacementPlanner:
    """Return one planner shared by the three separately logged reward terms."""
    planner = getattr(env, "_fairy96_foot_placement_planner", None)
    if planner is None:
        planner = Fairy96FootPlacementPlanner(env, **kwargs)
        env._fairy96_foot_placement_planner = planner
    return planner
