"""Temporal local-ground estimation from the policy's Fairy96 LiDAR."""

from __future__ import annotations

import torch


class Fairy96GroundEstimator:
    """Keep sparse downward Fairy96 hits in world coordinates and query local ground."""

    def __init__(
        self,
        env,
        sensor_name: str,
        cache_frames: int = 80,
        channels: int = 96,
        horizontal_points: int = 360,
        downward_channels: int = 3,
        forward_azimuth_deg: float = 10.0,
        azimuth_samples: int = 6,
    ):
        self.env = env
        self.sensor = env.scene.sensors[sensor_name]
        self.cache_frames = int(cache_frames)
        self.points_per_frame = int(downward_channels * azimuth_samples)
        self.capacity = self.cache_frames * self.points_per_frame
        self.points_w = torch.full((env.num_envs, self.capacity, 3), float("nan"), device=env.device)
        self._write_frame = 0
        self._last_update_step = -1

        azimuths = torch.linspace(-forward_azimuth_deg, forward_azimuth_deg, azimuth_samples)
        horizontal_indices = torch.round(azimuths + horizontal_points / 2).to(dtype=torch.long)
        channel_indices = torch.arange(downward_channels, dtype=torch.long)
        self.sample_indices = (
            channel_indices[:, None] * horizontal_points + horizontal_indices[None, :]
        ).reshape(-1).to(env.device)
        if channels * horizontal_points <= int(self.sample_indices.max()):
            raise ValueError("Fairy96 sparse sample indices exceed the configured scan shape.")

        sensor_period = float(getattr(self.sensor.cfg, "update_period", env.step_dt))
        self.update_stride = max(1, round(sensor_period / float(env.step_dt)))

    def reset(self, env_ids=None):
        """Discard points belonging to reset environments."""
        resolved_env_ids = slice(None) if env_ids is None else env_ids
        self.points_w[resolved_env_ids] = float("nan")

    def selected_current_hits(self) -> torch.Tensor:
        """Return the sparse lowest-channel, forward-facing hits from the current scan."""
        hits = self.sensor.data.ray_hits_w
        if hits.shape[1] <= int(self.sample_indices.max()):
            raise RuntimeError(
                f"Fairy96 scan has {hits.shape[1]} rays, but sparse ground sampling expects "
                f"at least {int(self.sample_indices.max()) + 1}."
            )
        return hits.index_select(1, self.sample_indices)

    def update(self):
        """Insert one sparse frame at the Fairy96 sensor cadence."""
        step = int(self.env.common_step_counter)
        if self._last_update_step >= 0 and step - self._last_update_step < self.update_stride:
            return

        hits = self.selected_current_hits().clone()
        hits[~torch.isfinite(hits).all(dim=-1)] = float("nan")
        start = self._write_frame * self.points_per_frame
        self.points_w[:, start : start + self.points_per_frame] = hits
        self._write_frame = (self._write_frame + 1) % self.cache_frames
        self._last_update_step = step

    def current_ground_fallback(self, predicted_ground: torch.Tensor, nearest_k: int) -> torch.Tensor:
        """Estimate ground from current sparse hits closest to the expected ground elevation."""
        current_z = self.selected_current_hits()[..., 2]
        valid = torch.isfinite(current_z)
        error = torch.abs(current_z[:, None, :] - predicted_ground[..., None]).masked_fill(
            ~valid[:, None, :], float("inf")
        )
        k = min(int(nearest_k), current_z.shape[1])
        nearest = torch.topk(error, k=k, dim=-1, largest=False).indices
        values = current_z[:, None, :].expand(-1, predicted_ground.shape[1], -1).gather(-1, nearest)
        selected_valid = torch.isfinite(error.gather(-1, nearest))
        median = torch.nanmedian(values.masked_fill(~selected_valid, float("nan")), dim=-1).values
        return torch.where(torch.isfinite(median), median, predicted_ground)

    def query(
        self,
        query_xy: torch.Tensor,
        predicted_ground: torch.Tensor,
        radius: float,
        nearest_k: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return local ground heights and whether each result came from cached nearby points."""
        self.update()
        if query_xy.ndim == 2:
            query_xy = query_xy.unsqueeze(1)
        if predicted_ground.ndim == 1:
            predicted_ground = predicted_ground.unsqueeze(1)

        valid_points = torch.isfinite(self.points_w).all(dim=-1)
        k = min(int(nearest_k), self.capacity)
        cached_heights = []
        cached_validity = []
        # Query axes one at a time.  This avoids allocating [env, query, point, xy]
        # temporaries (hundreds of MB at 4096 environments).
        for query_index in range(query_xy.shape[1]):
            delta_x = self.points_w[..., 0] - query_xy[:, query_index, 0].unsqueeze(1)
            distance_sq = delta_x.square()
            delta_y = self.points_w[..., 1] - query_xy[:, query_index, 1].unsqueeze(1)
            distance_sq.addcmul_(delta_y, delta_y)
            distance_sq.masked_fill_(~valid_points, float("inf"))
            nearest_distance, nearest_indices = torch.topk(distance_sq, k=k, dim=-1, largest=False)
            cached_z = self.points_w[..., 2].gather(1, nearest_indices)
            local_mask = torch.isfinite(nearest_distance) & (nearest_distance <= radius * radius)
            cached_heights.append(
                torch.nanmedian(cached_z.masked_fill(~local_mask, float("nan")), dim=-1).values
            )
            cached_validity.append(local_mask.any(dim=-1))

        cached_median = torch.stack(cached_heights, dim=1)
        has_local_points = torch.stack(cached_validity, dim=1)

        fallback = self.current_ground_fallback(predicted_ground, nearest_k=k)
        height = torch.where(has_local_points, cached_median, fallback)
        return height, has_local_points


def get_fairy96_ground_estimator(env, sensor_name: str, **kwargs) -> Fairy96GroundEstimator:
    """Return the shared estimator for a sensor, rejecting incompatible cache settings."""
    registry = getattr(env, "_fairy96_ground_estimators", None)
    if registry is None:
        registry = {}
        env._fairy96_ground_estimators = registry

    signature = tuple(sorted(kwargs.items()))
    entry = registry.get(sensor_name)
    if entry is None:
        estimator = Fairy96GroundEstimator(env, sensor_name, **kwargs)
        registry[sensor_name] = (signature, estimator)
        return estimator
    if entry[0] != signature:
        raise ValueError(f"Fairy96 estimator '{sensor_name}' was requested with inconsistent cache settings.")
    return entry[1]
