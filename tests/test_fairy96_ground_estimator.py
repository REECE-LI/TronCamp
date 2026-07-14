import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch


MODULE = Path(__file__).resolve().parents[1] / (
    "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/fairy96_ground.py"
)
spec = importlib.util.spec_from_file_location("fairy96_ground", MODULE)
fairy96_ground = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fairy96_ground)


def _fake_env(num_envs=2):
    hits = torch.full((num_envs, 96 * 360, 3), float("nan"))
    sensor = SimpleNamespace(data=SimpleNamespace(ray_hits_w=hits), cfg=SimpleNamespace(update_period=0.1))
    return SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        step_dt=0.02,
        common_step_counter=0,
        scene=SimpleNamespace(sensors={"height_scanner": sensor}),
    )


def test_temporal_cache_reuses_world_points_after_robot_moves():
    env = _fake_env()
    estimator = fairy96_ground.Fairy96GroundEstimator(env, "height_scanner", cache_frames=2)
    hits = env.scene.sensors["height_scanner"].data.ray_hits_w
    hits[:, estimator.sample_indices, 0] = 3.3
    hits[:, estimator.sample_indices, 1] = 0.0
    hits[:, estimator.sample_indices, 2] = torch.tensor([0.0, 0.4])[:, None]
    estimator.update()

    height, cached = estimator.query(
        torch.tensor([[3.3, 0.0], [3.3, 0.0]]),
        torch.tensor([0.0, 0.4]),
        radius=0.3,
    )

    assert torch.equal(cached.squeeze(1), torch.tensor([True, True]))
    assert torch.allclose(height.squeeze(1), torch.tensor([0.0, 0.4]))
    assert estimator.points_w.shape == (2, 36, 3)


def test_reset_clears_only_selected_environment_and_fallback_stays_finite():
    env = _fake_env()
    estimator = fairy96_ground.Fairy96GroundEstimator(env, "height_scanner", cache_frames=2)
    hits = env.scene.sensors["height_scanner"].data.ray_hits_w
    hits[:, estimator.sample_indices] = torch.tensor([3.3, 0.0, 0.0])
    estimator.update()
    estimator.reset(torch.tensor([0]))
    hits[:] = float("nan")

    height, cached = estimator.query(
        torch.tensor([[3.3, 0.0], [3.3, 0.0]]),
        torch.tensor([0.2, 0.2]),
        radius=0.3,
    )

    assert not cached[0, 0]
    assert cached[1, 0]
    assert torch.isfinite(height).all()
    assert height[0, 0] == 0.2


def test_spatial_query_selects_the_nearest_step_surface():
    env = _fake_env(num_envs=1)
    estimator = fairy96_ground.Fairy96GroundEstimator(env, "height_scanner", cache_frames=2)
    estimator.points_w[0, :4] = torch.tensor(
        [[-0.10, 0.0, 0.0], [-0.08, 0.0, 0.0], [0.30, 0.0, 0.4], [0.32, 0.0, 0.4]]
    )
    estimator._last_update_step = 0

    height, cached = estimator.query(
        torch.tensor([[[-0.1, 0.0], [0.31, 0.0]]]),
        torch.tensor([[0.0, 0.4]]),
        radius=0.12,
        nearest_k=2,
    )

    assert torch.equal(cached, torch.tensor([[True, True]]))
    assert torch.allclose(height, torch.tensor([[0.0, 0.4]]))
