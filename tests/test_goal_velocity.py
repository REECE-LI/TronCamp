import importlib.util
import math
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = (
    REPO_ROOT
    / "exts/bipedal_locomotion/bipedal_locomotion/utils/goal_velocity.py"
)
SPEC = importlib.util.spec_from_file_location("goal_velocity", MODULE_PATH)
goal_velocity = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(goal_velocity)


def _yaw_quaternion(yaw: float) -> torch.Tensor:
    return torch.tensor([[math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]])


def test_goal_pd_drives_forward_when_aligned():
    command = goal_velocity.goal_velocity_pd_command(
        torch.tensor([[0.0, 0.0, 1.0]]),
        _yaw_quaternion(0.0),
        torch.zeros(1, 3),
        torch.tensor([[10.0, 0.0]]),
    )

    assert torch.allclose(command, torch.tensor([[0.6, 0.0, 0.0]]), atol=1.0e-6)


def test_goal_pd_steers_against_heading_and_yaw_rate_error():
    command = goal_velocity.goal_velocity_pd_command(
        torch.tensor([[0.0, 0.0, 1.0]]),
        _yaw_quaternion(0.2),
        torch.tensor([[0.0, 0.0, 0.1]]),
        torch.tensor([[10.0, 0.0]]),
    )

    assert 0.0 < command[0, 0] < 0.6
    assert command[0, 2] < 0.0


def test_goal_pd_stops_at_finish():
    command = goal_velocity.goal_velocity_pd_command(
        torch.tensor([[9.8, 0.0, 1.0]]),
        _yaw_quaternion(0.4),
        torch.tensor([[0.0, 0.0, 0.2]]),
        torch.tensor([[10.0, 0.0]]),
        stop_radius=0.5,
    )

    assert torch.equal(command, torch.zeros_like(command))


def test_goal_pd_accepts_per_environment_forward_speed():
    command = goal_velocity.goal_velocity_pd_command(
        torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        _yaw_quaternion(0.0).repeat(2, 1),
        torch.zeros(2, 3),
        torch.tensor([[10.0, 0.0], [10.0, 0.0]]),
        forward_speed=torch.tensor([0.2, 0.8]),
    )

    assert torch.allclose(command[:, 0], torch.tensor([0.2, 0.8]))


def test_finish_zone_uses_inclusive_x_range_and_ignores_y():
    root_pos_w = torch.tensor(
        [[94.0, 100.0, 1.0], [99.0, -100.0, 1.0], [93.99, 0.0, 1.0], [99.01, 0.0, 1.0]]
    )
    finish_x_range_w = torch.tensor([[94.0, 99.0]]).repeat(4, 1)

    reached = goal_velocity.x_in_finish_range(root_pos_w, finish_x_range_w)

    assert torch.equal(reached, torch.tensor([True, True, False, False]))


def test_finish_corridor_requires_valid_lateral_position():
    root_pos_w = torch.tensor(
        [[94.0, 1.5, 1.0], [99.0, -1.5, 1.0], [96.0, 1.51, 1.0], [93.99, 0.0, 1.0]]
    )
    finish_x_range_w = torch.tensor([[94.0, 99.0]]).repeat(4, 1)

    reached = goal_velocity.in_finish_corridor(
        root_pos_w,
        finish_x_range_w,
        centerline_y=torch.zeros(4),
        half_width=1.5,
    )

    assert torch.equal(reached, torch.tensor([True, True, False, False]))
