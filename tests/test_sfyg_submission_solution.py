import importlib.util
from pathlib import Path

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SOLUTION_PATH = REPO_ROOT / "solution_dir/solution.py"
BUILD_POLICY_PATH = REPO_ROOT / "solution_dir/build_policy.py"


@pytest.fixture
def solution_module():
    if not SOLUTION_PATH.is_file():
        pytest.skip("solution_dir/solution.py does not exist yet")
    spec = importlib.util.spec_from_file_location("sfyg_submission_solution", SOLUTION_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def build_policy_module():
    if not BUILD_POLICY_PATH.is_file():
        pytest.skip("solution_dir/build_policy.py does not exist yet")
    spec = importlib.util.spec_from_file_location("sfyg_build_policy", BUILD_POLICY_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_solution_module_exists():
    assert SOLUTION_PATH.is_file(), "solution_dir/solution.py must exist"


def test_policy_builder_exists():
    assert BUILD_POLICY_PATH.is_file(), "solution_dir/build_policy.py must exist"


def test_policy_frame_matches_training_observation_layout(solution_module):
    proprio = torch.arange(66, dtype=torch.float32).unsqueeze(0)

    frame = solution_module._build_policy_frame(proprio, step_count=0)

    expected = torch.cat(
        (
            proprio[:, 3:6] * 0.25,
            proprio[:, 9:12],
            proprio[:, 12:28],
            proprio[:, 30:46] * 0.05,
            proprio[:, 48:64],
            torch.tensor([[0.0, 1.0]]),
            torch.tensor([[0.8, 0.5, 0.5, 0.3]]),
        ),
        dim=-1,
    )
    torch.testing.assert_close(frame, expected)
    assert frame.shape == (1, 60)


def test_lidar_is_resampled_to_training_layout(solution_module):
    channels = torch.arange(96, dtype=torch.float32).view(1, 96, 1) / 100.0
    azimuths = torch.arange(360, dtype=torch.float32).view(1, 1, 360) / 1000.0
    extero = (channels + azimuths).reshape(1, -1)

    compact = solution_module._compact_lidar(extero)

    source_angles = torch.linspace(-16.0, 16.0, 96)
    target_angles = torch.linspace(-16.0, -5.0, 16)
    vertical_indices = torch.argmin(torch.abs(target_angles[:, None] - source_angles[None, :]), dim=1)
    horizontal_indices = torch.arange(90, 270, 5)
    expected = (channels[:, vertical_indices] + azimuths[:, :, horizontal_indices]).reshape(1, 576)
    torch.testing.assert_close(compact, expected)


def test_lidar_non_finite_values_are_sanitized(solution_module):
    extero = torch.zeros(1, 96 * 360)
    selected_raw_indices = [
        solution_module._VERTICAL_INDICES[0] * 360 + solution_module._HORIZONTAL_INDICES[index]
        for index in range(3)
    ]
    extero[0, selected_raw_indices[0]] = float("nan")
    extero[0, selected_raw_indices[1]] = float("inf")
    extero[0, selected_raw_indices[2]] = float("-inf")

    compact = solution_module._compact_lidar(extero)

    assert torch.isfinite(compact).all()
    torch.testing.assert_close(compact[0, :3], torch.tensor([0.0, 2.0, -2.0]))


def test_velocity_commands_are_capped_at_training_limits(solution_module):
    proprio = torch.zeros(3, 66)
    proprio[:, 6:9] = torch.tensor(
        [
            [0.6, 0.0, 0.2],
            [1.2, 0.1, -0.9],
            [-0.2, -0.1, 0.8],
        ]
    )

    commands = solution_module._policy_commands(proprio)

    torch.testing.assert_close(
        commands,
        torch.tensor(
            [
                [0.6, 0.0, 0.2],
                [0.8, 0.1, -0.6],
                [-0.2, -0.1, 0.6],
            ]
        ),
    )
    # Command extraction must not mutate the evaluator observation tensor.
    assert proprio[1, 6].item() == pytest.approx(1.2)


def test_non_finite_commands_are_replaced_with_zero(solution_module):
    proprio = torch.zeros(1, 66)
    proprio[0, 6:9] = torch.tensor([float("nan"), float("inf"), float("-inf")])

    commands = solution_module._policy_commands(proprio)

    torch.testing.assert_close(commands, torch.zeros(1, 3))


def test_solution_maps_composite_policy_output_to_official_actions(solution_module, tmp_path, monkeypatch):
    class DummyPolicy(torch.nn.Module):
        def forward(self, history, policy_obs, commands):
            return policy_obs[:, 6:22]

    policy_path = tmp_path / "policy.pt"
    traced = torch.jit.trace(
        DummyPolicy(),
        (torch.zeros(1, 600), torch.zeros(1, 636), torch.zeros(1, 3)),
    )
    traced.save(str(policy_path))
    monkeypatch.setattr(solution_module, "POLICY_PATH", str(policy_path))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    solution = solution_module.AlgSolution()
    proprio = torch.zeros(1, 66)
    proprio[:, 12:28] = torch.arange(16)
    obs = {"proprio": proprio, "extero": torch.zeros(1, 96 * 360)}

    result = solution.predicts(obs, current_score=0.0)

    assert result["giveup"] is False
    assert result["action"] == [float(value) for value in range(16)] + [0.0, 0.0]
    assert solution.get_action_spec() == {
        "leg": {"mode": "position", "scale": 0.25},
        "arm": {
            "mode": "position",
            "scale": 0.15,
            "stiffness": [80.0] * 6 + [800.0] * 2,
            "damping": [8.0] * 6 + [40.0] * 2,
        },
    }


def test_solution_sanitizes_and_clamps_unsafe_policy_actions(solution_module, tmp_path, monkeypatch):
    class UnsafePolicy(torch.nn.Module):
        def forward(self, history, policy_obs, commands):
            output = torch.zeros(history.shape[0], 16)
            output[:, :5] = torch.tensor([float("nan"), float("inf"), float("-inf"), 90.0, -90.0])
            return output

    policy_path = tmp_path / "policy.pt"
    torch.jit.trace(
        UnsafePolicy(),
        (torch.zeros(1, 600), torch.zeros(1, 636), torch.zeros(1, 3)),
    ).save(str(policy_path))
    monkeypatch.setattr(solution_module, "POLICY_PATH", str(policy_path))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    solution = solution_module.AlgSolution()
    obs = {
        "proprio": torch.zeros(1, 66),
        "extero": torch.zeros(1, 96 * 360),
    }

    result = solution.predicts(obs, current_score=0.0)

    assert result["action"][:5] == [0.0, 0.0, 0.0, 80.0, -80.0]
    assert all(torch.isfinite(torch.tensor(result["action"])))


def test_reset_clears_history_and_gait_phase(solution_module, tmp_path, monkeypatch):
    class ZeroPolicy(torch.nn.Module):
        def forward(self, history, policy_obs, commands):
            return torch.zeros(history.shape[0], 16)

    policy_path = tmp_path / "policy.pt"
    traced = torch.jit.trace(
        ZeroPolicy(),
        (torch.zeros(1, 600), torch.zeros(1, 636), torch.zeros(1, 3)),
    )
    traced.save(str(policy_path))
    monkeypatch.setattr(solution_module, "POLICY_PATH", str(policy_path))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    solution = solution_module.AlgSolution()
    obs = {"proprio": torch.zeros(1, 66), "extero": torch.zeros(1, 96 * 360)}
    solution.predicts(obs, current_score=0.0)

    solution.reset()

    assert solution._step_count == 0
    assert solution._history is None


def test_history_matches_isaac_lab_oldest_to_newest_order(solution_module, tmp_path, monkeypatch):
    class ZeroPolicy(torch.nn.Module):
        def forward(self, history, policy_obs, commands):
            return torch.zeros(history.shape[0], 16)

    policy_path = tmp_path / "policy.pt"
    torch.jit.trace(
        ZeroPolicy(),
        (torch.zeros(1, 600), torch.zeros(1, 636), torch.zeros(1, 3)),
    ).save(str(policy_path))
    monkeypatch.setattr(solution_module, "POLICY_PATH", str(policy_path))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    solution = solution_module.AlgSolution()
    first = torch.zeros(1, 60)
    second = torch.ones(1, 60)

    initial_history = solution._append_history(first).reshape(1, 10, 60)
    rolled_history = solution._append_history(second).reshape(1, 10, 60)

    torch.testing.assert_close(initial_history, first.unsqueeze(1).repeat(1, 10, 1))
    torch.testing.assert_close(rolled_history[:, :9], first.unsqueeze(1).repeat(1, 9, 1))
    torch.testing.assert_close(rolled_history[:, 9], second)


def test_missing_policy_fails_loudly(solution_module, tmp_path, monkeypatch):
    monkeypatch.setattr(solution_module, "POLICY_PATH", str(tmp_path / "missing.pt"))
    with pytest.raises(FileNotFoundError, match="policy checkpoint"):
        solution_module.AlgSolution()


def test_policy_builder_combines_encoder_and_actor(build_policy_module, tmp_path):
    class DummyEncoder(torch.nn.Module):
        def forward(self, history):
            return history[:, :3]

    class DummyActor(torch.nn.Module):
        def forward(self, actor_input):
            return actor_input[:, :16]

    encoder_path = tmp_path / "encoder.pt"
    actor_path = tmp_path / "actor.pt"
    output_path = tmp_path / "policy.pt"
    torch.jit.trace(DummyEncoder(), torch.zeros(1, 600)).save(str(encoder_path))
    torch.jit.trace(DummyActor(), torch.zeros(1, 642)).save(str(actor_path))

    build_policy_module.build_policy(actor_path, encoder_path, output_path)

    composite = torch.jit.load(str(output_path))
    history = torch.linspace(-1.0, 1.0, 600).unsqueeze(0)
    policy_obs = torch.linspace(-1.0, 1.0, 636).unsqueeze(0)
    commands = torch.tensor([[0.5, 0.0, -0.3]])
    output = composite(history, policy_obs, commands)
    expected_input = torch.cat((history[:, :3], policy_obs, commands), dim=-1)
    torch.testing.assert_close(output, expected_input[:, :16])


def test_composite_policy_caps_velocity_commands(build_policy_module, tmp_path):
    class ZeroEncoder(torch.nn.Module):
        def forward(self, history):
            return torch.zeros(history.shape[0], 3)

    class CommandActor(torch.nn.Module):
        def forward(self, actor_input):
            output = torch.zeros(actor_input.shape[0], 16)
            output[:, :3] = actor_input[:, -3:]
            return output

    encoder_path = tmp_path / "encoder.pt"
    actor_path = tmp_path / "actor.pt"
    output_path = tmp_path / "policy.pt"
    torch.jit.trace(ZeroEncoder(), torch.zeros(1, 600)).save(str(encoder_path))
    torch.jit.trace(CommandActor(), torch.zeros(1, 642)).save(str(actor_path))
    build_policy_module.build_policy(actor_path, encoder_path, output_path)

    composite = torch.jit.load(str(output_path))
    output = composite(
        torch.zeros(1, 600),
        torch.zeros(1, 636),
        torch.tensor([[1.2, 0.1, -0.9]]),
    )
    torch.testing.assert_close(output[:, :3], torch.tensor([[0.8, 0.1, -0.6]]))


def test_composite_policy_sanitizes_inputs_and_actions(build_policy_module):
    class ZeroEncoder(torch.nn.Module):
        def forward(self, history):
            return history[:, :3]

    class UnsafeActor(torch.nn.Module):
        def forward(self, actor_input):
            output = torch.zeros(actor_input.shape[0], 16)
            output[:, :5] = torch.tensor([float("nan"), float("inf"), float("-inf"), 90.0, -90.0])
            return output

    composite = build_policy_module.CompositePolicy(UnsafeActor(), ZeroEncoder())
    output = composite(
        torch.full((1, 600), float("nan")),
        torch.full((1, 636), float("inf")),
        torch.tensor([[float("nan"), float("inf"), float("-inf")]]),
    )

    assert torch.isfinite(output).all()
    torch.testing.assert_close(output[0, :5], torch.tensor([0.0, 0.0, 0.0, 80.0, -80.0]))
