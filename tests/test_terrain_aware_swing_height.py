import importlib.util
import ast
from pathlib import Path

import torch


MODULE = Path(__file__).resolve().parents[1] / (
    "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/terrain_aware.py"
)
spec = importlib.util.spec_from_file_location("terrain_aware", MODULE)
terrain_aware = importlib.util.module_from_spec(spec)
spec.loader.exec_module(terrain_aware)


def _masked_median():
    rewards = Path(__file__).resolve().parents[1] / (
        "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/rewards.py"
    )
    module = ast.parse(rewards.read_text())
    reward_class = next(
        node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "TerrainAwareSwingHeightReward"
    )
    method = next(node for node in reward_class.body if isinstance(node, ast.FunctionDef) and node.name == "masked_median")
    method.decorator_list = []
    extracted_module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    namespace = {"torch": torch}
    exec(compile(extracted_module, str(rewards), "exec"), namespace)
    return namespace["masked_median"]


def test_swing_height_target_is_flat_in_deadband_and_clamped_on_slopes():
    targets = terrain_aware.terrain_aware_swing_height_target(
        torch.tensor([-0.20, -0.02, 0.00, 0.02, 0.15, 0.40]),
        nominal_height=0.30,
        min_height=0.18,
        max_height=0.45,
        deadband=0.02,
    )

    assert torch.allclose(targets, torch.tensor([0.18, 0.30, 0.30, 0.30, 0.45, 0.45]))


def test_sparse_event_reward_cancels_reward_manager_dt_scaling():
    event_reward = torch.tensor([1.0, -0.5, 0.0])

    reward_rate = terrain_aware.sparse_event_reward_rate(event_reward, step_dt=0.02)

    torch.testing.assert_close(reward_rate * 0.02, event_reward)


def test_sparse_event_reward_rejects_non_positive_step_dt():
    try:
        terrain_aware.sparse_event_reward_rate(torch.ones(1), step_dt=0.0)
    except ValueError as error:
        assert "step_dt must be positive" in str(error)
    else:
        raise AssertionError("expected non-positive step_dt to be rejected")


def test_feature_encounter_rearms_only_after_consecutive_clear_updates():
    consumed = torch.tensor([[False, False, True]])
    clear_updates = torch.zeros(1, 3, dtype=torch.long)

    consumed, clear_updates = terrain_aware.update_feature_encounter_gate(
        consumed, clear_updates, torch.tensor([terrain_aware.TERRAIN_FEATURE_UP_PLATFORM]), 3
    )
    assert consumed[0, 2]
    assert clear_updates[0, 2] == 0
    assert not terrain_aware.feature_encounter_available(
        consumed, torch.tensor([terrain_aware.TERRAIN_FEATURE_UP_PLATFORM])
    ).item()

    for expected_clear_count in (1, 2):
        consumed, clear_updates = terrain_aware.update_feature_encounter_gate(
            consumed, clear_updates, torch.tensor([terrain_aware.TERRAIN_FEATURE_FLAT]), 3
        )
        assert consumed[0, 2]
        assert clear_updates[0, 2] == expected_clear_count

    consumed, clear_updates = terrain_aware.update_feature_encounter_gate(
        consumed, clear_updates, torch.tensor([terrain_aware.TERRAIN_FEATURE_FLAT]), 3
    )
    assert not consumed[0, 2]
    assert terrain_aware.feature_encounter_available(
        consumed, torch.tensor([terrain_aware.TERRAIN_FEATURE_UP_PLATFORM])
    ).item()


def test_backward_foot_velocity_penalty_only_applies_during_swing():
    penalty = terrain_aware.masked_backward_foot_velocity_l2(
        foot_velocity_w=torch.tensor(
            [
                [[0.3, 0.0, 0.0], [-0.5, 0.0, 0.0]],
                [[0.0, -0.6, 0.0], [0.0, 0.2, 0.0]],
            ]
        ),
        forward_xy=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        swing_mask=torch.tensor([[True, True], [True, False]]),
        backward_tolerance=0.1,
    )

    torch.testing.assert_close(penalty, torch.tensor([0.08, 0.25]))


def test_forward_height_profile_classifies_gully_stair_and_platform():
    distances = torch.arange(1, 9, dtype=torch.float32) * 0.15
    heights = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, -0.3, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, -0.15, -0.15, -0.30, -0.30, -0.30, -0.30, -0.30],
            [0.0, 0.30, 0.30, 0.30, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    valid = torch.ones_like(heights, dtype=torch.bool)

    feature, landing_min, landing_max = terrain_aware.classify_forward_height_profile(
        heights, valid, distances, torch.zeros(4)
    )

    assert torch.equal(
        feature,
        torch.tensor(
            [
                terrain_aware.TERRAIN_FEATURE_FLAT,
                terrain_aware.TERRAIN_FEATURE_GULLY,
                terrain_aware.TERRAIN_FEATURE_DOWN_STAIR,
                terrain_aware.TERRAIN_FEATURE_UP_PLATFORM,
            ]
        ),
    )
    torch.testing.assert_close(landing_min, torch.tensor([0.0, 0.68, 0.25, 0.35]))
    torch.testing.assert_close(landing_max, torch.tensor([0.0, 0.86, 0.42, 0.55]))


def test_forward_height_profile_ignores_invalid_or_isolated_hits():
    distances = torch.arange(1, 9, dtype=torch.float32) * 0.15
    heights = torch.tensor([[0.0, 0.3, 0.0, -0.2, 0.0, 0.0, 0.0, 0.0]])
    valid = torch.tensor([[True, True, False, True, False, False, False, False]])

    feature, landing_min, landing_max = terrain_aware.classify_forward_height_profile(
        heights, valid, distances, torch.zeros(1)
    )

    assert feature.item() == terrain_aware.TERRAIN_FEATURE_FLAT
    assert landing_min.item() == 0.0
    assert landing_max.item() == 0.0


def test_relative_com_height_soft_limit_only_penalizes_excess_height():
    penalty = terrain_aware.relative_com_height_excess_l2(
        moving_height=torch.tensor([0.50, 0.65, 0.75, 1.00]),
        reference_height=torch.zeros(4),
        max_relative_height=0.65,
    )

    torch.testing.assert_close(penalty, torch.tensor([0.0, 0.0, 0.01, 0.1225]))


def test_terrain_aware_reward_uses_temporal_ground_queries_and_swing_phase_only():
    rewards = Path(__file__).resolve().parents[1] / (
        "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/rewards.py"
    )
    source = rewards.read_text()

    assert "class TerrainAwareSwingHeightReward(ManagerTermBase):" in source
    assert "get_fairy96_ground_estimator" in source
    assert "terrain_aware_swing_height_target" in source
    assert "swing_mask" in source
    assert "local_ground_height" in source
    assert "heading_quat[:, None, :].expand(-1, feet_pos_w.shape[1], -1)" in source
    assert "landing_ground_height - local_ground_height" in source


def test_foot_placement_planner_latches_targets_and_rewards_touchdown():
    planner = Path(__file__).resolve().parents[1] / (
        "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/terrain_foot_placement.py"
    )
    source = planner.read_text()

    assert "first_air = self.previous_contacts & ~contacts" in source
    assert "first_contact = ~self.previous_contacts & contacts" in source
    assert "self.liftoff_xy[latch, foot_index]" in source
    assert "self.target_min[latch, foot_index]" in source
    assert "self.previous_error - error" in source
    assert "progress >= self.target_min" in source
    assert "progress <= self.target_max" in source
    assert "~self.active.any(dim=1)" in source
    assert "self.encounter_consumed[completed, component_index] = True" in source


def test_terrain_aware_reward_call_accepts_captured_reward_params():
    rewards = Path(__file__).resolve().parents[1] / (
        "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/rewards.py"
    )
    module = ast.parse(rewards.read_text())
    reward_class = next(
        node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "TerrainAwareSwingHeightReward"
    )
    call_method = next(node for node in reward_class.body if isinstance(node, ast.FunctionDef) and node.name == "__call__")

    assert [argument.arg for argument in call_method.args.args] == [
        "self",
        "env",
        "sensor_cfg",
        "asset_cfg",
        "command_name",
        "nominal_height",
        "min_height",
        "max_height",
        "deadband",
        "height_sigma",
        "base_target_height",
        "query_radius",
        "landing_distance",
        "nearest_k",
        "cache_frames",
        "channels",
        "horizontal_points",
        "downward_channels",
        "forward_azimuth_deg",
        "azimuth_samples",
    ]
    assert call_method.args.kwarg is None


def test_masked_median_uses_only_sparse_selected_hits():
    result = _masked_median()(
        torch.tensor([[10.0, 1000.0, 20.0, -999.0, 30.0]]),
        torch.tensor([[True, False, True, False, True]]),
        torch.tensor([0.0]),
    )

    assert torch.equal(result, torch.tensor([20.0]))


def test_masked_median_uses_fallback_for_empty_patch():
    result = _masked_median()(
        torch.tensor([[10.0, 20.0, 30.0]]),
        torch.tensor([[False, False, False]]),
        torch.tensor([7.0]),
    )

    assert torch.equal(result, torch.tensor([7.0]))


def test_masked_median_ignores_excluded_values():
    masked_median = _masked_median()
    mask = torch.tensor([[True, False, True, False, True]])
    fallback = torch.tensor([0.0])

    low_excluded = masked_median(torch.tensor([[10.0, -1e6, 20.0, -1e6, 30.0]]), mask, fallback)
    high_excluded = masked_median(torch.tensor([[10.0, 1e6, 20.0, 1e6, 30.0]]), mask, fallback)

    assert torch.equal(low_excluded, high_excluded)
    assert torch.equal(low_excluded, torch.tensor([20.0]))


def test_curriculum_masks_ignore_spawn_offset_and_invalid_baselines():
    move_up, move_down = terrain_aware.terrain_level_move_masks(
        distance=torch.tensor([20.0, 3.9, 4.0, 0.0, 20.0]),
        valid_start=torch.tensor([True, True, True, True, False]),
        goal_reached=torch.tensor([True, False, False, False, True]),
        expected_distance=torch.tensor([20.0, 8.0, 8.0, 0.0, 20.0]),
        sampled_standing=torch.tensor([False, False, False, True, False]),
        downgrade_fraction=0.5,
    )

    assert torch.equal(move_up, torch.tensor([True, False, False, False, False]))
    assert torch.equal(move_down, torch.tensor([False, True, False, False, False]))
