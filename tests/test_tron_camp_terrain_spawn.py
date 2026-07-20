from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
EVENTS = REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/events.py"
REWARDS = REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/rewards.py"
CURRICULUMS = REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/curriculums.py"
SFYG_CFG = REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/robots/limx_solefoot_yg_tron2a_env_cfg.py"
MIXED_TERRAIN = REPO_ROOT / "training_terrain/mixed_terrain.py"
TERRAIN_BASE = REPO_ROOT / "training_terrain/terrain_base.py"
TRON_TERRAIN = REPO_ROOT / "training_terrain/tron_camp_training_terrain.py"
GOAL_COMMAND = REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/commands/goal_velocity_command.py"
PLAY = REPO_ROOT / "scripts/rsl_rl/play.py"


def test_tron_camp_mixed_terrain_uses_ordered_difficulty_curriculum():
    source = MIXED_TERRAIN.read_text()
    generator_block = source.split("terrain_generator=TerrainGeneratorCfg(", 1)[1]
    generator_block = generator_block.split("),\n        max_init_terrain_level", 1)[0]

    assert "curriculum=True" in generator_block
    assert "difficulty_range=(0.0, 1.0)" in generator_block


def test_training_terrain_records_each_generated_finish_for_play_pd():
    source = TERRAIN_BASE.read_text()

    assert "self.terrain_goal_offsets" in source
    assert "self.terrain_finish_x_ranges" in source
    assert 'getattr(sub_terrain_cfg, "finish_zone_length", 1.0)' in source
    assert "finish_x_max - finish_zone_length" in source


def test_default_track_keeps_full_layout_and_tron_preset_compresses_flat_sections():
    source = MIXED_TERRAIN.read_text()
    tron_source = TRON_TERRAIN.read_text()

    assert "track_length: float = 107.0" in source
    assert "s1_flat_length: float = 20.0" in source
    assert "s2_up_slope_length: float = 15.0" in source
    assert "s3_down_slope_length: float = 15.0" in source
    assert "s4_transition_length: float = 6.0" in source
    assert "s5_up_stairs_length: float = 10.0" in source
    assert "s6_down_stairs_length: float = 10.0" in source
    assert "s7_flat_length: float = 10.0" in source
    assert "s8_platform_length: float = 17.0" in source
    assert "finish_zone_length: float = 4.0" in source
    assert "slope_angle_deg_range: tuple = (10.0, 15.0)" in source
    assert "n_stairs_range: tuple = (6, 10)" in source
    assert "step_height_range: tuple = (0.10, 0.20)" in source
    assert "step_width_range: tuple = (0.28, 0.34)" in source
    assert "platform_height_ranges: tuple = ((0.15, 0.25), (0.25, 0.35), (0.35, 0.45))" in source
    assert "rng.dirichlet(np.ones(gap_count))" in source
    assert "rng.shuffle" not in source
    assert "_track.s1_flat_length = 12.0" in tron_source
    assert "_track.s4_transition_length = 4.0" in tron_source
    assert "_track.s7_flat_length = 6.0" in tron_source
    assert "_track.track_length = 93.0" in tron_source
    assert "cell_length=98.0" in tron_source
    assert "track.track_length = cell_length" not in source
    assert "if cell_length < track.track_length" in source


def test_training_and_play_require_finish_inside_scored_corridor():
    command_source = GOAL_COMMAND.read_text()
    play_source = PLAY.read_text()

    assert "self._finish_x_ranges" in command_source
    assert "in_finish_corridor(" in command_source
    assert "in_finish_corridor(" in play_source
    assert "half_width=1.5" in command_source
    assert "half_width=1.5" in play_source


def test_tron_camp_matches_scored_corridor_width_and_constraints():
    terrain_source = TRON_TERRAIN.read_text()
    rewards_source = REWARDS.read_text()
    cfg_source = SFYG_CFG.read_text()
    terminations_source = (
        REPO_ROOT
        / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/terminations.py"
    ).read_text()
    task_helper = cfg_source.split("def _configure_tron_camp_task", 1)[1]
    task_helper = task_helper.split("def _set_joint_obs_terms_to_controlled_joints", 1)[0]

    assert "TRACK_WIDTH = 3.0" in terrain_source
    assert "def lateral_corridor_deviation_l2(" in rewards_source
    assert "def lateral_corridor_out_of_bounds(" in terminations_source
    assert "self.rewards.lateral_corridor_deviation = RewTerm(" in task_helper
    assert "weight=-2.0" in task_helper
    assert 'params={"deadband": 0.25' in task_helper
    assert "self.terminations.lateral_corridor_out_of_bounds = DoneTerm(" in task_helper
    assert 'params={"half_width": 1.5' in task_helper


def test_tron_camp_resets_root_above_raycast_terrain_height():
    events_source = EVENTS.read_text()
    cfg_source = SFYG_CFG.read_text()

    assert "def reset_root_state_on_terrain(" in events_source
    assert "raycast_mesh(" in events_source
    assert "hit_positions[:, 2] + root_states[:, 2]" in events_source
    assert 'env._terrain_episode_start_xy[env_ids] = positions[:, :2]' in events_source

    train_block = cfg_source.split("class SFYG_TRON2A_TronCampEnvCfg", 1)[1]
    train_block = train_block.split("class SFYG_TRON2A_TronCampEnvCfg_PLAY", 1)[0]
    keyboard_block = cfg_source.split("class SFYG_TRON2A_TronCampKeyboardEnvCfg_PLAY", 1)[1]
    assert "self.events.reset_robot_base.func = mdp.reset_root_state_on_terrain" in train_block
    assert 'self.events.reset_robot_base.params["pose_range"]["x"] = (45.0, 60.0)' in train_block
    assert 'self.events.reset_robot_base.params["pose_range"]["y"] = (-0.7, 0.7)' in train_block
    assert 'self.events.reset_robot_base.params["pose_range"]["yaw"] = (-math.pi / 6, math.pi / 6)' in train_block
    assert "self.events.reset_robot_base.func = mdp.reset_root_state_on_terrain" in keyboard_block


def test_tron_camp_does_not_penalize_world_frame_yaw():
    cfg_source = SFYG_CFG.read_text()
    helper = cfg_source.split("def _configure_tron_camp_task", 1)[1]
    helper = helper.split("def _set_joint_obs_terms_to_controlled_joints", 1)[0]

    assert "self.rewards.root_yaw_error" not in helper
    assert "mdp.root_yaw_error_l2" not in helper


def test_tron_camp_uses_stair_tracking_and_base_regulation_weights():
    cfg_source = SFYG_CFG.read_text()
    helper = cfg_source.split("def _configure_tron_camp_task", 1)[1]
    helper = helper.split("def _set_joint_obs_terms_to_controlled_joints", 1)[0]

    assert "self.rewards.track_lin_vel_xy.weight = 2.0" in helper
    assert "self.rewards.track_ang_vel_z.weight = 2.0" in helper
    assert "self.rewards.lin_vel_z.weight = -1.0" in helper
    assert "self.rewards.flat_orientation.weight = -2.5" in helper


def test_tron_camp_uses_terrain_relative_height_and_progress_rewards():
    rewards_source = REWARDS.read_text()
    cfg_source = SFYG_CFG.read_text()
    terrain_helper = cfg_source.split("def _enable_terrain_aware_swing_height_reward", 1)[1]
    terrain_helper = terrain_helper.split("def _configure_stair_task", 1)[0]
    task_helper = cfg_source.split("def _configure_tron_camp_task", 1)[1]
    task_helper = task_helper.split("def _set_joint_obs_terms_to_controlled_joints", 1)[0]

    assert "class Fairy96TerrainRelativeBaseHeightReward" in rewards_source
    assert "def forward_velocity_positive(" in rewards_source
    assert "def forward_velocity_overspeed_l2(" in rewards_source
    assert "def yaw_rate_overspeed_l2(" in rewards_source
    assert 'self.rewards.gait_reward.params["tracking_contacts_shaped_height"] = 0.0' in terrain_helper
    assert "mdp.Fairy96TerrainRelativeBaseHeightReward" in terrain_helper
    assert "self.rewards.forward_progress = RewTerm(" in task_helper
    assert "self.rewards.forward_overspeed = RewTerm(" in task_helper
    assert "func=mdp.forward_velocity_overspeed_l2" in task_helper
    assert '"max_speed": 0.8' in task_helper
    assert "self.rewards.yaw_rate_overspeed = RewTerm(" in task_helper
    assert "func=mdp.yaw_rate_overspeed_l2" in task_helper
    assert '"max_yaw_rate": 0.6' in task_helper
    assert '"command_name": "base_velocity"' in task_helper
    assert "self.rewards.action_smoothness.weight = -0.01" in task_helper
    assert "self.rewards.action_rate_l2.weight = -0.005" in task_helper
    assert "_enable_terrain_aware_swing_height_reward(self, max_height=0.60)" in task_helper
    assert '"profile_query_radius": 0.18' in cfg_source
    assert "self.rewards.swing_foot_backward_velocity = RewTerm(" in task_helper
    assert "func=mdp.swing_foot_backward_velocity_l2" in task_helper


def test_tron_camp_only_uses_lidar_foot_placement_rewards():
    cfg_source = SFYG_CFG.read_text()
    placement_helper = cfg_source.split("def _enable_terrain_aware_foot_placement_rewards", 1)[1]
    placement_helper = placement_helper.split("def _configure_stair_task", 1)[0]
    stair_helper = cfg_source.split("def _configure_stair_task", 1)[1]
    stair_helper = stair_helper.split("def _configure_tron_camp_task", 1)[0]
    camp_helper = cfg_source.split("def _configure_tron_camp_task", 1)[1]
    camp_helper = camp_helper.split("def _set_joint_obs_terms_to_controlled_joints", 1)[0]

    assert "mdp.TerrainAwareFootPlacementReward" in placement_helper
    assert 'params={"mode": "gully", **common_params}' in placement_helper
    assert 'params={"mode": "down_stair", **common_params}' in placement_helper
    assert 'params={"mode": "up_platform", **common_params}' in placement_helper
    assert '"rearm_clear_updates": 3' in placement_helper
    assert "weight=0.05" in placement_helper
    assert "weight=0.04" in placement_helper
    assert "_enable_terrain_aware_foot_placement_rewards(self)" not in stair_helper
    assert "_enable_terrain_aware_foot_placement_rewards(self)" in camp_helper
    assert "self.rewards.feet_air_time.weight = 0.75" in camp_helper


def test_tron_camp_play_disables_world_frame_gait_height_reward():
    cfg_source = SFYG_CFG.read_text()
    play_block = cfg_source.split("class SFYG_TRON2A_TronCampEnvCfg_PLAY", 1)[1]
    play_block = play_block.split("class SFYG_TRON2A_TronCampKeyboardEnvCfg_PLAY", 1)[0]

    assert "_configure_tron_camp_task(self)" in play_block
    assert "self.curriculum.terrain_levels = None" in play_block
    assert "self.events.reset_robot_base.func = mdp.reset_root_state_on_terrain" in play_block
    assert "self.commands.base_velocity.rel_standing_envs = 0.0" in play_block
    assert "self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.8)" in play_block
    assert "self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)" in play_block
    assert "self.commands.base_velocity.ranges.ang_vel_z = (-0.6, 0.6)" in play_block
    assert "self.terminations.time_out = None" in play_block


def test_tron_camp_curriculum_uses_episode_spawn_baseline():
    source = CURRICULUMS.read_text()
    cfg_source = SFYG_CFG.read_text()

    assert "def tron_camp_terrain_levels_vel(" in source
    assert "asset.data.root_pos_w[env_ids, :2] - env._terrain_episode_start_xy[env_ids]" in source
    assert "terrain_level_move_masks(" in source
    assert "command_term.goal_reached[env_ids]" in source
    assert "command_term.expected_distance[env_ids]" in source
    assert "command_term.sampled_standing_env[env_ids]" in source
    assert 'self.curriculum.terrain_levels.params["downgrade_fraction"] = 0.5' in cfg_source
