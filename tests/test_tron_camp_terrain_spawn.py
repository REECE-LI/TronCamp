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


def test_all_mixed_tracks_are_100_m_with_randomized_middle_layout():
    source = MIXED_TERRAIN.read_text()
    tron_source = TRON_TERRAIN.read_text()

    assert "track_length: float = 100.0" in source
    assert "start_flat_length: float = 5.0" in source
    assert "finish_zone_length: float = 5.0" in source
    assert "rng.shuffle(segments)" in source
    assert "rng.dirichlet(np.ones(gap_count))" in source
    assert "total_len = cfg.track_length" in source
    assert "cell_length=100.0" in tron_source


def test_training_and_play_define_finish_by_robot_x_range():
    command_source = GOAL_COMMAND.read_text()
    play_source = PLAY.read_text()

    assert "self._finish_x_ranges" in command_source
    assert "x_in_finish_range(self.robot.data.root_pos_w, finish_x_range_w)" in command_source
    assert "commands[x_in_finish_range(robot.data.root_pos_w, finish_x_range_w)] = 0.0" in play_source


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
    assert 'self.rewards.gait_reward.params["tracking_contacts_shaped_height"] = 0.0' in terrain_helper
    assert "mdp.Fairy96TerrainRelativeBaseHeightReward" in terrain_helper
    assert "self.rewards.forward_progress = RewTerm(" in task_helper
    assert '"command_name": "base_velocity"' in task_helper
    assert "self.rewards.action_smoothness.weight = -0.003" in task_helper
    assert "self.rewards.action_rate_l2.weight = -0.005" in task_helper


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
