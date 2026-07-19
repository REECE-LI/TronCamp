from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
ROBOTS_INIT = REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/robots/__init__.py"
AGENT_CFG = REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/agents/limx_rsl_rl_ppo_cfg.py"
SFYG_ENV_CFG = (
    REPO_ROOT
    / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/robots/limx_solefoot_yg_tron2a_env_cfg.py"
)
SF_ENV_CFG = REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/robots/limx_solefoot_tron2a_env_cfg.py"
SFYG_BASE_ENV_CFG = (
    REPO_ROOT
    / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/cfg/SF_TRON2A/limx_base_env_cfg.py"
)


def test_all_sfyg_tasks_use_thirty_second_episodes():
    source = SFYG_BASE_ENV_CFG.read_text()

    assert "self.episode_length_s = 30.0" in source
    assert "self.decimation = 4" in source
    assert "self.sim.dt = 0.005" in source
    assert '"threshold": 80.0' in source


def test_sfyg_stair_tasks_are_registered_with_stair_runner():
    source = ROBOTS_INIT.read_text()

    assert 'id="Isaac-Limx-SFYG-TRON2A-Blind-Stair-v0"' in source
    assert "limx_solefoot_yg_tron2a_env_cfg.SFYG_TRON2A_BlindStairEnvCfg" in source
    assert 'id="Isaac-Limx-SFYG-TRON2A-Blind-Stair-Play-v0"' in source
    assert "limx_solefoot_yg_tron2a_env_cfg.SFYG_TRON2A_BlindStairEnvCfg_PLAY" in source
    stair_section = source.split("# SFYG_TRON2A Blind Stair Environment", 1)[1]
    stair_section = stair_section.split("# WFYG_TRON2A Blind Rough Environment", 1)[0]
    assert "limx_sfyg_tron2a_blind_stair_runner_cfg" in stair_section
    assert "limx_sfyg_tron2a_blind_rough_runner_cfg" not in stair_section


def test_sfyg_stair_runner_uses_separate_experiment_name():
    agent_source = AGENT_CFG.read_text()
    robots_source = ROBOTS_INIT.read_text()

    assert "SFYG_TRON2AStairPPORunnerCfg" in agent_source
    assert 'experiment_name = "sfyg_tron_2a_stair"' in agent_source
    assert "SFYG_TRON2AStairPPORunnerCfg" in robots_source
    assert "limx_sfyg_tron2a_blind_stair_runner_cfg = SFYG_TRON2AStairPPORunnerCfg()" in robots_source


def test_sfyg_stair_runner_uses_transfer_learning_rates():
    agent_source = AGENT_CFG.read_text()
    stair_block = agent_source.split("class SFYG_TRON2AStairPPORunnerCfg", 1)[1]
    stair_block = stair_block.split("class SFYG_TRON2ATronCampPPORunnerCfg", 1)[0]

    assert "self.algorithm.learning_rate = 5.0e-5" in stair_block
    assert "self.algorithm.est_learning_rate = 5.0e-5" in stair_block


def test_sfyg_tron_camp_tasks_are_registered_with_dedicated_runner():
    source = ROBOTS_INIT.read_text()

    assert 'id="Isaac-Limx-SFYG-TRON2A-TronCamp-v0"' in source
    assert "limx_solefoot_yg_tron2a_env_cfg.SFYG_TRON2A_TronCampEnvCfg" in source
    assert 'id="Isaac-Limx-SFYG-TRON2A-TronCamp-Play-v0"' in source
    assert "limx_solefoot_yg_tron2a_env_cfg.SFYG_TRON2A_TronCampEnvCfg_PLAY" in source
    tron_camp_section = source.split("# SFYG_TRON2A TronCamp Environment", 1)[1]
    tron_camp_section = tron_camp_section.split("# WFYG_TRON2A Blind Rough Environment", 1)[0]
    assert "limx_sfyg_tron2a_tron_camp_runner_cfg" in tron_camp_section
    assert "limx_sfyg_tron2a_blind_rough_runner_cfg" not in tron_camp_section


def test_sfyg_tron_camp_runner_uses_separate_experiment_name():
    agent_source = AGENT_CFG.read_text()
    robots_source = ROBOTS_INIT.read_text()

    assert "SFYG_TRON2ATronCampPPORunnerCfg" in agent_source
    assert 'experiment_name = "sfyg_tron_2a_tron_camp"' in agent_source
    assert "SFYG_TRON2ATronCampPPORunnerCfg" in robots_source
    assert "limx_sfyg_tron2a_tron_camp_runner_cfg = SFYG_TRON2ATronCampPPORunnerCfg()" in robots_source


def test_sfyg_tron_camp_cfg_loads_full_terrain_and_preserves_configured_spawn_height():
    source = SFYG_ENV_CFG.read_text()

    assert "def _apply_tron_camp_terrain(self):" in source
    assert "TRON_CAMP_TRAINING_TERRAIN_CFG" in source
    assert "self.scene.terrain = TRON_CAMP_TRAINING_TERRAIN_CFG" in source
    assert "self.scene.robot.init_state.pos = (0.0, 0.0, 0.966)" in source
    assert "class SFYG_TRON2A_TronCampEnvCfg(SFYG_TRON2A_BlindRoughEnvCfg):" in source
    assert "class SFYG_TRON2A_TronCampEnvCfg_PLAY(SFYG_TRON2A_BlindRoughEnvCfg_PLAY):" in source


def test_sfyg_tron_camp_play_disables_reset_randomization():
    source = SFYG_ENV_CFG.read_text()
    play_block = source.split("class SFYG_TRON2A_TronCampEnvCfg_PLAY", 1)[1]

    assert '"x": (0.0, 0.0)' in play_block
    assert '"y": (0.0, 0.0)' in play_block
    assert '"yaw": (0.0, 0.0)' in play_block
    assert '"z": (0.0, 0.0)' in play_block
    assert '"roll": (0.0, 0.0)' in play_block
    assert '"pitch": (0.0, 0.0)' in play_block
    assert 'self.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)' in play_block
    assert 'self.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)' in play_block


def test_sfyg_tron_camp_train_uses_goal_directed_commands_and_terrain_curriculum_reward():
    source = SFYG_ENV_CFG.read_text()
    train_block = source.split("class SFYG_TRON2A_TronCampEnvCfg", 1)[1]
    train_block = train_block.split("class SFYG_TRON2A_TronCampEnvCfg_PLAY", 1)[0]
    task_helper = source.split("def _configure_tron_camp_task", 1)[1]
    task_helper = task_helper.split("def _set_joint_obs_terms_to_controlled_joints", 1)[0]

    assert "lin_vel_x = (0.0, 0.8)" in task_helper
    assert "lin_vel_y = (0.0, 0.0)" in task_helper
    assert "ang_vel_z = (-0.6, 0.6)" in task_helper
    assert "heading_command = False" in task_helper
    assert "rel_heading_envs = 0.0" in task_helper
    assert "rel_standing_envs = 0.0" in task_helper
    assert 'params["pose_range"]["y"] = (-0.75, 0.75)' in train_block
    assert 'params["pose_range"]["yaw"] = (-math.pi / 3, math.pi / 3)' in train_block
    assert "self.rewards.track_ang_vel_z.weight = 2.0" in train_block
    assert "self.curriculum.terrain_levels is not None" in train_block
    assert "self.curriculum.terrain_levels.func = mdp.tron_camp_terrain_levels_vel" in train_block
    assert "self.commands.base_velocity.class_type = mdp.GoalDirectedVelocityCommand" in train_block
    assert "self.terminations.goal_reached = DoneTerm(" in train_block
    assert "func=mdp.command_goal_reached" in train_block
    assert "self.episode_length_s = 120.0" in train_block
    assert "_configure_tron_camp_task(self)" in train_block
    assert "_enable_terrain_aware_swing_height_reward(self, max_height=0.60)" in task_helper


def test_sfyg_stair_cfgs_enable_lidar_observations():
    source = SFYG_ENV_CFG.read_text()

    assert "SF_TRON2A_BlindStairEnvCfg," in source
    assert "SF_TRON2A_BlindStairEnvCfg_PLAY," in source
    assert "class SFYG_TRON2A_BlindStairEnvCfg(SF_TRON2A_BlindStairEnvCfg):" in source
    assert "class SFYG_TRON2A_BlindStairEnvCfg_PLAY(SF_TRON2A_BlindStairEnvCfg_PLAY):" in source

    stair_block = source.split("class SFYG_TRON2A_BlindStairEnvCfg", 1)[1]
    stair_block = stair_block.split("class SFYG_TRON2A_BlindStairEnvCfg_PLAY", 1)[0]
    stair_play_block = source.split("class SFYG_TRON2A_BlindStairEnvCfg_PLAY", 1)[1]

    assert "_enable_arm_control(self)" in stair_block
    assert "_enable_lidar_observations(self)" in stair_block
    assert "_enable_arm_control(self)" in stair_play_block
    assert "_enable_lidar_observations(self)" in stair_play_block


def test_sfyg_stair_cfgs_use_valid_swing_height_command():
    source = SFYG_ENV_CFG.read_text()
    stair_block = source.split("class SFYG_TRON2A_BlindStairEnvCfg", 1)[1]
    stair_block = stair_block.split("class SFYG_TRON2A_BlindStairEnvCfg_PLAY", 1)[0]
    stair_play_block = source.split("class SFYG_TRON2A_BlindStairEnvCfg_PLAY", 1)[1]

    helper_block = source.split("def _configure_stair_task", 1)[1]
    helper_block = helper_block.split("def _configure_tron_camp_task", 1)[0]

    assert "self.commands.gait_command.ranges.swing_height" in helper_block
    assert "_configure_stair_task(self)" in stair_block
    assert "_configure_stair_task(self)" in stair_play_block
    assert "swing_Aheight" not in stair_block
    assert "swing_Aheight" not in stair_play_block


def test_sfyg_stair_cfgs_use_terrain_relative_swing_height_reward():
    source = SFYG_ENV_CFG.read_text()
    helper_block = source.split("def _enable_terrain_aware_swing_height_reward", 1)[1]
    helper_block = helper_block.split("def _set_joint_obs_terms_to_controlled_joints", 1)[0]
    stair_block = source.split("class SFYG_TRON2A_BlindStairEnvCfg", 1)[1]
    stair_block = stair_block.split("class SFYG_TRON2A_BlindStairEnvCfg_PLAY", 1)[0]
    stair_play_block = source.split("class SFYG_TRON2A_BlindStairEnvCfg_PLAY", 1)[1]
    stair_play_block = stair_play_block.split("############################", 1)[0]

    assert 'self.rewards.gait_reward.params["tracking_contacts_shaped_height"] = 0.0' in helper_block
    assert "func=mdp.TerrainAwareSwingHeightReward" in helper_block
    assert "_configure_stair_task(self)" in stair_block
    assert "_configure_stair_task(self)" in stair_play_block


def test_sfyg_stair_cfgs_use_terrain_relative_base_height_reward():
    source = SFYG_ENV_CFG.read_text()
    stair_block = source.split("class SFYG_TRON2A_BlindStairEnvCfg", 1)[1]
    stair_block = stair_block.split("class SFYG_TRON2A_BlindStairEnvCfg_PLAY", 1)[0]
    stair_play_block = source.split("class SFYG_TRON2A_BlindStairEnvCfg_PLAY", 1)[1]
    stair_play_block = stair_play_block.split("############################", 1)[0]

    helper_block = source.split("def _enable_terrain_aware_swing_height_reward", 1)[1]
    helper_block = helper_block.split("def _configure_stair_task", 1)[0]

    assert "mdp.Fairy96TerrainRelativeBaseHeightReward" in helper_block
    assert '"target_height": 0.7' in helper_block
    assert '"sensor_cfg": SceneEntityCfg("height_scanner")' in helper_block
    assert '"query_radius": 0.30' in helper_block
    assert '"cache_frames": 80' in helper_block
    assert "_configure_stair_task(self)" in stair_block
    assert "_configure_stair_task(self)" in stair_play_block


def test_sfyg_stair_cfgs_use_the_tron_camp_spawn_height():
    source = SFYG_ENV_CFG.read_text()
    stair_block = source.split("class SFYG_TRON2A_BlindStairEnvCfg", 1)[1]
    stair_block = stair_block.split("class SFYG_TRON2A_BlindStairEnvCfg_PLAY", 1)[0]
    stair_play_block = source.split("class SFYG_TRON2A_BlindStairEnvCfg_PLAY", 1)[1]
    stair_play_block = stair_play_block.split("############################", 1)[0]

    assert "self.scene.robot.init_state.pos = (0.0, 0.0, 0.966)" in stair_block
    assert "self.scene.robot.init_state.pos = (0.0, 0.0, 0.966)" in stair_play_block


def test_all_sfyg_train_and_play_variants_share_the_tron_camp_spawn_height():
    source = SFYG_ENV_CFG.read_text()
    arm_control_block = source.split("def _enable_arm_control(self):", 1)[1]
    arm_control_block = arm_control_block.split("def _exclude_arm_from_events_and_rewards", 1)[0]

    assert "self.scene.robot.init_state.pos = (0.0, 0.0, 0.966)" in arm_control_block


def test_sf_stair_cfg_uses_existing_sf_reward_names():
    source = SF_ENV_CFG.read_text()
    stair_block = source.split("class SF_TRON2A_BlindStairEnvCfg", 1)[1]
    stair_block = stair_block.split("class SF_TRON2A_BlindStairEnvCfg_PLAY", 1)[0]

    assert "self.rewards.track_lin_vel_xy.weight = 2.0" in stair_block
    assert "self.rewards.track_ang_vel_z.weight = 1.5" in stair_block
    assert "self.rewards.lin_vel_z.weight = -1.0" in stair_block
    assert "self.rewards.ang_vel_xy.weight = -0.05" in stair_block
    assert "self.rewards.action_rate_l2.weight = -0.01" in stair_block
    assert "self.rewards.flat_orientation.weight = -2.5" in stair_block
    assert "self.rewards.rew_lin_vel_xy" not in stair_block
    assert "self.rewards.rew_ang_vel_z" not in stair_block
    assert "self.rewards.pen_lin_vel_z" not in stair_block
    assert "self.rewards.pen_ang_vel_xy" not in stair_block
    assert "self.rewards.pen_action_rate" not in stair_block
    assert "self.rewards.pen_flat_orientation" not in stair_block
    assert "self.rewards.pen_undesired_contacts" not in stair_block


def test_sf_rough_play_stair_override_uses_lowest_init_level():
    source = SF_ENV_CFG.read_text()
    rough_play_block = source.split("class SF_TRON2A_BlindRoughEnvCfg_PLAY", 1)[1]
    rough_play_block = rough_play_block.split("##############################", 1)[0]

    if "STAIRS_TERRAINS_PLAY_CFG" not in rough_play_block:
        return

    assert "self.scene.terrain.max_init_terrain_level = 0" in rough_play_block
    assert "self.scene.terrain.max_init_terrain_level = None" not in rough_play_block
