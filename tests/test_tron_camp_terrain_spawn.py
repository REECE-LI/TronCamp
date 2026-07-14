from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
EVENTS = REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/events.py"
REWARDS = REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/rewards.py"
SFYG_CFG = REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/robots/limx_solefoot_yg_tron2a_env_cfg.py"
MIXED_TERRAIN = REPO_ROOT / "training_terrain/mixed_terrain.py"


def test_tron_camp_mixed_terrain_uses_ordered_difficulty_curriculum():
    source = MIXED_TERRAIN.read_text()
    generator_block = source.split("terrain_generator=TerrainGeneratorCfg(", 1)[1]
    generator_block = generator_block.split("),\n        max_init_terrain_level", 1)[0]

    assert "curriculum=True" in generator_block
    assert "difficulty_range=(0.0, 1.0)" in generator_block


def test_tron_camp_resets_root_above_raycast_terrain_height():
    events_source = EVENTS.read_text()
    cfg_source = SFYG_CFG.read_text()

    assert "def reset_root_state_on_terrain(" in events_source
    assert "raycast_mesh(" in events_source
    assert "hit_positions[:, 2] + root_states[:, 2]" in events_source

    train_block = cfg_source.split("class SFYG_TRON2A_TronCampEnvCfg", 1)[1]
    train_block = train_block.split("class SFYG_TRON2A_TronCampEnvCfg_PLAY", 1)[0]
    keyboard_block = cfg_source.split("class SFYG_TRON2A_TronCampKeyboardEnvCfg_PLAY", 1)[1]
    assert "self.events.reset_robot_base.func = mdp.reset_root_state_on_terrain" in train_block
    assert "self.events.reset_robot_base.func = mdp.reset_root_state_on_terrain" in keyboard_block


def test_tron_camp_training_penalizes_base_yaw_error():
    rewards_source = REWARDS.read_text()
    cfg_source = SFYG_CFG.read_text()
    train_block = cfg_source.split("class SFYG_TRON2A_TronCampEnvCfg", 1)[1]
    train_block = train_block.split("class SFYG_TRON2A_TronCampEnvCfg_PLAY", 1)[0]

    assert "def root_yaw_error_l2(" in rewards_source
    assert "self.rewards.root_yaw_error = RewTerm(" in train_block
    assert "func=mdp.root_yaw_error_l2" in train_block


def test_tron_camp_uses_stair_tracking_and_base_regulation_weights():
    cfg_source = SFYG_CFG.read_text()
    train_block = cfg_source.split("class SFYG_TRON2A_TronCampEnvCfg", 1)[1]
    train_block = train_block.split("class SFYG_TRON2A_TronCampEnvCfg_PLAY", 1)[0]

    assert "self.rewards.track_lin_vel_xy.weight = 2.0" in train_block
    assert "self.rewards.track_ang_vel_z.weight = 1.5" in train_block
    assert "self.rewards.lin_vel_z.weight = -1.0" in train_block
    assert "self.rewards.flat_orientation.weight = -2.5" in train_block


def test_tron_camp_uses_terrain_relative_height_and_progress_rewards():
    rewards_source = REWARDS.read_text()
    cfg_source = SFYG_CFG.read_text()
    train_block = cfg_source.split("class SFYG_TRON2A_TronCampEnvCfg", 1)[1]
    train_block = train_block.split("class SFYG_TRON2A_TronCampEnvCfg_PLAY", 1)[0]

    assert "def base_height_above_terrain_l1(" in rewards_source
    assert "def forward_velocity_positive(" in rewards_source
    assert 'self.rewards.gait_reward.params["tracking_contacts_shaped_height"] = 0.0' in train_block
    assert "self.rewards.base_height.func = mdp.base_height_above_terrain_l1" in train_block
    assert "self.rewards.forward_progress = RewTerm(" in train_block
    assert '"local_radius": 3.0' in train_block
    assert '"command_name": "base_velocity"' in train_block
    assert "self.rewards.action_smoothness.weight = -0.003" in train_block
    assert "self.rewards.action_rate_l2.weight = -0.005" in train_block


def test_tron_camp_play_disables_world_frame_gait_height_reward():
    cfg_source = SFYG_CFG.read_text()
    play_block = cfg_source.split("class SFYG_TRON2A_TronCampEnvCfg_PLAY", 1)[1]
    play_block = play_block.split("class SFYG_TRON2A_TronCampKeyboardEnvCfg_PLAY", 1)[0]

    assert 'self.rewards.gait_reward.params["tracking_contacts_shaped_height"] = 0.0' in play_block
