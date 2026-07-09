from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
ROBOTS_INIT = REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/robots/__init__.py"
SFYG_ENV_CFG = (
    REPO_ROOT
    / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/robots/limx_solefoot_yg_tron2a_env_cfg.py"
)
SF_ENV_CFG = REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/robots/limx_solefoot_tron2a_env_cfg.py"


def test_sfyg_stair_tasks_are_registered_with_rough_runner():
    source = ROBOTS_INIT.read_text()

    assert 'id="Isaac-Limx-SFYG-TRON2A-Blind-Stair-v0"' in source
    assert "limx_solefoot_yg_tron2a_env_cfg.SFYG_TRON2A_BlindStairEnvCfg" in source
    assert 'id="Isaac-Limx-SFYG-TRON2A-Blind-Stair-Play-v0"' in source
    assert "limx_solefoot_yg_tron2a_env_cfg.SFYG_TRON2A_BlindStairEnvCfg_PLAY" in source
    assert source.count("limx_sfyg_tron2a_blind_rough_runner_cfg") >= 4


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

    assert "self.commands.gait_command.ranges.swing_height" in stair_block
    assert "self.commands.gait_command.ranges.swing_height" in stair_play_block
    assert "swing_Aheight" not in stair_block
    assert "swing_Aheight" not in stair_play_block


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
