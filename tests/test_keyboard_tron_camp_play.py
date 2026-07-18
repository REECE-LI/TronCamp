from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
ROBOTS_INIT = REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/robots/__init__.py"
SFYG_ENV_CFG = (
    REPO_ROOT
    / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/robots/limx_solefoot_yg_tron2a_env_cfg.py"
)
KEYBOARD = REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/utils/keyboard.py"
PLAY_SCRIPT = REPO_ROOT / "scripts/rsl_rl/play.py"


def test_keyboard_tron_camp_play_task_uses_one_robot_and_one_track():
    robots_source = ROBOTS_INIT.read_text()
    env_source = SFYG_ENV_CFG.read_text()

    assert 'id="Isaac-Limx-SFYG-TRON2A-TronCamp-Keyboard-Play-v0"' in robots_source
    assert "SFYG_TRON2A_TronCampKeyboardEnvCfg_PLAY" in robots_source
    assert "class SFYG_TRON2A_TronCampKeyboardEnvCfg_PLAY" in env_source

    keyboard_cfg = env_source.split("class SFYG_TRON2A_TronCampKeyboardEnvCfg_PLAY", 1)[1]
    assert "self.scene.num_envs = 1" in keyboard_cfg
    assert "num_rows=1" in keyboard_cfg
    assert "num_cols=1" in keyboard_cfg
    assert '"x": (0.0, 0.0)' in keyboard_cfg
    assert '"y": (0.0, 0.0)' in keyboard_cfg
    assert 'self.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)' in keyboard_cfg
    assert "self.terminations.time_out = None" in keyboard_cfg


def test_keyboard_maps_arrow_press_and_release_to_base_velocity_command():
    source = KEYBOARD.read_text()

    assert '"UP": "forward"' in source
    assert '"DOWN": "backward"' in source
    assert '"LEFT": "turn left"' in source
    assert '"RIGHT": "turn right"' in source
    assert "KeyboardEventType.KEY_RELEASE" in source
    assert 'get_term("base_velocity").command' in source
    assert 'command[:, 0] = 0.4 if "UP" in self._pressed_motion_keys' in source
    assert "command[:, 0]" in source
    assert "command[:, 2]" in source


def test_play_loop_refreshes_policy_command_after_keyboard_update():
    source = PLAY_SCRIPT.read_text()
    play_loop = source.split("while simulation_app.is_running():", 1)[1]

    assert "keyboard_control = args_cli.task ==" in source
    assert "Keyboard(env.unwrapped, control_base_velocity=keyboard_control)" in source
    assert "commands = keyboard.advance()" in source
    assert "keyboard.look_at()" not in play_loop
