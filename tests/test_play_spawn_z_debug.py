from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PLAY_SCRIPT = REPO_ROOT / "scripts/rsl_rl/play.py"


def test_play_script_has_optional_spawn_z_debug_flag():
    source = PLAY_SCRIPT.read_text()

    assert 'parser.add_argument("--debug_spawn_z"' in source
    assert "def print_spawn_z_debug(env):" in source
    assert "args_cli.debug_spawn_z" in source
    assert "terrain.env_origins" in source
    assert "robot.data.root_pos_w" in source
    assert "root_z_minus_origin_z" in source
