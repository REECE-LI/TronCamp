from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
LOCOMOTION_ROOT = REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion"


def test_locomotion_configs_do_not_import_through_source_tree_namespace():
    invalid_import = "from exts.bipedal_locomotion"
    config_files = list((LOCOMOTION_ROOT / "cfg").rglob("*.py"))
    robot_files = list((LOCOMOTION_ROOT / "robots").glob("*_env_cfg.py"))

    offenders = [path.relative_to(REPO_ROOT) for path in config_files + robot_files if invalid_import in path.read_text()]

    assert offenders == []


def test_locomotion_mdp_package_uses_the_original_location():
    assert (LOCOMOTION_ROOT / "mdp" / "__init__.py").is_file()
    assert not (LOCOMOTION_ROOT / "robots" / "mdp" / "__init__.py").exists()
