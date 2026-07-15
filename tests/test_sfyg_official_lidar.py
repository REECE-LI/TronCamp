import importlib.util
from pathlib import Path

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
FAIRY96_UTIL = (
    REPO_ROOT / "exts/bipedal_locomotion/bipedal_locomotion/utils/fairy96.py"
)
SFYG_CFG = (
    REPO_ROOT
    / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/robots/limx_solefoot_yg_tron2a_env_cfg.py"
)
OBSERVATIONS = (
    REPO_ROOT
    / "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/observations.py"
)
SOLUTION = REPO_ROOT / "solution_dir/solution.py"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fairy96_compactor_exists():
    assert FAIRY96_UTIL.is_file()


def test_sfyg_train_and_play_use_official_fairy96_geometry():
    source = SFYG_CFG.read_text()

    assert "SFYG_LIDAR_CHANNELS = 96" in source
    assert "SFYG_LIDAR_HORIZONTAL_RES = 1.0" in source
    assert "SFYG_LIDAR_VERTICAL_FOV = (-16.0, 16.0)" in source
    assert "SFYG_LIDAR_MAX_DISTANCE = 30.0" in source
    assert 'ray_alignment="base"' in source
    assert "max_distance=SFYG_LIDAR_MAX_DISTANCE" in source
    assert "self.scene.height_scanner.update_period = 0.1" in source
    assert "func=mdp.compact_fairy96_height_scan" in source


@pytest.mark.skipif(not FAIRY96_UTIL.is_file(), reason="Fairy96 compactor not implemented")
def test_compactor_selects_distinct_official_vertical_channels():
    fairy96 = _load_module(FAIRY96_UTIL, "fairy96_test_module")
    source = torch.arange(96 * 360, dtype=torch.float32).reshape(1, -1)

    compact = fairy96.compact_fairy96_height_values(source)

    assert compact.shape == (1, 576)
    assert len(set(fairy96.COMPACT_VERTICAL_INDICES)) == 16
    expected = source.reshape(1, 96, 360)[:, fairy96.COMPACT_VERTICAL_INDICES][
        :, :, fairy96.COMPACT_HORIZONTAL_INDICES
    ].reshape(1, 576)
    torch.testing.assert_close(compact, expected)

    assert len(fairy96.COMPACT_HORIZONTAL_INDICES) == 36
    assert fairy96.COMPACT_HORIZONTAL_INDICES[0] == 90
    assert fairy96.COMPACT_HORIZONTAL_INDICES[-1] == 265
    assert 180 in fairy96.COMPACT_HORIZONTAL_INDICES


@pytest.mark.skipif(not FAIRY96_UTIL.is_file(), reason="Fairy96 compactor not implemented")
def test_training_and_submission_use_identical_lidar_indices():
    fairy96 = _load_module(FAIRY96_UTIL, "fairy96_index_module")
    solution = _load_module(SOLUTION, "solution_index_module")

    assert solution._VERTICAL_INDICES == fairy96.COMPACT_VERTICAL_INDICES
    assert solution._HORIZONTAL_INDICES == fairy96.COMPACT_HORIZONTAL_INDICES
    assert "def compact_fairy96_height_scan(" in OBSERVATIONS.read_text()
