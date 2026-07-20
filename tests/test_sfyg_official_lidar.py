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


@pytest.mark.skipif(not FAIRY96_UTIL.is_file(), reason="Fairy96 corridor mask not implemented")
def test_corridor_mask_preserves_shape_and_tracks_world_hit_y():
    fairy96 = _load_module(FAIRY96_UTIL, "fairy96_corridor_module")
    values = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    hits = torch.zeros(2, 4, 3)
    hits[0, :, 1] = torch.tensor([-1.5, 1.5, 1.51, -1.51])
    hits[1, :, 1] = torch.tensor([8.5, 11.5, 8.49, 11.51])
    hits[1, 1, 0] = float("inf")

    masked = fairy96.mask_height_values_outside_corridor(
        values,
        hits,
        centerline_y=torch.tensor([0.0, 10.0]),
        half_width=1.5,
        invalid_value=2.0,
    )

    assert masked.shape == values.shape
    torch.testing.assert_close(
        masked,
        torch.tensor([[0.0, 1.0, 2.0, 2.0], [4.0, 2.0, 2.0, 2.0]]),
    )


def test_only_tron_camp_enables_dynamic_corridor_mask():
    source = SFYG_CFG.read_text()
    stair_helper = source.split("def _configure_stair_task", 1)[1]
    stair_helper = stair_helper.split("def _configure_tron_camp_task", 1)[0]
    camp_helper = source.split("def _configure_tron_camp_task", 1)[1]
    camp_helper = camp_helper.split("def _set_joint_obs_terms_to_controlled_joints", 1)[0]

    assert "_mask_lidar_to_tron_camp_corridor(self)" not in stair_helper
    assert "_mask_lidar_to_tron_camp_corridor(self)" in camp_helper
    assert 'heights.params["corridor_half_width"] = 1.5' in source
    assert 'heights.params["invalid_value"] = 2.0' in source


@pytest.mark.skipif(not FAIRY96_UTIL.is_file(), reason="Fairy96 compactor not implemented")
def test_training_and_submission_use_identical_lidar_indices():
    fairy96 = _load_module(FAIRY96_UTIL, "fairy96_index_module")
    solution = _load_module(SOLUTION, "solution_index_module")

    assert solution._VERTICAL_INDICES == fairy96.COMPACT_VERTICAL_INDICES
    assert solution._HORIZONTAL_INDICES == fairy96.COMPACT_HORIZONTAL_INDICES
    assert "def compact_fairy96_height_scan(" in OBSERVATIONS.read_text()
