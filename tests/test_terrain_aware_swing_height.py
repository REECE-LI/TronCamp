import importlib.util
from pathlib import Path

import torch


MODULE = Path(__file__).resolve().parents[1] / (
    "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/terrain_aware.py"
)
spec = importlib.util.spec_from_file_location("terrain_aware", MODULE)
terrain_aware = importlib.util.module_from_spec(spec)
spec.loader.exec_module(terrain_aware)


def test_swing_height_target_is_flat_in_deadband_and_clamped_on_slopes():
    targets = terrain_aware.terrain_aware_swing_height_target(
        torch.tensor([-0.20, -0.02, 0.00, 0.02, 0.15, 0.40]),
        nominal_height=0.30,
        min_height=0.18,
        max_height=0.45,
        deadband=0.02,
    )

    assert torch.allclose(targets, torch.tensor([0.18, 0.30, 0.30, 0.30, 0.45, 0.45]))
