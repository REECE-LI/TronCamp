# TronCamp (TRON2) 训练地形 —— 固定 S1--S8 顺序、宽阔开放。
#
# 用它来训练（例如在 tron2_rl_lab 内）。你最终按固定的评测赛道评分，而不是这条训练地形。
# 接入方式见 README.md。
#
#   from tron_camp_training_terrain import TRON_CAMP_TRAINING_TERRAIN_CFG, TRON2_SPAWN_Z
#   env_cfg.scene.terrain = TRON_CAMP_TRAINING_TERRAIN_CFG

from __future__ import annotations

from mixed_terrain import MixedTrackCfg, make_training_terrain_cfg

# TRON2 站高略低于 1 m；把 base 放在距地格原点上方约 0.97 m（与评测环境一致）。
TRON2_SPAWN_Z = 0.966

# Match the scored corridor so leaving |y| <= 1.5 m is never a valid shortcut.
TRACK_WIDTH = 3.0

# 按固定 S1--S8 分段生成；压缩纯平地区段，让单位训练距离包含更多障碍。
# 障碍本身的长度保持不变，避免改变坡度、楼梯和高台的通过动作。
_track = MixedTrackCfg()
_track.s1_flat_length = 12.0
_track.s4_transition_length = 4.0
_track.s7_flat_length = 6.0
_track.track_length = 93.0

# 10 x 10 = 100 条各自独立随机化的赛道（难度随行递增）。按你的 GPU 调整。
TRON_CAMP_TRAINING_TERRAIN_CFG = make_training_terrain_cfg(
    width=TRACK_WIDTH,
    cell_length=98.0,  # 93 m 紧凑赛道 + 5 m X 向隔离空隙
    num_rows=10,
    num_cols=10,
    base_seed=0,
    track_cfg=_track,
)
