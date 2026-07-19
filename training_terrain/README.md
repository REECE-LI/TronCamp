# 训练地形(TronCamp / HumanoidCamp)

用于**训练**你的 TRON2 或 Oli 策略的宽阔/开放 IsaacLab 地形。赛道均按固定的 S1--S8
顺序排列，坡度、楼梯及三高台的高度、尺寸和间距按 cell 随机。

- TRON2 紧凑预设：12 m 平地 → 15 m 上坡 → 15 m 下坡 → 4 m 过渡 → 10 m 上楼梯 →
  10 m 下楼梯 → 6 m 平地 → 17 m 三高台 → 4 m 终点，总长 93 m。
- Oli 默认预设：20 m 平地 → 15 m 上坡 → 15 m 下坡 → 6 m 过渡 → 10 m 上楼梯 →
  10 m 下楼梯 → 10 m 平地 → 17 m 三高台 → 4 m 终点，总长 107 m。

你是在**固定评测赛道上被评分的**,而非这个地形。在这里训练是为了泛化。

## 文件

| 文件 | 说明 |
| --- | --- |
| `mixed_terrain.py` | 固定 S1--S8 构建器、`MixedTrackCfg` 和 `make_training_terrain_cfg(...)`。 |
| `tron_camp_training_terrain.py` | TRON2 预设 → `TRON_CAMP_TRAINING_TERRAIN_CFG`、`TRON2_SPAWN_Z`。 |
| `humanoid_camp_training_terrain.py` | Oli 预设 → `HUMANOID_CAMP_TRAINING_TERRAIN_CFG`、`OLI_SPAWN_Z`。 |
| `terrain_base.py` | `BetterTerrainGenerator` / `BetterTerrainImporter`。增加了一个永久性保护:每个基本体都必须具有正体积(法线朝外),否则就会抛出异常——PhysX 三角碰撞体是单面的,因此一个翻转的 mesh 会让机器人直接穿模掉落。 |

## 依赖要求

- IsaacLab(v2.3.x)+ Isaac Sim、`trimesh`、`numpy`。地形本身不需要其他任何依赖。
- 把此文件夹放到 `PYTHONPATH` 上(各模块之间以顶层名相互 import,例如
  `from terrain_base import ...`)。例如:`sys.path.insert(0, ".../participant_kit/training_terrain")`。

## 在你的训练环境中使用

```python
import sys
sys.path.insert(0, "/path/to/participant_kit/training_terrain")
from tron_camp_training_terrain import TRON_CAMP_TRAINING_TERRAIN_CFG, TRON2_SPAWN_Z

# 在你的 ManagerBasedRLEnvCfg 中:
env_cfg.scene.terrain = TRON_CAMP_TRAINING_TERRAIN_CFG
# 在网格原点生成机器人 base,z = TRON2_SPAWN_Z(Oli:OLI_SPAWN_Z = 1.0)。
```

一个 `num_rows × num_cols` 的网格(默认 10×10 = 100 个网格)一次性给出 100 条同序赛道；
内部参数难度随行数升高,形成课程式难度曲线。它可以直接插入 IsaacLab 的 velocity-locomotion
训练脚手架或 `tron2_rl_lab`。

## 调参

编辑 `MixedTrackCfg` 上的分段长度或楼梯范围，或向
`make_training_terrain_cfg(...)` 传入你自己的 `track_cfg=`:

```python
from mixed_terrain import MixedTrackCfg, make_training_terrain_cfg
t = MixedTrackCfg()
t.step_height_range = (0.08, 0.14)     # 更平缓的台阶
cfg = make_training_terrain_cfg(width=8.0, num_rows=20, num_cols=20, track_cfg=t)
```

- `width` —— mesh 走廊宽度(默认 8 m TRON2 / 7 m Oli;评测走廊为 3 m / 5 m)。
- `slope_angle_deg_range`、楼梯范围和 `platform_*_range` —— 按 cell 随机的内部参数。
- `cell_length` 是 X 向排列步长，必须不小于对应的 `track_length`。TRON2 使用 98 m、
  Oli 使用 112 m，均保留 5 m 地图间隔。
