# 用于 TronCamp / HumanoidCamp 基准的固定分段训练赛道。
#
# 为何存在
# ---------------
# 评测赛道是唯一确定性的赛道 —— 这对公平计分非常理想，但如果你直接在其上训练，你的策略会
# 记住那个确切的布局并过拟合。本构建器按评测式 S1--S8 顺序排列，并运行在更宽 / 更开阔的
# 走廊上。坡度、楼梯和平台参数仍按地形格随机，从而保留课程多样性。在此训练，
# 在固定的评测赛道上接受评分。
#
# 它包含 TronCamp 与 HumanoidCamp 全部地形要素的并集，使一个策略能够学会一切：
#   S1 平地 -> S2 上坡 -> S3 下坡 -> S4 平地 -> S5 上楼梯
#   -> S6 下楼梯 -> S7 平地 -> S8 三个固定高台 -> 终点区
#
# 坡度、楼梯和平台参数将 IsaacLab 课程式 `difficulty` (0->1，更难的行) 与按地形格的随机性混合。
# 使用 num_rows x num_cols > 1 可一次性得到不同难度的赛道。所有贯穿地面的特征都跨越整个
# mesh 宽度 (使其无法被绕行)；斜坡是经 fix_normals() 挤出的
# prism，从而让 PhysX 单面 collider 朝外。

from __future__ import annotations

import math

import numpy as np
import trimesh

import isaaclab.sim as sim_utils
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass

from terrain_base import BetterTerrainGenerator, BetterTerrainImporter

# 一个按进程计数的计数器，使相继地形格得到不同但可复现的内部参数。
_CALL_COUNTER = 0


def _next_rng(base_seed: int) -> np.random.Generator:
    global _CALL_COUNTER
    seed = (base_seed * 1_000_003 + _CALL_COUNTER) & 0x7FFFFFFF
    _CALL_COUNTER += 1
    return np.random.default_rng(seed)


def _blend(rng: np.random.Generator, lo: float, hi: float, difficulty: float, d_weight: float) -> float:
    """在 [lo, hi] 内采样，将课程式 difficulty 与随机性混合。
    d_weight=0 -> 纯随机 (用于几何多样性)；d_weight~0.6 -> 更难的地形格趋向更大。"""
    frac = d_weight * float(difficulty) + (1.0 - d_weight) * float(rng.random())
    return lo + (hi - lo) * max(0.0, min(1.0, frac))


def make_mixed_track(difficulty: float, cfg: "MixedTrackCfg"):
    """构建一条固定 S1--S8 分段赛道。按 IsaacLab 的约定返回 (mesh_list, origin)。

    地形格局部坐标：x in [0, cfg.track_length], y in [0, cfg.size[1]]；生成器将地形格居中于世界原点。
    每次调用重新采样坡度、楼梯和平台内部参数 (见 _next_rng)。"""
    rng = _next_rng(cfg.base_seed)
    W = cfg.width
    cy = cfg.size[1] / 2.0
    y0, y1 = cy - W / 2.0, cy + W / 2.0
    meshes: list[trimesh.Trimesh] = []

    def _box(x_center, z_center, ext_x, ext_z, ext_y=W, y_center=cy):
        return trimesh.creation.box(
            (ext_x, ext_y, ext_z),
            trimesh.transformations.translation_matrix((x_center, y_center, z_center)),
        )

    def _ramp_prism(x_lo, x_hi, z_lo, z_hi):
        """一个在 (x,z) 平面上的直角三角形 prism，跨整个宽度挤出。fix_normals() -> 朝外的面。"""
        profile = [(x_lo, z_lo), (x_hi, z_lo), (x_hi, z_hi)] if z_hi >= z_lo \
            else [(x_lo, z_lo), (x_hi, z_hi), (x_lo, z_hi)]
        verts = np.array([[x, y0, z] for (x, z) in profile] + [[x, y1, z] for (x, z) in profile], dtype=float)
        n = len(profile)
        faces = []
        for i in range(n):
            a, b = i, (i + 1) % n
            faces.append([a, b, b + n])
            faces.append([a, b + n, a + n])
        for i in range(1, n - 1):
            faces.append([0, i, i + 1])
            faces.append([n, n + i + 1, n + i])
        m = trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=False)
        m.fix_normals()
        return m

    segment_lengths = (
        cfg.s1_flat_length,
        cfg.s2_up_slope_length,
        cfg.s3_down_slope_length,
        cfg.s4_transition_length,
        cfg.s5_up_stairs_length,
        cfg.s6_down_stairs_length,
        cfg.s7_flat_length,
        cfg.s8_platform_length,
        cfg.finish_zone_length,
    )
    total_len = float(sum(segment_lengths))
    if not math.isclose(total_len, cfg.track_length, abs_tol=1.0e-6):
        raise ValueError(
            f"Configured segment lengths total {total_len:.2f} m, expected track_length "
            f"{cfg.track_length:.2f} m."
        )

    # S1: 20 m flat start.  The base plate supplies all z=0 flat surfaces.
    x = cfg.s1_flat_length

    # S2/S3: symmetric slopes sampled around the evaluation's +/-15 degrees.
    slope_angle_deg = _blend(rng, *cfg.slope_angle_deg_range, difficulty, 0.6)
    slope_rise = cfg.s2_up_slope_length * math.tan(math.radians(slope_angle_deg))
    meshes.append(_ramp_prism(x, x + cfg.s2_up_slope_length, 0.0, slope_rise))
    x += cfg.s2_up_slope_length
    meshes.append(_ramp_prism(x, x + cfg.s3_down_slope_length, slope_rise, 0.0))
    x += cfg.s3_down_slope_length

    # S4: 6 m flat transition.
    x += cfg.s4_transition_length

    # S5/S6: one randomized staircase mirrored around their shared boundary.
    n_steps = int(round(_blend(rng, *cfg.n_stairs_range, difficulty, 0.5)))
    step_height = _blend(rng, *cfg.step_height_range, difficulty, 0.5)
    step_width = _blend(rng, *cfg.step_width_range, difficulty, 0.0)
    stair_run = n_steps * step_width
    if stair_run > min(cfg.s5_up_stairs_length, cfg.s6_down_stairs_length):
        raise ValueError("The sampled staircase does not fit inside S5/S6.")
    up_stair_start = x + cfg.s5_up_stairs_length - stair_run
    for index in range(n_steps):
        height = (index + 1) * step_height
        meshes.append(
            _box(up_stair_start + (index + 0.5) * step_width, height / 2.0, step_width, height)
        )
    x += cfg.s5_up_stairs_length
    for index in range(n_steps):
        height = (n_steps - index) * step_height
        meshes.append(_box(x + (index + 0.5) * step_width, height / 2.0, step_width, height))
    x += cfg.s6_down_stairs_length

    # S7: 10 m flat recovery section.
    x += cfg.s7_flat_length

    # S8: three immovable platforms with ordered height bands and randomized
    # top sizes/spacing.  The four gaps exactly fill the fixed 17 m segment.
    platform_heights = [
        _blend(rng, *height_range, difficulty, 0.35)
        for height_range in cfg.platform_height_ranges
    ]
    platform_face_x = [
        _blend(rng, *cfg.platform_face_x_range, difficulty, 0.0)
        for _ in platform_heights
    ]
    platform_face_y = [
        _blend(rng, *cfg.platform_face_y_range, difficulty, 0.0)
        for _ in platform_heights
    ]
    gap_count = len(platform_heights) + 1
    random_gap_space = (
        cfg.s8_platform_length
        - sum(platform_face_x)
        - gap_count * cfg.platform_min_gap
    )
    if random_gap_space < 0.0:
        raise ValueError("The sampled S8 platforms do not fit inside the fixed segment.")
    platform_gaps = (
        cfg.platform_min_gap
        + rng.dirichlet(np.ones(gap_count)) * random_gap_space
    )
    platform_x = x + float(platform_gaps[0])
    for index, height in enumerate(platform_heights):
        center_x = platform_x + platform_face_x[index] / 2.0
        meshes.append(
            _box(
                center_x,
                height / 2.0,
                platform_face_x[index],
                height,
                ext_y=platform_face_y[index],
            )
        )
        platform_x += platform_face_x[index] + float(platform_gaps[index + 1])
    x += cfg.s8_platform_length
    x += cfg.finish_zone_length
    if not math.isclose(x, total_len, abs_tol=1.0e-6):
        raise RuntimeError(f"Terrain cursor ended at {x:.2f} m instead of {total_len:.2f} m.")

    meshes.insert(0, _box(total_len / 2.0, -0.1, total_len, 0.2))

    origin = np.array([1.0, cy, 0.05])  # 在起始平地内约 1 m 处放置
    return meshes, origin


@configclass
class MixedTrackCfg(SubTerrainBaseCfg):
    """固定 S1--S8 训练赛道的子地形配置。

    所有范围均为 (low, high)。编辑这些以让训练更容易/更难，或匹配某个机器人。
    """

    function = make_mixed_track

    width: float = 8.0                       # mesh 的 y 跨度 (相比 3 m / 5 m 评测走廊更宽更开阔)
    base_seed: int = 0                       # 与按地形格的计数器组合以产生布局多样性

    track_length: float = 107.0
    s1_flat_length: float = 20.0
    s2_up_slope_length: float = 15.0
    s3_down_slope_length: float = 15.0
    s4_transition_length: float = 6.0
    s5_up_stairs_length: float = 10.0
    s6_down_stairs_length: float = 10.0
    s7_flat_length: float = 10.0
    s8_platform_length: float = 17.0
    finish_zone_length: float = 4.0

    slope_angle_deg_range: tuple = (10.0, 15.0)
    n_stairs_range: tuple = (6, 10)
    step_height_range: tuple = (0.10, 0.20)
    step_width_range: tuple = (0.28, 0.34)
    platform_height_ranges: tuple = ((0.15, 0.25), (0.25, 0.35), (0.35, 0.45))
    platform_face_x_range: tuple = (0.70, 0.90)
    platform_face_y_range: tuple = (0.90, 1.10)
    platform_min_gap: float = 1.5


def make_training_terrain_cfg(
    *,
    width: float = 8.0,
    cell_length: float = 112.0,
    num_rows: int = 10,
    num_cols: int = 10,
    base_seed: int = 0,
    track_cfg: "MixedTrackCfg | None" = None,
) -> TerrainImporterCfg:
    """构建一个由固定分段地形格组成的 TerrainImporterCfg，用于训练。

    生成 num_rows x num_cols 个不同的地形格；`difficulty` 随行递增 (课程式)，且
    每个地形格独立随机坡度、楼梯和平台内部参数。赛道实际长度由 `track.track_length` 决定；
    `cell_length` 是相邻地形原点的 X 向排列步长，多出的部分形成隔离空隙。
    把返回的 cfg 接入你的训练环境的 scene.terrain。
    """
    track = track_cfg or MixedTrackCfg()
    track.width = width
    track.base_seed = base_seed
    if cell_length < track.track_length:
        raise ValueError(
            f"cell_length ({cell_length:.2f} m) must be at least track_length "
            f"({track.track_length:.2f} m)."
        )
    return TerrainImporterCfg(
        class_type=BetterTerrainImporter,
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            class_type=BetterTerrainGenerator,
            seed=base_seed,
            size=(cell_length, max(width, 8.0)),
            border_width=0.0,
            num_rows=num_rows,
            num_cols=num_cols,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            curriculum=True,
            difficulty_range=(0.0, 1.0),
            sub_terrains={"track": track},
        ),
        max_init_terrain_level=0,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        # 纯色视觉：不依赖外部 MDL 材质资源 (训练通常是 headless 的)。
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.6, 0.6)),
        debug_vis=False,
    )
