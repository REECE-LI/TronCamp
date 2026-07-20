import math
import sys
from pathlib import Path

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveGaussianNoiseCfg as GaussianNoise

from bipedal_locomotion.assets.config.solefoot_yg_tron2a_cfg import SOLEFOOT_YG_TRON2A_CFG
from bipedal_locomotion.tasks.locomotion import mdp
from bipedal_locomotion.tasks.locomotion.robots.limx_solefoot_tron2a_env_cfg import (
    SF_TRON2A_BaseEnvCfg,
    SF_TRON2A_BaseEnvCfg_PLAY,
    SF_TRON2A_BlindFlatEnvCfg,
    SF_TRON2A_BlindFlatEnvCfg_PLAY,
    SF_TRON2A_BlindRoughEnvCfg,
    SF_TRON2A_BlindRoughEnvCfg_PLAY,
    SF_TRON2A_BlindStairEnvCfg,
    SF_TRON2A_BlindStairEnvCfg_PLAY,
)

# 腿 + 躯干 link 白名单（SFYG）。
# 用于把"作用于全 robot body / 全关节"的随机化事件限定到非机械臂部分。
SFYG_LEG_TORSO_LINKS = [
    "base_Link",
    "proximal_pitch_[LR]_Link",
    "proximal_roll_[LR]_Link",
    "proximal_yaw_[LR]_Link",
    "knee_[LR]_Link",
    "ankle_pitch_[LR]_Link",
]

# 腿 + 躯干 关节白名单（SFYG）。用于只想作用到腿部的 reset / randomization。
SFYG_LEG_JOINTS = [
    "proximal_pitch_[LR]_Joint",
    "proximal_roll_[LR]_Joint",
    "proximal_yaw_[LR]_Joint",
    "knee_[LR]_Joint",
    "ankle_pitch_[LR]_Joint",
]

# Policy 控制关节顺序：先保持原 10 维腿部顺序，再追加 6 维机械臂。
SFYG_LEG_POLICY_JOINTS = [
    "proximal_pitch_L_Joint", "proximal_roll_L_Joint", "proximal_yaw_L_Joint", "knee_L_Joint", "ankle_pitch_L_Joint",
    "proximal_pitch_R_Joint", "proximal_roll_R_Joint", "proximal_yaw_R_Joint", "knee_R_Joint", "ankle_pitch_R_Joint",
]

SFYG_ARM_JOINTS = [
    "arm1_Joint",
    "arm2_Joint",
    "arm3_Joint",
    "arm4_Joint",
    "arm5_Joint",
    "arm6_Joint",
]

SFYG_ARM_LINKS = [
    "arm_base_Link",
    "arm[1-6]_Link",
    "gripper_base_Link",
    "gripper[12]_Link",
]

SFYG_CONTROLLED_JOINTS = SFYG_LEG_POLICY_JOINTS + SFYG_ARM_JOINTS
SFYG_ACTION_SCALE = {joint_name: 0.25 for joint_name in SFYG_LEG_POLICY_JOINTS}
SFYG_ACTION_SCALE.update({joint_name: 0.15 for joint_name in SFYG_ARM_JOINTS})
SFYG_ARM_POWER_WEIGHT = {joint_name: 0.1 for joint_name in SFYG_ARM_JOINTS}

# Official Fairy96 geometry; observations are deterministically compressed to 16x36.
SFYG_LIDAR_CHANNELS = 96
SFYG_LIDAR_HORIZONTAL_RES = 1.0
SFYG_LIDAR_VERTICAL_FOV = (-16.0, 16.0)
SFYG_LIDAR_HORIZONTAL_FOV = (-180.0, 180.0)
SFYG_LIDAR_MAX_DISTANCE = 30.0


def _apply_tron_camp_terrain(self):
    training_terrain_dir = Path(__file__).resolve().parents[6] / "training_terrain"
    if str(training_terrain_dir) not in sys.path:
        sys.path.insert(0, str(training_terrain_dir))

    from tron_camp_training_terrain import TRON_CAMP_TRAINING_TERRAIN_CFG

    self.scene.terrain = TRON_CAMP_TRAINING_TERRAIN_CFG
    self.scene.robot.init_state.pos = (0.0, 0.0, 0.966)


def _lidar_height_obs_term(enable_noise: bool):
    params = {"sensor_cfg": SceneEntityCfg("height_scanner")}
    if enable_noise:
        return ObsTerm(
            func=mdp.compact_fairy96_height_scan,
            params=params,
            noise=GaussianNoise(mean=0.0, std=0.01),
            clip=(-2.0, 2.0),
            scale=1.0,
        )
    return ObsTerm(
        func=mdp.compact_fairy96_height_scan,
        params=params,
        clip=(-2.0, 2.0),
        scale=1.0,
    )


def _enable_lidar_observations(self):
    """Enable a compact LiDAR height scan for SFYG rough-terrain policies."""
    self.scene.height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_Link",
        ray_alignment="base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.18058, 0.0, 0.23876)),
        pattern_cfg=patterns.LidarPatternCfg(
            channels=SFYG_LIDAR_CHANNELS,
            vertical_fov_range=SFYG_LIDAR_VERTICAL_FOV,
            horizontal_fov_range=SFYG_LIDAR_HORIZONTAL_FOV,
            horizontal_res=SFYG_LIDAR_HORIZONTAL_RES,
        ),
        max_distance=SFYG_LIDAR_MAX_DISTANCE,
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    self.observations.policy.heights = _lidar_height_obs_term(enable_noise=True)
    self.observations.critic.heights = _lidar_height_obs_term(enable_noise=False)
    self.scene.height_scanner.update_period = 0.1


def _mask_lidar_to_tron_camp_corridor(self):
    """Hide ray hits outside the scored corridor while preserving 576 inputs."""
    for group_name in ("policy", "critic"):
        heights = getattr(getattr(self.observations, group_name), "heights", None)
        if heights is not None:
            heights.params["corridor_half_width"] = 1.5
            heights.params["invalid_value"] = 2.0


def _enable_terrain_aware_swing_height_reward(self, max_height: float = 0.45):
    """Use one temporal Fairy96 ground estimator for base and swing clearance."""
    cache_params = {
        "cache_frames": 80,
        "channels": SFYG_LIDAR_CHANNELS,
        "horizontal_points": 360,
        "downward_channels": 3,
        "forward_azimuth_deg": 10.0,
        "azimuth_samples": 6,
    }
    self.rewards.base_height.func = mdp.Fairy96TerrainRelativeBaseHeightReward
    self.rewards.base_height.params = {
        "target_height": 0.7,
        "sensor_cfg": SceneEntityCfg("height_scanner"),
        "asset_cfg": SceneEntityCfg("robot"),
        "query_radius": 0.30,
        "nearest_k": 8,
        **cache_params,
    }
    self.rewards.gait_reward.params["tracking_contacts_shaped_height"] = 0.0
    self.rewards.terrain_aware_swing_height = RewTerm(
        func=mdp.TerrainAwareSwingHeightReward,
        weight=0.5,
        params={
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            "asset_cfg": SceneEntityCfg("robot", body_names="ankle_pitch_.*"),
            "command_name": "gait_command",
            "nominal_height": 0.30,
            "min_height": 0.18,
            "max_height": max_height,
            "deadband": 0.02,
            "height_sigma": 0.01,
            "base_target_height": 0.7,
            "query_radius": 0.25,
            "landing_distance": 0.35,
            "nearest_k": 8,
            **cache_params,
        },
    )


def _enable_terrain_aware_foot_placement_rewards(self):
    """Plan horizontal landing zones from Fairy96 only for TronCamp."""
    common_params = {
        "sensor_cfg": SceneEntityCfg("height_scanner"),
        "asset_cfg": SceneEntityCfg("robot", body_names="ankle_pitch_.*"),
        "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names="ankle_pitch_.*"),
        "profile_distances": tuple(0.15 * index for index in range(1, 9)),
        "profile_query_radius": 0.18,
        "nearest_k": 8,
        "base_target_height": 0.7,
        "cache_frames": 80,
        "channels": SFYG_LIDAR_CHANNELS,
        "horizontal_points": 360,
        "downward_channels": 3,
        "forward_azimuth_deg": 10.0,
        "azimuth_samples": 6,
        # A feature must be absent for three consecutive 10 Hz LiDAR updates
        # before another touchdown event of the same type can be rewarded.
        "rearm_clear_updates": 3,
    }
    self.rewards.gully_crossing = RewTerm(
        func=mdp.TerrainAwareFootPlacementReward,
        weight=0.05,
        params={"mode": "gully", **common_params},
    )
    self.rewards.down_stair_step = RewTerm(
        func=mdp.TerrainAwareFootPlacementReward,
        weight=0.04,
        params={"mode": "down_stair", **common_params},
    )
    self.rewards.platform_landing = RewTerm(
        func=mdp.TerrainAwareFootPlacementReward,
        weight=0.05,
        params={"mode": "up_platform", **common_params},
    )


def _configure_stair_task(self):
    """Apply task semantics shared by Stair train and play."""
    _enable_terrain_aware_swing_height_reward(self)
    self.commands.base_velocity.ranges.lin_vel_x = (0.5, 1.0)
    self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    self.commands.base_velocity.ranges.ang_vel_z = (-math.pi / 6, math.pi / 6)
    self.commands.gait_command.ranges.swing_height = (0.3, 0.3)
    self.rewards.gait_reward.weight = 1.2
    self.rewards.knee_joint_orientation.weight = -0.6
    self.rewards.orientation_exp_knee.weight = 0.1


def _configure_tron_camp_task(self):
    """Apply task semantics shared by TronCamp train and play."""
    _mask_lidar_to_tron_camp_corridor(self)
    _enable_terrain_aware_swing_height_reward(self, max_height=0.60)
    _enable_terrain_aware_foot_placement_rewards(self)
    self.commands.base_velocity.heading_command = False
    self.commands.base_velocity.rel_heading_envs = 0.0
    # Goal-directed fine-tuning currently uses locomotion environments only.
    self.commands.base_velocity.rel_standing_envs = 0.0
    self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.8)
    self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    self.commands.base_velocity.ranges.ang_vel_z = (-0.6, 0.6)
    self.commands.base_velocity.ranges.heading = (0.0, 0.0)
    self.commands.gait_command.ranges.swing_height = (0.3, 0.3)
    self.rewards.track_lin_vel_xy.weight = 2.0
    # The evaluator uses yaw-rate commands to steer the robot back toward the
    # route center. Give those commands the same priority as linear tracking.
    self.rewards.track_ang_vel_z.weight = 2.0
    self.rewards.lin_vel_z.weight = -1.0
    self.rewards.flat_orientation.weight = -2.5
    self.rewards.forward_progress = RewTerm(
        func=mdp.forward_velocity_positive,
        weight=0.5,
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot")},
    )
    self.rewards.lateral_corridor_deviation = RewTerm(
        func=mdp.lateral_corridor_deviation_l2,
        weight=-2.0,
        params={"deadband": 0.25, "asset_cfg": SceneEntityCfg("robot")},
    )
    self.terminations.lateral_corridor_out_of_bounds = DoneTerm(
        func=mdp.lateral_corridor_out_of_bounds,
        params={"half_width": 1.5, "asset_cfg": SceneEntityCfg("robot")},
    )
    self.rewards.forward_overspeed = RewTerm(
        func=mdp.forward_velocity_overspeed_l2,
        weight=-2.0,
        params={
            "command_name": "base_velocity",
            "max_speed": 0.8,
            "command_margin": 0.05,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    self.rewards.yaw_rate_overspeed = RewTerm(
        func=mdp.yaw_rate_overspeed_l2,
        weight=-2.0,
        params={
            "command_name": "base_velocity",
            "max_yaw_rate": 0.6,
            "command_margin": 0.05,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    self.rewards.action_smoothness.weight = -0.01
    self.rewards.action_rate_l2.weight = -0.005
    self.rewards.gait_reward.weight = 1.2
    self.rewards.feet_air_time.weight = 0.75
    self.rewards.swing_foot_backward_velocity = RewTerm(
        func=mdp.swing_foot_backward_velocity_l2,
        weight=-0.2,
        params={
            "gait_command_name": "gait_command",
            "base_command_name": "base_velocity",
            "backward_tolerance": 0.05,
            "asset_cfg": SceneEntityCfg("robot", body_names="ankle_pitch_.*"),
        },
    )
    self.rewards.knee_joint_orientation.weight = -0.6
    self.rewards.orientation_exp_knee.weight = 0.1


def _set_joint_obs_terms_to_controlled_joints(self):
    """Make policy/history/critic joint obs match the SFYG action joint order."""
    for group_name in ("policy", "obsHistory", "critic"):
        group = getattr(self.observations, group_name, None)
        if group is None:
            continue
        for term_name in ("joint_pos", "joint_vel"):
            term = getattr(group, term_name, None)
            if term is None:
                continue
            term.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=SFYG_CONTROLLED_JOINTS, preserve_order=True
            )


def _enable_arm_control(self):
    """Expose the 6 arm joints to the policy while keeping the gripper locked."""
    self.scene.robot.init_state.pos = (0.0, 0.0, 0.966)
    self.actions.joint_pos.joint_names = SFYG_CONTROLLED_JOINTS
    self.actions.joint_pos.scale = SFYG_ACTION_SCALE
    self.actions.joint_pos.preserve_order = True
    _set_joint_obs_terms_to_controlled_joints(self)

    if self.rewards.stand_still is not None:
        self.rewards.stand_still.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=SFYG_CONTROLLED_JOINTS, preserve_order=True
        )
    if self.rewards.dof_pos_limits is not None:
        self.rewards.dof_pos_limits.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=SFYG_CONTROLLED_JOINTS, preserve_order=True
        )
    if self.rewards.dof_vel_limits is not None:
        self.rewards.dof_vel_limits.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=SFYG_CONTROLLED_JOINTS, preserve_order=True
        )
    self.rewards.arm_deviation_l2 = RewTerm(
        func=mdp.joint_deviation_from_default_l2,
        weight=-0.05,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=SFYG_ARM_JOINTS, preserve_order=True),
        },
    )
    self.rewards.arm_power_l1 = RewTerm(
        func=mdp.weighted_joint_power_l1,
        weight=-2.5e-7,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=SFYG_ARM_JOINTS, preserve_order=True),
            "power_weight": SFYG_ARM_POWER_WEIGHT,
        },
    )
    self.rewards.arm_body_com_damping = RewTerm(
        func=mdp.projected_com_distance_velocity_l2,
        weight=-1.2,
        params={
            "moving_body_cfg": SceneEntityCfg("robot", body_names=SFYG_ARM_LINKS),
            "reference_body_cfg": SceneEntityCfg("robot", body_names=SFYG_LEG_TORSO_LINKS),
            "projection_axis": 2,
        },
    )
    self.rewards.angular_momentum_stability = RewTerm(
        func=mdp.AngularMomentumStabilityPenalty,
        weight=-1.0e-4,
        params={
            "body_cfg": SceneEntityCfg("robot", body_names=SFYG_LEG_TORSO_LINKS),
            "arm_cfg": SceneEntityCfg("robot", body_names=SFYG_ARM_LINKS),
            "component_weights": {
                "body_momentum": 0.09,
                "body_momentum_rate": 0.002,
                "arm_momentum": 0.9,
                "arm_momentum_rate": 0.04,
                "total_momentum": 0.9,
                "total_momentum_rate": 0.03,
            },
        },
    )


def _enable_arm_com_height_soft_limit(self):
    """Limit excessive upward arm extension without penalizing the nominal pose."""
    self.rewards.arm_com_height = RewTerm(
        func=mdp.relative_com_height_soft_limit_l2,
        weight=-2.0,
        params={
            "moving_body_cfg": SceneEntityCfg("robot", body_names=SFYG_ARM_LINKS),
            "reference_body_cfg": SceneEntityCfg("robot", body_names=SFYG_LEG_TORSO_LINKS),
            "max_relative_height": 0.65,
        },
    )


def _exclude_arm_from_events_and_rewards(self):
    """把基类中使用 body_names='.*' 或 joint_names='.*' 的项限定到非机械臂部分。

    纯仿真赛阶段这些 event 已被禁用（=None），不需要修改 params。
    """
    # 1. physics material 随机化：原 body_names='.*'，缩到腿+躯干
    if self.events.robot_physics_material is not None:
        self.events.robot_physics_material.params["asset_cfg"].body_names = SFYG_LEG_TORSO_LINKS
    # 2. actuator 增益随机化：原 joint_names='.*'，缩到腿部关节。
    #    机械臂现在由 policy 控制，训练初期仍避免随机增益把全身协调问题放大。
    if self.events.randomize_actuator_gains is not None:
        self.events.randomize_actuator_gains.params["asset_cfg"].joint_names = SFYG_LEG_JOINTS
    # 3. center of mass 随机化：基类未指定 body_names，默认匹配全 body；缩到腿+躯干。
    if self.events.robot_center_of_mass is not None:
        self.events.robot_center_of_mass.params["asset_cfg"].body_names = SFYG_LEG_TORSO_LINKS
    # 4. stand_still reward：原 joint_names='.*'，缩到腿部关节
    if self.rewards.stand_still is not None:
        self.rewards.stand_still.params["asset_cfg"].joint_names = SFYG_LEG_JOINTS
    # 5. reset_robot_joints：基类无 asset_cfg（默认全关节），
    #    会给 gripper（限位 0~0.05 m）±0.5 m 偏移，也会让机械臂从大偏移起步。
    #    注入 asset_cfg 缩到腿部关节，机械臂/夹爪 reset 时保持 default joint pos。
    if self.events.reset_robot_joints is not None:
        self.events.reset_robot_joints.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=SFYG_LEG_JOINTS)
    # 6. dof_pos_limits / dof_vel_limits reward：原 joint_names='.*'，缩到腿部关节，
    #    避免 reset 偏移引起的瞬时 penalty 干扰策略学习。
    if self.rewards.dof_pos_limits is not None:
        self.rewards.dof_pos_limits.params["asset_cfg"].joint_names = SFYG_LEG_JOINTS
    if self.rewards.dof_vel_limits is not None:
        self.rewards.dof_vel_limits.params["asset_cfg"].joint_names = SFYG_LEG_JOINTS
    # 7. feet_distance reward：SFYG 因为机械臂重量分布与 SF 不同，期望步距更窄，
    #    权重从 base 0.2 减半到 0.1，避免过强约束牵制 locomotion 学习。
    self.rewards.feet_distance.weight = 0.1


######################
# SFYG_TRON2A Base Environment
######################


@configclass
class SFYG_TRON2A_BaseEnvCfg(SF_TRON2A_BaseEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SOLEFOOT_YG_TRON2A_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        _exclude_arm_from_events_and_rewards(self)
        _enable_arm_control(self)


@configclass
class SFYG_TRON2A_BaseEnvCfg_PLAY(SF_TRON2A_BaseEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SOLEFOOT_YG_TRON2A_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        _exclude_arm_from_events_and_rewards(self)
        _enable_arm_control(self)


############################
# SFYG_TRON2A Blind Flat Environment
############################


@configclass
class SFYG_TRON2A_BlindFlatEnvCfg(SF_TRON2A_BlindFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SOLEFOOT_YG_TRON2A_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        _exclude_arm_from_events_and_rewards(self)
        _enable_arm_control(self)


@configclass
class SFYG_TRON2A_BlindFlatEnvCfg_PLAY(SF_TRON2A_BlindFlatEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SOLEFOOT_YG_TRON2A_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        _exclude_arm_from_events_and_rewards(self)
        _enable_arm_control(self)


############################
# SFYG_TRON2A Blind Rough Environment
############################


@configclass
class SFYG_TRON2A_BlindRoughEnvCfg(SF_TRON2A_BlindRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SOLEFOOT_YG_TRON2A_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        _exclude_arm_from_events_and_rewards(self)
        _enable_arm_control(self)
        _enable_arm_com_height_soft_limit(self)
        _enable_lidar_observations(self)
        # rough 地形下速度跟踪更难，权重相对 base (lin=1.0, ang=0.5) 提到 1.5×；
        # 转向单独再加一档（→ 1.5×base 之外再 ×1.5 ≈ base 2.25×），rough 上转向更难学。
        self.rewards.track_lin_vel_xy.weight = 1.5
        self.rewards.track_ang_vel_z.weight = 1.125
        # 命令分布：不要横移，x 负向速度减半
        self.commands.base_velocity.ranges.lin_vel_x = (-0.5, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        # push_robot 已在 base cfg 关闭（纯仿真赛）
        # rough 地形下加大期望抬脚高度防绊脚，base swing_height=0.20 -> 0.28
        # 并把 gait_reward 权重 0.75 -> 1.0，让 swing-height 跟踪更具引导性
        self.commands.gait_command.ranges.swing_height = (0.28, 0.28)
        self.rewards.gait_reward.weight = 1.0
        # 同比例放松膝盖位形约束（与 stand_still 偏离 default 惩罚有重叠，避免压制策略）：
        # knee_joint_orientation: -2.0 -> -0.7，orientation_exp_knee: 0.2 -> 0.1
        self.rewards.knee_joint_orientation.weight = -0.7
        self.rewards.orientation_exp_knee.weight = 0.1


@configclass
class SFYG_TRON2A_BlindRoughEnvCfg_PLAY(SF_TRON2A_BlindRoughEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SOLEFOOT_YG_TRON2A_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        _exclude_arm_from_events_and_rewards(self)
        _enable_arm_control(self)
        _enable_arm_com_height_soft_limit(self)
        _enable_lidar_observations(self)
        self.rewards.track_lin_vel_xy.weight = 1.5
        self.rewards.track_ang_vel_z.weight = 1.125
        self.commands.base_velocity.ranges.lin_vel_x = (-0.5, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        # PLAY 基类会 self.events.push_robot = None，这里无需再调扰动
        # 与训练 cfg 保持一致的抬脚高度与 gait 权重，方便回放对照
        self.commands.gait_command.ranges.swing_height = (0.28, 0.28)
        self.rewards.gait_reward.weight = 1.0
        self.rewards.knee_joint_orientation.weight = -0.7
        self.rewards.orientation_exp_knee.weight = 0.1


############################
# SFYG_TRON2A Blind Stair Environment
############################


@configclass
class SFYG_TRON2A_BlindStairEnvCfg(SF_TRON2A_BlindStairEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SOLEFOOT_YG_TRON2A_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.966)
        _exclude_arm_from_events_and_rewards(self)
        _enable_arm_control(self)
        _enable_lidar_observations(self)
        _configure_stair_task(self)


@configclass
class SFYG_TRON2A_BlindStairEnvCfg_PLAY(SF_TRON2A_BlindStairEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SOLEFOOT_YG_TRON2A_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.966)
        _exclude_arm_from_events_and_rewards(self)
        _enable_arm_control(self)
        _enable_lidar_observations(self)
        _configure_stair_task(self)
        self.curriculum.terrain_levels = None
        self.events.reset_robot_base.params["pose_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.events.reset_robot_base.params["velocity_range"] = {
            key: (0.0, 0.0) for key in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        self.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
        self.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)


############################
# SFYG_TRON2A TronCamp Environment
############################


@configclass
class SFYG_TRON2A_TronCampEnvCfg(SFYG_TRON2A_BlindRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_tron_camp_terrain(self)
        # Finish-based curriculum needs enough time to traverse a randomized
        # track at the evaluation-aligned 0--0.8 m/s command range.
        self.episode_length_s = 120.0
        self.events.reset_robot_base.func = mdp.reset_root_state_on_terrain
        # The compact 93 m track starts its 4 m finish zone at x=89 m.
        # Keep at least 23 m between the latest random spawn and the finish,
        # matching the previous 107 m track's 0--80 m sampling margin.
        self.events.reset_robot_base.params["pose_range"]["x"] = (0.0, 60.0)
        # Expose the policy to evaluation-like heading corrections at reset.
        # The 8 m training track leaves enough room for lateral recovery, while
        # these bounds stay inside the narrower 3 m evaluation corridor.
        self.events.reset_robot_base.params["pose_range"]["y"] = (-0.2, 0.2)
        self.events.reset_robot_base.params["pose_range"]["yaw"] = (-math.pi / 6, math.pi / 6)
        assert self.curriculum.terrain_levels is not None
        self.curriculum.terrain_levels.func = mdp.tron_camp_terrain_levels_vel
        self.curriculum.terrain_levels.params["downgrade_fraction"] = 0.5
        _configure_tron_camp_task(self)
        # Replace independently sampled yaw commands with evaluation-like
        # finish-directed PD steering. Forward speed is still sampled 0--0.8.
        self.commands.base_velocity.class_type = mdp.GoalDirectedVelocityCommand
        self.terminations.goal_reached = DoneTerm(
            func=mdp.command_goal_reached,
            params={"command_name": "base_velocity"},
        )
        self.rewards.track_lin_vel_xy.weight = 2.0
        self.rewards.track_ang_vel_z.weight = 2.0
        self.rewards.lin_vel_z.weight = -1.0
        self.rewards.ang_vel_xy.weight = -0.05
        self.rewards.action_rate_l2.weight = -0.01
        self.rewards.flat_orientation.weight = -2.5



@configclass
class SFYG_TRON2A_TronCampEnvCfg_PLAY(SFYG_TRON2A_BlindRoughEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _apply_tron_camp_terrain(self)
        # Record a single course and keep the robot framed as it progresses.
        self.scene.num_envs = 1
        self.scene.terrain.terrain_generator = self.scene.terrain.terrain_generator.replace(
            num_rows=1,
            num_cols=1,
        )
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
        self.viewer.env_index = 0
        self.viewer.eye = (-4.5, -3.0, 2.4)
        self.viewer.lookat = (0.8, 0.0, 0.75)
        self.events.reset_robot_base.func = mdp.reset_root_state_on_terrain
        self.curriculum.terrain_levels = None
        _configure_tron_camp_task(self)
        # Normal Play uses non-negative forward speed and allows only the
        # bounded yaw-rate correction produced by play.py's goal PD. Keyboard
        # Play inherits these defaults but overwrites commands at runtime.
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.8)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.6, 0.6)
        self.terminations.time_out = None

        self.events.reset_robot_base.params["pose_range"] = {
            "x": (0.0, 0.0),
            "y": (-0.7, 0.7),
            "yaw": (-math.pi / 6, math.pi / 6),
        }
        self.events.reset_robot_base.params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
        self.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)


@configclass
class SFYG_TRON2A_TronCampKeyboardEnvCfg_PLAY(SFYG_TRON2A_TronCampEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 1
        self.scene.terrain.terrain_generator = self.scene.terrain.terrain_generator.replace(
            num_rows=1,
            num_cols=1,
        )
        self.events.reset_robot_base.params["pose_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.events.reset_robot_base.params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
        self.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
        self.events.reset_robot_base.func = mdp.reset_root_state_on_terrain
        self.terminations.time_out = None
        self.rewards.gait_reward.weight = 1.2
        self.rewards.knee_joint_orientation.weight = -0.6
        self.rewards.orientation_exp_knee.weight = 0.1
