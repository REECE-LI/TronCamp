# 当前 `main` 分支训练设计梳理（由Codex进行整理）

> 分支：`main`  
> HEAD：`6e3141a`（增加了固定视角的视频录制）  
> 整理日期：2026-07-20  
> 范围：SFYG TRON2A 的 Flat、Rough、Stair 与 TronCamp 训练配置。本文只描述当前 `main`，不会把 `base-51` 的后续修改混入现状。

## 1. 一句话总结

当前方案的核心不是堆很多奖励，而是把评测任务拆成一个闭环：

```text
评测顺序一致、参数随机的赛道
        ↓
地形表面感知的随机出生
        ↓
指向终点的 PD 速度指令
        ↓
Fairy96 当前观测 + 10 帧本体历史
        ↓
速度估计器 + 16 关节全身策略
        ↓
地形相对机身高度、动态抬脚、落脚区奖励
        ↓
以“真正到达终点”为升级条件的课程学习
```

它的主要巧思是：保留评测的任务结构，但随机化障碍参数；让策略学习“如何通过这一类障碍”，而不是背住一张固定地图。

## 2. 训练地形：顺序不变，几何随机

TronCamp 训练赛道固定采用评测式 S1–S8 顺序，但每条赛道独立随机坡度、楼梯和高台参数：

| 分段 | 当前长度 | 随机内容 |
|---|---:|---|
| S1 平地 | 20 m | 固定 |
| S2 上坡 | 15 m | 坡度 10–15° |
| S3 下坡 | 15 m | 与上坡对称 |
| S4 过渡平地 | 6 m | 固定 |
| S5 上楼梯 | 10 m | 6–10 级，阶高 0.10–0.20 m，阶宽 0.28–0.34 m |
| S6 下楼梯 | 10 m | 与上楼梯共用随机参数 |
| S7 恢复平地 | 10 m | 固定 |
| S8 三个高台 | 17 m | 高度分段递增，台面尺寸与间距随机 |
| 终点区 | 4 m | 固定 |

整条赛道长 107 m、宽 8 m。训练时生成 `10 × 10 = 100` 条赛道，地形难度随行递增，同时每个 cell 保留独立随机性。

这里有三个值得保留的设计：

1. **任务顺序对齐、数值不过拟合。** 策略始终按平地、坡、楼梯、高台的顺序学习，保留任务先验；具体坡度和尺寸变化，避免只记动作时间表。
2. **难度与随机性混合。** 坡度、阶高等参数不是单纯随 curriculum 线性增长，而是将 difficulty 与随机采样混合，因此同一难度层仍有几何多样性。
3. **地形碰撞安全检查。** 自定义 terrain generator 会检查封闭 mesh 的体积方向，提前阻止法线翻转导致的 PhysX 单面碰撞穿透。

相关实现：[`training_terrain/mixed_terrain.py`](training_terrain/mixed_terrain.py)、[`training_terrain/terrain_base.py`](training_terrain/terrain_base.py)、[`training_terrain/tron_camp_training_terrain.py`](training_terrain/tron_camp_training_terrain.py)。

## 3. 随机出生不是简单改坐标，而是贴着真实地形放置

TronCamp 训练从赛道 `x = 0–80 m`、`y = ±0.1 m` 随机开始。出生函数会从采样点上方向下 raycast，找到生成地形的真实表面，再将机器人放到表面上方正确的初始高度。

这解决了两个问题：

- 随机出生到坡面、楼梯或高台时，不会悬空或埋入 mesh；
- 一条长赛道的后半段障碍不必等待机器人每回合从起点走过去，样本利用率明显更高。

出生点还会被记录为该 episode 的起点，课程学习统计的是“本回合实际走了多远”，不会把地形 cell 的世界坐标误当进度。

相关实现：[`events.py`](exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/events.py)、[`limx_solefoot_yg_tron2a_env_cfg.py`](exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/robots/limx_solefoot_yg_tron2a_env_cfg.py)。

## 4. 目标 PD 指令：训练时就模拟评测导航器

普通 locomotion 训练通常独立采样前进速度和 yaw rate；当前 TronCamp 改成了 `GoalDirectedVelocityCommand`：

- 前进速度仍从 `0–0.8 m/s` 采样；
- 每个控制步根据“机器人当前位置 → 当前赛道终点”计算期望航向；
- yaw 指令采用 `kp = 1.5`、`kd = 0.15`，并限制在 `±0.6 rad/s`；
- 偏航误差越大，前进速度按 `cos(heading_error)` 自动降低，避免一边严重偏航一边高速冲出路线；
- 进入终点 x 区间后自动置零命令并结束 episode。

这相当于把上层导航器也纳入训练分布，使 policy 学到的是“服从连续变化的转向命令”，而不是只会直行或响应随机急转。

相关实现：[`goal_velocity_command.py`](exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/commands/goal_velocity_command.py)、[`goal_velocity.py`](exts/bipedal_locomotion/bipedal_locomotion/utils/goal_velocity.py)。

## 5. 观测结构：当前帧负责反应，历史负责估速

策略使用两条信息通路：

- **当前 policy observation**：角速度、投影重力、16 个受控关节的位置与速度、上一动作、步态相位、步态参数，以及压缩 LiDAR；
- **10 帧本体历史**：不含 LiDAR，由 MLP encoder 压缩为 3 维速度估计，再与当前观测和 3 维速度指令一起输入 actor。

这种结构的好处是：

- 不把真实线速度直接交给 actor，降低对仿真特权状态的依赖；
- 历史编码器可以从关节、姿态和动作变化中估计运动状态；
- LiDAR 只放当前帧，避免把高维扫描复制 10 次。当前每帧本体历史为 60 维，10 帧共 600 维。

PPO actor/critic 均为 `[512, 256, 128]` ELU MLP，速度 encoder 为 `[256, 128] → 3`。TronCamp 每个环境 rollout 24 步，checkpoint 每 500 iteration 保存一次。

相关实现：[`on_policy_runner.py`](rsl_rl/rsl_rl/runner/on_policy_runner.py)、[`limx_rsl_rl_ppo_cfg.py`](exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/agents/limx_rsl_rl_ppo_cfg.py)。

## 6. Fairy96：保留官方几何，压缩到有效前向区域

仿真传感器按官方 Fairy96 几何建立：96 通道、水平 360°、1° 分辨率、最大距离 30 m，安装在 base 上并以 base 对齐。

策略没有直接吃 `96 × 360 = 34560` 个值，而是确定性选择：

- 16 个向下的垂直通道；
- 前向 180° 范围内每 5° 取一点，共 36 个方位；
- 最终得到 `16 × 36 = 576` 维。

训练 policy 端加入 `std = 0.01` 的高斯噪声，critic 使用无噪声扫描；传感器以 0.1 s 更新，即控制频率 50 Hz 下的 10 Hz LiDAR。训练和提交适配器共用同一组选点索引，减少部署时的观测错位。

相关实现：[`fairy96.py`](exts/bipedal_locomotion/bipedal_locomotion/utils/fairy96.py)、[`observations.py`](exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/observations.py)。

## 7. LiDAR 不只作为输入，还被复用为时序局部地面图

当前实现从每帧 Fairy96 中稀疏抽取最低的 3 个通道、前方约 ±10° 的 6 个方位，共 18 个点，并缓存 80 帧世界坐标点云。按 10 Hz 更新计算，相当于约 8 秒的局部地形记忆。

查询某个脚下或前方位置的地面高度时，会：

1. 在缓存中寻找半径内最近的最多 8 个点；
2. 使用中位数抵抗边缘点和离群值；
3. 若局部没有有效点，再从当前扫描中选择最接近预测地面的点作为 fallback；
4. 按 query 逐个计算，避免在 4096 环境下构造巨大的 `[env, query, point, xy]` 临时张量。

同一个 estimator 被机身高度、动态抬脚和落脚规划共享，既保证这些奖励看到同一张“地面图”，又避免重复维护多份缓存。

相关实现：[`fairy96_ground.py`](exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/fairy96_ground.py)。

## 8. 地形相对奖励：目标随障碍变化，而不是固定世界高度

### 8.1 机身高度

`base_height` 不再用世界 z 直接判断，而是以 LiDAR 估计的局部地面为基准，目标相对高度为 0.70 m。机器人上坡或站上高台后不会因为世界高度变化被错误惩罚。

### 8.2 动态抬脚

每只脚在当前落点前方 0.35 m 查询地面，目标 clearance 为：

```text
target = clamp(0.30 m + 前方地面高差, 0.18 m, 0.45 m)
```

再用步态相位生成正弦摆动弧线，只在 swing phase 奖励脚高跟踪。与此同时，旧 `gait_reward` 中基于绝对世界高度的分量被关闭，避免两个高度目标相互打架。

### 8.3 落脚区规划

前方以 0.15 m 间隔查询 8 个点，根据高度剖面分类为：平地、沟槽、下台阶或上高台。只有连续平台样本才被识别为台阶/高台，可过滤单个噪声点和障碍边缘。

在脚离地瞬间锁定落脚区；摆动过程中根据“落脚误差是否缩小”提供 shaping；首次触地时，落在区间内给正奖励，否则给负奖励。沟槽、下台阶和上高台分别独立记录，便于看曲线判断哪类障碍退化。

相关实现：[`terrain_aware.py`](exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/terrain_aware.py)、[`terrain_foot_placement.py`](exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/terrain_foot_placement.py)、[`rewards.py`](exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/rewards.py)。

## 9. 全身策略：机械臂可参与平衡，但被软约束

策略动作从原来的 10 个腿关节扩展到 16 个关节：10 腿 + 6 臂。腿动作 scale 为 0.25，机械臂为 0.15；两个夹爪不交给策略，以高刚度锁定在默认开合位置。

为了避免“加了机械臂后所有原奖励和随机化都误伤机械臂”，配置做了明确的身体分区：

- 腿/躯干负责原有物理随机化、关节 reset 和多数 locomotion 约束；
- 机械臂单独使用默认位姿偏差、功率和相对 COM 运动惩罚；
- 角动量惩罚同时考虑躯干、机械臂和总系统的角动量及其变化率；
- 机械臂相对躯干 COM 高度设置软上限，防止策略用夸张举臂投机稳定。

这是一个比较好的折中：允许机械臂成为主动平衡器，但不让它主导动作空间或破坏已经学好的腿部步态。

相关实现：[`solefoot_yg_tron2a_cfg.py`](exts/bipedal_locomotion/bipedal_locomotion/assets/config/solefoot_yg_tron2a_cfg.py)、[`limx_solefoot_yg_tron2a_env_cfg.py`](exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/robots/limx_solefoot_yg_tron2a_env_cfg.py)。

## 10. 奖励组合：任务推进、稳定性和动作质量分层

当前 TronCamp 的主要奖励意图可以分为四层：

| 层次 | 代表项 | 目的 |
|---|---|---|
| 完成任务 | 速度跟踪、yaw 跟踪、正向进度 | 保证机器人确实向终点移动并服从转向 |
| 障碍技能 | 动态抬脚、沟槽/下台阶/高台落脚 | 学会不同障碍的脚部策略 |
| 机体稳定 | 相对机身高度、竖直速度、横滚俯仰角速度、平姿态、角动量 | 降低摔倒和大幅摆动 |
| 动作质量 | action rate、二阶 action smoothness、力矩/功率、脚滑、触地姿态 | 减少抖动、打滑和暴力动作 |

另外增加了两项边界型速度惩罚：实际前进速度超过 `max(命令 + 0.05, 0.8)` 后二次惩罚；实际 yaw rate 超过 `max(|命令| + 0.05, 0.6)` 后二次惩罚。它们用于避免策略通过高速冲刺或过度旋转刷正向进度。

当前 TronCamp helper 中的重要权重为：

- `track_lin_vel_xy = 2.0`
- `track_ang_vel_z = 2.0`，训练类最终覆盖为 `1.5`
- `forward_progress = 0.5`
- `forward_overspeed = -2.0`
- `yaw_rate_overspeed = -2.0`
- `terrain_aware_swing_height = 0.5`
- `gully/down_stair/platform = 1.0 / 0.8 / 1.0`
- `action_smoothness = -0.003`
- `action_rate_l2` 在训练类最终为 `-0.01`
- `feet_air_time = 0.25`

## 11. 课程学习：用“完赛”升级，而不是只看走了多远

课程升级条件是进入该 cell 的终点区；未完赛时，如果实际位移小于累计期望位移的 50%，则降级。原地站立样本不参与升级/降级。

相比单纯使用“走过地形长度的一半”判断，这种方式更贴近最终目标：

- 从赛道后半段出生也能公平统计；
- 低速度命令不会因为绝对距离较短被误判失败；
- 真正完成路线才升级，不鼓励只在容易区段走远。

相关实现：[`curriculums.py`](exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/curriculums.py)、[`terminations.py`](exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/terminations.py)。

## 12. 训练稳定性和工程细节

- Flat/Rough 使用标准 PPO 初始学习率 `1e-3`；Stair 和 TronCamp 假设从已收敛 Rough 策略微调，将 actor/critic 与 encoder 学习率都降到 `5e-5`，避免加载后第一次更新破坏已有步态。
- checkpoint loader 对形状不匹配的 actor、critic 和 encoder 参数选择性加载，便于从 10 关节策略迁移到 16 关节策略；代价是必须认真检查 warning，不能把“部分加载”误认为完整恢复。
- gait command 在 reset 时将相位归零，防止新 episode 沿用上一回合的摆动相位。
- 物理步长为 0.005 s，decimation 为 4，因此策略控制周期为 0.02 s（50 Hz）。
- 增大 GPU rigid patch 和 collision stack 容量，避免 4096 并行环境、复杂 mesh 与大量接触点导致 PhysX 缓冲区不足。
- 当前明确关闭质量、摩擦、执行器增益、COM 和外力 push 等 domain randomization，目标是纯仿真评测对齐，而不是 sim-to-real 泛化。

## 13. 当前 `main` 的边界与风险

下面这些不是推测，而是当前 `main` 与后续 `base-51` 配置的实际差异。阅读旧训练曲线或继续训练时需要特别注意。

1. **训练赛道宽 8 m，但计分走廊只有 3 m。** 当前没有横向偏移惩罚，也没有 `|y| > 1.5 m` 终止，策略可能学会在宽场地绕障碍。
2. **终点判定只检查 x。** 即使横向已经越出计分走廊，只要进入终点 x 区间也会被标为成功并升级。
3. **初始 yaw 没有随机化。** 当前训练出生为 `y = ±0.1 m、yaw = 0`，对初始偏航和较大横向误差的恢复训练不足。
4. **LiDAR 未屏蔽相邻跑道。** 30 m 射程可能命中并行生成的其他赛道；当前 `main` 没有按本跑道 `±1.5 m` 动态遮罩。
5. **落脚奖励没有“每次障碍只触发一次”的 encounter gate。** 同一高台仍可能在连续步态中重复触发落脚奖励。
6. **稀疏 touchdown 事件直接返回给 RewardManager。** 事件值还会再乘 `dt = 0.02`，因此配置权重并不等于一次落脚的最终贡献。
7. **稳定性配置较弱。** 当前为 `action_smoothness = -0.003`、`feet_air_time = 0.25`，没有恢复到 Stair 使用的 `-0.01 / 0.75`。
8. **TronCamp 动态抬脚上限仍是 0.45 m。** 当前 `main` 不是后来尝试过的 0.60 m 配置。
9. **平地区段占比较高。** 107 m 中 S1/S4/S7 共 36 m，单位采样距离内的有效障碍密度偏低。

这些问题解释了为什么当前设计整体思路不错，但策略仍可能出现“训练曲线好看、提交却越界”“直线状态不错、带初始 yaw 就失控”或“落脚奖励上涨但真实通过率没同步上涨”。

## 14. 当前分支最值得复用的部分

如果后续重构训练配置，建议优先保留：

1. 评测顺序一致、障碍参数随机的 mixed track；
2. 基于真实 mesh raycast 的随机出生；
3. 终点 PD 指令与累计期望距离 curriculum；
4. 官方 Fairy96 索引与训练/提交统一；
5. 共享的时序局部地面 estimator；
6. 地形相对机身高度和动态抬脚目标；
7. 机械臂与腿/躯干分区后的全身控制；
8. 从 Rough 到 Stair/TronCamp 的低学习率微调。

需要优先修正的则是：走廊约束、终点横向有效性、随机 yaw/横向初始化、相邻跑道 LiDAR 遮罩，以及落脚奖励的一次性 gating。
