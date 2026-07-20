"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../rsl_rl")))

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--checkpoint_path", type=str, default=None, help="Relative path to checkpoint file.")
parser.add_argument("--training_terrain", action="store_true", default=False, help="Use the TronCamp training terrain.")
parser.add_argument("--debug_spawn_z", action="store_true", default=False, help="Print terrain origin and robot root z diagnostics after environment reset.")
parser.add_argument("--debug_motion", action="store_true", default=False, help="Print policy commands, actions, and root motion during play.")
parser.add_argument("--goal_forward_speed", type=float, default=0.6, help="Forward speed for TronCamp Play goal steering.")
parser.add_argument("--goal_distance", type=float, default=100.0, help="Fallback goal distance when terrain endpoint metadata is unavailable.")
parser.add_argument("--goal_heading_kp", type=float, default=1.5, help="Heading-error P gain for TronCamp Play.")
parser.add_argument("--goal_yaw_rate_kd", type=float, default=0.15, help="Yaw-rate D gain for TronCamp Play.")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""


import gymnasium as gym
import os
import torch

from rsl_rl.runner import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnvCfg,DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.dict import print_dict
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
# Import extensions to set up environment tasks
import bipedal_locomotion  # noqa: F401
from bipedal_locomotion.utils.wrappers.rsl_rl import RslRlPpoAlgorithmMlpCfg, export_mlp_as_onnx, export_policy_as_jit, export_encoder_as_jit
from bipedal_locomotion.utils.goal_velocity import goal_velocity_pd_command, in_finish_corridor


def apply_training_terrain(env_cfg: ManagerBasedRLEnvCfg):
    """Replace the task terrain with the randomized TronCamp training terrain."""
    training_terrain_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../training_terrain"))
    if training_terrain_dir not in sys.path:
        sys.path.insert(0, training_terrain_dir)

    from tron_camp_training_terrain import TRON2_SPAWN_Z, TRON_CAMP_TRAINING_TERRAIN_CFG

    env_cfg.scene.terrain = TRON_CAMP_TRAINING_TERRAIN_CFG
    env_cfg.scene.robot.init_state.pos = (0.0, 0.0, TRON2_SPAWN_Z)
    print(f"[INFO] Using TronCamp training terrain from: {training_terrain_dir}")


def print_spawn_z_debug(env):
    """Print z-axis alignment diagnostics for generated terrain spawn origins."""
    unwrapped = env.unwrapped
    terrain = unwrapped.scene.terrain
    robot = unwrapped.scene["robot"]

    env_origins = getattr(terrain, "env_origins", None)
    terrain_origins = getattr(terrain, "terrain_origins", None)
    root_pos_w = robot.data.root_pos_w
    default_root_state = robot.data.default_root_state

    env_ids = torch.arange(min(8, root_pos_w.shape[0]), device=root_pos_w.device)
    print("[DEBUG][spawn_z] robot.init_state.pos:", unwrapped.cfg.scene.robot.init_state.pos)
    print("[DEBUG][spawn_z] terrain_type:", unwrapped.cfg.scene.terrain.terrain_type)
    print("[DEBUG][spawn_z] max_init_terrain_level:", unwrapped.cfg.scene.terrain.max_init_terrain_level)
    if unwrapped.cfg.scene.terrain.terrain_generator is not None:
        terrain_generator_cfg = unwrapped.cfg.scene.terrain.terrain_generator
        print("[DEBUG][spawn_z] terrain size:", terrain_generator_cfg.size)
        print("[DEBUG][spawn_z] terrain rows/cols:", terrain_generator_cfg.num_rows, terrain_generator_cfg.num_cols)
        print("[DEBUG][spawn_z] difficulty_range:", terrain_generator_cfg.difficulty_range)
    if terrain_origins is not None:
        print("[DEBUG][spawn_z] terrain.terrain_origins shape:", tuple(terrain_origins.shape))
        print("[DEBUG][spawn_z] terrain.terrain_origins z min/max:", float(terrain_origins[..., 2].min()), float(terrain_origins[..., 2].max()))
    if env_origins is not None:
        print("[DEBUG][spawn_z] terrain.env_origins sample:", env_origins[env_ids].detach().cpu().tolist())
        origin_z = env_origins[env_ids, 2]
    else:
        print("[DEBUG][spawn_z] terrain.env_origins: None")
        origin_z = torch.zeros_like(root_pos_w[env_ids, 2])
    print("[DEBUG][spawn_z] robot.default_root_state sample:", default_root_state[env_ids, :3].detach().cpu().tolist())
    print("[DEBUG][spawn_z] robot.data.root_pos_w sample:", root_pos_w[env_ids, :3].detach().cpu().tolist())
    print("[DEBUG][spawn_z] root_z_minus_origin_z:", (root_pos_w[env_ids, 2] - origin_z).detach().cpu().tolist())


def main():
    """Play with RSL-RL agent."""
    # parse configuration
    env_cfg: ManagerBasedRLEnvCfg = parse_env_cfg(
        task_name=args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs
    )
    agent_cfg: RslRlPpoAlgorithmMlpCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    if args_cli.training_terrain:
        apply_training_terrain(env_cfg)

    env_cfg.seed = agent_cfg.seed

    # specify directory for logging experiments
    if args_cli.checkpoint_path is None:
        log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
        log_root_path = os.path.abspath(log_root_path)
        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    else:
        resume_path = args_cli.checkpoint_path
    log_dir = os.path.dirname(resume_path)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if args_cli.debug_spawn_z:
        env.reset()
        print_spawn_z_debug(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)
    # load previously trained model
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)

    # obtain the trained policy for inference
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)
    encoder = ppo_runner.get_inference_encoder(device=env.unwrapped.device)

    # export policy to onnx
    if EXPORT_POLICY:
        export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
        export_policy_as_jit(
            ppo_runner.alg.actor_critic, export_model_dir
        )
        print("Exported policy as jit script to: ", export_model_dir)
        export_mlp_as_onnx(
            ppo_runner.alg.actor_critic.actor, 
            export_model_dir, 
            "policy",
            ppo_runner.alg.actor_critic.num_actor_obs,
        )
        export_mlp_as_onnx(
            ppo_runner.alg.encoder,
            export_model_dir,
            "encoder",
            ppo_runner.alg.encoder.num_input_dim,
        )
        export_encoder_as_jit(ppo_runner.alg.encoder, export_model_dir)
    # reset environment
    obs_dict = env.get_observations()
    obs = obs_dict["policy"]
    obs_history = obs_dict.get("obsHistory")
    obs_history = obs_history.flatten(start_dim=1)
    commands = obs_dict.get("commands") 

    keyboard_control = args_cli.task == "Isaac-Limx-SFYG-TRON2A-TronCamp-Keyboard-Play-v0"
    goal_pd_control = args_cli.task == "Isaac-Limx-SFYG-TRON2A-TronCamp-Play-v0"
    goal_xy = None
    finish_x_range_w = None
    if goal_pd_control:
        robot = env.unwrapped.scene["robot"]
        terrain = env.unwrapped.scene.terrain
        terrain_generator = getattr(terrain, "terrain_generator", None)
        goal_offsets = getattr(terrain_generator, "terrain_goal_offsets", None)
        if goal_offsets is not None and hasattr(terrain, "terrain_levels") and hasattr(terrain, "terrain_types"):
            goal_offsets = torch.as_tensor(goal_offsets, device=robot.device, dtype=robot.data.root_pos_w.dtype)
            terrain_indices = (terrain.terrain_levels, terrain.terrain_types)
            selected_goal_offsets = goal_offsets[terrain_indices]
            goal_xy = terrain.env_origins[:, :2] + selected_goal_offsets
            finish_x_ranges = getattr(terrain_generator, "terrain_finish_x_ranges", None)
            if finish_x_ranges is not None:
                finish_x_ranges = torch.as_tensor(
                    finish_x_ranges, device=robot.device, dtype=robot.data.root_pos_w.dtype
                )
                finish_x_range_w = terrain.env_origins[:, 0:1] + finish_x_ranges[terrain_indices]
            else:
                finish_x_range_w = torch.stack((goal_xy[:, 0] - 0.5, goal_xy[:, 0] + 0.5), dim=1)
            goal_description = (
                f"generated finish center distance="
                f"{float(selected_goal_offsets[:, 0].min()):.2f}.."
                f"{float(selected_goal_offsets[:, 0].max()):.2f} m"
            )
        else:
            goal_xy = robot.data.root_pos_w[:, :2].clone()
            goal_xy[:, 0] += args_cli.goal_distance
            finish_x_range_w = torch.stack((goal_xy[:, 0] - 0.5, goal_xy[:, 0] + 0.5), dim=1)
            goal_description = f"fallback distance={args_cli.goal_distance:.2f} m"
        print(
            "[INFO] TronCamp Play goal PD enabled:"
            f" {goal_description},"
            f" vx={args_cli.goal_forward_speed:.2f} m/s,"
            f" kp={args_cli.goal_heading_kp:.2f},"
            f" kd={args_cli.goal_yaw_rate_kd:.2f}"
        )
    if not args_cli.headless:
        from bipedal_locomotion.utils.keyboard import Keyboard
        keyboard: Keyboard = Keyboard(env.unwrapped, control_base_velocity=keyboard_control)  # type: ignore

    # simulate environment
    debug_motion_step = 0
    while simulation_app.is_running():
        if not args_cli.headless and keyboard is not None:
            if keyboard_control:
                commands = keyboard.advance()
        # run everything in inference mode
        with torch.inference_mode():
            if goal_pd_control:
                robot = env.unwrapped.scene["robot"]
                commands = goal_velocity_pd_command(
                    robot.data.root_pos_w,
                    robot.data.root_quat_w,
                    robot.data.root_ang_vel_w,
                    goal_xy,
                    forward_speed=args_cli.goal_forward_speed,
                    heading_kp=args_cli.goal_heading_kp,
                    yaw_rate_kd=args_cli.goal_yaw_rate_kd,
                    max_yaw_rate=0.6,
                )
                commands[
                    in_finish_corridor(
                        robot.data.root_pos_w,
                        finish_x_range_w,
                        goal_xy[:, 1],
                        half_width=1.5,
                    )
                ] = 0.0
                env.unwrapped.command_manager.get_command("base_velocity")[:] = commands
            # agent stepping
            debug_command = commands[0, :3].detach().clone() if args_cli.debug_motion else None
            est = encoder(obs_history)
            actions = policy(torch.cat((est, obs, commands), dim=-1).detach())
            # env stepping
            obs_dict, _, _, infos = env.step(actions)
            debug_motion_step += 1
            if args_cli.debug_motion and (debug_motion_step <= 10 or debug_motion_step % 60 == 0):
                robot = env.unwrapped.scene["robot"]
                root_pos = robot.data.root_pos_w[0]
                root_lin_vel = robot.data.root_lin_vel_w[0]
                foot_planner = getattr(env.unwrapped, "_fairy96_foot_placement_planner", None)
                terrain_debug = "" if foot_planner is None else " " + foot_planner.debug_description(0)
                print(
                    f"[DEBUG][motion] step={debug_motion_step} "
                    f"command={debug_command.detach().cpu().tolist()} "
                    f"action_norm={float(actions[0].norm()):.4f} "
                    f"root_z={float(root_pos[2]):.4f} "
                    f"root_vx={float(root_lin_vel[0]):.4f} "
                    f"root_vz={float(root_lin_vel[2]):.4f}"
                    f"{terrain_debug}"
                )
            obs = obs_dict["policy"]
            obs_history = obs_dict.get("obsHistory")
            obs_history = obs_history.flatten(start_dim=1)
            commands = obs_dict.get("commands") 

    # close the simulator
    env.close()


if __name__ == "__main__":
    EXPORT_POLICY = True
    # run the main execution
    main()
    # close sim app
    simulation_app.close()
