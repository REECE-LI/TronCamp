from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
GAIT_COMMAND = REPO_ROOT / (
    "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/commands/gait_command.py"
)
OBSERVATIONS = REPO_ROOT / (
    "exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/observations.py"
)


def test_gait_command_reset_restarts_the_internal_phase_for_selected_envs():
    source = GAIT_COMMAND.read_text()
    reset_block = source.split("def reset(self, env_ids", 1)[1]
    reset_block = reset_block.split("def __str__", 1)[0]

    assert "torch.arange(self.num_envs" in reset_block
    assert "extras = super().reset(env_ids=resolved_env_ids)" in reset_block
    assert "self.gait_indices[resolved_env_ids] = 0.0" in reset_block
    assert "self.stand_still_flag[resolved_env_ids] = False" in reset_block


def test_gait_phase_observation_uses_the_reward_phase_clock():
    source = OBSERVATIONS.read_text()
    phase_block = source.split("def get_gait_phase", 1)[1]
    phase_block = phase_block.split("def get_gait_command", 1)[0]

    assert 'get_term("gait_command")' in phase_block
    assert "command_term.gait_indices.unsqueeze(-1)" in phase_block
    assert "episode_length_buf" not in phase_block
