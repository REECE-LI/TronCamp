"""Official TronCamp adapter for the SFYG RSL-RL policy."""

from __future__ import annotations

import math
import os
from typing import Any

import torch


POLICY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "policy.pt")

CONTROL_DT = 0.02
GAIT_FREQUENCY = 0.8
GAIT_COMMAND = (0.8, 0.5, 0.5, 0.3)
HISTORY_LENGTH = 10
POLICY_FRAME_DIM = 60
COMPACT_LIDAR_DIM = 16 * 36
MAX_FORWARD_COMMAND = 0.8
MAX_YAW_RATE_COMMAND = 0.6
MAX_POLICY_ACTION = 80.0

# Match the 16 distinct official channels used by the training observation.
_VERTICAL_INDICES = (0, 2, 4, 7, 9, 11, 13, 15, 17, 20, 22, 24, 26, 28, 30, 33)
# Raw azimuth indices are -180..179 degrees. Keep the forward -90..85 degree sector.
_HORIZONTAL_INDICES = tuple(range(90, 270, 5))


def _as_batch(tensor: Any, device: torch.device) -> torch.Tensor:
    value = torch.as_tensor(tensor, dtype=torch.float32, device=device)
    return value.unsqueeze(0) if value.ndim == 1 else value


def _build_policy_frame(proprio: torch.Tensor, step_count: int) -> torch.Tensor:
    """Convert official TRON2 proprioception to the trained 60-value layout."""
    if proprio.ndim != 2 or proprio.shape[-1] != 66:
        raise ValueError(f"expected proprio shape (batch, 66), got {tuple(proprio.shape)}")

    phase = 2.0 * math.pi * ((step_count * CONTROL_DT * GAIT_FREQUENCY) % 1.0)
    gait_phase = proprio.new_tensor((math.sin(phase), math.cos(phase))).expand(proprio.shape[0], -1)
    gait_command = proprio.new_tensor(GAIT_COMMAND).expand(proprio.shape[0], -1)
    frame = torch.cat(
        (
            proprio[:, 3:6] * 0.25,
            proprio[:, 9:12],
            proprio[:, 12:28],
            proprio[:, 30:46] * 0.05,
            proprio[:, 48:64],
            gait_phase,
            gait_command,
        ),
        dim=-1,
    )
    frame = torch.nan_to_num(frame, nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100.0, 100.0)
    if frame.shape[-1] != POLICY_FRAME_DIM:
        raise RuntimeError(f"constructed policy frame has {frame.shape[-1]} values, expected {POLICY_FRAME_DIM}")
    return frame


def _compact_lidar(extero: torch.Tensor) -> torch.Tensor:
    """Resample the evaluator's 96x360 height scan to the trained 16x36 scan."""
    if extero.ndim == 1:
        extero = extero.unsqueeze(0)
    if extero.ndim != 2 or extero.shape[-1] != 96 * 360:
        raise ValueError(f"expected extero shape (batch, 34560), got {tuple(extero.shape)}")
    scan = extero.reshape(extero.shape[0], 96, 360)
    compact = scan[:, _VERTICAL_INDICES][:, :, _HORIZONTAL_INDICES].reshape(
        extero.shape[0], COMPACT_LIDAR_DIM
    )
    return torch.nan_to_num(compact, nan=0.0, posinf=2.0, neginf=-2.0).clamp(-2.0, 2.0)


def _policy_commands(proprio: torch.Tensor) -> torch.Tensor:
    """Extract evaluator commands and cap them at the training limits."""
    commands = proprio[:, 6:9].clone()
    commands = torch.nan_to_num(commands, nan=0.0, posinf=0.0, neginf=0.0)
    commands[:, 0].clamp_(max=MAX_FORWARD_COMMAND)
    commands[:, 2].clamp_(min=-MAX_YAW_RATE_COMMAND, max=MAX_YAW_RATE_COMMAND)
    return commands


class AlgSolution:
    """Adapt official evaluator observations to the trained SFYG policy."""

    def __init__(self):
        if not os.path.isfile(POLICY_PATH):
            raise FileNotFoundError(f"policy checkpoint not found: {POLICY_PATH}")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = torch.jit.load(POLICY_PATH, map_location=self.device).eval()
        self._history: torch.Tensor | None = None
        self._step_count = 0

    def reset(self, **kwargs):
        """Clear state retained across control steps."""
        self._history = None
        self._step_count = 0

    def get_action_spec(self) -> dict[str, dict[str, Any]]:
        """Match the position-action scales used during training."""
        return {
            "leg": {"mode": "position", "scale": 0.25},
            "arm": {
                "mode": "position",
                "scale": 0.15,
                "stiffness": [80.0] * 6 + [800.0] * 2,
                "damping": [8.0] * 6 + [40.0] * 2,
            },
        }

    def _append_history(self, frame: torch.Tensor) -> torch.Tensor:
        if self._history is None or self._history.shape[0] != frame.shape[0]:
            self._history = frame.unsqueeze(1).repeat(1, HISTORY_LENGTH, 1)
        else:
            self._history = torch.roll(self._history, shifts=-1, dims=1)
            self._history[:, -1] = frame
        return self._history.reshape(frame.shape[0], HISTORY_LENGTH * POLICY_FRAME_DIM)

    def predicts(self, obs, current_score) -> dict:
        """Return 18 actions in the evaluator's fixed SFYG joint order."""
        proprio = _as_batch(obs["proprio"], self.device)
        extero_raw = obs.get("extero")
        if extero_raw is None:
            raise KeyError("TRON2 evaluation observation is missing extero")
        extero = _as_batch(extero_raw, self.device)

        frame = _build_policy_frame(proprio, self._step_count)
        history = self._append_history(frame)
        lidar = _compact_lidar(extero)
        policy_obs = torch.cat((frame, lidar), dim=-1)
        commands = _policy_commands(proprio)

        with torch.inference_mode():
            action = self.policy(history, policy_obs, commands)
        if action.ndim != 2 or action.shape != (proprio.shape[0], 16):
            raise RuntimeError(f"policy returned shape {tuple(action.shape)}, expected ({proprio.shape[0]}, 16)")
        # Keep one unstable inference step from corrupting the simulator and
        # turning all subsequent proprioception into NaN/Inf.
        action = torch.nan_to_num(
            action,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(-MAX_POLICY_ACTION, MAX_POLICY_ACTION)
        if not torch.isfinite(action).all():
            raise RuntimeError("failed to sanitize non-finite policy actions")

        grippers = torch.zeros(action.shape[0], 2, dtype=action.dtype, device=action.device)
        official_action = torch.cat((action, grippers), dim=-1)
        self._step_count += 1
        return {"action": official_action.squeeze(0).cpu().tolist(), "giveup": False}
