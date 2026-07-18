"""Bundle the exported SFYG encoder and actor into one TorchScript checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


class CompositePolicy(torch.nn.Module):
    def __init__(self, actor: torch.jit.ScriptModule, encoder: torch.jit.ScriptModule):
        super().__init__()
        self.actor = actor
        self.encoder = encoder

    def forward(
        self,
        history: torch.Tensor,
        policy_obs: torch.Tensor,
        commands: torch.Tensor,
    ) -> torch.Tensor:
        estimated_velocity = self.encoder(history)
        bounded_commands = torch.stack(
            (
                commands[:, 0].clamp(max=0.8),
                commands[:, 1],
                commands[:, 2].clamp(min=-0.6, max=0.6),
            ),
            dim=-1,
        )
        return self.actor(torch.cat((estimated_velocity, policy_obs, bounded_commands), dim=-1))


def build_policy(actor_path: Path, encoder_path: Path, output_path: Path) -> None:
    """Validate and combine the separately exported TorchScript modules."""
    actor = torch.jit.load(str(actor_path), map_location="cpu").eval()
    encoder = torch.jit.load(str(encoder_path), map_location="cpu").eval()
    history = torch.zeros(1, 600)
    policy_obs = torch.zeros(1, 636)
    commands = torch.zeros(1, 3)

    with torch.inference_mode():
        estimated_velocity = encoder(history)
        if estimated_velocity.shape != (1, 3):
            raise ValueError(f"encoder returned {tuple(estimated_velocity.shape)}, expected (1, 3)")
        action = actor(torch.cat((estimated_velocity, policy_obs, commands), dim=-1))
        if action.shape != (1, 16):
            raise ValueError(f"actor returned {tuple(action.shape)}, expected (1, 16)")

    composite = CompositePolicy(actor, encoder).eval()
    traced = torch.jit.trace(composite, (history, policy_obs, commands), strict=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(output_path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True, help="Exported 642-to-16 actor TorchScript file")
    parser.add_argument("--encoder", type=Path, required=True, help="Exported 600-to-3 encoder TorchScript file")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("policy.pt"))
    args = parser.parse_args()
    build_policy(args.actor, args.encoder, args.output)
    print(f"Saved composite policy to {args.output}")


if __name__ == "__main__":
    main()
