import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Type

from src.ai.replay_buffer import ReplayBuffer


class DQNAgent:
    """Double DQN agent with NoisyNet exploration.

    Model-agnostic: receives *model_class* and *model_kwargs*, instantiates
    policy and target networks internally.  Works with any ``nn.Module`` that
    exposes ``forward(x) -> Q-values`` and ``reset_noise()``.

    Key design choices (from lessons.md):
      - eval() during greedy inference, train() during noisy exploration
      - reset_noise() called before EVERY forward pass (select_action + train_step)
      - SmoothL1Loss (Huber) for robustness to outlier rewards
      - Gradient clipping (max_norm=1.0) to prevent divergence
      - Soft target update (Polyak) every training step
      - Returns mean_q / max_q for monitoring Q-value health
    """

    def __init__(
        self,
        model_class: Type[nn.Module],
        model_kwargs: dict,
        obs_shape: tuple,
        gamma: float = 0.99,
        lr: float = 1e-4,
        buffer_size: int = 100_000,
        batch_size: int = 256,
        tau: float = 0.01,
        train_every_n_steps: int = 1,
        min_replay_size: int = 1000,
        grad_clip: float = 1.0,
        device: str = "auto",
    ) -> None:
        # ---- device ---------------------------------------------------
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # ---- networks -------------------------------------------------
        self.policy_net: nn.Module = model_class(**model_kwargs).to(self.device)
        self.target_net: nn.Module = model_class(**model_kwargs).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # target net always in eval (no noise)

        # ---- optimizer ------------------------------------------------
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss — robust to outliers

        # ---- replay buffer --------------------------------------------
        self.buffer = ReplayBuffer(buffer_size, obs_shape)

        # ---- hyperparameters ------------------------------------------
        self.gamma = gamma
        self.batch_size = batch_size
        self.tau = tau
        self.train_every_n_steps = train_every_n_steps
        self.min_replay_size = min_replay_size
        self.grad_clip = grad_clip

        # ---- counters -------------------------------------------------
        self.total_steps: int = 0
        self.total_updates: int = 0

    # ==================================================================
    # Action selection
    # ==================================================================

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> int:
        """Pick an action given a single observation.

        When *deterministic* is False (default during training), the policy net
        stays in train() mode so NoisyLinear layers inject exploration noise.
        ``reset_noise()`` is called first to get fresh noise samples.

        When *deterministic* is True (evaluation / rendering), the policy net
        is set to eval() mode so NoisyLinear layers use only their learned
        means — producing a greedy policy.
        """
        if deterministic:
            self.policy_net.eval()
        else:
            # NoisyNet exploration: train mode keeps noise active
            self.policy_net.train()
            self.policy_net.reset_noise()

        with torch.no_grad():
            state_t = torch.tensor(
                state, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            q_values = self.policy_net(state_t)

        # Restore train mode only if we were not in deterministic eval
        if not deterministic:
            self.policy_net.train()

        return int(q_values.argmax(dim=1).item())

    # ==================================================================
    # Memory
    # ==================================================================

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store a transition and bump the global step counter."""
        self.buffer.push(state, action, reward, next_state, done)
        self.total_steps += 1

    # ==================================================================
    # Training
    # ==================================================================

    def can_train(self) -> bool:
        """Check whether we have enough data and it is the right step."""
        return (
            len(self.buffer) >= self.min_replay_size
            and self.total_steps % self.train_every_n_steps == 0
        )

    def train_step(self) -> dict:
        """One Double DQN gradient step.

        Returns a dict with: loss, mean_q, max_q, grad_norm.
        """
        states, actions, rewards, next_states, dones = self.buffer.sample(
            self.batch_size, self.device
        )

        # Fresh noise for policy net before forward passes
        self.policy_net.reset_noise()

        # ---- current Q(s, a) -----------------------------------------
        all_q = self.policy_net(states)                        # (B, n_actions)
        current_q = all_q.gather(1, actions.unsqueeze(1))      # (B, 1)

        # ---- Double DQN target ----------------------------------------
        # Policy net selects the best next action; target net evaluates it.
        with torch.no_grad():
            next_q_policy = self.policy_net(next_states)
            best_next_actions = next_q_policy.argmax(dim=1, keepdim=True)

            next_q_target = self.target_net(next_states)
            next_q_value = next_q_target.gather(1, best_next_actions)  # (B, 1)

            target_q = rewards + self.gamma * next_q_value * (1.0 - dones)

        # ---- loss + backprop ------------------------------------------
        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.policy_net.parameters(), self.grad_clip
        )
        self.optimizer.step()

        # ---- soft target update (every step, like SAC_2) ---------------
        self._soft_update()
        self.total_updates += 1

        return {
            "loss": loss.item(),
            "mean_q": all_q.mean().item(),
            "max_q": all_q.max().item(),
            "grad_norm": (
                grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm
            ),
        }

    # ==================================================================
    # Target network
    # ==================================================================

    def _soft_update(self) -> None:
        """Polyak averaging: target <- tau * policy + (1 - tau) * target."""
        with torch.no_grad():
            for target_p, policy_p in zip(
                self.target_net.parameters(), self.policy_net.parameters()
            ):
                target_p.data.mul_(1.0 - self.tau).add_(policy_p.data, alpha=self.tau)

    # ==================================================================
    # Checkpointing
    # ==================================================================

    def save_checkpoint(self, path: str, **meta) -> None:
        """Save full training state so training can resume exactly.

        Includes: both network weights, optimizer state, step counters,
        and any caller-supplied metadata (episode, best_score, etc.).
        """
        checkpoint = {
            "policy_net": self.policy_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "total_steps": self.total_steps,
            "total_updates": self.total_updates,
            "meta": meta,
        }
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str) -> dict:
        """Load a checkpoint and restore all training state.

        Returns the *meta* dict that was stored alongside the checkpoint.
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.total_steps = checkpoint.get("total_steps", 0)
        self.total_updates = checkpoint.get("total_updates", 0)
        return checkpoint.get("meta", {})
