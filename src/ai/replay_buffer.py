import numpy as np
import torch
from typing import Tuple


class ReplayBuffer:
    """Fixed-size circular replay buffer with preallocated numpy arrays.

    Uses the SAC_2 driver pattern: flat numpy storage with a circular pointer
    for O(1) insertion and efficient batch sampling.
    """

    def __init__(self, capacity: int, obs_shape: tuple) -> None:
        self.capacity = capacity
        self.ptr = 0
        self.size = 0

        # Preallocated arrays — no dynamic resizing, no Python list overhead
        self.states = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store a single transition, overwriting oldest if at capacity."""
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = float(done)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a random batch and return tensors on the given device.

        Returns:
            (states, actions, rewards, next_states, dones)
            - states:      (batch, *obs_shape)
            - actions:     (batch,)
            - rewards:     (batch, 1)
            - next_states: (batch, *obs_shape)
            - dones:       (batch, 1)
        """
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.tensor(self.states[idx], dtype=torch.float32, device=device),
            torch.tensor(self.actions[idx], dtype=torch.int64, device=device),
            torch.tensor(self.rewards[idx], dtype=torch.float32, device=device).unsqueeze(1),
            torch.tensor(self.next_states[idx], dtype=torch.float32, device=device),
            torch.tensor(self.dones[idx], dtype=torch.float32, device=device).unsqueeze(1),
        )

    def __len__(self) -> int:
        return self.size
