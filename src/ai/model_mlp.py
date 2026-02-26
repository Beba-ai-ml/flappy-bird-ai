import torch
import torch.nn as nn

from src.ai.noisy_linear import NoisyLinear


class FlappyDQN_MLP(nn.Module):
    """Dueling DQN with NoisyLinear for vector observations."""

    def __init__(self, input_dim: int = 9, hidden_dim: int = 128, output_dim: int = 2):
        super().__init__()

        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.value_stream = nn.Sequential(
            NoisyLinear(hidden_dim, 64),
            nn.ReLU(),
            NoisyLinear(64, 1),
        )

        self.advantage_stream = nn.Sequential(
            NoisyLinear(hidden_dim, 64),
            nn.ReLU(),
            NoisyLinear(64, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        features = self.backbone(x)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)

    def reset_noise(self) -> None:
        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.reset_noise()
