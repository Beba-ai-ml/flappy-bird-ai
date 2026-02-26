import torch
import torch.nn as nn

from src.ai.noisy_linear import NoisyLinear


class FlappyDQN_CNN(nn.Module):
    """Dueling DQN with CNN backbone and NoisyLinear for pixel observations.

    Architecture follows the Nature DQN paper (Mnih et al. 2015) adapted
    with Dueling heads (Wang et al. 2016) and factorized NoisyNet exploration
    (Fortunato et al. 2017).

    Input:  (batch, input_channels, 84, 84) — stacked grayscale frames
    Output: (batch, output_dim) — Q-values per action
    """

    def __init__(self, input_channels: int = 4, output_dim: int = 2):
        super().__init__()

        # CNN backbone (Nature DQN architecture)
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=8, stride=4),  # 84 → 20
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),              # 20 → 9
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),              # 9 → 7
            nn.ReLU(),
            nn.Flatten(),
        )

        conv_out_size = self._conv_out_size(input_channels)

        # Shared fully-connected layer
        self.fc = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
        )

        # Dueling heads with NoisyLinear for learned exploration
        self.value_stream = nn.Sequential(
            NoisyLinear(512, 256),
            nn.ReLU(),
            NoisyLinear(256, 1),
        )

        self.advantage_stream = nn.Sequential(
            NoisyLinear(512, 256),
            nn.ReLU(),
            NoisyLinear(256, output_dim),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _conv_out_size(self, input_channels: int, h: int = 84, w: int = 84) -> int:
        """Calculate flattened conv output size dynamically."""
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, h, w)
            out = self.conv(dummy)
        return int(out.shape[1])

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return Q-values for each action.

        Accepts both single samples (3D: C, H, W) and batches (4D: B, C, H, W).
        """
        if x.dim() == 3:
            x = x.unsqueeze(0)

        features = self.conv(x)
        features = self.fc(features)

        value = self.value_stream(features)
        advantage = self.advantage_stream(features)

        # Dueling aggregation: Q = V + (A - mean(A))
        return value + advantage - advantage.mean(dim=1, keepdim=True)

    def reset_noise(self) -> None:
        """Resample noise for all NoisyLinear layers."""
        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.reset_noise()
