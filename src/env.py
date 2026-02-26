import numpy as np
from collections import deque

from src.game import FlappyGame


class FlappyEnv:
    """Gym-like RL environment for Flappy Bird."""

    def __init__(self, mode: str = 'mlp', stack_frames: int = 4, action_repeat: int = 1) -> None:
        self.mode = mode
        self.stack_frames = stack_frames
        self.action_repeat = action_repeat
        self.game = FlappyGame()
        self._frame_stack: deque = deque(maxlen=stack_frames)

    def reset(self) -> np.ndarray:
        self.game.reset()
        if self.mode == 'mlp':
            return self.game.get_state_vector()
        else:
            frame = self.game.get_frame()
            for _ in range(self.stack_frames):
                self._frame_stack.append(frame)
            return np.array(self._frame_stack, dtype=np.float32) / 255.0

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        total_reward = 0.0
        done = False
        info = {}

        for _ in range(self.action_repeat):
            _, done, info = self.game.step(action)

            if done:
                total_reward += -1.0
                break
            else:
                # Gap-proximity reward: closer to gap center = higher reward
                next_pipe = self.game._get_next_pipe()
                if next_pipe is not None:
                    gap_center = next_pipe['gap_y']
                    distance_to_center = abs(self.game.bird_y - gap_center)
                    max_distance = self.game.GROUND_Y / 2.0
                    proximity = 1.0 - (distance_to_center / max_distance)
                    total_reward += 0.1 * max(proximity, 0.0)

                if info.get('scored', False):
                    total_reward += 1.0

        if self.mode == 'mlp':
            obs = self.game.get_state_vector()
        else:
            frame = self.game.get_frame()
            self._frame_stack.append(frame)
            obs = np.array(self._frame_stack, dtype=np.float32) / 255.0

        info['score'] = self.game.score
        return obs, total_reward, done, info

    @property
    def observation_shape(self) -> tuple:
        if self.mode == 'mlp':
            return (9,)
        else:
            return (self.stack_frames, 84, 84)

    @property
    def action_space_n(self) -> int:
        return 2
