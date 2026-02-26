import numpy as np
from typing import Optional


class FlappyGame:
    """Headless Flappy Bird game engine. No pygame dependency."""

    SCREEN_WIDTH = 288
    SCREEN_HEIGHT = 512
    GROUND_Y = 400
    BIRD_X = 60
    BIRD_WIDTH = 34
    BIRD_HEIGHT = 24
    PIPE_WIDTH = 52
    PIPE_GAP = 120
    PIPE_SPACING = 200
    GRAVITY = 0.5
    JUMP_VELOCITY = -8.0
    PIPE_SPEED = 3.0
    MAX_VELOCITY = 12.0

    def __init__(self) -> None:
        self.bird_y: float = 0.0
        self.bird_velocity: float = 0.0
        self.pipes: list[dict] = []
        self.score: int = 0
        self.frame_count: int = 0
        self.alive: bool = True
        self.reset()

    def reset(self) -> None:
        self.bird_y = self.SCREEN_HEIGHT / 2.0
        self.bird_velocity = 0.0
        self.pipes = []
        self.score = 0
        self.frame_count = 0
        self.alive = True
        self._spawn_initial_pipes()

    def step(self, action: int) -> tuple[float, bool, dict]:
        if not self.alive:
            return 0.0, True, {'score': self.score}

        if action == 1:
            self.bird_velocity = self.JUMP_VELOCITY

        self.bird_velocity += self.GRAVITY
        self.bird_velocity = min(self.bird_velocity, self.MAX_VELOCITY)
        self.bird_y += self.bird_velocity

        for pipe in self.pipes:
            pipe['x'] -= self.PIPE_SPEED

        self.pipes = [p for p in self.pipes if p['x'] + self.PIPE_WIDTH > -10]

        if not self.pipes or self.pipes[-1]['x'] < self.SCREEN_WIDTH - self.PIPE_SPACING:
            self._spawn_pipe(self.SCREEN_WIDTH)

        scored = False
        for pipe in self.pipes:
            if not pipe['scored'] and pipe['x'] + self.PIPE_WIDTH / 2 < self.BIRD_X:
                pipe['scored'] = True
                self.score += 1
                scored = True

        if self._check_collision():
            self.alive = False
            self.frame_count += 1
            return 0.0, True, {'score': self.score, 'scored': False}

        self.frame_count += 1
        return 0.0, False, {'score': self.score, 'scored': scored}

    def get_state_vector(self) -> np.ndarray:
        next_pipe = self._get_next_pipe()
        second_pipe = self._get_second_pipe()

        if next_pipe is not None:
            pipe_dx = (next_pipe['x'] + self.PIPE_WIDTH - self.BIRD_X) / self.SCREEN_WIDTH
            gap_center = next_pipe['gap_y'] / self.GROUND_Y
            bird_to_gap = (self.bird_y - next_pipe['gap_y']) / (self.GROUND_Y / 2.0)
            dist_to_top = (self.bird_y - (next_pipe['gap_y'] - self.PIPE_GAP / 2)) / self.GROUND_Y
            dist_to_bottom = ((next_pipe['gap_y'] + self.PIPE_GAP / 2) - self.bird_y) / self.GROUND_Y
        else:
            pipe_dx = 1.0
            gap_center = 0.5
            bird_to_gap = 0.0
            dist_to_top = 0.3
            dist_to_bottom = 0.3

        if second_pipe is not None:
            next_pipe_dx = (second_pipe['x'] + self.PIPE_WIDTH - self.BIRD_X) / self.SCREEN_WIDTH
            next_pipe_gap_y = second_pipe['gap_y'] / self.GROUND_Y
        else:
            next_pipe_dx = pipe_dx + self.PIPE_SPACING / self.SCREEN_WIDTH
            next_pipe_gap_y = 0.5

        state = np.array([
            self.bird_y / self.GROUND_Y,
            self.bird_velocity / self.MAX_VELOCITY,
            pipe_dx,
            gap_center,
            bird_to_gap,
            dist_to_top,
            dist_to_bottom,
            next_pipe_dx,
            next_pipe_gap_y,
        ], dtype=np.float32)

        return state

    def get_frame(self, size: int = 84) -> np.ndarray:
        canvas = np.zeros((self.SCREEN_HEIGHT, self.SCREEN_WIDTH), dtype=np.uint8)

        canvas[self.GROUND_Y:, :] = 100

        for pipe in self.pipes:
            px = int(pipe['x'])
            gap_top = int(pipe['gap_y'] - self.PIPE_GAP / 2)
            gap_bottom = int(pipe['gap_y'] + self.PIPE_GAP / 2)

            x0 = max(0, px)
            x1 = min(self.SCREEN_WIDTH, px + self.PIPE_WIDTH)
            if x0 < x1:
                canvas[0:gap_top, x0:x1] = 160
                canvas[gap_bottom:self.GROUND_Y, x0:x1] = 160

        by = int(self.bird_y)
        bx = self.BIRD_X
        y0 = max(0, by - self.BIRD_HEIGHT // 2)
        y1 = min(self.SCREEN_HEIGHT, by + self.BIRD_HEIGHT // 2)
        x0 = max(0, bx - self.BIRD_WIDTH // 2)
        x1 = min(self.SCREEN_WIDTH, bx + self.BIRD_WIDTH // 2)
        if y0 < y1 and x0 < x1:
            canvas[y0:y1, x0:x1] = 255

        from PIL import Image  # cached by Python after first import
        img = Image.fromarray(canvas)
        img = img.resize((size, size), Image.BILINEAR)
        return np.array(img, dtype=np.uint8)

    def _spawn_initial_pipes(self) -> None:
        start_x = self.SCREEN_WIDTH + 100
        for i in range(3):
            self._spawn_pipe(start_x + i * self.PIPE_SPACING)

    def _spawn_pipe(self, x: float) -> None:
        gap_y = float(np.random.randint(80, self.GROUND_Y - 80))
        self.pipes.append({'x': x, 'gap_y': gap_y, 'scored': False})

    def _get_next_pipe(self) -> Optional[dict]:
        for pipe in sorted(self.pipes, key=lambda p: p['x']):
            if pipe['x'] + self.PIPE_WIDTH > self.BIRD_X:
                return pipe
        return None

    def _get_second_pipe(self) -> Optional[dict]:
        found_first = False
        for pipe in sorted(self.pipes, key=lambda p: p['x']):
            if pipe['x'] + self.PIPE_WIDTH > self.BIRD_X:
                if found_first:
                    return pipe
                found_first = True
        return None

    def _check_collision(self) -> bool:
        if self.bird_y + self.BIRD_HEIGHT / 2 >= self.GROUND_Y:
            return True
        if self.bird_y - self.BIRD_HEIGHT / 2 <= 0:
            return True

        margin = 2
        bird_left = self.BIRD_X - self.BIRD_WIDTH / 2 + margin
        bird_right = self.BIRD_X + self.BIRD_WIDTH / 2 - margin
        bird_top = self.bird_y - self.BIRD_HEIGHT / 2 + margin
        bird_bottom = self.bird_y + self.BIRD_HEIGHT / 2 - margin

        for pipe in self.pipes:
            pipe_left = pipe['x']
            pipe_right = pipe['x'] + self.PIPE_WIDTH
            gap_top = pipe['gap_y'] - self.PIPE_GAP / 2
            gap_bottom = pipe['gap_y'] + self.PIPE_GAP / 2

            if bird_right > pipe_left and bird_left < pipe_right:
                if bird_top < gap_top or bird_bottom > gap_bottom:
                    return True

        return False
