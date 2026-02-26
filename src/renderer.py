import pygame
import numpy as np
from pathlib import Path
from typing import Optional

from src.game import FlappyGame


class FlappyRenderer:
    """Pygame renderer for watching the game."""

    ASSET_DIR = Path(__file__).parent.parent / "assets" / "sprites"
    FPS = 60

    def __init__(self, game: FlappyGame) -> None:
        self.game = game
        pygame.init()
        pygame.display.set_caption("Flappy Bird AI")
        self.screen = pygame.display.set_mode(
            (FlappyGame.SCREEN_WIDTH, FlappyGame.SCREEN_HEIGHT)
        )
        self.clock = pygame.time.Clock()
        self.sprites_loaded = self._load_sprites()
        self._bird_frame = 0
        self._bird_anim_counter = 0

    def render(self) -> None:
        self.clock.tick(self.FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                raise SystemExit

        if self.sprites_loaded:
            self._draw_with_sprites()
        else:
            self._draw_fallback()

        pygame.display.flip()

    def close(self) -> None:
        pygame.quit()

    def _load_sprites(self) -> bool:
        try:
            self.bg = pygame.image.load(str(self.ASSET_DIR / "background-day.png")).convert()

            self.bird_sprites = [
                pygame.image.load(str(self.ASSET_DIR / "yellowbird-downflap.png")).convert_alpha(),
                pygame.image.load(str(self.ASSET_DIR / "yellowbird-midflap.png")).convert_alpha(),
                pygame.image.load(str(self.ASSET_DIR / "yellowbird-upflap.png")).convert_alpha(),
            ]

            pipe_img = pygame.image.load(str(self.ASSET_DIR / "pipe-green.png")).convert_alpha()
            self.pipe_bottom = pipe_img
            self.pipe_top = pygame.transform.flip(pipe_img, False, True)

            self.base = pygame.image.load(str(self.ASSET_DIR / "base.png")).convert_alpha()

            self.digit_sprites = {}
            for i in range(10):
                path = self.ASSET_DIR / f"{i}.png"
                if path.exists():
                    self.digit_sprites[str(i)] = pygame.image.load(str(path)).convert_alpha()

            return True
        except (pygame.error, FileNotFoundError):
            return False

    def _draw_with_sprites(self) -> None:
        self.screen.blit(self.bg, (0, 0))

        for pipe in self.game.pipes:
            gap_top = pipe['gap_y'] - FlappyGame.PIPE_GAP / 2
            gap_bottom = pipe['gap_y'] + FlappyGame.PIPE_GAP / 2

            top_pipe_y = gap_top - self.pipe_top.get_height()
            self.screen.blit(self.pipe_top, (pipe['x'], top_pipe_y))
            self.screen.blit(self.pipe_bottom, (pipe['x'], gap_bottom))

        base_y = FlappyGame.GROUND_Y
        base_width = self.base.get_width()
        offset = int(self.game.frame_count * FlappyGame.PIPE_SPEED) % base_width
        self.screen.blit(self.base, (-offset, base_y))
        self.screen.blit(self.base, (-offset + base_width, base_y))

        self._bird_anim_counter += 1
        if self._bird_anim_counter % 5 == 0:
            self._bird_frame = (self._bird_frame + 1) % 3
        bird_sprite = self.bird_sprites[self._bird_frame]

        angle = -self.game.bird_velocity * 3
        angle = max(-90, min(30, angle))
        rotated = pygame.transform.rotate(bird_sprite, angle)
        rect = rotated.get_rect(center=(
            FlappyGame.BIRD_X,
            int(self.game.bird_y)
        ))
        self.screen.blit(rotated, rect)

        self._draw_score()

    def _draw_fallback(self) -> None:
        self.screen.fill((78, 192, 202))

        for pipe in self.game.pipes:
            gap_top = int(pipe['gap_y'] - FlappyGame.PIPE_GAP / 2)
            gap_bottom = int(pipe['gap_y'] + FlappyGame.PIPE_GAP / 2)
            px = int(pipe['x'])
            pw = FlappyGame.PIPE_WIDTH

            pygame.draw.rect(self.screen, (40, 180, 40), (px, 0, pw, gap_top))
            pygame.draw.rect(self.screen, (30, 140, 30), (px - 2, gap_top - 26, pw + 4, 26))

            pygame.draw.rect(self.screen, (40, 180, 40), (px, gap_bottom, pw, FlappyGame.GROUND_Y - gap_bottom))
            pygame.draw.rect(self.screen, (30, 140, 30), (px - 2, gap_bottom, pw + 4, 26))

        pygame.draw.rect(self.screen, (222, 216, 149), (0, FlappyGame.GROUND_Y, FlappyGame.SCREEN_WIDTH, FlappyGame.SCREEN_HEIGHT - FlappyGame.GROUND_Y))

        bird_rect = pygame.Rect(
            FlappyGame.BIRD_X - FlappyGame.BIRD_WIDTH // 2,
            int(self.game.bird_y) - FlappyGame.BIRD_HEIGHT // 2,
            FlappyGame.BIRD_WIDTH,
            FlappyGame.BIRD_HEIGHT,
        )
        pygame.draw.rect(self.screen, (255, 255, 0), bird_rect)
        eye_x = bird_rect.right - 8
        eye_y = bird_rect.top + 6
        pygame.draw.circle(self.screen, (255, 255, 255), (eye_x, eye_y), 5)
        pygame.draw.circle(self.screen, (0, 0, 0), (eye_x + 1, eye_y), 2)

        font = pygame.font.SysFont(None, 48)
        text = font.render(str(self.game.score), True, (255, 255, 255))
        text_rect = text.get_rect(center=(FlappyGame.SCREEN_WIDTH // 2, 50))
        self.screen.blit(text, text_rect)

    def _draw_score(self) -> None:
        score_str = str(self.game.score)
        if self.digit_sprites:
            total_width = sum(self.digit_sprites[d].get_width() for d in score_str if d in self.digit_sprites)
            x = (FlappyGame.SCREEN_WIDTH - total_width) // 2
            y = 30
            for d in score_str:
                if d in self.digit_sprites:
                    self.screen.blit(self.digit_sprites[d], (x, y))
                    x += self.digit_sprites[d].get_width()
        else:
            font = pygame.font.SysFont(None, 48)
            text = font.render(score_str, True, (255, 255, 255))
            text_rect = text.get_rect(center=(FlappyGame.SCREEN_WIDTH // 2, 50))
            self.screen.blit(text, text_rect)
