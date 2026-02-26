"""Record a demo GIF of the AI playing Flappy Bird.

Uses PIL to render frames headlessly (no display needed).
Loads sprites from assets/sprites/ and composites them onto each frame.

Usage:
    python3 scripts/record_demo.py --checkpoint checkpoints/session_mlp_v2/best_model.pt
    python3 scripts/record_demo.py --checkpoint checkpoints/session_mlp_v2/best_model.pt --episodes 3
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from PIL import Image
import torch

from src.game import FlappyGame
from src.ai.agent import DQNAgent
from src.ai.model_mlp import FlappyDQN_MLP


SPRITE_DIR = Path(__file__).parent.parent / "assets" / "sprites"


def load_sprites():
    sprites = {}
    try:
        sprites['bg'] = Image.open(SPRITE_DIR / "background-day.png").convert("RGBA")
        sprites['bird'] = [
            Image.open(SPRITE_DIR / "yellowbird-downflap.png").convert("RGBA"),
            Image.open(SPRITE_DIR / "yellowbird-midflap.png").convert("RGBA"),
            Image.open(SPRITE_DIR / "yellowbird-upflap.png").convert("RGBA"),
        ]
        sprites['pipe'] = Image.open(SPRITE_DIR / "pipe-green.png").convert("RGBA")
        sprites['pipe_top'] = sprites['pipe'].transpose(Image.FLIP_TOP_BOTTOM)
        sprites['base'] = Image.open(SPRITE_DIR / "base.png").convert("RGBA")
        sprites['digits'] = {}
        for i in range(10):
            p = SPRITE_DIR / f"{i}.png"
            if p.exists():
                sprites['digits'][str(i)] = Image.open(p).convert("RGBA")
    except FileNotFoundError:
        return None
    return sprites


def render_frame(game: FlappyGame, sprites: dict, bird_frame: int) -> Image.Image:
    W, H = FlappyGame.SCREEN_WIDTH, FlappyGame.SCREEN_HEIGHT
    frame = Image.new("RGBA", (W, H))

    bg = sprites['bg'].resize((W, H))
    frame.paste(bg, (0, 0))

    for pipe in game.pipes:
        gap_top = int(pipe['gap_y'] - FlappyGame.PIPE_GAP / 2)
        gap_bottom = int(pipe['gap_y'] + FlappyGame.PIPE_GAP / 2)
        px = int(pipe['x'])
        top_pipe = sprites['pipe_top']
        top_y = gap_top - top_pipe.height
        frame.paste(top_pipe, (px, top_y), top_pipe)
        frame.paste(sprites['pipe'], (px, gap_bottom), sprites['pipe'])

    base = sprites['base']
    base_offset = int(game.frame_count * FlappyGame.PIPE_SPEED) % base.width
    frame.paste(base, (-base_offset, FlappyGame.GROUND_Y), base)
    frame.paste(base, (-base_offset + base.width, FlappyGame.GROUND_Y), base)

    bird_sprite = sprites['bird'][bird_frame % 3]
    angle = -game.bird_velocity * 3
    angle = max(-90, min(30, angle))
    rotated = bird_sprite.rotate(angle, expand=True, resample=Image.BICUBIC)
    bx = FlappyGame.BIRD_X - rotated.width // 2
    by = int(game.bird_y) - rotated.height // 2
    frame.paste(rotated, (bx, by), rotated)

    score_str = str(game.score)
    if sprites['digits']:
        digit_imgs = [sprites['digits'][d] for d in score_str if d in sprites['digits']]
        if digit_imgs:
            total_w = sum(d.width for d in digit_imgs)
            sx = (W - total_w) // 2
            for d in digit_imgs:
                frame.paste(d, (sx, 30), d)
                sx += d.width

    return frame.convert("RGB")


def record(checkpoint_path: str, output_path: str, episodes: int = 3,
           action_repeat: int = 4, fps: int = 30, max_frames: int = 4000):
    """Record episodes by running the game frame-by-frame, rendering every frame."""
    model_kwargs = {'input_dim': 9, 'hidden_dim': 128, 'output_dim': 2}
    agent = DQNAgent(
        model_class=FlappyDQN_MLP,
        model_kwargs=model_kwargs,
        obs_shape=(9,),
        device='cpu',
    )
    agent.load_checkpoint(checkpoint_path)
    agent.policy_net.eval()

    sprites = load_sprites()
    if sprites is None:
        print("ERROR: Sprites not found in assets/sprites/")
        return

    frames = []
    frame_skip = 2  # Render every Nth game frame (reduces GIF size)

    for ep in range(episodes):
        game = FlappyGame()
        game.reset()
        game_frame = 0
        action = 0

        while game.alive and len(frames) < max_frames:
            # AI decides every action_repeat frames
            if game_frame % action_repeat == 0:
                state = game.get_state_vector()
                with torch.no_grad():
                    action = agent.select_action(state, deterministic=True)

            # Render this frame
            if game_frame % frame_skip == 0:
                bird_frame = (game_frame // 5) % 3
                img = render_frame(game, sprites, bird_frame)
                frames.append(img)

            # Step the game (action only applied on first frame of repeat)
            game.step(action if game_frame % action_repeat == 0 else 0)
            game_frame += 1

        # Render final death frame
        bird_frame = (game_frame // 5) % 3
        img = render_frame(game, sprites, bird_frame)
        frames.append(img)

        print(f"Episode {ep + 1}: score={game.score}, total_frames={len(frames)}")

        # Pause at death (0.5s)
        for _ in range(fps // 2):
            frames.append(frames[-1])

    if not frames:
        print("No frames recorded!")
        return

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    duration = int(1000 / fps)
    frames[0].save(
        str(output),
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
        optimize=True,
    )

    size_mb = output.stat().st_size / (1024 * 1024)
    print(f"Saved {len(frames)} frames to {output} ({size_mb:.1f} MB)")

    if size_mb > 10:
        print("GIF too large, reducing resolution...")
        small = [f.resize((144, 256), Image.LANCZOS) for f in frames]
        small[0].save(
            str(output), save_all=True, append_images=small[1:],
            duration=duration, loop=0, optimize=True,
        )
        print(f"Resized to {output.stat().st_size / (1024 * 1024):.1f} MB")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Record Flappy Bird AI demo GIF')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', default='assets/demo.gif')
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--action-repeat', type=int, default=4)
    parser.add_argument('--fps', type=int, default=30)
    args = parser.parse_args()
    record(args.checkpoint, args.output, args.episodes, args.action_repeat, args.fps)
