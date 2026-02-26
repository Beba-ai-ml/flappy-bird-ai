import pygame

from src.game import FlappyGame
from src.renderer import FlappyRenderer


def play() -> None:
    """Manual play mode."""
    pygame.init()
    game = FlappyGame()
    renderer = FlappyRenderer(game)

    try:
        while True:
            game.reset()
            while game.alive:
                action = 0
                # Process input events before renderer.render() which also
                # calls pygame.event.get() (consuming remaining events).
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        renderer.close()
                        return
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                        action = 1
                    if event.type == pygame.MOUSEBUTTONDOWN:
                        action = 1

                game.step(action)
                # renderer.render() already calls clock.tick(60) internally
                renderer.render()

            print(f"Score: {game.score}")
            pygame.time.wait(1000)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        renderer.close()
