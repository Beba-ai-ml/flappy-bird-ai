import time

from src.env import FlappyEnv
from src.renderer import FlappyRenderer
from src.ai.agent import DQNAgent
from src.ai.model_mlp import FlappyDQN_MLP
from src.ai.model_cnn import FlappyDQN_CNN


def watch(config: dict, checkpoint_path: str) -> None:
    """Watch a trained model play."""
    model_type = config.get('model_type', 'mlp')

    if model_type == 'mlp':
        model_class = FlappyDQN_MLP
        model_kwargs = {
            'input_dim': 9,
            'hidden_dim': config.get('hidden_dim', 128),
            'output_dim': 2,
        }
        env = FlappyEnv(mode='mlp')
    else:
        model_class = FlappyDQN_CNN
        model_kwargs = {
            'input_channels': config.get('stack_frames', 4),
            'output_dim': 2,
        }
        env = FlappyEnv(mode='cnn', stack_frames=config.get('stack_frames', 4))

    agent = DQNAgent(
        model_class=model_class,
        model_kwargs=model_kwargs,
        obs_shape=env.observation_shape,
        device=config.get('device', 'cpu'),
    )
    agent.load_checkpoint(checkpoint_path)
    agent.policy_net.eval()

    renderer = FlappyRenderer(env.game)

    try:
        while True:
            state = env.reset()
            done = False
            while not done:
                action = agent.select_action(state, deterministic=True)
                state, reward, done, info = env.step(action)
                # renderer.render() already calls clock.tick(60) internally
                renderer.render()
            print(f"Score: {info.get('score', 0)}")
            time.sleep(1)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        renderer.close()
