import json
import random
import numpy as np
from collections import deque
from pathlib import Path

from src.env import FlappyEnv
from src.ai.agent import DQNAgent
from src.ai.model_mlp import FlappyDQN_MLP
from src.ai.model_cnn import FlappyDQN_CNN
from src.utils.logger import CSVLogger


def train(config: dict, session_id: str, resume_path: str = None) -> None:
    """
    Full training loop with logging and checkpointing.
    Runs indefinitely until Ctrl+C.
    """
    # 1. Setup session directory
    session_dir = Path(f"checkpoints/session_{session_id}")
    session_dir.mkdir(parents=True, exist_ok=True)

    # Save config for reproducibility
    with open(session_dir / "config.json", 'w') as f:
        json.dump(config, f, indent=2)

    # 2. Select model based on config
    model_type = config.get('model_type', 'mlp')
    if model_type == 'mlp':
        model_class = FlappyDQN_MLP
        model_kwargs = {
            'input_dim': 9,
            'hidden_dim': config.get('hidden_dim', 128),
            'output_dim': 2,
        }
        env = FlappyEnv(mode='mlp', action_repeat=config.get('action_repeat', 4))
    else:  # cnn
        model_class = FlappyDQN_CNN
        model_kwargs = {
            'input_channels': config.get('stack_frames', 4),
            'output_dim': 2,
        }
        env = FlappyEnv(mode='cnn', stack_frames=config.get('stack_frames', 4), action_repeat=config.get('action_repeat', 4))

    # 3. Create agent
    agent = DQNAgent(
        model_class=model_class,
        model_kwargs=model_kwargs,
        obs_shape=env.observation_shape,
        gamma=config.get('gamma', 0.99),
        lr=config.get('learning_rate', 1e-4),
        buffer_size=config.get('replay_buffer_size', 100_000),
        batch_size=config.get('batch_size', 256),
        tau=config.get('tau', 0.01),
        train_every_n_steps=config.get('train_every_n_steps', 1),
        min_replay_size=config.get('min_replay_size', 1000),
        grad_clip=config.get('grad_clip', 1.0),
        device=config.get('device', 'auto'),
    )

    # 4. Resume from checkpoint if provided
    start_episode = 0
    best_reward = float('-inf')
    if resume_path:
        meta = agent.load_checkpoint(resume_path)
        start_episode = meta.get('episode', 0) + 1
        best_reward = meta.get('best_reward', float('-inf'))
        print(f"Resumed from episode {start_episode}, best_reward={best_reward:.1f}")

    # 5. Setup logging
    csv_logger = CSVLogger(session_dir / "training.csv")

    # 6. Training state
    scores_window = deque(maxlen=100)
    save_freq = config.get('save_freq', 500)

    print(f"Training {model_type.upper()} on {agent.device}")
    print(f"Session: {session_dir}")
    print(f"Press Ctrl+C to stop and save checkpoint.")

    episode = start_episode
    try:
        while True:
            state = env.reset()
            episode_reward = 0.0
            episode_steps = 0
            episode_losses = []
            episode_mean_qs = []
            episode_max_qs = []
            episode_grad_norms = []
            done = False
            warmup = len(agent.buffer) < agent.min_replay_size

            while not done:
                if warmup:
                    action = random.randint(0, 1)
                else:
                    action = agent.select_action(state)
                next_state, reward, done, info = env.step(action)
                agent.remember(state, action, reward, next_state, done)

                if agent.can_train():
                    warmup = False
                    train_info = agent.train_step()
                    episode_losses.append(train_info['loss'])
                    episode_mean_qs.append(train_info['mean_q'])
                    episode_max_qs.append(train_info['max_q'])
                    episode_grad_norms.append(train_info['grad_norm'])

                state = next_state
                episode_reward += reward
                episode_steps += 1

            score = info.get('score', 0)
            scores_window.append(score)
            mean_score_100 = np.mean(scores_window)
            avg_loss = np.mean(episode_losses) if episode_losses else 0.0
            avg_mean_q = np.mean(episode_mean_qs) if episode_mean_qs else 0.0
            avg_max_q = np.mean(episode_max_qs) if episode_max_qs else 0.0
            avg_grad_norm = np.mean(episode_grad_norms) if episode_grad_norms else 0.0

            # CSV logging
            csv_logger.write({
                'episode': episode,
                'score': score,
                'reward': round(episode_reward, 4),
                'steps': episode_steps,
                'loss': round(avg_loss, 6),
                'mean_q': round(avg_mean_q, 4),
                'max_q': round(avg_max_q, 4),
                'grad_norm': round(avg_grad_norm, 4),
                'mean_score_100': round(float(mean_score_100), 2),
            })

            # Console output every 10 episodes
            if episode % 10 == 0:
                print(f"Ep {episode:5d} | Score: {score:3d} | "
                      f"Mean(100): {mean_score_100:.1f} | "
                      f"Reward: {episode_reward:.1f} | "
                      f"Loss: {avg_loss:.4f} | "
                      f"Steps: {agent.total_steps}")

            # Periodic checkpointing
            if episode % save_freq == 0 and episode > 0:
                path = session_dir / f"checkpoint_ep{episode}.pt"
                agent.save_checkpoint(str(path), episode=episode, best_reward=best_reward)

            # Best model checkpointing
            if episode_reward > best_reward:
                best_reward = episode_reward
                path = session_dir / "best_model.pt"
                agent.save_checkpoint(str(path), episode=episode, best_reward=best_reward)

            # Deterministic eval every 50 episodes
            if episode % 50 == 0 and not warmup:
                eval_env = FlappyEnv(mode=model_type, action_repeat=config.get('action_repeat', 4))
                eval_scores = []
                agent.policy_net.eval()
                for _ in range(5):
                    es = eval_env.reset()
                    ed = False
                    while not ed:
                        ea = agent.select_action(es, deterministic=True)
                        es, _, ed, ei = eval_env.step(ea)
                    eval_scores.append(ei.get('score', 0))
                agent.policy_net.train()
                eval_mean = np.mean(eval_scores)
                print(f"  [EVAL] Ep {episode} | Deterministic mean(5): {eval_mean:.1f} | scores: {eval_scores}")

            episode += 1

    except KeyboardInterrupt:
        print(f"\nTraining interrupted at episode {episode}. Saving...")
        path = session_dir / f"checkpoint_ep{episode}.pt"
        agent.save_checkpoint(str(path), episode=episode, best_reward=best_reward)
        print(f"Checkpoint saved to {path}")

    finally:
        csv_logger.close()
