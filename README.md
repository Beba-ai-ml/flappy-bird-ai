# Flappy Bird AI

A Flappy Bird replica with two neural network agents that learn to play from scratch using reinforcement learning. The MLP agent uses a 9-feature state vector; the CNN agent learns directly from pixels.

![Demo](assets/demo.gif)

---

## Key Features

- **Dueling Double DQN** -- separate value and advantage streams with Double DQN target evaluation
- **NoisyNet exploration** -- factorized Gaussian noise replaces epsilon-greedy (Fortunato et al. 2017)
- **Two model variants** -- lightweight MLP (51K params) and CNN Nature DQN (2.2M params)
- **Gap-proximity reward shaping** -- directional signal guides the agent toward pipe gaps
- **Action repeat** -- agent decides every 4 game frames (MLP), reducing noise in replay buffer
- **Headless game engine** -- pure numpy physics with no pygame dependency during training
- **Sprite-based renderer** -- original Flappy Bird assets with animated bird rotation
- **Session management** -- CSV logging, periodic checkpoints, graceful Ctrl+C resume

---

## Architecture

```
main.py (argparse: --mode train/watch/play --model mlp/cnn --session NAME)
  |
  +-- FlappyGame          Headless engine (numpy). Physics, collision, scoring.
  |     |
  |     +-- get_state_vector()   9 normalized features for MLP
  |     +-- get_frame()          84x84 grayscale for CNN
  |
  +-- FlappyEnv            Gym-like wrapper. Reward shaping + action repeat.
  |
  +-- DQNAgent              Model-agnostic Double DQN + NoisyNet
  |     |
  |     +-- FlappyDQN_MLP   9 -> 128 -> 128 -> Dueling NoisyLinear -> 2
  |     +-- FlappyDQN_CNN   4x84x84 -> Nature DQN conv -> 512 -> Dueling NoisyLinear -> 2
  |     |
  |     +-- ReplayBuffer    Circular numpy arrays, O(1) push, random sample
  |
  +-- FlappyRenderer        Pygame sprite renderer (watch/play modes only)
  +-- CSVLogger              Per-episode metrics to training.csv
```

### Network Architecture (MLP)

```
Input (9 features)
  |
  Linear(9, 128) -> ReLU -> Linear(128, 128) -> ReLU        [backbone]
  |                                                |
  NoisyLinear(128,64) -> ReLU -> NoisyLinear(64,1)    [value stream V(s)]
  NoisyLinear(128,64) -> ReLU -> NoisyLinear(64,2)    [advantage stream A(s,a)]
  |
  Q(s,a) = V(s) + A(s,a) - mean(A)                    [dueling aggregation]
```

### State Vector (9 features)

| Index | Feature | Normalization | Range |
|-------|---------|--------------|-------|
| 0 | Bird Y position | / GROUND_Y | [0, 1] |
| 1 | Bird velocity | / MAX_VELOCITY | [-0.67, 1] |
| 2 | Distance to next pipe | / SCREEN_WIDTH | [0, 1.3] |
| 3 | Next pipe gap center | / GROUND_Y | [0.2, 0.8] |
| 4 | Bird-to-gap offset | / (GROUND_Y/2) | [-1.5, 1.5] |
| 5 | Distance to gap top edge | / GROUND_Y | [-0.3, 1] |
| 6 | Distance to gap bottom edge | / GROUND_Y | [-0.3, 1] |
| 7 | Distance to second pipe | / SCREEN_WIDTH | [0.7, 2] |
| 8 | Second pipe gap center | / GROUND_Y | [0.2, 0.8] |

### Reward Structure

| Event | Reward |
|-------|--------|
| Alive (per frame) | 0 -- 0.1 (proximity to gap center) |
| Pass a pipe | +1.0 |
| Death | -1.0 |

---

## Quick Start

```bash
git clone https://github.com/Beba-ai-ml/flappy-bird-ai.git
cd flappy-bird-ai
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

### Train

```bash
# MLP agent (fast -- learns in ~5-20K episodes)
python3 main.py --mode train --model mlp --session mlp_1

# CNN agent (slow -- learns from pixels, ~50-200K episodes)
python3 main.py --mode train --model cnn --session cnn_1

# Resume training from checkpoint
python3 main.py --mode train --model mlp --session mlp_1 \
    --resume checkpoints/session_mlp_1/checkpoint_ep5000.pt
```

### Watch AI play

```bash
python3 main.py --mode watch --model mlp --session mlp_1
# Loads best_model.pt from the session directory
```

### Play manually

```bash
python3 main.py --mode play
# Space or click to flap
```

### Record demo GIF

```bash
python3 scripts/record_demo.py \
    --checkpoint checkpoints/session_mlp_1/best_model.pt \
    --episodes 3 --output assets/demo.gif
```

---

## How It Works

### Double DQN with NoisyNet

The agent uses **Double DQN** to avoid Q-value overestimation: the policy network selects the best next action, but the target network evaluates its value. **NoisyNet** replaces epsilon-greedy exploration with learned parametric noise in the final layers -- the network decides how much to explore based on state uncertainty.

### Gap-Proximity Reward

Instead of a flat survival bonus, the agent receives a reward proportional to how close it is to the center of the next pipe gap. This gives the network a gradient toward the goal, not just "stay alive." Combined with +1.0 per pipe passed and -1.0 on death.

### Action Repeat (Frame Skip)

The MLP agent decides every 4 game frames. This reduces the replay buffer size by 75% while making each stored transition more meaningful. The same action is held for 4 consecutive frames.

---

## Configuration

### MLP (`config/dqn_mlp.yaml`)

| Parameter | Value | Description |
|-----------|-------|-------------|
| hidden_dim | 128 | MLP backbone width |
| gamma | 0.99 | Discount factor |
| learning_rate | 1e-4 | Adam optimizer LR |
| batch_size | 256 | Replay buffer sample size |
| replay_buffer_size | 500,000 | Max stored transitions |
| tau | 0.005 | Polyak averaging coefficient |
| train_every_n_steps | 1 | Gradient steps per env step |
| min_replay_size | 5,000 | Warmup transitions (random policy) |
| grad_clip | 1.0 | Max gradient norm |
| action_repeat | 4 | Frames per agent decision |

### CNN (`config/dqn_cnn.yaml`)

| Parameter | Value | Description |
|-----------|-------|-------------|
| stack_frames | 4 | Stacked grayscale frames |
| learning_rate | 2.5e-4 | Adam optimizer LR |
| batch_size | 128 | Replay buffer sample size |
| replay_buffer_size | 100,000 | Max stored transitions |
| tau | 0.005 | Polyak averaging coefficient |
| train_every_n_steps | 4 | Gradient steps per 4 env steps |
| min_replay_size | 10,000 | Warmup transitions |
| grad_clip | 10.0 | Max gradient norm (higher for conv) |
| action_repeat | 1 | No frame skip (stacking needs every frame) |

---

## Session Output

Each training session saves to `checkpoints/session_{name}/`:

```
checkpoints/session_mlp_1/
  config.json          Config snapshot
  training.csv         Per-episode metrics
  best_model.pt        Best episode reward checkpoint
  checkpoint_ep500.pt  Periodic checkpoint (every 500 eps)
  checkpoint_ep1000.pt
  ...
```

The CSV tracks: episode, score, reward, steps, loss, mean_q, max_q, grad_norm, mean_score_100.

Every 50 episodes, a deterministic evaluation runs 5 episodes without noise and prints results.

---

## Project Structure

```
flappy-bird-ai/
  main.py                  Entry point
  requirements.txt         Python dependencies
  config/
    dqn_mlp.yaml           MLP hyperparameters
    dqn_cnn.yaml           CNN hyperparameters
  src/
    game.py                Headless game engine
    env.py                 RL environment wrapper
    renderer.py            Pygame sprite renderer
    play.py                Manual play mode
    train.py               Training loop
    watch.py               Watch trained model
    ai/
      agent.py             Double DQN agent
      model_mlp.py         MLP Dueling DQN
      model_cnn.py         CNN Dueling DQN
      noisy_linear.py      NoisyNet layer
      replay_buffer.py     Circular replay buffer
    utils/
      logger.py            CSV logger
  assets/
    sprites/               16 PNGs from FlapPyBird
    demo.gif               Recorded gameplay
  scripts/
    record_demo.py         Headless GIF recorder
```

---

## References

- **Double DQN** -- van Hasselt et al. 2016, [Deep RL with Double Q-learning](https://arxiv.org/abs/1509.06461)
- **Dueling DQN** -- Wang et al. 2016, [Dueling Network Architectures](https://arxiv.org/abs/1511.06581)
- **NoisyNet** -- Fortunato et al. 2017, [Noisy Networks for Exploration](https://arxiv.org/abs/1706.10295)
- **Nature DQN** -- Mnih et al. 2015, [Human-level Control through Deep RL](https://www.nature.com/articles/nature14236)
- **Sprites** -- sourabhv/[FlapPyBird](https://github.com/sourabhv/FlapPyBird)

---

## License

MIT
