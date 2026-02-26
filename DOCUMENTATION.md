# Flappy Bird AI — Technical Documentation

Last updated: 2026-02-26

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture](#2-architecture)
3. [Module Reference](#3-module-reference)
   - [main.py](#31-mainpy)
   - [src/game.py](#32-srcgamepy)
   - [src/env.py](#33-srcenvpy)
   - [src/train.py](#34-srctrainpy)
   - [src/watch.py](#35-srcwatchpy)
   - [src/play.py](#36-srcplaypy)
   - [src/renderer.py](#37-srcrendererpy)
   - [src/ai/agent.py](#38-srcaiagentpy)
   - [src/ai/model_mlp.py](#39-srcaimodel_mlppy)
   - [src/ai/model_cnn.py](#310-srcaimodel_cnnpy)
   - [src/ai/noisy_linear.py](#311-srcainoisy_linearpy)
   - [src/ai/replay_buffer.py](#312-srcaireplay_bufferpy)
   - [src/utils/logger.py](#313-srcutilsloggerpy)
4. [Configuration Reference](#4-configuration-reference)
   - [config/dqn_mlp.yaml](#41-configdqn_mlpyaml)
   - [config/dqn_cnn.yaml](#42-configdqn_cnnyaml)
5. [Training Pipeline](#5-training-pipeline)
6. [Reward Design](#6-reward-design)
7. [State Representation](#7-state-representation)
8. [Evaluation](#8-evaluation)

---

## 1. Project Overview

Flappy Bird AI trains a Deep Q-Network agent to play a headless Flappy Bird implementation. The project supports two observation modalities:

- **MLP mode**: The agent receives a hand-crafted 9-dimensional state vector (bird position, velocity, pipe distances/gaps). Training converges in thousands of episodes on CPU.
- **CNN mode**: The agent receives 4 stacked 84×84 grayscale frames and learns directly from pixels. Requires significantly more training steps and benefits from GPU.

Both modes use a **Dueling Double DQN with NoisyNet exploration** (no epsilon-greedy). The game engine is entirely headless (no display dependency) and uses numpy for physics. Pygame is only used for the renderer in `watch` and `play` modes.

The project exists as a clean, hackable baseline combining three modern DQN improvements (Double DQN, Dueling networks, NoisyNet) in a minimal codebase. It is meant as a testbed for RL experimentation on a simple, well-understood game.

---

## 2. Architecture

### Component Diagram

```
main.py (CLI entry point)
    │
    ├──[train]──► src/train.py::train()
    │                 │
    │                 ├──► src/env.py::FlappyEnv         (gym-like wrapper)
    │                 │         └──► src/game.py::FlappyGame   (headless engine)
    │                 │
    │                 └──► src/ai/agent.py::DQNAgent
    │                           ├──► src/ai/model_mlp.py::FlappyDQN_MLP   (MLP path)
    │                           ├──► src/ai/model_cnn.py::FlappyDQN_CNN   (CNN path)
    │                           │         └──► src/ai/noisy_linear.py::NoisyLinear
    │                           └──► src/ai/replay_buffer.py::ReplayBuffer
    │
    ├──[watch]──► src/watch.py::watch()
    │                 ├──► src/env.py::FlappyEnv
    │                 └──► src/renderer.py::FlappyRenderer  (pygame display)
    │
    └──[play]───► src/play.py::play()
                      └──► src/renderer.py::FlappyRenderer  (pygame display)
```

### Data Flow (Training Loop)

```
env.reset()
    │
    ▼
FlappyGame.reset() → state vector (9,) or stacked frames (4,84,84)
    │
    ▼  [per step]
agent.select_action(state)
    │  NoisyLinear injects noise in train() mode
    │  Returns int: 0 (no flap) or 1 (flap)
    ▼
env.step(action)
    │  Loops action_repeat times:
    │    FlappyGame.step(action)   — physics + pipe logic
    │    accumulate reward          — gap-proximity + pipe + death
    │  Returns (next_state, total_reward, done, info)
    ▼
agent.remember(state, action, reward, next_state, done)
    │  ReplayBuffer.push() — O(1) circular write
    ▼
agent.can_train()?   — buffer >= min_replay_size AND step % train_every_n_steps == 0
    │
    ▼ [if yes]
agent.train_step()
    │  1. Sample batch from ReplayBuffer
    │  2. policy_net.reset_noise()
    │  3. current_q = policy_net(states).gather(actions)
    │  4. Double DQN target:
    │       best_next_actions = policy_net(next_states).argmax()
    │       next_q = target_net(next_states).gather(best_next_actions)
    │       target = reward + gamma * next_q * (1 - done)
    │  5. loss = SmoothL1Loss(current_q, target)
    │  6. optimizer.step() with grad_clip
    │  7. _soft_update(): target_net ← tau*policy + (1-tau)*target
    ▼
[next episode or Ctrl+C → save checkpoint]
```

### Two Model Paths

| Aspect | MLP | CNN |
|---|---|---|
| Input | `(9,)` float32 state vector | `(4, 84, 84)` float32 stacked frames |
| Backbone | 2× Linear(128) + ReLU | Conv(32,8,4) → Conv(64,4,2) → Conv(64,3,1) → FC(512) |
| Dueling heads | NoisyLinear(128→64→1/2) | NoisyLinear(512→256→1/2) |
| Parameters | ~50k | ~1.7M |
| Warmup steps | 5,000 | 10,000 |
| train_every_n | 1 | 4 |

---

## 3. Module Reference

### 3.1 `main.py`

Entry point. Parses CLI arguments, loads YAML config, dispatches to train/watch/play.

**No classes.** One function:

#### `main() -> None`

Parses the following arguments:

| Argument | Type | Default | Effect |
|---|---|---|---|
| `--mode` | str | `'train'` | `train`, `watch`, or `play` |
| `--model` | str | `'mlp'` | `mlp` or `cnn`; selects config file |
| `--session` | str | `'default'` | Session name; checkpoints go to `checkpoints/session_{session}/` |
| `--config` | str | `None` | Override config path (defaults to `config/dqn_{model}.yaml`) |
| `--checkpoint` | str | `None` | Checkpoint path for `watch` mode |
| `--resume` | str | `None` | Checkpoint path to resume training from |
| `--device` | str | `'auto'` | Override device (`auto`, `cpu`, `cuda`) |

Config is loaded with `yaml.safe_load`, then `config['model_type']` is injected from `--model`. The config dict is passed verbatim to `train()`, `watch()`, or `play()`.

**Watch mode auto-resolution:** If `--checkpoint` is not provided in watch mode, `main()` automatically resolves it to `checkpoints/session_{session}/best_model.pt` (lines 38–39).

---

### 3.2 `src/game.py`

The headless game engine. No pygame dependency. Physics and collision run entirely in Python/numpy.

#### Class `FlappyGame`

**Constants** (class-level, lines 8–20):

| Constant | Value | Meaning |
|---|---|---|
| `SCREEN_WIDTH` | 288 | Canvas width in pixels |
| `SCREEN_HEIGHT` | 512 | Canvas height in pixels |
| `GROUND_Y` | 400 | Y-coordinate of ground; playable height |
| `BIRD_X` | 60 | Fixed horizontal position of bird |
| `BIRD_WIDTH` | 34 | Bird hitbox width |
| `BIRD_HEIGHT` | 24 | Bird hitbox height |
| `PIPE_WIDTH` | 52 | Pipe width |
| `PIPE_GAP` | 120 | Vertical gap between top and bottom pipe |
| `PIPE_SPACING` | 200 | Horizontal distance between consecutive pipes |
| `GRAVITY` | 0.5 | Velocity added per step (downward) |
| `JUMP_VELOCITY` | -8.0 | Velocity set on flap action (upward = negative) |
| `PIPE_SPEED` | 3.0 | Pixels pipes move left per step |
| `MAX_VELOCITY` | 12.0 | Terminal velocity (downward) |

**Instance attributes** (set in `__init__` and `reset`):

- `bird_y: float` — current Y position of bird center
- `bird_velocity: float` — current vertical velocity (positive = falling)
- `pipes: list[dict]` — each dict has keys `x` (float), `gap_y` (float), `scored` (bool)
- `score: int` — pipes cleared this episode
- `frame_count: int` — total steps this episode
- `alive: bool` — False after collision

#### Methods

```python
def __init__(self) -> None
```
Calls `reset()`.

---

```python
def reset(self) -> None
```
Resets all instance state. Spawns 3 initial pipes via `_spawn_initial_pipes()`. Starting bird Y is `SCREEN_HEIGHT / 2.0 = 256.0`.

---

```python
def step(self, action: int) -> tuple[float, bool, dict]
```
Single physics step. Returns `(raw_reward, done, info)`.

- `action=1` sets `bird_velocity = JUMP_VELOCITY` (-8.0).
- Applies gravity: `bird_velocity += GRAVITY`, clamped to `MAX_VELOCITY`.
- Moves all pipes left by `PIPE_SPEED` (3.0 px), removes pipes that scroll off screen.
- Spawns new pipe when rightmost pipe is within `SCREEN_WIDTH - PIPE_SPACING` (88 px from left edge).
- Scores a pipe when `pipe['x'] + PIPE_WIDTH/2 < BIRD_X` (pipe midpoint passes bird X=60).
- If collision: returns `(0.0, True, {'score': ..., 'scored': False})`.
- If alive: returns `(0.0, False, {'score': ..., 'scored': bool})`.

Note: the raw game reward is always 0.0. Reward shaping happens in `FlappyEnv.step()`.

---

```python
def get_state_vector(self) -> np.ndarray
```
Returns shape `(9,)` float32. All values normalized. Full breakdown in [Section 7](#7-state-representation).

---

```python
def get_frame(self, size: int = 84) -> np.ndarray
```
Renders the game to a grayscale numpy array of shape `(size, size)` uint8.

Pixel values used:
- `0` — sky (black background)
- `100` — ground
- `160` — pipes
- `255` — bird

Uses PIL `Image.resize(..., Image.BILINEAR)` to scale from `(512, 288)` to `(84, 84)`. PIL is imported lazily inside this method (cached by Python after first import).

---

```python
def _spawn_initial_pipes(self) -> None
```
Spawns 3 pipes starting at `SCREEN_WIDTH + 100 = 388`, spaced `PIPE_SPACING = 200` apart. So initial pipe Xs are 388, 588, 788.

---

```python
def _spawn_pipe(self, x: float) -> None
```
Creates one pipe dict. `gap_y` is uniformly sampled from `randint(80, GROUND_Y - 80)` = `randint(80, 320)`.

---

```python
def _get_next_pipe(self) -> Optional[dict]
```
Returns the first pipe whose right edge (`x + PIPE_WIDTH`) is ahead of the bird (`> BIRD_X = 60`). Pipes are sorted by X before searching.

---

```python
def _get_second_pipe(self) -> Optional[dict]
```
Same traversal as `_get_next_pipe` but skips the first qualifying pipe and returns the second.

---

```python
def _check_collision(self) -> bool
```
Returns True if:
- Bird bottom (`bird_y + BIRD_HEIGHT/2`) >= `GROUND_Y` (400), or
- Bird top (`bird_y - BIRD_HEIGHT/2`) <= 0 (ceiling), or
- Bird hitbox (with 2px margin on all sides) overlaps any pipe body (above gap top or below gap bottom).

The 2px margin means effective hitbox is 30×20 (vs 34×24 nominal).

---

### 3.3 `src/env.py`

Gym-style wrapper around `FlappyGame`. Handles frame stacking (CNN mode), action repeat, and reward shaping.

#### Class `FlappyEnv`

**Constructor:**

```python
def __init__(self, mode: str = 'mlp', stack_frames: int = 4, action_repeat: int = 1) -> None
```

- `mode`: `'mlp'` or `'cnn'`.
- `stack_frames`: number of frames to stack (CNN only); uses `collections.deque(maxlen=stack_frames)`.
- `action_repeat`: how many game steps to execute per `env.step()` call.

---

```python
def reset(self) -> np.ndarray
```
Calls `game.reset()`.
- **MLP**: returns `game.get_state_vector()` — shape `(9,)`.
- **CNN**: fills frame stack with `stack_frames` copies of the initial frame, returns `np.array(frame_stack) / 255.0` — shape `(4, 84, 84)` float32 in [0, 1].

---

```python
def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]
```
Executes `action_repeat` game steps (or fewer if death occurs mid-repeat).

**Reward accumulation per sub-step:**
1. If `done` (death): adds `-1.0` to `total_reward`, breaks loop.
2. Else: computes gap-proximity reward (see [Section 6](#6-reward-design)) and adds to `total_reward`.
3. If `info['scored']` is True: adds `+1.0` to `total_reward`.

Returns `(observation, total_reward, done, info)` where `info['score']` is the game score.

---

```python
@property
def observation_shape(self) -> tuple
```
- MLP: `(9,)`
- CNN: `(stack_frames, 84, 84)` — e.g., `(4, 84, 84)`

---

```python
@property
def action_space_n(self) -> int
```
Always `2` (no-flap=0, flap=1).

---

### 3.4 `src/train.py`

The main training loop. Runs indefinitely until Ctrl+C.

#### Function `train(config: dict, session_id: str, resume_path: str = None) -> None`

**Setup (lines 19–71):**

1. Creates `checkpoints/session_{session_id}/` directory.
2. Saves config as `config.json` for reproducibility.
3. Instantiates the correct model class and env based on `config['model_type']`.
4. Creates `DQNAgent` with hyperparameters from config.
5. If `resume_path` is given: calls `agent.load_checkpoint(resume_path)` and reads `start_episode` and `best_reward` from returned metadata.
6. Creates `CSVLogger` at `session_dir/training.csv`.
7. Initializes `scores_window = deque(maxlen=100)` for rolling mean score.

**Main loop (lines 82–176):**

Per-episode:
- Warmup check: `warmup = len(agent.buffer) < agent.min_replay_size`. During warmup, uses `random.randint(0, 1)` instead of `agent.select_action()`.
- Runs inner while-not-done loop, calling `agent.remember()` and (if not warmup and `can_train()`) `agent.train_step()`.
- After episode: logs to CSV, prints console update every 10 episodes.
- Periodic checkpoint every `save_freq` episodes: `checkpoint_ep{N}.pt`.
- Best model checkpoint: saved whenever `episode_reward > best_reward` to `best_model.pt`.
- Deterministic eval every 50 episodes (see [Section 8](#8-evaluation)).

**Interruption handling:** `KeyboardInterrupt` triggers a final checkpoint save before exit. `CSVLogger.close()` is called in `finally`.

**Tracked metrics per episode:**
- `score`: pipes cleared
- `reward`: total shaped reward
- `steps`: environment steps
- `loss`, `mean_q`, `max_q`, `grad_norm`: averages across all `train_step()` calls in the episode
- `mean_score_100`: rolling mean of last 100 episode scores

---

### 3.5 `src/watch.py`

Loads a checkpoint and runs the agent in a pygame window.

#### Function `watch(config: dict, checkpoint_path: str) -> None`

1. Instantiates the correct model class from config.
2. Creates `DQNAgent` (device defaults to `'cpu'` for watch mode).
3. Calls `agent.load_checkpoint(checkpoint_path)`.
4. Sets `agent.policy_net.eval()` — disables noise in NoisyLinear layers.
5. Creates `FlappyRenderer(env.game)`.
6. Runs infinite loop: `env.reset()` → step loop calling `agent.select_action(state, deterministic=True)` → `renderer.render()` (which calls `clock.tick(60)` internally).
7. Prints score after each episode, sleeps 1 second.
8. `KeyboardInterrupt` or `SystemExit` breaks cleanly; `renderer.close()` called in `finally`.

---

### 3.6 `src/play.py`

Manual human play mode using pygame.

#### Function `play() -> None`

1. Calls `pygame.init()`, creates `FlappyGame` and `FlappyRenderer`.
2. Outer loop restarts game after death.
3. Inner loop processes pygame events: `QUIT` exits, `KEYDOWN K_SPACE` or `MOUSEBUTTONDOWN` sets `action=1`.
4. Events are processed before `renderer.render()` because the renderer also calls `pygame.event.get()` internally (which would consume unprocessed events).
5. Prints score after each death, waits 1 second.

---

### 3.7 `src/renderer.py`

Pygame renderer for visual display. Used by both `watch` and `play` modes.

#### Class `FlappyRenderer`

**Constants:**
- `ASSET_DIR`: `assets/sprites/` relative to the repo root (resolved via `Path(__file__).parent.parent`).
- `FPS = 60`

**Constructor:**

```python
def __init__(self, game: FlappyGame) -> None
```
Initializes pygame display at `(SCREEN_WIDTH=288, SCREEN_HEIGHT=512)`. Attempts to load sprites via `_load_sprites()`; falls back to geometric drawing if sprites are missing.

---

```python
def render(self) -> None
```
Called once per game step. Does:
1. `clock.tick(FPS)` — rate limiting to 60fps.
2. Drains pygame event queue (handles `QUIT` by calling `close()` and raising `SystemExit`).
3. Dispatches to `_draw_with_sprites()` or `_draw_fallback()`.
4. `pygame.display.flip()`.

---

```python
def close(self) -> None
```
Calls `pygame.quit()`.

---

```python
def _load_sprites(self) -> bool
```
Attempts to load from `assets/sprites/`:
- `background-day.png` — background
- `yellowbird-downflap.png`, `yellowbird-midflap.png`, `yellowbird-upflap.png` — 3-frame bird animation
- `pipe-green.png` — pipe (flipped vertically for top pipe)
- `base.png` — scrolling ground
- `0.png` through `9.png` — digit sprites for score display

Returns `True` on success, `False` on any `pygame.error` or `FileNotFoundError`.

---

```python
def _draw_with_sprites(self) -> None
```
Sprite-based rendering:
- Background tiled at (0, 0).
- Pipes: top pipe Y calculated as `gap_top - pipe_top.get_height()`.
- Ground: scrolls at `frame_count * PIPE_SPEED % base_width` offset to match pipe speed.
- Bird: animated (frame advances every 5 renders); rotated by `-bird_velocity * 3` degrees, clamped to [-90, 30].
- Score via `_draw_score()`.

---

```python
def _draw_fallback(self) -> None
```
Geometric fallback (no sprites):
- Sky: solid `(78, 192, 202)` fill.
- Pipes: green rectangles with darker cap rectangles.
- Ground: `(222, 216, 149)` rect from `GROUND_Y` to bottom.
- Bird: yellow rectangle with white circle eye and black pupil.
- Score: `pygame.font.SysFont(None, 48)` centered at top.

---

```python
def _draw_score(self) -> None
```
Renders score using digit sprites if available; falls back to SysFont.

---

### 3.8 `src/ai/agent.py`

The Double DQN agent. Model-agnostic: receives any `nn.Module` class via `model_class`.

#### Class `DQNAgent`

**Constructor:**

```python
def __init__(
    self,
    model_class: Type[nn.Module],
    model_kwargs: dict,
    obs_shape: tuple,
    gamma: float = 0.99,
    lr: float = 1e-4,
    buffer_size: int = 100_000,
    batch_size: int = 256,
    tau: float = 0.01,
    train_every_n_steps: int = 1,
    min_replay_size: int = 1000,
    grad_clip: float = 1.0,
    device: str = "auto",
) -> None
```

Creates two networks: `policy_net` (online, updated every step) and `target_net` (frozen copy, soft-updated). Both are instantiated with `model_class(**model_kwargs)`. Target net is initialized from policy net weights and kept in `.eval()` permanently (no noise injection during target evaluation).

Optimizer: `Adam(policy_net.parameters(), lr=lr)`.
Loss: `SmoothL1Loss()` (Huber loss — robust to outlier rewards).

**Instance attributes:**
- `policy_net: nn.Module`
- `target_net: nn.Module`
- `optimizer: Adam`
- `loss_fn: SmoothL1Loss`
- `buffer: ReplayBuffer`
- `gamma, batch_size, tau, train_every_n_steps, min_replay_size, grad_clip`
- `total_steps: int` — incremented in `remember()`
- `total_updates: int` — incremented in `train_step()`

---

```python
def select_action(self, state: np.ndarray, deterministic: bool = False) -> int
```
Selects action for a single observation.

- **Training mode** (`deterministic=False`): sets `policy_net.train()`, calls `policy_net.reset_noise()` to get fresh noise samples, then runs `policy_net(state).argmax()` under `torch.no_grad()`. NoisyLinear layers inject noise because the module is in `train()` mode.
- **Eval mode** (`deterministic=True`): sets `policy_net.eval()` first. NoisyLinear layers use only learned means (no noise). This produces a deterministic greedy policy.

Converts `state` to `float32` tensor, adds batch dimension with `unsqueeze(0)`.

Returns `int`.

---

```python
def remember(
    self,
    state: np.ndarray,
    action: int,
    reward: float,
    next_state: np.ndarray,
    done: bool,
) -> None
```
Calls `buffer.push(...)` and increments `total_steps`.

---

```python
def can_train(self) -> bool
```
Returns `True` when:
- `len(buffer) >= min_replay_size`, AND
- `total_steps % train_every_n_steps == 0`

---

```python
def train_step(self) -> dict
```
One Double DQN gradient update.

1. Samples `(states, actions, rewards, next_states, dones)` from `ReplayBuffer`.
2. Calls `policy_net.reset_noise()` — fresh noise before both forward passes.
3. **Current Q**: `all_q = policy_net(states)`, `current_q = all_q.gather(1, actions)` — shape `(B, 1)`.
4. **Double DQN target** (under `torch.no_grad()`):
   - `best_next_actions = policy_net(next_states).argmax(dim=1)` — policy net selects action.
   - `next_q_value = target_net(next_states).gather(1, best_next_actions)` — target net evaluates it.
   - `target_q = rewards + gamma * next_q_value * (1 - dones)`.
5. `loss = SmoothL1Loss(current_q, target_q)`.
6. `optimizer.zero_grad(); loss.backward()`.
7. Gradient clipping: `clip_grad_norm_(policy_net.parameters(), grad_clip)`.
8. `optimizer.step()`.
9. `_soft_update()`.
10. Increments `total_updates`.

Returns `{'loss': float, 'mean_q': float, 'max_q': float, 'grad_norm': float}`.

---

```python
def _soft_update(self) -> None
```
Polyak averaging: `target_p ← (1 - tau) * target_p + tau * policy_p` for every parameter pair. Executed under `torch.no_grad()` using in-place operations: `target_p.data.mul_(1 - tau).add_(policy_p.data, alpha=tau)`.

---

```python
def save_checkpoint(self, path: str, **meta) -> None
```
Saves to a `.pt` file via `torch.save()`:
```python
{
    "policy_net": policy_net.state_dict(),
    "target_net": target_net.state_dict(),
    "optimizer":  optimizer.state_dict(),
    "total_steps": int,
    "total_updates": int,
    "meta": meta,   # episode, best_reward, etc.
}
```

---

```python
def load_checkpoint(self, path: str) -> dict
```
Loads with `torch.load(path, map_location=self.device, weights_only=False)`. Restores all state dicts and counters. Returns the `meta` dict.

---

### 3.9 `src/ai/model_mlp.py`

Dueling DQN with NoisyLinear for the 9-dimensional state vector.

#### Class `FlappyDQN_MLP(nn.Module)`

```python
def __init__(self, input_dim: int = 9, hidden_dim: int = 128, output_dim: int = 2)
```

Network structure:

```
backbone:
  Linear(input_dim → hidden_dim) + ReLU
  Linear(hidden_dim → hidden_dim) + ReLU

value_stream:
  NoisyLinear(hidden_dim → 64) + ReLU
  NoisyLinear(64 → 1)                    ← V(s)

advantage_stream:
  NoisyLinear(hidden_dim → 64) + ReLU
  NoisyLinear(64 → output_dim)           ← A(s, a) for each action

output: Q(s, a) = V(s) + A(s, a) - mean(A(s, ·))
```

Approximately 50k parameters total.

---

```python
def forward(self, x: torch.Tensor) -> torch.Tensor
```
Accepts shape `(B, input_dim)` or `(input_dim,)` (auto-unsqueezed on line 33). Returns shape `(B, output_dim)`.

Dueling aggregation (line 38): `value + advantage - advantage.mean(dim=1, keepdim=True)`.

---

```python
def reset_noise(self) -> None
```
Iterates all submodules; calls `module.reset_noise()` on every `NoisyLinear` instance. Called before every forward pass during training.

---

### 3.10 `src/ai/model_cnn.py`

Dueling DQN with CNN backbone and NoisyLinear for pixel observations.

#### Class `FlappyDQN_CNN(nn.Module)`

```python
def __init__(self, input_channels: int = 4, output_dim: int = 2)
```

Network structure (Nature DQN + Dueling + NoisyNet):

```
conv backbone:
  Conv2d(input_channels → 32, kernel=8, stride=4)  84×84 → 20×20  ReLU
  Conv2d(32 → 64,            kernel=4, stride=2)   20×20 → 9×9    ReLU
  Conv2d(64 → 64,            kernel=3, stride=1)   9×9   → 7×7    ReLU
  Flatten()                                          → 3136

fc:
  Linear(3136 → 512) + ReLU

value_stream:
  NoisyLinear(512 → 256) + ReLU
  NoisyLinear(256 → 1)

advantage_stream:
  NoisyLinear(512 → 256) + ReLU
  NoisyLinear(256 → output_dim)

output: Q(s, a) = V(s) + A(s, a) - mean(A(s, ·))
```

Approximately 1.7M parameters. The `_conv_out_size()` helper computes the flattened conv output dynamically by running a dummy forward pass.

---

```python
def _conv_out_size(self, input_channels: int, h: int = 84, w: int = 84) -> int
```
Runs `conv(torch.zeros(1, input_channels, h, w))` under `torch.no_grad()` and returns `int(out.shape[1])`. For default inputs this is 3136 (64 channels × 7 × 7).

---

```python
def forward(self, x: torch.Tensor) -> torch.Tensor
```
Accepts shape `(B, C, H, W)` or `(C, H, W)` (auto-unsqueezed on line 73). Returns shape `(B, output_dim)`.

---

```python
def reset_noise(self) -> None
```
Same pattern as MLP: iterates submodules, calls `reset_noise()` on each `NoisyLinear`.

---

### 3.11 `src/ai/noisy_linear.py`

Factorized Gaussian NoisyNet layer (Fortunato et al. 2017). Replaces epsilon-greedy exploration with learned parametric noise.

#### Class `NoisyLinear(nn.Module)`

```python
def __init__(self, in_features: int, out_features: int, sigma_init: float = 0.5)
```

Parameters (trained by backprop):
- `weight_mu`: shape `(out_features, in_features)` — learned mean weights.
- `weight_sigma`: shape `(out_features, in_features)` — learned noise scale.
- `bias_mu`: shape `(out_features,)`.
- `bias_sigma`: shape `(out_features,)`.

Buffers (not trained, resampled on `reset_noise()`):
- `weight_eps`: shape `(out_features, in_features)`.
- `bias_eps`: shape `(out_features,)`.

**Initialization** (line 23–28):
- `mu` values: uniform in `[-1/sqrt(in_features), +1/sqrt(in_features)]`.
- `sigma` values: `sigma_init / sqrt(in_features)` for weights; `sigma_init / sqrt(out_features)` for biases.

---

```python
def reset_parameters(self, sigma_init: float) -> None
```
Initializes mu and sigma as described above.

---

```python
def reset_noise(self) -> None
```
Resamples factorized noise using `_scale_noise()`:
- `eps_in = _scale_noise(in_features)` — shape `(in_features,)`
- `eps_out = _scale_noise(out_features)` — shape `(out_features,)`
- `weight_eps = eps_out.outer(eps_in)` — outer product gives `(out, in)` matrix.
- `bias_eps = eps_out`.

Factorized noise requires only `p + q` random samples instead of `p × q`, making it much cheaper than independent per-weight noise.

---

```python
@staticmethod
def _scale_noise(size: int) -> torch.Tensor
```
`x = randn(size); return sign(x) * sqrt(abs(x))` — the signed square root transform that gives factorized Gaussian noise the right statistical properties.

---

```python
def forward(self, x: torch.Tensor) -> torch.Tensor
```
- **Training mode** (`self.training = True`): `weight = weight_mu + weight_sigma * weight_eps`. Noise is active.
- **Eval mode** (`self.training = False`): `weight = weight_mu`. Deterministic greedy.

`F.linear(x, weight, bias)` performs the actual matrix multiply.

---

### 3.12 `src/ai/replay_buffer.py`

Fixed-size circular replay buffer with preallocated numpy arrays.

#### Class `ReplayBuffer`

```python
def __init__(self, capacity: int, obs_shape: tuple) -> None
```

Preallocates five numpy arrays at construction time (no dynamic resizing):
- `states`: `(capacity, *obs_shape)` float32
- `actions`: `(capacity,)` int64
- `rewards`: `(capacity,)` float32
- `next_states`: `(capacity, *obs_shape)` float32
- `dones`: `(capacity,)` float32

State pointers: `ptr` (write head, circular), `size` (current fill level, capped at `capacity`).

**Memory footprint** (CNN mode, capacity=100k):
- States + next_states: `100,000 × 4 × 84 × 84 × 4 bytes ≈ 2.26 GB`.
- Reduce capacity in `dqn_cnn.yaml` if RAM is limited.

---

```python
def push(
    self,
    state: np.ndarray,
    action: int,
    reward: float,
    next_state: np.ndarray,
    done: bool,
) -> None
```
Writes to `ptr`, then `ptr = (ptr + 1) % capacity`. O(1).

---

```python
def sample(
    self, batch_size: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
```
Samples `batch_size` random indices from `[0, size)`. Returns five tensors on `device`:
- `states`: `(batch_size, *obs_shape)` float32
- `actions`: `(batch_size,)` int64
- `rewards`: `(batch_size, 1)` float32 — unsqueezed for broadcasting with Q-values.
- `next_states`: `(batch_size, *obs_shape)` float32
- `dones`: `(batch_size, 1)` float32 — unsqueezed.

---

```python
def __len__(self) -> int
```
Returns `self.size`.

---

### 3.13 `src/utils/logger.py`

Per-episode CSV logger that appends metrics to disk immediately (flushed after each write).

#### Class `CSVLogger`

**Field names** (in order):
`episode`, `score`, `reward`, `steps`, `loss`, `mean_q`, `max_q`, `grad_norm`, `mean_score_100`

```python
def __init__(self, path: Path)
```
Opens file in append mode (`'a'`). Writes CSV header only if file is empty (supports resume without duplicate headers).

---

```python
def write(self, row: dict) -> None
```
Writes one row via `csv.DictWriter` and immediately flushes to disk. Called once per episode.

---

```python
def close(self) -> None
```
Closes the file handle. Called in the `finally` block of `train()`.

---

### 3.14 `scripts/record_demo.py`

Records a GIF of the trained agent playing. Runs entirely headless (no pygame, no display).

#### Functions

```python
def load_sprites() -> Optional[dict]
```
Loads all sprites from `assets/sprites/` as PIL RGBA images. Returns a dict with keys `'bg'`, `'bird'` (list of 3), `'pipe'`, `'pipe_top'`, `'base'`, `'digits'` (dict 0–9). Returns `None` if any file is missing.

---

```python
def render_frame(game: FlappyGame, sprites: dict, bird_frame: int) -> Image.Image
```
Composites one RGB game frame using PIL paste operations. Bird rotation: `-bird_velocity * 3` degrees, clamped to [-90, 30]. Returns `Image.RGB`.

---

```python
def record(
    checkpoint_path: str,
    output_path: str,
    episodes: int = 3,
    action_repeat: int = 4,
    fps: int = 30,
    max_frames: int = 4000,
) -> None
```
Runs `episodes` deterministic episodes. Always uses MLP model (hardcoded `input_dim=9`, `hidden_dim=128`).

Key behavior:
- AI decides action every `action_repeat` frames (default 4).
- Renders every `frame_skip=2` game frames (reduces GIF size).
- Between-action frames repeat the last chosen action (passed as `action` on repeat frames, as `0` in the raw game call but the outer action variable is held — actually the game is stepped with the held `action` when `game_frame % action_repeat == 0`, else with `0`; see lines 133–135).
- Adds 0.5-second pause (repeat last frame `fps//2` times) after each death.
- If output GIF exceeds 10 MB, auto-resizes all frames to `(144, 256)` and re-saves.

**Command-line arguments:**
- `--checkpoint` (required): path to `.pt` file.
- `--output`: output path (default `assets/demo.gif`).
- `--episodes`: number of episodes to record (default 3).
- `--action-repeat`: frames between AI decisions (default 4).
- `--fps`: GIF playback speed (default 30).

---

## 4. Configuration Reference

### 4.1 `config/dqn_mlp.yaml`

Full file:
```yaml
model_type: mlp
hidden_dim: 128

gamma: 0.99
learning_rate: 0.0001
batch_size: 256
replay_buffer_size: 500000
tau: 0.005
train_every_n_steps: 1
min_replay_size: 5000
grad_clip: 1.0
action_repeat: 4

save_freq: 500

device: auto
```

| Parameter | Type | Default | Effect |
|---|---|---|---|
| `model_type` | str | `mlp` | Selects `FlappyDQN_MLP`. Overridable by `--model` CLI arg. |
| `hidden_dim` | int | `128` | Width of both backbone Linear layers in MLP. |
| `gamma` | float | `0.99` | Discount factor. High value needed for long episodes. |
| `learning_rate` | float | `0.0001` | Adam learning rate. Conservative for stability. |
| `batch_size` | int | `256` | Transitions sampled per gradient step. |
| `replay_buffer_size` | int | `500000` | Maximum transitions stored. MLP uses 500k (low memory cost). |
| `tau` | float | `0.005` | Polyak averaging rate. Higher = faster target update. |
| `train_every_n_steps` | int | `1` | Train on every step. MLP forward pass is cheap. |
| `min_replay_size` | int | `5000` | Steps of random warmup before first gradient update. |
| `grad_clip` | float | `1.0` | Max gradient norm. MLP gradients are small. |
| `action_repeat` | int | `4` | Game steps per agent decision. Effective action rate = 1/4 of physics rate. |
| `save_freq` | int | `500` | Periodic checkpoint every N episodes. |
| `device` | str | `auto` | `auto` selects CUDA if available, else CPU. |

**Effect of `action_repeat=4`:** The agent makes one decision every 4 physics steps. This means the reward per decision step can be at most `4 × 0.1 = 0.4` (proximity) `+ 1.0` (pipe) and at minimum `-1.0` (death). It also reduces the effective episode length in agent steps (a 300-physics-step episode becomes 75 agent steps).

### 4.2 `config/dqn_cnn.yaml`

Full file:
```yaml
model_type: cnn
stack_frames: 4

gamma: 0.99
learning_rate: 0.00025
batch_size: 128
replay_buffer_size: 100000
tau: 0.005
train_every_n_steps: 4
min_replay_size: 10000
grad_clip: 10.0
action_repeat: 1

save_freq: 500

device: auto
```

| Parameter | Type | Default | Effect |
|---|---|---|---|
| `model_type` | str | `cnn` | Selects `FlappyDQN_CNN`. |
| `stack_frames` | int | `4` | Number of frames to stack; determines input channels to CNN. |
| `gamma` | float | `0.99` | Same as MLP. |
| `learning_rate` | float | `0.00025` | Higher than MLP; follows Nature DQN convention. |
| `batch_size` | int | `128` | Halved vs MLP; each sample is `4×84×84` float32 (~110 KB). |
| `replay_buffer_size` | int | `100000` | Limited by RAM. 100k ≈ 2.26 GB float32 storage. |
| `tau` | float | `0.005` | Same as MLP. |
| `train_every_n_steps` | int | `4` | Trains every 4 steps; amortizes expensive CNN forward pass cost. |
| `min_replay_size` | int | `10000` | Larger warmup needed for CNN to see diverse visual states. |
| `grad_clip` | float | `10.0` | Relaxed vs MLP; CNN gradients are larger due to conv layers. |
| `action_repeat` | int | `1` | No action repeat for CNN; the frame stack itself encodes temporal context. |
| `save_freq` | int | `500` | Same as MLP. |
| `device` | str | `auto` | CNN training is impractical on CPU; use CUDA. |

**Why `action_repeat=1` for CNN:** The CNN's temporal context comes from the 4-frame stack. Each new step adds a new frame to the stack, so `action_repeat=1` gives the network maximum temporal resolution. With `action_repeat=4`, 4 game frames would pass per decision but only one new observation would be pushed to the stack — the other 3 game frames are invisible to the network.

---

## 5. Training Pipeline

Detailed step-by-step walkthrough for one complete training iteration:

### Step 1: `env.reset()`

```python
state = env.reset()
```

`FlappyEnv.reset()` calls `FlappyGame.reset()`, which:
- Sets `bird_y = 256.0`, `bird_velocity = 0.0`, `score = 0`, `frame_count = 0`, `alive = True`.
- Spawns 3 pipes at X = 388, 588, 788 with random `gap_y` in [80, 320].

For MLP: returns `game.get_state_vector()` — `(9,)` float32.
For CNN: pre-fills `frame_stack` deque with 4 identical frames, returns `np.array(frame_stack) / 255.0` — `(4, 84, 84)` float32.

### Step 2: `agent.select_action(state)`

During warmup (`len(buffer) < min_replay_size`), the training loop uses `random.randint(0, 1)` instead of calling this method.

After warmup:
```python
action = agent.select_action(state)  # deterministic=False
```

1. `policy_net.train()` — ensures NoisyLinear is in training mode.
2. `policy_net.reset_noise()` — resamples all NoisyLinear noise buffers. This is the exploration mechanism (no epsilon-greedy).
3. `state_t = torch.tensor(state, dtype=float32).unsqueeze(0)` — adds batch dim.
4. `q_values = policy_net(state_t)` — forward pass returns `(1, 2)` Q-values.
5. Returns `int(q_values.argmax(dim=1).item())` — 0 or 1.

### Step 3: `env.step(action)`

```python
next_state, reward, done, info = env.step(action)
```

Loops `action_repeat` times (default 4 for MLP):
- Calls `game.step(action)` once per sub-step.
- If `game.step()` returns `done=True`: adds `-1.0` to `total_reward`, breaks.
- Else: computes gap-proximity reward and adds to `total_reward` (see [Section 6](#6-reward-design)).
- If `info['scored']`: adds `+1.0` to `total_reward`.

After loop: gets new observation from game, adds `info['score']`, returns.

### Step 4: `agent.remember(state, action, reward, next_state, done)`

```python
agent.remember(state, action, reward, next_state, done)
```

1. `buffer.push(state, action, reward, next_state, done)` — writes to circular buffer at `ptr`, advances `ptr`.
2. `total_steps += 1`.

### Step 5: `agent.train_step()` (when `can_train()` is True)

```python
train_info = agent.train_step()
```

1. `states, actions, rewards, next_states, dones = buffer.sample(batch_size, device)` — random batch.
2. `policy_net.reset_noise()` — fresh noise for this gradient step.
3. **Forward pass (policy net):** `all_q = policy_net(states)` shape `(B, 2)`.
4. **Gather current Q:** `current_q = all_q.gather(1, actions.unsqueeze(1))` shape `(B, 1)`.
5. **Double DQN target** (no grad):
   - `next_q_policy = policy_net(next_states)` — online net selects best action.
   - `best_next_actions = next_q_policy.argmax(dim=1, keepdim=True)` — shape `(B, 1)`.
   - `next_q_target = target_net(next_states)` — target net evaluates it.
   - `next_q_value = next_q_target.gather(1, best_next_actions)` — shape `(B, 1)`.
   - `target_q = rewards + gamma * next_q_value * (1.0 - dones)`.
6. `loss = SmoothL1Loss(current_q, target_q)`.
7. `optimizer.zero_grad(); loss.backward()`.
8. `grad_norm = clip_grad_norm_(policy_net.parameters(), grad_clip)`.
9. `optimizer.step()`.
10. `_soft_update()`: `target_p ← (1-tau)*target_p + tau*policy_p` for each param pair.
11. Returns `{'loss', 'mean_q', 'max_q', 'grad_norm'}`.

### Step 6: `_soft_update()` (called inside `train_step`)

Polyak averaging every single gradient step (not periodic). With `tau=0.005`, each update moves the target net 0.5% toward the policy net. After 1000 steps, the target net has substantially tracked the policy net but with 1000-step lag. This is slower and more stable than the original DQN hard update (copy every N steps).

### Step 7: Checkpoint Saving

Three checkpointing triggers in the training loop:
1. **Best model**: if `episode_reward > best_reward` → saves to `best_model.pt`.
2. **Periodic**: every `save_freq=500` episodes → saves to `checkpoint_ep{N}.pt`.
3. **Interrupt**: `KeyboardInterrupt` → saves to `checkpoint_ep{N}.pt` at the interrupted episode.

Checkpoint format:
```python
{
    "policy_net": ...,     # state_dict
    "target_net": ...,     # state_dict
    "optimizer":  ...,     # state_dict (includes Adam moment estimates)
    "total_steps": int,
    "total_updates": int,
    "meta": {"episode": int, "best_reward": float},
}
```

Resuming with `--resume`: restores all state including optimizer moments (warm-started Adam), step counters, and best_reward threshold.

---

## 6. Reward Design

### Gap-Proximity Reward (per sub-step)

Computed in `src/env.py` lines 40–46 for each non-terminal sub-step within `action_repeat`:

```python
next_pipe = self.game._get_next_pipe()
if next_pipe is not None:
    gap_center = next_pipe['gap_y']
    distance_to_center = abs(self.game.bird_y - gap_center)
    max_distance = self.game.GROUND_Y / 2.0   # = 200.0
    proximity = 1.0 - (distance_to_center / max_distance)
    total_reward += 0.1 * max(proximity, 0.0)
```

- When bird is exactly at gap center: `distance=0`, `proximity=1.0`, reward per sub-step = `+0.1`.
- When bird is 200 px from gap center (at ground or ceiling level relative to gap): `proximity=0.0`, reward = `0.0`.
- If `distance > max_distance` (bird is more than half the playable height from gap center): `proximity < 0`, clamped to 0 — no penalty.
- Maximum per-decision-step (action_repeat=4): `4 × 0.1 = +0.4`.

### Pipe Cleared Reward

`+1.0` added once per pipe, on the sub-step where scoring is detected (`info['scored'] = True`).

### Death Penalty

`-1.0` added once when `done=True`, immediately breaks the action-repeat loop.

### Reward Scale Summary

| Event | Reward | Notes |
|---|---|---|
| Alive at gap center, per sub-step | +0.1 | Maximum proximity |
| Alive far from gap center, per sub-step | 0.0 to +0.1 | Scaled by proximity |
| Pipe cleared | +1.0 | Once per pipe |
| Death | -1.0 | Overrides remaining sub-steps |

### Interaction with `action_repeat`

With `action_repeat=4`, a single `env.step()` call accumulates up to 4 sub-step rewards. A single decision step that clears a pipe at gap center yields `4 × 0.1 + 1.0 = +1.4`. This means the reward scale is `action_repeat`-dependent. The CSV logger records the total per-decision-step reward.

### Known Hazard: Survival Domination

An agent surviving 300 physics steps (75 decision steps with action_repeat=4) near gap center earns `75 × 0.1 = +7.5` without clearing any pipes. Compare to dying after clearing 3 pipes in 60 steps: `60 × 0.05 (average proximity) + 3.0 = +6.0`. This can incentivize hovering near the start. Mitigation: reduce proximity coefficient from `0.1` to `0.01` if the agent plateaus at 0–1 pipes after 10k episodes.

---

## 7. State Representation

### MLP: 9-Dimensional State Vector

Computed in `src/game.py::get_state_vector()` (lines 74–110). All features are float32.

| Index | Feature | Formula | Normalization Denominator | Range |
|---|---|---|---|---|
| 0 | `bird_y` | `bird_y / GROUND_Y` | `GROUND_Y = 400` | ~[0, 1] |
| 1 | `bird_velocity` | `bird_velocity / MAX_VELOCITY` | `MAX_VELOCITY = 12.0` | [-0.67, 1.0] (jump: -8/12) |
| 2 | `pipe_dx` | `(next_pipe['x'] + PIPE_WIDTH - BIRD_X) / SCREEN_WIDTH` | `SCREEN_WIDTH = 288` | [0, ~1.5] |
| 3 | `gap_center` | `next_pipe['gap_y'] / GROUND_Y` | `GROUND_Y = 400` | [0.2, 0.8] |
| 4 | `bird_to_gap` | `(bird_y - next_pipe['gap_y']) / (GROUND_Y / 2.0)` | `200.0` | [-1, 1] |
| 5 | `dist_to_top` | `(bird_y - (gap_y - PIPE_GAP/2)) / GROUND_Y` | `GROUND_Y = 400` | [-∞, ~1] |
| 6 | `dist_to_bottom` | `((gap_y + PIPE_GAP/2) - bird_y) / GROUND_Y` | `GROUND_Y = 400` | [-∞, ~1] |
| 7 | `next_pipe_dx` | `(second_pipe['x'] + PIPE_WIDTH - BIRD_X) / SCREEN_WIDTH` | `SCREEN_WIDTH = 288` | [0, ~2] |
| 8 | `next_pipe_gap_y` | `second_pipe['gap_y'] / GROUND_Y` | `GROUND_Y = 400` | [0.2, 0.8] |

**Default values when no pipe exists:**
- `pipe_dx = 1.0`, `gap_center = 0.5`, `bird_to_gap = 0.0`, `dist_to_top = 0.3`, `dist_to_bottom = 0.3`
- `next_pipe_dx = pipe_dx + PIPE_SPACING / SCREEN_WIDTH = 1.0 + 0.694 = 1.694`, `next_pipe_gap_y = 0.5`

**Feature design rationale:**

- **Index 0 (`bird_y`)**: Absolute position for ceiling/floor danger awareness.
- **Index 1 (`bird_velocity`)**: Jump at -8/12 = -0.667; gravity adds 0.5/12 = 0.042/step. Encodes trajectory prediction.
- **Index 2 (`pipe_dx`)**: Positive when pipe is to the right of bird X; 0 when pipe right edge aligns with bird.
- **Index 3 (`gap_center`)**: Absolute gap center Y — needed to know where to aim.
- **Index 4 (`bird_to_gap`)**: Signed relative offset (positive = bird below gap center, negative = above). The primary aim signal.
- **Index 5 (`dist_to_top`)**: Distance from bird to top pipe edge; negative when bird is inside top pipe = collision imminent. Encodes vertical clearance above.
- **Index 6 (`dist_to_bottom`)**: Distance from bird to bottom pipe edge; negative when inside bottom pipe. Encodes vertical clearance below.
- **Index 7 (`next_pipe_dx`)**: Look-ahead to second pipe. At `PIPE_SPEED=3.0` px/step and `PIPE_SPACING=200`, the agent has ~67 steps between pipes — long enough to need to start planning the next approach while still in the current gap.
- **Index 8 (`next_pipe_gap_y`)**: Gap center of the second pipe. Essential for large vertical gap changes between consecutive pipes.

**Note on ARCHITECTURE.md discrepancy:** The `ARCHITECTURE.md` describes 7 features (indices 0–6). The actual implementation in `src/game.py` returns 9 features (indices 0–8), adding `dist_to_top` and `dist_to_bottom` as explicit gap clearance signals. The train.py hardcodes `input_dim: 9` accordingly.

### CNN: Stacked Grayscale Frames

Computed in `src/game.py::get_frame()` and assembled in `src/env.py`.

**Full pipeline:**

```
FlappyGame.get_frame(size=84)
    └── numpy canvas (512, 288) uint8:
            sky=0, ground=100, pipes=160, bird=255
    └── PIL.Image.fromarray(canvas)
    └── PIL.Image.resize((84, 84), BILINEAR)
    └── np.array(img, dtype=uint8)   → shape (84, 84)

FlappyEnv.step():
    └── frame_stack.append(frame)   ← deque(maxlen=4)
    └── np.array(frame_stack, dtype=float32) / 255.0
    → shape (4, 84, 84), values in [0, 1]
```

**Pixel value encoding:**
| Region | Raw value | Normalized |
|---|---|---|
| Sky/background | 0 | 0.000 |
| Ground | 100 | 0.392 |
| Pipes | 160 | 0.627 |
| Bird | 255 | 1.000 |

**Frame stacking:** The 4-frame stack encodes temporal information without explicit velocity computation. The network learns to infer velocity from the difference in bird position across frames. The deque is pre-filled with 4 copies of the reset frame at `env.reset()` to avoid garbage initial state.

---

## 8. Evaluation

### Deterministic Eval Every 50 Episodes

Implemented in `src/train.py` lines 155–168:

```python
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
```

Key behaviors:
- Creates a **fresh `eval_env`** — does not pollute training env state.
- Runs exactly **5 episodes** using `deterministic=True` (NoisyLinear noise disabled, pure greedy policy).
- Sets `policy_net.eval()` before eval, restores `policy_net.train()` after — critical for NoisyLinear mode switching.
- Eval scores are **not logged to CSV** (printed to console only). To track them, add to CSVLogger fieldnames.
- Only runs when `not warmup` — prevents eval during random exploration phase.

### Watch Mode

```bash
python main.py --mode watch --model mlp --session my_session
# or with explicit checkpoint:
python main.py --mode watch --checkpoint checkpoints/session_my_session/best_model.pt --config config/dqn_mlp.yaml
```

`src/watch.py::watch()` runs infinite episodes with:
- `agent.policy_net.eval()` — deterministic greedy policy.
- `agent.select_action(state, deterministic=True)` — no noise.
- `renderer.render()` at 60 FPS via `clock.tick(60)`.
- Score printed after each episode; 1-second pause between episodes.

### Demo Recording

```bash
python scripts/record_demo.py \
    --checkpoint checkpoints/session_default/best_model.pt \
    --output assets/demo.gif \
    --episodes 3 \
    --action-repeat 4 \
    --fps 30
```

The script runs headlessly (PIL only, no pygame):
- Renders every 2 game frames (`frame_skip=2`) to reduce GIF size.
- AI decides every `action_repeat` game frames.
- Auto-resizes to `(144, 256)` if output exceeds 10 MB.
- Always uses MLP model (CNN recording is not supported by this script).
- Maximum 4000 frames total across all episodes (`max_frames` parameter).

---

## Dependencies

```
torch>=2.0.0     # Neural networks, autograd, CUDA
numpy>=1.24.0    # Physics, replay buffer storage, state vectors
pygame>=2.5.0    # Renderer (watch and play modes only)
pyyaml>=6.0      # Config loading
Pillow>=9.0.0    # Frame rendering (CNN mode) and demo recording
```

Pygame is not imported during training — only `src/renderer.py`, `src/watch.py`, and `src/play.py` import it. CNN training requires Pillow for `FlappyGame.get_frame()`.

---

## File Structure

```
flappy-bird-ai/
├── main.py                       # CLI entry point
├── requirements.txt
├── config/
│   ├── dqn_mlp.yaml              # MLP hyperparameters
│   └── dqn_cnn.yaml              # CNN hyperparameters
├── src/
│   ├── game.py                   # Headless game engine (FlappyGame)
│   ├── env.py                    # RL environment wrapper (FlappyEnv)
│   ├── train.py                  # Training loop
│   ├── watch.py                  # Watch trained agent
│   ├── play.py                   # Manual human play
│   ├── renderer.py               # Pygame display (FlappyRenderer)
│   ├── ai/
│   │   ├── agent.py              # DQNAgent (Double DQN + soft update)
│   │   ├── model_mlp.py          # FlappyDQN_MLP (Dueling + NoisyNet)
│   │   ├── model_cnn.py          # FlappyDQN_CNN (Nature DQN + Dueling + NoisyNet)
│   │   ├── noisy_linear.py       # NoisyLinear (Fortunato et al. 2017)
│   │   └── replay_buffer.py      # ReplayBuffer (circular, preallocated)
│   └── utils/
│       └── logger.py             # CSVLogger (per-episode metrics)
├── scripts/
│   └── record_demo.py            # GIF recorder (headless PIL)
└── assets/
    └── sprites/                  # PNG sprites (optional; fallback rendering works without)
```

Checkpoints are written to `checkpoints/session_{name}/` at runtime (not committed to repo).

---

## References

- Mnih et al. (2015) — *Human-level control through deep reinforcement learning* (Nature DQN)
- Wang et al. (2016) — *Dueling Network Architectures for Deep Reinforcement Learning*
- Fortunato et al. (2017) — *Noisy Networks for Exploration* (NoisyNet)
- Van Hasselt et al. (2016) — *Deep Reinforcement Learning with Double Q-learning* (DDQN)
