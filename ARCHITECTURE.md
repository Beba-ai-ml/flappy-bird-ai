# Flappy Bird AI — Architecture Decision Document

Last updated: 2026-02-25

---

## 1. Architecture Overview

```
                        FLAPPY BIRD AI
                        ─────────────

  FlappyGame (headless engine)
  ├── get_state_vector() → 7 floats     ─────────►  MLP DQN path
  └── get_frame()        → 84×84 uint8  ─────────►  CNN DQN path

  ┌─────────────────────────────────────────────────────┐
  │  FlappyEnv (gym-like wrapper)                       │
  │  mode='mlp' │ mode='cnn'                            │
  │  reward: +0.1 survive / +1.0 pipe / -1.0 death      │
  └─────────────────────────────────────────────────────┘
         │                            │
         ▼                            ▼
  ┌─────────────┐              ┌─────────────────┐
  │ FlappyDQN   │              │ FlappyDQN_CNN    │
  │  _MLP       │              │                 │
  │             │              │  Conv(4→32,8,4) │
  │  FC(7→128)  │              │  Conv(32→64,4,2)│
  │  FC(128→128)│              │  Conv(64→64,3,1)│
  │             │              │  FC(3136→512)   │
  │  Dueling    │              │  Dueling        │
  │  NoisyLinear│              │  NoisyLinear    │
  │  → 2 Q-vals │              │  → 2 Q-vals     │
  └─────────────┘              └─────────────────┘
         │                            │
         └──────────┬─────────────────┘
                    ▼
            Double DQN training loop
            ├── Online network  (updated every step / 4 steps)
            ├── Target network  (soft-updated via tau)
            └── ReplayBuffer    (circular, preallocated numpy)
```

**Action space:** 2 discrete actions — 0 = do nothing, 1 = flap.

**Game constants relevant to both variants:**
- Screen: 288×512, playable height to ground: 400 px
- Bird: 34×24 px, fixed X=60, gravity=0.5, jump_v=-8.0, max_v=12.0
- Pipe: width=52, gap=120, spacing=200, speed=3.0 px/step

---

## 2. MLP Variant

### Network Architecture

```
Input: [bird_y, bird_vel, pipe_dx, pipe_top_y, pipe_bottom_y, next_pipe_dx, next_pipe_gap_y]
       shape (7,)   — all normalized to [~0, 1]

Backbone:
  Linear(7 → 128) + ReLU
  Linear(128 → 128) + ReLU

Value stream:
  NoisyLinear(128 → 64) + ReLU
  NoisyLinear(64 → 1)           ← V(s)

Advantage stream:
  NoisyLinear(128 → 64) + ReLU
  NoisyLinear(64 → 2)           ← A(s, a)

Output: Q(s,a) = V(s) + A(s,a) − mean(A(s,·))   shape (2,)
```

**Parameter count:** ~50k parameters total (backbone ~18k, two heads ~17k each).

### State Vector Breakdown

| Index | Feature             | Normalization                  | Why it matters                               |
|-------|---------------------|--------------------------------|----------------------------------------------|
| 0     | bird_y              | / GROUND_Y (400)               | Absolute height — danger of ceiling / floor  |
| 1     | bird_velocity       | / MAX_VELOCITY (12)            | Trajectory prediction — jump timing          |
| 2     | pipe_dx             | / SCREEN_WIDTH (288)           | Distance to upcoming pipe                    |
| 3     | pipe_top_y          | / GROUND_Y                     | Upper edge of gap for current pipe           |
| 4     | pipe_bottom_y       | / GROUND_Y                     | Lower edge of gap for current pipe           |
| 5     | next_pipe_dx        | / SCREEN_WIDTH                 | Look-ahead for chained pipe sequences        |
| 6     | next_pipe_gap_y     | / GROUND_Y                     | Gap center of second pipe — trajectory setup |

The inclusion of the second pipe (indices 5–6) is deliberate: at 3 px/step and spacing=200, the agent can be mid-gap on pipe N while already needing to plan approach to pipe N+1. Without look-ahead, the agent cannot anticipate large vertical gap jumps in time.

### Rationale: Why 128 Hidden Units

Comparison against reference architectures:

| Project          | Input              | Hidden units      | Actions |
|------------------|--------------------|-------------------|---------|
| Snake DQN 88     | 9-ch 8×8 occupancy | Conv(64,128)+2048+512+Dueling(256) | 4 |
| CartPole typical | 4 scalars          | 64–128            | 2       |
| Flappy MLP (this)| 7 scalars          | 128               | 2       |

Snake DQN operates on a spatial grid with 9 channels — the huge FC layers exist to compress rich spatial encodings. Flappy's 7-dimensional input is fully pre-processed (no spatial reasoning needed) and has only 2 actions. The two-layer 128-unit backbone is already 2× over-parameterized for this task. The dueling heads at 64 units then reduce gracefully.

**Conclusion:** 128 is not tight — it is comfortable headroom. No upsizing needed unless training proves unstable at sub-100 scores.

---

## 3. CNN Variant

### Network Architecture

```
Input: 4 stacked grayscale frames, shape (4, 84, 84), float32 in [0, 1]

CNN backbone (Nature DQN, Mnih et al. 2015):
  Conv2d(4→32,  kernel=8, stride=4)   84→20   ReLU
  Conv2d(32→64, kernel=4, stride=2)   20→9    ReLU
  Conv2d(64→64, kernel=3, stride=1)   9→7     ReLU
  Flatten → 3136

Shared FC:
  Linear(3136 → 512)  ReLU

Value stream:
  NoisyLinear(512 → 256) + ReLU
  NoisyLinear(256 → 1)

Advantage stream:
  NoisyLinear(512 → 256) + ReLU
  NoisyLinear(256 → 2)

Output: Q(s,a) = V(s) + A(s,a) − mean(A(s,·))   shape (2,)
```

**Parameter count:** ~1.7M parameters (conv ~200k, FC ~1.6M). Significantly larger than the MLP variant — this is the price of learning from raw pixels.

### Frame Processing Pipeline

```
Raw game render (288×512 uint8 grayscale)
  → PIL.Image.resize(84, 84, BILINEAR)
  → numpy uint8 (84, 84)
  → pushed into deque(maxlen=4)
  → stacked: numpy float32 (4, 84, 84)
  → /255.0 → [0, 1]   (done in FlappyEnv.step)
```

**Frame stacking rationale:** A single frame gives position but not velocity. Four stacked frames encode:
- Current position
- Direction of movement (implicit from frame diff)
- Jump arc shape (3 frames of trajectory)

Velocity is a learned implicit feature — no explicit computation needed. This mirrors the original Atari DQN design and is well-validated.

**Raw frames vs. difference frames:** Raw frames are used (not frame deltas). For Flappy Bird's low visual complexity (3 pixel values: 0=sky, 100=ground, 160=pipe, 255=bird), raw stacking provides sufficient motion signal. Difference frames would eliminate the static background but introduce sign ambiguity at zero velocity — an unnecessary complication.

### Is Nature DQN Overkill for Flappy Bird?

| Visual complexity           | Atari (Breakout/Pong) | Flappy Bird              |
|-----------------------------|----------------------|--------------------------|
| Unique objects per frame    | 5–20+                | 3 (bird, pipes, ground)  |
| Color channels              | 3 (RGB)              | 1 (grayscale, 4 values)  |
| Background variation        | Yes (changing)       | None (static sky)        |
| Pixel density (useful info) | High                 | Low (<5% of frame)       |

Flappy Bird frames are visually trivial. A smaller CNN (e.g., 16→32→32, FC 1024→256) would likely work. However:

1. The Nature DQN backbone is **battle-tested** — divergence risk is known and manageable.
2. The bottleneck in Flappy CNN training is **sample efficiency**, not forward-pass FPS. The 3136→512 FC does the heavy lifting on reducing 3136 features to 512 abstract features; shrinking it risks information loss before the dueling heads.
3. Optimization can always go smaller in v2. Start with proven architecture.

**Decision: keep Nature DQN backbone.** If training speed is unacceptable on CPU, shrink first layer: 32→16 channels cuts conv params by 4×.

---

## 4. Hyperparameter Table

| Parameter           | MLP DQN                  | CNN DQN                    | Notes                                                    |
|---------------------|--------------------------|----------------------------|----------------------------------------------------------|
| gamma               | 0.99                     | 0.99                       | Long episodes → need long-range credit assignment        |
| learning_rate       | 1e-4                     | 2.5e-4 (or 1e-4)           | MLP: conservative; CNN: matches Tetris DQN precedent     |
| optimizer           | Adam                     | Adam                       | Standard for DQN; RMSProp is equivalent                  |
| batch_size          | 256                      | 128 (or 64 on low VRAM)    | CNN batches are 4× heavier in memory (4×84×84 per sample)|
| tau                 | 0.01                     | 0.005                      | MLP: faster convergence OK; CNN: pixel features need stability |
| buffer_size         | 100,000                  | 100,000                    | 100k is sufficient — Flappy episodes are short (~300 steps max) |
| warmup_steps        | 5,000                    | 10,000                     | Fill buffer before first train; CNN needs more diversity |
| train_every_n_steps | 1                        | 4                          | CNN forward pass is expensive; 4-step skip amortizes cost |
| hidden_dim          | 128                      | —                          | Backbone; see section 2                                  |
| frame_stack         | —                        | 4                          | Standard; provides velocity encoding                     |
| sigma_init (NoisyNet)| 0.5                     | 0.5                        | Factorized Gaussian; standard from Fortunato et al. 2017 |
| grad_clip           | 1.0 (max_norm)           | 10.0 (max_norm)            | CNN gradients are larger due to conv layers              |
| target_update       | Soft (tau)               | Soft (tau)                 | Soft update more stable than hard update every N steps   |

### Buffer Size Justification

- Snake DQN: 100k–300k (longer episodes, more state diversity needed)
- SAC_2: 2M (64 parallel envs generating data at 64× rate)
- Flappy Bird: Episodes average ~150–400 steps. At 100k capacity, buffer holds ~250–660 full episodes. That is sufficient diversity for stable mini-batch sampling.
- **100k is the right default.** Increase to 200k if training diverges after ~20k episodes due to catastrophic forgetting patterns.

---

## 5. Reward Design

### Implemented Reward (Dense Survival + Pipe)

```python
if done:
    reward = -1.0          # death penalty
else:
    reward = +0.1          # survival bonus per step
    if scored:
        reward += +1.0     # pipe cleared
```

### Comparison of Approaches

| Approach                   | Pros                              | Cons                                         |
|----------------------------|-----------------------------------|----------------------------------------------|
| **Sparse** (+1 pipe, -1 death) | No reward hacking; clean signal | Hard to bootstrap; agent may never clear first pipe |
| **Dense: survival + pipe** (current) | Encourages staying alive; pipe reward drives progress | Mild risk: agent learns to hover near start |
| **Distance-to-gap-center** | Strongest learning signal; fastest convergence | Local optima: agent oscillates in gap; no forward progress incentive |

### Current Design Analysis

The +0.1 survival bonus per step is calibrated relative to pipe reward:
- A 300-step episode with 0 pipes cleared = +30.0 survival reward
- A 150-step episode with 3 pipes cleared = +15.0 + 3.0 = +18.0

This creates a tension: surviving without scoring is currently **more rewarding** than dying quickly after scoring. This is a known mild hazard — the agent may learn to stay in a "safe zone" near the start of the screen.

**Mitigation:** If the agent plateaus at 0–1 pipes after 10,000 episodes, reduce survival bonus to +0.01 (10× reduction). The pipe +1.0 then dominates at episode level.

**Reward shaping escalation plan:**
1. Start with current (+0.1 survival, +1.0 pipe, -1.0 death)
2. If stalled at ep 10k: reduce survival to +0.01
3. If still stalled at ep 20k: add gap-proximity bonus: `+0.05 * (1 - |bird_y - gap_center_y| / (PIPE_GAP/2))` clamped to [0, +0.05]
4. Gap proximity should only be active during current pipe approach window

---

## 6. Training Strategy

### MLP DQN Protocol

```
Phase 1 — Warmup (0 to 5,000 steps):
  Collect transitions with NoisyNet exploration (no gradient updates)
  Target: fill replay buffer with diverse (death) experiences

Phase 2 — Early training (5k to 50k steps):
  train_every_n_steps = 1
  tau = 0.01
  Watch: loss should decrease, mean_q should rise slowly

Phase 3 — Refinement (50k+ steps):
  Monitor mean_score_100 (logged in CSVLogger)
  If score plateau: check if reward hacking (survival without pipes)
  Expected score >10 by episode 5,000, >50 by episode 15,000
```

**Reset noise:** Call `model.reset_noise()` before every forward pass during training. This resamples factorized Gaussian noise — critical for NoisyNet to provide varied exploration paths.

### CNN DQN Protocol

```
Phase 1 — Warmup (0 to 10,000 steps):
  Larger warmup needed — CNN needs diverse visual states
  Frame stack must be populated: first 4 steps use same frame

Phase 2 — Early training (10k to 200k steps):
  train_every_n_steps = 4
  tau = 0.005 (slower target update for stability)
  Normalize frames to [0, 1] before every forward pass

Phase 3 — Refinement (200k+ steps):
  CNN typically needs 5–10× more episodes than MLP for same score level
  Watch for Q-value divergence (see section 7)
```

### Double DQN Target Computation

Both variants use Double DQN (DDQN) to reduce Q-value overestimation:

```python
# Standard DQN (biased):
target = r + gamma * target_net(s').max()

# Double DQN (unbiased):
next_action = online_net(s').argmax()          # action selection: online net
target = r + gamma * target_net(s')[next_action]  # Q-value evaluation: target net
```

For a 2-action discrete game, overestimation from standard DQN is a real risk — the max over 2 Q-values has a non-trivial positive bias that compounds over time.

---

## 7. Known Risks and Mitigations

### Risk 1: Q-Value Divergence

**Symptom:** `mean_q` in CSVLogger grows unboundedly (>50 at episode 1,000 for MLP, >100 at episode 5,000 for CNN).

**Cause:** Positive reward feedback loop — high Q-values drive overestimates → target overestimates → online net overestimates further.

**Mitigations:**
- Double DQN (already implemented) is the primary defense
- Soft target update (tau=0.01/0.005) slows feedback loop
- Gradient clipping: max_norm=1.0 (MLP), 10.0 (CNN)
- If divergence persists: reduce learning_rate by 5× and restart

### Risk 2: Reward Hacking (Hover Without Advancing)

**Symptom:** Agent survives long episodes (high episode reward) but score stays 0.

**Cause:** Survival reward (+0.1/step × 300 steps = +30) dominates pipe reward (+1.0 per pipe).

**Mitigation:** Reduce survival bonus to +0.01 per step. See reward escalation plan in section 5.

### Risk 3: Action Frequency vs. Physics

**Symptom:** Agent flaps repeatedly (every frame) and bounces near ceiling.

**Cause:** At 60fps (or equivalent simulation steps), each flap sets velocity=-8.0. Back-to-back flaps before gravity can act creates ceiling collision.

**Mitigation:** No immediate action — this is the correct behavior space and the agent should learn to not spam flap. If pathological, implement an **action repeat of 3**: the chosen action is applied for 3 consecutive frames, and only the final frame's state/reward is stored. This reduces effective action frequency to 20fps equivalent. Note: action repeat changes the reward scale (3× per decision step) — adjust accordingly.

**Current implementation:** No frame skip in `FlappyEnv.step()`. Physics runs at 1:1 step ratio. Monitor in early training before adding complexity.

### Risk 4: CNN Frame Normalization Inconsistency

**Symptom:** CNN loss NaN on first batch.

**Cause:** `get_frame()` returns uint8 (0–255). FlappyEnv divides by 255.0 at observation return. If any training code re-normalizes (divides by 255 again), input goes to near-zero and gradients vanish.

**Mitigation:** Normalization is done exactly once in `FlappyEnv` (`/ 255.0`). Verify that training code does NOT re-normalize. The replay buffer stores float32 in [0,1] range — this is correct.

### Risk 5: Buffer Memory for CNN

**100k transitions × (4, 84, 84) float32:**
```
100,000 × 4 × 84 × 84 × 4 bytes = ~1.13 GB (states alone)
× 2 (states + next_states) = ~2.26 GB
```

On machines with <8 GB RAM, this will cause OOM. Alternatives:
- Reduce buffer to 50k (1.13 GB): acceptable, lower diversity
- Store uint8 and cast to float32 at sample time: 4× memory reduction (~565 MB total)
- The current `ReplayBuffer` uses float32 storage — consider adding a `dtype=np.uint8` option

### Risk 6: Stuck in Local Minimum (CNN Only)

**Symptom:** CNN learns to always flap OR never flap, ignoring frame content.

**Cause:** At warmup, the first 10k transitions are dominated by death events (agent hasn't learned anything). The Q-network may collapse to a constant action.

**Mitigation:** During warmup, use a random policy (50% flap probability) rather than NoisyNet. NoisyNet exploration during warmup may have insufficient variance before weights have been updated even once.

---

## 8. Expected Training Curve

### MLP DQN

```
Episodes:    0       1k      5k      10k     20k     50k
─────────────────────────────────────────────────────────
Mean score:  0.0     0–1     2–5     10–20   30–60   100+
Mean reward: ~-0.9  ~-0.8   ~1.0    ~3.5    ~8.0    ~15+
Loss trend:  n/a    high    ↘       ↘↘      plateau  stable
mean_q:      0.0    ~0.5    ~2.0    ~5.0    ~8.0    ~12.0

Key milestones:
  ep ~200:   first successful pipe clear (agent discovers +1.0 reward)
  ep ~1,000: consistent 1–3 pipes per episode
  ep ~5,000: mean score >5 (basic flapping strategy formed)
  ep ~20,000: mean score >30 (approach timing learned)
  ep ~50,000: mean score >100 (near-optimal; mainly randomness limits)
```

### CNN DQN

```
Steps (k):   0       10k     50k     100k    200k    500k
─────────────────────────────────────────────────────────
Mean score:  0.0     0.0     0–2     2–8     10–30   50–150
Mean reward: ~-0.9  ~-0.8   ~-0.5   ~1.0    ~4.0    ~12+
Loss trend:  n/a    high    ↘       ↘↘      ↘       plateau
mean_q:      0.0    ~0.1    ~0.5    ~2.0    ~5.0    ~10.0

Key milestones:
  ~5k steps:   first pipe clear (rare)
  ~20k steps:  agent learns to flap reactively
  ~50k steps:  basic pipe approach visible
  ~200k steps: consistent multi-pipe sequences
  ~500k steps: comparable to MLP at 20k episodes

CNN is 5–10× less sample-efficient than MLP — this is expected and normal.
Visual feature learning requires far more experience than using pre-extracted state.
```

### Divergence Warning Signs (both variants)

| Metric          | Healthy range at ep/step 1k | Warning threshold     |
|-----------------|-----------------------------|-----------------------|
| mean_q          | 0.1 – 2.0                  | >10 (diverging fast)  |
| loss            | 0.01 – 0.5                 | >5.0 (instability)    |
| mean_score_100  | 0 – 3                      | stuck at 0 after 5k ep|
| grad_norm       | 0.1 – 2.0                  | >20 (exploding grads) |

All metrics are logged per-episode in CSVLogger. Plot `mean_q` and `mean_score_100` at minimum. If `mean_q` grows monotonically without `mean_score_100` improving, terminate and diagnose before continuing.

---

## References

- Mnih et al. (2015) — *Human-level control through deep reinforcement learning* (Nature DQN)
- Wang et al. (2016) — *Dueling Network Architectures for Deep Reinforcement Learning*
- Fortunato et al. (2017) — *Noisy Networks for Exploration* (NoisyNet)
- Van Hasselt et al. (2016) — *Deep Reinforcement Learning with Double Q-learning* (DDQN)
- Internal reference: `occupancy_racer/Soft_Actor_Critic_2/src/` (ReplayBuffer pattern, buffer sizing)
