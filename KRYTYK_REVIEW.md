# KRYTYK Review -- Flappy Bird AI

Adversarial code review of the entire codebase against the ARCHITECTURE.md spec.

Reviewer: Krytyk | Date: 2026-02-25

---

## 1. CRITICAL -- Must Fix (Would Cause Training Failure or Incorrect Behavior)

### C1. `watch.py` never uses deterministic inference [FIXED]

**File:** `/home/beba/flappy-bird-ai/src/watch.py`, line 46

**Problem:** `agent.select_action(state)` is called without `deterministic=True`. During watch mode, the policy net is in `train()` mode, and NoisyLinear injects random noise on every action selection. The watched agent behaves stochastically -- you cannot evaluate how good the trained policy actually is.

Even though `agent.policy_net.eval()` is called on line 37, the `select_action()` method on line 91 of `agent.py` calls `self.policy_net.train()` when `deterministic=False` (default), re-enabling noise. So the eval() on line 37 is immediately undone.

**Impact:** Every "watch" session shows noisy random-ish behavior. Users will conclude training failed when it may have succeeded.

**Fix applied:** Changed to `agent.select_action(state, deterministic=True)`.

---

### C2. CNN config `grad_clip: 1.0` contradicts architecture spec of `10.0` [FIXED]

**File:** `/home/beba/flappy-bird-ai/config/dqn_cnn.yaml`, line 14

**Problem:** ARCHITECTURE.md section 4 explicitly states CNN should use `grad_clip: 10.0` because CNN gradients are naturally larger due to conv layers. The config has `1.0`, which is the MLP value copy-pasted over.

**Impact:** CNN gradients will be aggressively clipped to norm 1.0, severely slowing or preventing learning. Convolution weight gradients often have norms of 5-15 during early training. Clipping to 1.0 effectively caps the learning rate at 1/5th to 1/15th of the configured value.

**Fix applied:** Changed CNN config `grad_clip` from `1.0` to `10.0`.

---

### C3. `min_replay_size` is dangerously low for MLP (1000 vs. architecture spec of 5000)

**File:** `/home/beba/flappy-bird-ai/config/dqn_mlp.yaml`, line 12

**Problem:** ARCHITECTURE.md section 6 specifies warmup of 5,000 steps for MLP and 10,000 for CNN. The MLP config uses `min_replay_size: 1000` and CNN uses 5000. These are both lower than specified.

With `batch_size: 256` and `min_replay_size: 1000`, the first training batches sample from only 1000 transitions with replacement. Those 1000 transitions are dominated by early random play (mostly falling/dying). The agent will overfit to "always do nothing = die from falling" before seeing any pipe-clearing behavior.

**Impact:** Early training updates are computed from a pathologically narrow data distribution. With batch_size=256 drawing from 1000 samples, each batch resamples ~25% of the same transitions -- extremely high overlap that can lock Q-values into a degenerate solution.

**Recommendation:** Set `min_replay_size: 5000` for MLP and `min_replay_size: 10000` for CNN, matching the architecture document. Not auto-fixed because it doesn't cause an immediate crash, but it will cause significantly degraded early training.

---

## 2. IMPORTANT -- Should Fix (Would Cause Suboptimal Training)

### I1. Survival reward dominates pipe reward -- the math is worse than acknowledged

**File:** `/home/beba/flappy-bird-ai/src/env.py`, lines 29-35

**Problem:** ARCHITECTURE.md section 5 acknowledges this risk but underestimates it. The analysis says "A 300-step episode with 0 pipes cleared = +30.0 survival reward." But that is the raw sum. Under gamma=0.99, the discounted return is even more skewed:

Consider the Q-value decomposition. The agent learns Q(s,a) = expected future discounted reward. For a state where the bird is alive and far from pipes, the survival stream gives:
- Future survival: 0.1 + 0.99*0.1 + 0.99^2*0.1 + ... = 0.1 / (1 - 0.99) = 10.0

For a pipe that is 67 steps away (200px at 3px/step): discounted pipe reward = 0.99^67 * 1.0 = 0.51.

So survival Q-value (10.0) is 20x larger than a single pipe crossing (0.51). The agent rationally learns that staying alive matters far more than approaching pipes. This is not a "mild hazard" -- it is the dominant signal in the Q-values.

**Recommendation:** Start with `survival_reward = 0.01` from the beginning, not `0.1`. With 0.01, the survival Q-contribution is 1.0 and the discounted pipe crossing is 0.51 -- much more balanced. The architecture already identifies this as the escalation step. Why wait for failure? Start balanced.

---

### I2. No random warmup policy -- NoisyNet explores poorly at initialization

**File:** `/home/beba/flappy-bird-ai/src/train.py`, line 91 and `/home/beba/flappy-bird-ai/src/ai/agent.py`, line 76

**Problem:** During warmup (before `min_replay_size` transitions are collected), the code calls `agent.select_action(state)` which uses NoisyNet noise. At initialization, the NoisyNet parameters (`weight_sigma`, `bias_sigma`) are all set to the same values. The factorized noise at init produces highly correlated outputs -- it does NOT produce uniform random exploration over the 2-action space.

ARCHITECTURE.md section 7, Risk 6 explicitly warns: "During warmup, use a random policy (50% flap probability) rather than NoisyNet."

**Impact:** Warmup transitions will be biased toward one action (whichever the untrained network + init noise favors). The replay buffer starts with a non-uniform action distribution, which biases early training.

**Recommendation:** In the training loop, during warmup steps, use `action = np.random.randint(0, 2)` instead of `agent.select_action(state)`. Alternatively, add a `warmup` flag to `select_action` that bypasses the network entirely.

---

### I3. Target network `reset_noise()` call is wasteful and conceptually misleading

**File:** `/home/beba/flappy-bird-ai/src/ai/agent.py`, line 143

**Problem:** `self.target_net.reset_noise()` is called in `train_step()`. But the target net is permanently in `eval()` mode (set on line 51 of agent.py). In eval mode, `NoisyLinear.forward()` uses only `weight_mu` and `bias_mu` -- the noise buffers (`weight_eps`, `bias_eps`) are never read. So `reset_noise()` writes to buffers that are never consumed.

This is not a correctness bug (the target net behaves correctly), but:
1. It wastes compute generating random numbers every training step
2. It misleads future readers into thinking the target net uses noise
3. It violates the architecture intent ("target net always in eval, no noise")

**Recommendation:** Remove `self.target_net.reset_noise()` from `train_step()`.

---

### I4. mean_q / max_q logging captures only the LAST training step per episode

**File:** `/home/beba/flappy-bird-ai/src/train.py`, lines 115-117

**Problem:** The CSV log writes `train_info.get('mean_q', 0)` -- but `train_info` is overwritten on every training step (line 96). Only the LAST training step's metrics survive to the log.

For a 30-step episode with `train_every_n_steps=1`, this means 29 out of 30 mean_q measurements are discarded. The logged value is a single sample, not an episode average.

**Impact:** Q-value divergence detection (section 7 of ARCHITECTURE.md) relies on monitoring mean_q trends. A single-sample estimate is noisy and unreliable. Divergence could be missed or false-alarmed.

**Recommendation:** Track running averages of mean_q, max_q, and grad_norm across all training steps in the episode, similar to how `episode_losses` already accumulates losses. For example:
```python
episode_mean_q = []
# ... in loop:
episode_mean_q.append(train_info['mean_q'])
# ... after loop:
avg_mean_q = np.mean(episode_mean_q) if episode_mean_q else 0.0
```

---

### I5. CNN replay buffer stores float32 -- 2.26 GB for states alone

**File:** `/home/beba/flappy-bird-ai/src/ai/replay_buffer.py`, line 19

**Problem:** ARCHITECTURE.md section 7, Risk 5 explicitly calculates this:
- 100k * (4, 84, 84) * float32 = 1.13 GB for states
- x2 for next_states = 2.26 GB
- The document suggests storing uint8 and casting at sample time for 4x reduction

The current implementation uses float32 for all observations. For MLP (7 floats per state), this is negligible. For CNN, it will cause OOM on machines with <8GB RAM.

**Impact:** Training will crash with `MemoryError` or extreme swapping on typical consumer hardware. Many ML developers work with 8GB RAM laptops.

**Recommendation:** Store CNN observations as uint8 in the buffer. Cast to float32 and divide by 255.0 only at `sample()` time. This requires the env to pass uint8 frames to the buffer and handle normalization differently -- but it is a 4x memory savings.

---

### I6. Bird velocity normalization uses wrong divisor range

**File:** `/home/beba/flappy-bird-ai/src/game.py`, line 95

**Problem:** `self.bird_velocity / self.MAX_VELOCITY` normalizes to [-1, 1] because velocity ranges from `JUMP_VELOCITY=-8.0` to `MAX_VELOCITY=12.0`. But this normalization is asymmetric:
- Upward velocity: -8.0 / 12.0 = -0.667
- Downward velocity: 12.0 / 12.0 = 1.0

The feature is NOT in [0, 1] as claimed by the ARCHITECTURE.md table. It is in [-0.667, 1.0]. This is an asymmetric and unintuitive range. The network can still learn with this, but it creates an asymmetric gradient landscape for the first hidden layer.

**Impact:** Minor -- the network can adapt. But it is sloppy and the documentation is misleading. A more correct normalization would be `(bird_velocity - JUMP_VELOCITY) / (MAX_VELOCITY - JUMP_VELOCITY)` to map to [0, 1], or divide by `abs(JUMP_VELOCITY)` and clamp to map to [-1, 1] symmetrically.

---

### I7. No seed control -- training is not reproducible

**File:** All files

**Problem:** There is no `np.random.seed()`, `torch.manual_seed()`, or `random.seed()` call anywhere. The config files have no `seed` parameter. Training runs are entirely non-reproducible.

**Impact:** When debugging training failures, you cannot reproduce the exact run. When comparing hyperparameter changes, you have no way to attribute differences to the change vs. randomness. This is a fundamental ML engineering hygiene issue.

**Recommendation:** Add a `seed` config parameter. In `train()`, set:
```python
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
```

---

## 3. ARCHITECTURAL CONCERNS -- Design Issues to Consider

### A1. No frame skip / action repeat -- agent acts every single physics frame

**Problem:** The agent makes a decision every single step. With `PIPE_SPEED=3.0` px/step, crossing one 52px pipe takes ~17 steps. Most of these steps should be "do nothing." Without frame skip, the replay buffer is filled with highly correlated consecutive states -- this hurts the i.i.d. assumption of mini-batch SGD.

The architecture document acknowledges this in Risk 3 and section 4 mentions `train_every_n_steps=4` for CNN. But `train_every_n_steps` only controls training frequency, not action frequency. The agent still decides an action every frame; it just doesn't train on every frame.

**Impact:** For MLP, this is tolerable because forward passes are cheap and the 7-float state vector changes meaningfully each step (bird_y and bird_velocity change due to gravity). For CNN, consecutive 84x84 frames are nearly identical -- massive redundancy in the buffer.

**Recommendation:** For CNN, implement `action_repeat=4`: execute the chosen action for 4 frames, accumulate rewards, return only the final observation. This 4x reduces buffer correlation and 4x increases effective temporal coverage per buffer entry.

---

### A2. NoisyNet for a 2-action space may be overkill

**Problem:** NoisyNet was designed for environments with large action spaces (Atari games with 4-18 actions) where epsilon-greedy exploration is wasteful. With only 2 actions (flap / don't flap), epsilon-greedy with epsilon=0.1 would explore action=1 5% of the time -- which is already more exploration than a typical Flappy Bird agent needs.

NoisyNet adds 4 NoisyLinear layers to the MLP (value+advantage heads) with extra parameters, buffers, and `reset_noise()` calls. The exploration benefit over epsilon-greedy is marginal for a binary action space.

**Counter-argument:** NoisyNet provides state-dependent exploration (explores more in unfamiliar states). For Flappy Bird, this means the agent explores more aggressively when it encounters unusual pipe configurations. This IS valuable.

**Verdict:** Acceptable choice, but keep epsilon-greedy as a fallback option if NoisyNet proves unstable.

---

### A3. Collision detection uses a hardcoded 2px margin

**File:** `/home/beba/flappy-bird-ai/src/game.py`, line 166

```python
margin = 2
```

This collision forgiveness margin is hardcoded. It makes the game slightly easier than the visual representation suggests. If the margin is intended (forgiving hitbox), document it. If not, remove it.

More importantly: the CNN `get_frame()` renders the bird at its full `BIRD_WIDTH x BIRD_HEIGHT` but collisions use `BIRD_WIDTH-4 x BIRD_HEIGHT-4`. The CNN agent sees a larger bird than the collision box -- the agent might learn to avoid positions that are actually safe, or might be confused when "overlapping" pixels don't cause death.

---

### A4. Pipe gap position range may be too tight for early learning

**File:** `/home/beba/flappy-bird-ai/src/game.py`, line 142

```python
gap_y = float(np.random.randint(80, self.GROUND_Y - 80))
```

Gap center ranges from y=80 to y=320 (GROUND_Y=400, so 400-80=320). With PIPE_GAP=120, the actual gap spans:
- Highest gap: 80 - 60 = 20 (top) to 80 + 60 = 140 (bottom)
- Lowest gap: 320 - 60 = 260 (top) to 320 + 60 = 380 (bottom)

The vertical traversal range is 240px (from y=80 to y=320 gap centers). With gravity=0.5 and jump_velocity=-8.0, a single flap gives about 64 pixels of upward travel before gravity neutralizes it (v=-8, travel = 8^2/(2*0.5) = 64px). So worst-case consecutive pipes (gap at 80 then at 320) require ~4 flaps to traverse 240px -- tight but doable. This is fine.

---

### A5. CSVLogger is NOT thread-safe despite the docstring

**File:** `/home/beba/flappy-bird-ai/src/utils/logger.py`, line 5

The docstring says "Thread-safe CSV logger" but there is no threading lock. The `write()` method does `self._writer.writerow()` then `self._file.flush()` with no mutex.

Currently there is only one thread writing, so this is not a bug. But the docstring is a lie. Either add a lock or remove the "thread-safe" claim.

---

### A6. `get_frame()` imports PIL inside the method -- called every step

**File:** `/home/beba/flappy-bird-ai/src/game.py`, line 131

```python
from PIL import Image
```

This `from PIL import Image` is inside `get_frame()`, which is called every step during CNN training. Python caches module imports, so the import statement itself is cheap after the first call. However, it is unconventional and signals lazy design. Move it to the top of the file.

---

### A7. No learning rate scheduler

**Problem:** Both MLP and CNN use a fixed learning rate throughout training. ARCHITECTURE.md section 7 suggests "reduce learning_rate by 5x" if divergence happens, but this requires manual intervention and training restart.

**Recommendation:** Add an optional `ReduceLROnPlateau` or simple linear decay scheduler. Many DQN implementations benefit from reducing LR in the later stages of training when Q-values have stabilized and fine-grained updates are needed.

---

### A8. Checkpoint saves do not include replay buffer state

**File:** `/home/beba/flappy-bird-ai/src/ai/agent.py`, `save_checkpoint()` / `load_checkpoint()`

When training is resumed from a checkpoint, the replay buffer starts empty. This means:
1. The agent must re-collect `min_replay_size` transitions before training resumes
2. Those transitions come from the trained policy (not diverse random play), creating a biased buffer
3. Training effectively restarts from a degraded position

For MLP (buffer = 700 KB), saving the buffer is trivial. For CNN (buffer = 2.26 GB), it is expensive but important.

**Recommendation:** At minimum, save the buffer for MLP. For CNN, document that resume starts with an empty buffer and the first N episodes after resume will show degraded performance.

---

## 4. APPROVED -- What Looks Correct

### Double DQN implementation
The target computation in `agent.py` lines 151-158 correctly implements Double DQN: online network selects best action, target network evaluates it. This is textbook correct.

### Dueling architecture
Both MLP and CNN correctly implement `Q = V + A - mean(A)` with the mean subtraction across actions. This prevents the identifiability issue in the original dueling paper.

### NoisyLinear implementation
Factorized Gaussian noise with `f(x) = sign(x) * sqrt(|x|)` scaling. Matches Fortunato et al. 2017 exactly. Parameter initialization with `sigma_init / sqrt(n)` is correct.

### Replay buffer design
Preallocated numpy arrays with circular pointer. O(1) insertion, O(batch_size) sampling. Clean and efficient. The `sample()` method correctly converts to PyTorch tensors on the target device.

### Game engine physics
Gravity, velocity capping, pipe spawning, collision detection (modulo the 2px margin comment) -- all look physically reasonable for a Flappy Bird clone. The scoring trigger (pipe center passes bird X) is correct.

### State vector design
The 7 features are well-chosen. Including the second pipe look-ahead is a good design decision given pipe_spacing=200 and pipe_speed=3.0. The normalization divisors are correct for mapping to approximately [0,1] range (except bird_velocity, see I6).

### CNN backbone
Nature DQN architecture with correct kernel sizes and strides. The dynamic `_conv_out_size()` calculation avoids hardcoding. The architecture is proven for Atari-class visual complexity.

### Soft target update
Polyak averaging implementation is correct: `target = (1-tau)*target + tau*policy`. Applied every training step as specified.

### Gradient clipping
`clip_grad_norm_` with max_norm is applied after backprop and before optimizer step. Correct placement.

### Code organization
Clean separation: game engine (no ML dependency) -> env wrapper (gym-like) -> model (pure nn.Module) -> agent (training logic) -> train loop (orchestration). Each file has a single responsibility. Good.

---

## Summary

| Severity | Count | Key Issues |
|----------|-------|------------|
| CRITICAL | 3 | watch.py deterministic=False, CNN grad_clip wrong, min_replay_size too low |
| IMPORTANT | 7 | Reward imbalance, no warmup random policy, wasted target noise, Q logging, CNN memory, velocity normalization, no seeds |
| ARCHITECTURAL | 8 | No frame skip, NoisyNet overkill for 2 actions, collision margin, thread-safe lie, PIL import location, no LR scheduler, no buffer checkpoint, pipe gap range |
| APPROVED | 10 | Core RL logic is solid |

**Bottom line:** The RL fundamentals (Double DQN, Dueling, NoisyNet, replay buffer, soft update) are correctly implemented. The critical issues are in the surrounding infrastructure -- config mismatches, evaluation mode bug, and insufficient warmup. Fix C1-C3 before the first training run. Address I1 (reward balance) early or expect the agent to plateau at 0-1 pipes.

Two fixes have been applied directly: C1 (watch.py deterministic) and C2 (CNN grad_clip).
