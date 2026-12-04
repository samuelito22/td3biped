# TD3 + FORK on BipedalWalker Hardcore

A from-scratch PyTorch implementation of **TD3** (Fujimoto et al., 2018) extended with **FORK**, a forward-looking actor (Wei & Ying, 2020). It is applied to `BipedalWalker-v3` in hardcore mode, which adds stumps, pits and stairs. A walker that falls receives -100 and the episode ends. The environment counts as "solved" at an average of 300 over 100 episodes.

![learning curves](assets/learning_curves.png)

## Results (early stop, 0.6–1.26 M steps, one Apple M4 CPU core per run)

Each row is the best saved policy, scored over **100 held-out episodes** with the environment's true reward and no reward shaping:

| Run | Steps at best checkpoint | Mean ± std | Median | Episodes ≥ 300 | Falls |
|---|---|---|---|---|---|
| TD3 + FORK, seed 0 | 0.50 M | 166.7 ± 147.6 | 168.0 | 47 % | 20 % |
| TD3 + FORK, seed 1 | 0.38 M | 183.0 ± 144.6 | **304.4** | **52 %** | 18 % |
| TD3 (no FORK), seed 0 | 1.24 M | **239.4 ± 114.7** | 298.8 | 42 % | **9 %** |
| *Sanity check: TD3 + FORK on normal (non-hardcore) mode* | 0.16 M | 309.8 ± 28.6 | 312.7 | 99 % | 0 % |

Average eval return (10 episodes) at equal step counts:

| Steps | TD3 + FORK s0 | TD3 + FORK s1 | TD3 |
|---|---|---|---|
| 300 k | 31 | 197 | 36 |
| 500 k | 211 | 153 | 10 |
| 600 k | 142 | 160 | 86 |

**What these results show**
- **FORK learns from fewer steps.** Both FORK seeds were above 150 by about 500k steps. Plain TD3 needed about 900k steps to get there.
- **Per hour of compute, FORK is not cheaper.** Each FORK update also trains a dynamics model and a reward model, so on this CPU it ran at about 315 steps/s against about 650 for TD3. At equal wall-clock time (about 32 minutes), plain TD3 is ahead: about 190–300 against about 140–160 for FORK. FORK's benefit is sample efficiency, which matters most when environment steps are expensive, as with real robots.
- **Seed variance is large.** Seed 1 was 167 points ahead of seed 0 at 300k steps. Any claim from these runs needs several seeds, which is why the table reports two.
- **The policies are bimodal.** The median is near 300 while the mean is lower, because episodes either clear the course or fall at a pit. Falls are the remaining gap to "solved".
- **Not solved yet.** The runs were stopped early, and no policy reaches a 300 average over 100 episodes. The TD3 run's best 10-episode eval score was 298, but its 100-episode score is 239. That gap comes from choosing the best checkpoint by a 10-episode score, and it is why the table uses 100 held-out episodes.

## Method

### TD3
- **Twin critics with clipped double-Q targets** (`min(Q1', Q2')`), to counter overestimation of values.
- **Target-policy smoothing:** clipped Gaussian noise on the target action.
- **Delayed actor and target-network updates**, every 2 critic steps.
- **Correct handling of episode endings.** Only true terminal states (falls) cut off bootstrapping. A time-out at 2000 steps is stored as non-terminal, so the critic still uses the value of the next state.

### FORK (`Agent.update`)
- **Learned models:** a system model `F(s,a)→s'` (400-300 MLP, Huber loss, outputs clamped to the observation bounds) and a reward model `R(s,s',a)→r`.
- **Look-ahead in the actor objective.** The actor additionally maximises a 2-step rollout through the learned models: `R(s,s₁,π(s)) + γR(s₁,s₂,π(s₁)) + γ²Q₁(s₂,π(s₂))`. The policy can therefore "see" the reward consequences of its actions before the critic has learned them, which helps on rare events such as pits.
- **Accuracy gate:** the look-ahead term is used only once the system model's loss is below a threshold.
- **Adaptive weight:** `w = 0.6·clip(1 − R̄/300, 0, 1)` gives the model term weight early in training and fades it out as returns approach 300.

### Reward shaping (training only)
The -100 fall penalty swamps the per-step progress reward, and the agent learns to stand still. Following FORK, a fall is replaced with -5 and every other reward is scaled by 5. This is **not** potential-based shaping (Ng et al., 1999), so it does not guarantee the same optimal policy. It trades that guarantee for a better-conditioned learning signal. Every reported number uses the true reward.

## Usage
```bash
uv venv --python 3.12 && uv pip install swig && uv pip install -r requirements.txt
python train.py                         # TD3+FORK, hardcore, shaped reward (3M steps)
python train.py --no-fork               # TD3 ablation
python train.py --resume                # continue from runs/<name>/checkpoint.pt
python train.py --test  runs/<name>/best.pt   # 100-episode score
python train.py --watch runs/<name>/best.pt   # render it
python plot.py                          # runs/learning_curves.png
python test_agent.py                    # smoke check: shaping + one FORK update
```

## Files
- `Agent.py` contains TD3 + FORK.
- `Buffer.py` is a NumPy replay buffer.
- `Network.py` is an MLP helper.
- `train.py` covers training, evaluation, checkpointing, and the `--test` and `--watch` modes.

## Next steps
- **Train longer and with more seeds.** The curves were still rising when the runs were stopped.
- **Use a recurrent or frame-stacked policy.** The lidar only sees what's directly ahead, so the task is partially observable.
- **Prioritise rare failures.** Prioritised replay, or a curriculum over obstacle types, would address the remaining falls at pits.
- **Speed up training.** Running the environments vectorised and the updates on a GPU would recover FORK's per-step compute cost.

## References
- Fujimoto, van Hoof, Meger. *Addressing Function Approximation Error in Actor-Critic Methods* (TD3), ICML 2018.
- Wei, Ying. *FORK: A Forward-Looking Actor for Model-Free Reinforcement Learning*, [arXiv:2010.01652](https://arxiv.org/abs/2010.01652).
- Ng, Harada, Russell. *Policy Invariance Under Reward Transformations*, ICML 1999.
