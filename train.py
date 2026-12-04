"""Train TD3 + FORK on BipedalWalkerHardcore (stumps, pits, stairs).

    python train.py                      # full run, TD3+FORK, shaped reward
    python train.py --no-fork            # plain TD3 baseline (for the ablation plot)
    python train.py --resume             # continue from runs/<name>/checkpoint.pt
    python train.py --watch runs/<name>/best.pt   # render the best policy
    python train.py --test runs/<name>/best.pt    # official score: 100 episodes, no rendering
"""

import argparse
import csv
import os
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch as T

from Agent import Agent
from Buffer import Buffer

SOLVED = 300.0  # gym's "solved" threshold for BipedalWalkerHardcore (within 2000 steps)


def makeEnv(hardcore: bool, renderMode=None):
    return gym.make("BipedalWalker-v3", hardcore=hardcore, max_episode_steps=2000, render_mode=renderMode)


def shapeReward(reward: float, fallPenalty: float, scale: float) -> float:
    # FORK's Hardcore shaping: a fall gives -100, which swamps the forward-progress
    # signal and teaches the agent to stand still. Shrink it and scale everything else.
    # Used only for learning; all logged returns are the env's true reward.
    return fallPenalty if reward <= -100 else scale * reward


def evaluate(agent: Agent, env, episodes: int, seed: int) -> np.ndarray:
    returns = []
    for i in range(episodes):
        state, _ = env.reset(seed=seed + i)
        done, total = False, 0.0
        while not done:
            state, reward, terminated, truncated, _ = env.step(agent.act(state))
            total += reward
            done = terminated or truncated
        returns.append(total)
    return np.array(returns)


def parseArgs(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", default=None, help="run folder under runs/ (default: derived from flags)")
    p.add_argument("--steps", type=int, default=3_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--easy", action="store_true", help="normal BipedalWalker instead of Hardcore")
    p.add_argument("--no-fork", action="store_true", help="plain TD3")
    p.add_argument("--no-shaping", action="store_true")
    p.add_argument("--fall-penalty", type=float, default=-5.0)
    p.add_argument("--reward-scale", type=float, default=5.0)
    p.add_argument("--sys-weight", type=float, default=0.6, help="FORK look-ahead weight w0")
    p.add_argument("--start-steps", type=int, default=10_000, help="uniform-random warm-up steps")
    p.add_argument("--batch", type=int, default=100)
    p.add_argument("--explore-noise", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=20_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--checkpoint-every", type=int, default=100_000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--watch", metavar="CHECKPOINT", help="render a saved policy and exit")
    p.add_argument("--test", metavar="CHECKPOINT", help="score a saved policy over 100 episodes and exit")
    return p.parse_args(argv)


def watch(checkpoint: str, hardcore: bool, episodes: int, render: bool):
    env = makeEnv(hardcore, renderMode="human" if render else None)
    agent = Agent(env.observation_space.shape[0], env.action_space.shape[0],
                  env.observation_space.low, env.observation_space.high)
    agent.actor.load_state_dict(T.load(checkpoint)["actor"])
    # seeds differ from the training-time eval seeds (10_000+), so this is a held-out score
    returns = evaluate(agent, env, episodes, seed=100_000)
    print(f"{checkpoint}: mean {returns.mean():.1f} ± {returns.std():.1f} | median {np.median(returns):.1f} "
          f"| >=300 in {(returns >= SOLVED).mean():.0%} | falls {(returns < 0).mean():.0%} over {episodes} episodes")
    return returns


def train(args):
    hardcore = not args.easy
    name = args.name or "_".join([
        "hardcore" if hardcore else "easy",
        "td3" if args.no_fork else "td3fork",
        "raw" if args.no_shaping else "shaped",
        f"s{args.seed}",
    ])
    runDir = os.path.join("runs", name)
    os.makedirs(runDir, exist_ok=True)
    T.manual_seed(args.seed)
    np.random.seed(args.seed)
    T.set_num_threads(1)  # small nets, batch 100: one thread beats the threading overhead

    env, evalEnv = makeEnv(hardcore), makeEnv(hardcore)
    obsDim, actDim = env.observation_space.shape[0], env.action_space.shape[0]
    env.action_space.seed(args.seed)
    agent = Agent(obsDim, actDim, env.observation_space.low, env.observation_space.high,
                  useFork=not args.no_fork)
    buffer = Buffer(obsDim, actDim)
    step, bestEval = 0, -np.inf
    ckptPath, csvPath = os.path.join(runDir, "checkpoint.pt"), os.path.join(runDir, "progress.csv")

    if args.resume and os.path.exists(ckptPath):
        ckpt = T.load(ckptPath, weights_only=False)
        agent.loadStateDict(ckpt["agent"])
        step, bestEval = ckpt["step"], ckpt["bestEval"]
        buffer.load(os.path.join(runDir, "buffer.npz"))
        print(f"resumed at step {step}, best eval {bestEval:.1f}")
    elif not os.path.exists(csvPath) or not args.resume:
        with open(csvPath, "w", newline="") as f:
            csv.writer(f).writerow(["step", "episodes", "eval_mean", "eval_std", "eval_min",
                                    "train_return_avg100", "sys_loss", "sys_weight", "minutes"])

    recentReturns = deque(maxlen=100)
    state, _ = env.reset(seed=args.seed)
    episodeReturn, episodes, startTime, startStep = 0.0, 0, time.time(), step

    while step < args.steps:
        step += 1
        if step <= args.start_steps:
            action = env.action_space.sample()
        else:
            action = agent.act(state, args.explore_noise)
        nextState, reward, terminated, truncated, _ = env.step(action)
        learnReward = reward if args.no_shaping else shapeReward(reward, args.fall_penalty, args.reward_scale)
        # store `terminated` only: a 2000-step time-out is not a real terminal state
        buffer.store(state, action, learnReward, nextState, terminated)
        state, episodeReturn = nextState, episodeReturn + reward

        if terminated or truncated:
            recentReturns.append(episodeReturn)
            episodes += 1
            state, _ = env.reset()
            episodeReturn = 0.0

        if step > args.start_steps:
            # FORK's adaptive weight: lean on the model early, fade it out as returns approach "solved"
            trainAvg = np.mean(recentReturns) if recentReturns else -100.0
            sysWeight = args.sys_weight * float(np.clip(1 - trainAvg / SOLVED, 0, 1))
            agent.update(buffer.sample(args.batch, agent.device), sysWeight)

        if step % args.eval_every == 0:
            returns = evaluate(agent, evalEnv, args.eval_episodes, seed=10_000)
            minutes = (time.time() - startTime) / 60
            trainAvg = np.mean(recentReturns) if recentReturns else float("nan")
            row = [step, episodes, returns.mean(), returns.std(), returns.min(), trainAvg,
                   agent.stats["sysLoss"], sysWeight if step > args.start_steps else 0.0, minutes]
            with open(csvPath, "a", newline="") as f:
                csv.writer(f).writerow([f"{x:.4f}" if isinstance(x, float) else x for x in row])
            if returns.mean() > bestEval:
                bestEval = returns.mean()
                T.save({"actor": agent.actor.state_dict(), "step": step, "eval": returns.tolist()}, os.path.join(runDir, "best.pt"))
            print(f"step {step:8d} | eps {episodes:5d} | eval {returns.mean():7.1f} ± {returns.std():5.1f} "
                  f"(best {bestEval:7.1f}) | train avg100 {trainAvg:7.1f} | sysLoss {agent.stats['sysLoss']:.4f} "
                  f"| {(step - startStep) / max(minutes * 60, 1e-9):5.0f} steps/s", flush=True)

        if step % args.checkpoint_every == 0:
            T.save({"agent": agent.stateDict(), "step": step, "bestEval": bestEval}, ckptPath)
            buffer.save(os.path.join(runDir, "buffer.npz"))

    return bestEval


if __name__ == "__main__":
    args = parseArgs()
    if args.watch:
        watch(args.watch, not args.easy, 5, render=True)
    elif args.test:
        watch(args.test, not args.easy, 100, render=False)
    else:
        train(args)
