"""Smallest checks that fail if the shaping or a TD3+FORK update breaks.  Run: python test_agent.py"""

import numpy as np
import torch as T

from Agent import Agent
from Buffer import Buffer
from train import shapeReward

# shaping: fall -> small penalty, everything else scaled
assert shapeReward(-100.0, -5.0, 5.0) == -5.0
assert shapeReward(0.3, -5.0, 5.0) == 1.5

# one full update with the FORK look-ahead branch forced on must change the actor
obs, act = 24, 4
agent = Agent(obs, act, -np.ones(obs), np.ones(obs), sysThreshold=float("inf"))
buf = Buffer(obs, act, size=500)
for _ in range(500):
    buf.store(np.random.uniform(-1, 1, obs), np.random.uniform(-1, 1, act), 1.0,
              np.random.uniform(-1, 1, obs), 0.0)
before = [p.clone() for p in agent.actor.parameters()]
agent.update(buf.sample(64, agent.device), sysWeight=0.6)  # critic + models
agent.update(buf.sample(64, agent.device), sysWeight=0.6)  # + delayed actor step
assert any(not T.equal(a, b) for a, b in zip(before, agent.actor.parameters())), "actor did not update"
assert all(np.isfinite(v) for v in agent.stats.values())
print("ok")
