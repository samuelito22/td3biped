"""TD3 (Fujimoto et al., 2018) + FORK forward-looking actor (Wei & Ying, 2020).

TD3 pieces: twin critics with clipped double-Q targets, target-policy smoothing,
delayed actor/target updates.

FORK pieces: a learned system model F(s, a) -> s' and reward model R(s, s', a) -> r.
The actor is additionally trained to maximise a 2-step model rollout:
    R(s, s1, pi(s)) + gamma * R(s1, s2, pi(s1)) + gamma^2 * Q1(s2, pi(s2)),
    s1 = F(s, pi(s)),  s2 = F(s1, pi(s1))
which lets the policy "look ahead" at obstacles before the critic has learned them.
The rollout term is only used once the system model is accurate (loss < threshold).
"""

from copy import deepcopy

import numpy as np
import torch as T
import torch.nn.functional as F

from Network import mlp


class Agent:
    def __init__(
        self,
        observationDim: int,
        actionDim: int,
        observationLow: np.ndarray,
        observationHigh: np.ndarray,
        device: str = "cpu",
        gamma: float = 0.99,
        tau: float = 0.005,
        learningRate: float = 3e-4,
        policyDelay: int = 2,
        targetNoise: float = 0.2,
        noiseClip: float = 0.5,
        useFork: bool = True,
        sysThreshold: float = 0.02,
    ):
        self.device = T.device(device)
        self.gamma, self.tau, self.policyDelay = gamma, tau, policyDelay
        self.targetNoise, self.noiseClip = targetNoise, noiseClip
        self.useFork, self.sysThreshold = useFork, sysThreshold
        self.obsLow = T.as_tensor(observationLow, dtype=T.float32, device=self.device)
        self.obsHigh = T.as_tensor(observationHigh, dtype=T.float32, device=self.device)
        obs, act = observationDim, actionDim

        self.actor = mlp([obs, 256, 256, act], T.nn.Tanh).to(self.device)
        self.critic1 = mlp([obs + act, 256, 256, 1]).to(self.device)
        self.critic2 = mlp([obs + act, 256, 256, 1]).to(self.device)
        self.targetActor = deepcopy(self.actor)
        self.targetCritic1 = deepcopy(self.critic1)
        self.targetCritic2 = deepcopy(self.critic2)
        self.actorOpt = T.optim.Adam(self.actor.parameters(), lr=learningRate)
        self.criticOpt = T.optim.Adam(
            [*self.critic1.parameters(), *self.critic2.parameters()], lr=learningRate
        )
        # FORK: system (dynamics) model and reward model, sizes from the FORK paper
        self.sysModel = mlp([obs + act, 400, 300, obs]).to(self.device)
        self.rewardModel = mlp([2 * obs + act, 256, 256, 1]).to(self.device)
        self.sysOpt = T.optim.Adam(self.sysModel.parameters(), lr=learningRate)
        self.rewardOpt = T.optim.Adam(self.rewardModel.parameters(), lr=learningRate)

        self.updates = 0
        self.stats = {"criticLoss": 0.0, "sysLoss": 1.0, "rewardLoss": 0.0, "actorLoss": 0.0}

    # ---------- acting ----------
    @T.no_grad()
    def act(self, state: np.ndarray, noise: float = 0.0) -> np.ndarray:
        action = self.actor(T.as_tensor(state, dtype=T.float32, device=self.device)).cpu().numpy()
        if noise > 0:
            action = action + np.random.normal(0, noise, action.shape)
        return np.clip(action, -1.0, 1.0)

    # ---------- learning ----------
    def predictNext(self, s: T.Tensor, a: T.Tensor) -> T.Tensor:
        return T.clamp(self.sysModel(T.cat([s, a], 1)), self.obsLow, self.obsHigh)

    def update(self, batch, sysWeight: float):
        s, a, r, s2, terminal = batch
        self.updates += 1

        # critic: clipped double-Q target with target-policy smoothing
        with T.no_grad():
            noise = (T.randn_like(a) * self.targetNoise).clamp(-self.noiseClip, self.noiseClip)
            a2 = (self.targetActor(s2) + noise).clamp(-1, 1)
            s2a2 = T.cat([s2, a2], 1)
            targetQ = T.min(self.targetCritic1(s2a2), self.targetCritic2(s2a2))
            y = r + self.gamma * (1 - terminal) * targetQ
        sa = T.cat([s, a], 1)
        criticLoss = F.mse_loss(self.critic1(sa), y) + F.mse_loss(self.critic2(sa), y)
        self.criticOpt.zero_grad()
        criticLoss.backward()
        self.criticOpt.step()
        self.stats["criticLoss"] = criticLoss.item()

        if self.useFork:
            sysLoss = F.smooth_l1_loss(self.predictNext(s, a), s2)
            self.sysOpt.zero_grad()
            sysLoss.backward()
            self.sysOpt.step()
            rewardLoss = F.mse_loss(self.rewardModel(T.cat([s, s2, a], 1)), r)
            self.rewardOpt.zero_grad()
            rewardLoss.backward()
            self.rewardOpt.step()
            self.stats["sysLoss"], self.stats["rewardLoss"] = sysLoss.item(), rewardLoss.item()

        if self.updates % self.policyDelay:
            return

        # actor: maximise Q1, plus FORK's 2-step model rollout once the model is accurate
        pi = self.actor(s)
        actorLoss = -self.critic1(T.cat([s, pi], 1)).mean()
        if self.useFork and sysWeight > 0 and self.stats["sysLoss"] < self.sysThreshold:
            s1 = self.predictNext(s, pi)  # gradient flows through F into pi
            r1 = self.rewardModel(T.cat([s, s1.detach(), pi], 1))
            pi1 = self.actor(s1.detach())
            s2Hat = self.predictNext(s1, pi1)
            r2 = self.rewardModel(T.cat([s1.detach(), s2Hat.detach(), pi1], 1))
            pi2 = self.actor(s2Hat.detach())
            q2 = self.critic1(T.cat([s2Hat.detach(), pi2], 1))
            lookAhead = -(r1 + self.gamma * r2 + self.gamma**2 * q2).mean()
            actorLoss = actorLoss + sysWeight * lookAhead
        self.actorOpt.zero_grad()
        actorLoss.backward()
        self.actorOpt.step()
        self.stats["actorLoss"] = actorLoss.item()

        with T.no_grad():
            for target, net in (
                (self.targetActor, self.actor),
                (self.targetCritic1, self.critic1),
                (self.targetCritic2, self.critic2),
            ):
                for tp, p in zip(target.parameters(), net.parameters()):
                    tp.lerp_(p, self.tau)

    # ---------- checkpoints ----------
    def stateDict(self) -> dict:
        names = ["actor", "critic1", "critic2", "targetActor", "targetCritic1", "targetCritic2",
                 "sysModel", "rewardModel", "actorOpt", "criticOpt", "sysOpt", "rewardOpt"]
        return {n: getattr(self, n).state_dict() for n in names} | {"updates": self.updates}

    def loadStateDict(self, d: dict):
        self.updates = d.pop("updates")
        for name, state in d.items():
            getattr(self, name).load_state_dict(state)
