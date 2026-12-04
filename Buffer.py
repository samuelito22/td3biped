import numpy as np
import torch as T


class Buffer:
    """Fixed-size circular replay buffer kept in NumPy (cheap per-step writes on CPU)."""

    def __init__(self, observationDim: int, actionDim: int, size: int = 1_000_000):
        self.states = np.zeros((size, observationDim), np.float32)
        self.actions = np.zeros((size, actionDim), np.float32)
        self.rewards = np.zeros((size, 1), np.float32)
        self.nextStates = np.zeros((size, observationDim), np.float32)
        # 1.0 only for true terminal states (falls), never for time-limit truncation
        self.terminals = np.zeros((size, 1), np.float32)
        self.size, self.pointer, self.currentSize = size, 0, 0

    def store(self, state, action, reward, nextState, terminal):
        i = self.pointer
        self.states[i], self.actions[i], self.rewards[i] = state, action, reward
        self.nextStates[i], self.terminals[i] = nextState, terminal
        self.pointer = (i + 1) % self.size
        self.currentSize = min(self.currentSize + 1, self.size)

    def sample(self, batchSize: int, device: T.device):
        idx = np.random.randint(0, self.currentSize, batchSize)
        return tuple(
            T.as_tensor(x[idx], device=device)
            for x in (self.states, self.actions, self.rewards, self.nextStates, self.terminals)
        )

    def save(self, path: str):
        n = self.currentSize
        np.savez(path, states=self.states[:n], actions=self.actions[:n], rewards=self.rewards[:n],
                 nextStates=self.nextStates[:n], terminals=self.terminals[:n], pointer=self.pointer)

    def load(self, path: str):
        data = np.load(path)
        n = len(data["states"])
        for key in ("states", "actions", "rewards", "nextStates", "terminals"):
            getattr(self, key)[:n] = data[key]
        self.currentSize, self.pointer = n, int(data["pointer"])
