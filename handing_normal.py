import torch as T
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import pickle
import torch.nn as nn
from copy import deepcopy
import csv
import gym as gym
from os import path
from time import time

# HYPERPARAMETERS BELOW
gamma = 0.99  # discount factor for rewards
learningRate = 3e-4  # learning rate for actor and critic networks
tau = 0.005  # tracking parameter used to update target networks slowly
actionSigma = 0.1  # contributes noise to deterministic policy output
trainingSigma = 0.2  # contributes noise to target actions
trainingClip = 0.5  # clips target actions to keep them close to true actions
miniBatchSize = 100  # how large a mini-batch should be when updating
policyDelay = 2  # how many steps to wait before updating the policy
resume = True  # resume from previous checkpoint if possible?
render = True  # render out the environment on-screen?
max_steps = 2000
video_every = 100
envName = "BipedalWalker-v3"
hardcore = True  # stumps, pits and stairs (BipedalWalkerHardcore)
fallPenalty = -5.0  # replaces the env's -100 on falling (TD3-FORK, Wei & Ying 2020)
rewardScale = 5.0  # scales every other step reward


def shapeReward(reward):
    # ponytail: shaping is applied only to what the agent learns from; eval/CSV keep the true reward
    return fallPenalty if reward <= -100 else rewardScale * reward


class Network(nn.Module):
    def __init__(
        self,
        shape,
        outputActivation,
        learningRate,
        device,
    ):
        super().__init__()
        # initialize the network
        layers = []
        for i in range(1, len(shape)):
            dim1 = shape[i - 1]
            dim2 = shape[i]
            layers.append(nn.Linear(dim1, dim2))
            if i < len(shape) - 1:
                layers.append(nn.ReLU())
        layers.append(outputActivation())
        self.network = nn.Sequential(*layers)

        self.optimizer = optim.Adam(self.parameters(), lr=learningRate)
        self.device = device
        self.to(self.device)

    def forward(self, state: T.Tensor) -> T.Tensor:
        return self.network(state)

    def gradientDescentStep(self, loss: T.Tensor, retainGraph: bool = False) -> None:
        self.optimizer.zero_grad()
        loss.backward(retain_graph=retainGraph)
        self.optimizer.step()


class Buffer:
    def __init__(
        self,
        observationDim,
        actionDim,
        device,
        size = 1_000_000,
    ):
        self.device = device
        # use a fixed-size buffer to prevent constant list instantiations
        self.states = T.zeros((size, observationDim), device=self.device)
        self.actions = T.zeros((size, actionDim), device=self.device)
        self.rewards = T.zeros(size, device=self.device)
        self.nextStates = T.zeros((size, observationDim), device=self.device)
        self.doneFlags = T.zeros(size, device=self.device)
        # use a pointer to keep track of where in the buffer we are
        self.pointer = 0
        # use current size to ensure we don't train on any non-existent data points
        self.currentSize = 0
        self.size = size

    def store(
        self,
        state,
        action,
        reward,
        nextState,
        doneFlag,
    ):
        # store all the data for this transition
        ptr = self.pointer
        tensorState = T.tensor(state, device=self.device)
        tensorAction = T.tensor(action, device=self.device)
        tensorNextState = T.tensor(nextState, device=self.device)
        self.states[ptr, :] = tensorState
        self.actions[ptr, :] = tensorAction
        self.rewards[ptr] = reward
        self.nextStates[ptr, :] = tensorNextState
        self.doneFlags[ptr] = float(doneFlag)
        # update the pointer and current size
        self.pointer = (self.pointer + 1) % self.size
        self.currentSize = min(self.currentSize + 1, self.size)

    def getMiniBatch(self, size: int) -> dict[str, T.Tensor]:
        # ensure size is not bigger than the current size of the buffer
        size = min(size, self.currentSize)
        # generate random indices
        indices = T.randint(0, self.currentSize, (size,), device=self.device)
        # return the mini-batch of transitions
        return {
            "states": self.states[indices, :],
            "actions": self.actions[indices, :],
            "rewards": self.rewards[indices],
            "nextStates": self.nextStates[indices, :],
            "doneFlags": self.doneFlags[indices],
        }


class Agent:
    def __init__(
        self,
        env,
        learningRate,
        gamma,
        tau,
        shouldLoad = True,
        saveFolder = "saved",
    ):
        self.observationDim = env.observation_space.shape[0]
        self.actionDim = env.action_space.shape[0]
        self.gamma = gamma
        self.tau = tau
        # check if the saveFolder path exists
        if not os.path.isdir(saveFolder):
            os.mkdir(saveFolder)
        self.envName = os.path.join(saveFolder, env.name + ".")
        name = self.envName
        self.device = T.device("cuda" if T.cuda.is_available() else "cpu")
        self.buffer = (
            pickle.load(open(name + "Replay", "rb"))
            if shouldLoad and os.path.exists(name + "Replay")
            else Buffer(self.observationDim, self.actionDim, self.device)
        )
        # initialize the actor and critics
        self.actor = (
            pickle.load(open(name + "Actor", "rb"))
            if shouldLoad and os.path.exists(name + "Actor")
            else Network(
                [self.observationDim, 256, 256, self.actionDim],
                nn.Tanh,
                learningRate,
                self.device,
            )
        )
        self.critic1 = (
            pickle.load(open(name + "Critic1", "rb"))
            if shouldLoad and os.path.exists(name + "Critic1")
            else Network(
                [self.observationDim + self.actionDim, 256, 256, 1],
                nn.Identity,
                learningRate,
                self.device,
            )
        )
        self.critic2 = (
            pickle.load(open(name + "Critic2", "rb"))
            if shouldLoad and os.path.exists(name + "Critic2")
            else Network(
                [self.observationDim + self.actionDim, 256, 256, 1],
                nn.Identity,
                learningRate,
                self.device,
            )
        )
        # create target networks
        self.targetActor = (
            pickle.load(open(name + "TargetActor", "rb"))
            if shouldLoad and os.path.exists(name + "TargetActor")
            else deepcopy(self.actor)
        )
        self.targetCritic1 = (
            pickle.load(open(name + "TargetCritic1", "rb"))
            if shouldLoad and os.path.exists(name + "TargetCritic1")
            else deepcopy(self.critic1)
        )
        self.targetCritic2 = (
            pickle.load(open(name + "TargetCritic2", "rb"))
            if shouldLoad and os.path.exists(name + "TargetCritic2")
            else deepcopy(self.critic2)
        )

    def getNoisyAction(self, state: np.ndarray, sigma: float) -> np.ndarray:
        deterministicAction = self.getDeterministicAction(state)
        noise = np.random.normal(0, sigma, deterministicAction.shape)
        return np.clip(deterministicAction + noise, -1, +1)

    def getDeterministicAction(self, state: np.ndarray) -> np.ndarray:
        actions: T.Tensor = self.actor.forward(T.tensor(state, device=self.device))
        return actions.cpu().detach().numpy()

    def update(
        self,
        miniBatchSize,
        trainingSigma,
        trainingClip,
        updatePolicy,
    ):
        # randomly sample a mini-batch from the replay buffer
        miniBatch = self.buffer.getMiniBatch(miniBatchSize)
        # create tensors to start generating computational graph
        states = miniBatch["states"]
        actions = miniBatch["actions"]
        rewards = miniBatch["rewards"]
        nextStates = miniBatch["nextStates"]
        dones = miniBatch["doneFlags"]
        # compute the targets
        targets = self.computeTargets(
            rewards, nextStates, dones, trainingSigma, trainingClip
        )
        # do a single step on each critic network
        Q1Loss = self.computeQLoss(self.critic1, states, actions, targets)
        self.critic1.gradientDescentStep(Q1Loss, True)
        Q2Loss = self.computeQLoss(self.critic2, states, actions, targets)
        self.critic2.gradientDescentStep(Q2Loss)
        if updatePolicy:
            # do a single step on the actor network
            policyLoss = self.computePolicyLoss(states)
            self.actor.gradientDescentStep(policyLoss)
            # update target networks
            self.updateTargetNetwork(self.targetActor, self.actor)
            self.updateTargetNetwork(self.targetCritic1, self.critic1)
            self.updateTargetNetwork(self.targetCritic2, self.critic2)

    def computeTargets(
        self,
        rewards,
        nextStates,
        dones,
        trainingSigma,
        trainingClip,
    ) -> T.Tensor:
        targetActions = self.targetActor.forward(nextStates.float())
        # create additive noise for target actions
        noise = T.normal(0, trainingSigma, targetActions.shape, device=self.device)
        clippedNoise = T.clip(noise, -trainingClip, +trainingClip)
        targetActions = T.clip(targetActions + clippedNoise, -1, +1)
        # compute targets
        targetQ1Values = T.squeeze(
            self.targetCritic1.forward(T.hstack([nextStates, targetActions]).float())
        )
        targetQ2Values = T.squeeze(
            self.targetCritic2.forward(T.hstack([nextStates, targetActions]).float())
        )
        targetQValues = T.minimum(targetQ1Values, targetQ2Values)
        return rewards + self.gamma * (1 - dones) * targetQValues

    def computeQLoss(
        self, network: Network, states: T.Tensor, actions: T.Tensor, targets: T.Tensor
    ) -> T.Tensor:
        # compute the MSE of the Q function with respect to the targets
        QValues = T.squeeze(network.forward(T.hstack([states, actions]).float()))
        return T.square(QValues - targets).mean()

    def computePolicyLoss(self, states: T.Tensor):
        actions = self.actor.forward(states.float())
        QValues = T.squeeze(self.critic1.forward(T.hstack([states, actions]).float()))
        return -QValues.mean()

    def updateTargetNetwork(self, targetNetwork: Network, network: Network):
        with T.no_grad():
            for targetParameter, parameter in zip(
                targetNetwork.parameters(), network.parameters()
            ):
                targetParameter.mul_(1 - self.tau)
                targetParameter.add_(self.tau * parameter)

    def save(self):
        name = self.envName
        pickle.dump(self.buffer, open(name + "Replay", "wb"))
        pickle.dump(self.actor, open(name + "Actor", "wb"))
        pickle.dump(self.critic1, open(name + "Critic1", "wb"))
        pickle.dump(self.critic2, open(name + "Critic2", "wb"))
        pickle.dump(self.targetActor, open(name + "TargetActor", "wb"))
        pickle.dump(self.targetCritic1, open(name + "TargetCritic1", "wb"))
        pickle.dump(self.targetCritic2, open(name + "TargetCritic2", "wb"))


for trial in range(64):
    log_f = f"agent-log-trial-{trial}.txt"
    with open(log_f, "w") as file:  # delete old file
        file.write("")
    # record video
    renderMode = "human" if render else None
    temp_env = gym.make(envName, hardcore=hardcore, render_mode="rgb_array")
    temp_env.name = envName + ("-hardcore" if hardcore else "") + "_" + str(trial)
    csvName = temp_env.name + "-data.csv"
    temp_env._max_episode_steps = max_steps
    env = gym.wrappers.RecordVideo(
        env=temp_env,
        video_folder="./video",
        name_prefix=f"test-video_trial_{trial}",
        episode_trigger=lambda x: x % (2 * video_every) == 0,
    )

    agent = Agent(env, learningRate, gamma, tau, resume)
    state, info = env.reset()
    env.start_video_recorder()

    step = 0
    runningReward = None

    # determine the last episode if we have saved training in progress
    numEpisode = 0
    if resume and path.exists(csvName):
        fileData = list(csv.reader(open(csvName)))
        lastLine = fileData[-1]
        numEpisode = int(lastLine[0])

    start_time = time()

    while numEpisode <= 2000:
        # choose an action from the agent's policy
        action = agent.getNoisyAction(state, actionSigma)
        # take a step in the environment and collect information
        nextState, reward, terminated, truncated, info = env.step(action)
        # store data in buffer
        agent.buffer.store(state, action, shapeReward(reward), nextState, terminated)

        if terminated or truncated:
            elapsed_time = time() - start_time
            start_time = time()
            print(f"training episode: {elapsed_time} s")
            numEpisode += 1
            # evaluate the deterministic agent on a test episode
            sumRewards = 0.0
            state, info = env.reset()
            terminated = truncated = False
            while not terminated and not truncated:
                action = agent.getDeterministicAction(state)
                nextState, reward, terminated, truncated, info = env.step(action)
                state = nextState
                sumRewards += reward
            elapsed_time = time() - start_time
            start_time = time()
            print(f"testing episode: {elapsed_time} s")
            state, info = env.reset()
            # keep a running average to see how well we're doing
            runningReward = (
                sumRewards
                if runningReward is None
                else runningReward * 0.99 + sumRewards * 0.01
            )
            # log progress in csv file
            fields = [numEpisode, sumRewards, runningReward]
            with open(env.name + "-data.csv", "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(fields)
            agent.save()
            # print episode tracking
            print(
                f"episode {numEpisode:6d} --- "
                + f"total reward: {sumRewards:7.2f} --- "
                + f"running average: {runningReward:7.2f}",
                flush=True,
            )
            with open(log_f, "a") as file:
                file.write(f"episode: {numEpisode}, reward: {sumRewards}\n")
        else:
            state = nextState
        step += 1

        shouldUpdatePolicy = step % policyDelay == 0
        agent.update(miniBatchSize, trainingSigma, trainingClip, shouldUpdatePolicy)

    env.close_video_recorder()
    env.close()
