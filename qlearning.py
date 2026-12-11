# -*- coding: utf-8 -*-
"""分解式表格 Q-learning：每个分区独立维护一张 Q 表，用于与 PPO 对照。

将连续观测离散为 (信号, 分区库存, 中央库存, 疫情阶段, 在途量) 五元组，
每区 2×3×3×3×3 = 162 个状态、4 个动作。分解意味着每区的动作值只用自己的
局部状态近似、共享同一全局奖励，忽略了分区之间的耦合。
"""
from __future__ import annotations

import numpy as np

from campus_env import EPISODE_DAYS, N_ZONES

SIGNAL_LEVELS = 2                                # 有/无信号（预警与确认合并）
ZSTOCK_BINS = np.array([150.0, 400.0])           # 分区库存分档阈值
CENTRAL_BINS = np.array([400.0, 1200.0])         # 中央库存分档阈值
PHASE_BINS = np.array([10, 20])                  # 疫情阶段分界（天）
TRANSIT_BINS = np.array([120.0, 400.0])          # 在途量分档阈值
N_ACT = 4                                        # 每区动作：0/40/120/240


def zone_state(z: int, obs) -> tuple[int, int, int, int, int]:
    """分区 z 的离散化状态"""
    signal = int(obs[2 * N_ZONES + z] > 0)
    zstock = int(np.digitize(obs[z] * 100.0, ZSTOCK_BINS))
    central = int(np.digitize(obs[15] * 1000.0, CENTRAL_BINS))
    phase = int(np.digitize(obs[16] * EPISODE_DAYS, PHASE_BINS))
    transit = int(np.digitize(obs[3 * N_ZONES + 2 + z] * 100.0, TRANSIT_BINS))
    return (signal, zstock, central, phase, transit)


class DecomposedQLearner:
    """分解式多目标表格 Q-learning"""

    def __init__(self, alpha: float = 0.1, gamma: float = 0.99, epsilon: float = 1.0,
                 eps_min: float = 0.05, eps_decay: float = 0.9993, seed: int = 0) -> None:
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.eps_min = eps_min
        self.eps_decay = eps_decay
        self.rng = np.random.default_rng(seed)
        self.q: list[dict[tuple, np.ndarray]] = [dict() for _ in range(N_ZONES)]

    def _qrow(self, z: int, s: tuple) -> np.ndarray:
        row = self.q[z].get(s)
        if row is None:
            row = np.zeros(N_ACT)
            self.q[z][s] = row
        return row

    def act(self, obs, explore: bool = False):
        actions = np.zeros(N_ZONES, dtype=int)
        for z in range(N_ZONES):
            s = zone_state(z, obs)
            if explore and self.rng.random() < self.epsilon:
                actions[z] = int(self.rng.integers(N_ACT))
            else:
                actions[z] = int(np.argmax(self._qrow(z, s)))
        return actions

    def learn_step(self, obs, actions, reward: float, next_obs, done: bool) -> None:
        for z in range(N_ZONES):
            s, s2 = zone_state(z, obs), zone_state(z, next_obs)
            q = self._qrow(z, s)
            target = reward + (0.0 if done else self.gamma * np.max(self._qrow(z, s2)))
            q[actions[z]] += self.alpha * (target - q[actions[z]])

    def decay_eps(self) -> None:
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)


def train_qlearning(env, episodes: int = 12000, seed: int = 0,
                    log_every: int = 3000, seed0: int = 20000):
    """在给定环境中训练分解式 Q-learning。

    Args:
        env: 已构造的 Gymnasium 环境（复用同一实例，避免逐回合重建）。
        episodes: 训练回合数。
        seed: 学习器自身的随机种子（探索用）。
        log_every: 打印间隔。
        seed0: 训练回合种子起点，与评估种子区间（1000–1099）保持隔离。

    Returns:
        (agent, curve)，curve 为逐回合累计奖励。
    """
    agent = DecomposedQLearner(seed=seed)
    curve: list[float] = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed0 + ep)
        done = False
        ep_reward = 0.0
        while not done:
            a = agent.act(obs, explore=True)
            next_obs, r, term, trunc, _ = env.step(a)
            agent.learn_step(obs, a, r, next_obs, term)
            obs = next_obs
            ep_reward += r
            done = term or trunc
        agent.decay_eps()
        curve.append(ep_reward)
        if log_every and (ep + 1) % log_every == 0:
            recent = float(np.mean(curve[-200:]))
            print(f"  [Q-learning] ep {ep + 1}/{episodes} "
                  f"近200回合奖励均值 {recent:.1f} eps={agent.epsilon:.3f}")
    return agent, curve
