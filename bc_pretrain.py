# -*- coding: utf-8 -*-
"""行为克隆（BC）预训练：采集贪婪规则基线的决策轨迹，监督预训练 PPO 策略网络。

训练好的权重供 ``train_ppo.py`` 热启动使用。用法：``python bc_pretrain.py``
"""
from __future__ import annotations

import os

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from torch.optim import Adam

from campus_env import CampusSupplyEnv
from policies import GreedyPolicy
from train_ppo import MODEL_DIR, make_env

N_EPISODES = 2000
EPOCHS = 35
BATCH = 1024
SEED0 = 50_000


def collect_greedy(n_episodes: int = N_EPISODES):
    """用贪婪规则跑 n_episodes 个回合，收集 (观测, 动作) 对"""
    env = CampusSupplyEnv()
    policy = GreedyPolicy()
    obs_list, act_list = [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=SEED0 + ep)
        policy.reset()
        done = False
        while not done:
            a = np.asarray(policy.act(obs), dtype=np.int64)
            obs_list.append(obs.copy())
            act_list.append(a)
            obs, _, term, trunc, _ = env.step(a)
            done = term or trunc
    obs_arr = np.array(obs_list, dtype=np.float32)
    act_arr = np.array(act_list, dtype=np.int64)
    print(f"采集完成：{len(obs_arr)} 条贪婪决策轨迹（{n_episodes} 回合）")
    return obs_arr, act_arr


def pretrain(obs_arr: np.ndarray, act_arr: np.ndarray) -> PPO:
    """以负对数似然为损失，监督训练策略网络的 5 个动作头"""
    model = PPO("MlpPolicy", DummyVecEnv([make_env(0)]), seed=0, verbose=0,
                policy_kwargs=dict(net_arch=[64, 64]))
    policy = model.policy
    policy.train()
    opt = Adam(policy.parameters(), lr=3e-4)
    obs_t = torch.tensor(obs_arr)
    act_t = torch.tensor(act_arr)
    n = len(obs_t)
    for epoch in range(EPOCHS):
        perm = torch.randperm(n)
        total_nll, n_batches = 0.0, 0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            log_prob = policy.get_distribution(obs_t[idx]).log_prob(act_t[idx])
            loss = -log_prob.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_nll += float(loss.item())
            n_batches += 1
        print(f"  BC epoch {epoch + 1}/{EPOCHS} 平均负对数似然 {total_nll / n_batches:.4f}")
    return model


def main() -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    obs_arr, act_arr = collect_greedy()
    model = pretrain(obs_arr, act_arr)

    from evaluate import evaluate_policy
    s, _ = evaluate_policy(lambda obs: model.predict(obs, deterministic=True)[0],
                           n_episodes=100)
    print(f"BC 预训练策略（零样本）: 缺口 {s['shortage'][0]:.0f}±{s['shortage'][1]:.0f} | "
          f"成本 {s['cost'][0]:.0f} | 保障率 {s['service'][0]:.3f}")

    model.save(os.path.join(MODEL_DIR, "bc_policy"))
    print("已保存 bc_policy.zip")


if __name__ == "__main__":
    main()
