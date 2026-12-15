# -*- coding: utf-8 -*-
"""PPO 主训练脚本（Stable-Baselines3）。

5 个随机种子 × 350k 步，8 个并行环境（DummyVecEnv），从行为克隆权重热启动，
训练过程中按绝对步数定期评估并记录学习曲线。

说明：``learn`` 只调用一次，学习率随 ``progress_remaining`` 从 5e-4 单调退火到 0。
若像常见写法那样把训练切成多段 ``learn(10_000, reset_num_timesteps=False)``，
SB3 每次都会把分母重设为"本次步数 + 已走步数"，而进度用的是绝对步数，
导致每次调用末尾进度变为负、学习率取负值（等价于对损失做梯度上升）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import LinearSchedule
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from campus_env import CampusSupplyEnv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "Train Models")
BC_PATH = os.path.join(MODEL_DIR, "bc_policy.zip")

SEEDS = [0, 1, 2, 3, 4]
TOTAL_STEPS = 350_000
N_ENVS = 8
N_STEPS = 512
BATCH_SIZE = 512
ROLLOUT_BATCH = N_ENVS * N_STEPS          # 一次 rollout 收集的样本数
EVAL_EVERY = 10_000
EVAL_EPS = 20
EVAL_SEED0 = 90_000                       # 训练期监控用种子，与最终评估（1000–1099）隔离


class RewardScale(gym.Wrapper):
    """奖励缩放（不改变 info 中的原始指标），稳定值函数估计"""

    def __init__(self, env: gym.Env, scale: float = 0.02) -> None:
        super().__init__(env)
        self.scale = scale

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return obs, r * self.scale, term, trunc, info


class SeededEnv(gym.Wrapper):
    """为每个训练回合分配固定且可复现的回合种子"""

    def __init__(self, env: gym.Env, seed_base: int) -> None:
        super().__init__(env)
        self.seed_base = seed_base
        self._ep = 0

    def reset(self, **kwargs):
        kwargs.pop("seed", None)
        self._ep += 1
        return self.env.reset(seed=self.seed_base + self._ep, **kwargs)


def make_env(seed: int, rank: int = 0, env_kwargs: dict | None = None):
    """训练环境工厂：回合种子自 1_000_000 起，按训练种子与并行环境编号分段"""
    kwargs = dict(env_kwargs or {})

    def _f():
        base = 1_000_000 + seed * 100_000 + rank * 10_000
        return SeededEnv(RewardScale(CampusSupplyEnv(**kwargs), scale=0.02),
                         seed_base=base)

    return _f


def eval_model(model: PPO, n_eps: int = EVAL_EPS, seed0: int = EVAL_SEED0,
               env_kwargs: dict | None = None) -> tuple[float, float]:
    """在独立评估种子上评估当前策略，返回 (平均回报, 平均缺口)。

    ``env_kwargs`` 必须与训练环境一致，否则重训实验的学习曲线会画在基准环境上。
    """
    env = CampusSupplyEnv(**(env_kwargs or {}))
    rewards, shortages = [], []
    for i in range(n_eps):
        obs, _ = env.reset(seed=seed0 + i)
        done, ep_r, ep_s = False, 0.0, 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            ep_r += r
            ep_s += info["shortage"]
            done = term or trunc
        rewards.append(ep_r)
        shortages.append(ep_s)
    return float(np.mean(rewards)), float(np.mean(shortages))


class CurveCallback(BaseCallback):
    """按绝对步数触发评估并记录学习曲线（横轴为真实已走步数）"""

    def __init__(self, every: int = EVAL_EVERY, n_eps: int = EVAL_EPS,
                 env_kwargs: dict | None = None) -> None:
        super().__init__()
        self.every, self.n_eps = every, n_eps
        self.env_kwargs = dict(env_kwargs or {})
        self.steps: list[int] = []
        self.rewards: list[float] = []
        self.shortages: list[float] = []
        self._next = every
        self._t0 = time.time()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next:
            mean_r, mean_s = eval_model(self.model, self.n_eps,
                                        env_kwargs=self.env_kwargs)
            self.steps.append(int(self.num_timesteps))
            self.rewards.append(mean_r)
            self.shortages.append(mean_s)
            self._next += self.every
            print(f"  step {self.num_timesteps:>7d} | 评估奖励 {mean_r:>9.1f} | "
                  f"缺口 {mean_s:>7.1f} | {time.time() - self._t0:.0f}s", flush=True)
        return True


def train_one(seed: int, steps: int = TOTAL_STEPS, model_dir: str = MODEL_DIR,
              curve_dir: str | None = None, env_kwargs: dict | None = None,
              prefix: str = "ppo", use_bc: bool = True) -> dict[str, Any]:
    """训练单个种子的 PPO 策略并保存。

    Args:
        seed: 训练种子。
        steps: 目标训练步数（内部向上取整到 rollout 边界，保证末步学习率为 0）。
        model_dir: 模型保存目录。
        curve_dir: 学习曲线保存目录，None 表示与 model_dir 相同。
        env_kwargs: 传给环境的参数（如 demand_scale / transport_weight）。
        prefix: 模型文件名前缀。
        use_bc: 是否从行为克隆权重热启动。

    Returns:
        训练元信息（声明步数、实际步数、末步学习率、耗时）。
    """
    t0 = time.time()
    total = math.ceil(steps / ROLLOUT_BATCH) * ROLLOUT_BATCH
    curve_dir = curve_dir or model_dir
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(curve_dir, exist_ok=True)

    venv = VecMonitor(DummyVecEnv([make_env(seed, i, env_kwargs) for i in range(N_ENVS)]))
    model = PPO("MlpPolicy", venv, seed=seed, verbose=0,
                learning_rate=LinearSchedule(5e-4, 0.0, 1.0), n_steps=N_STEPS,
                batch_size=BATCH_SIZE, gamma=0.99, gae_lambda=0.95, ent_coef=0.003,
                policy_kwargs=dict(net_arch=[64, 64]))

    if use_bc and os.path.exists(BC_PATH):
        model.policy.load_state_dict(PPO.load(BC_PATH, device="cpu").policy.state_dict())
        print(f"  已从行为克隆权重热启动（{BC_PATH}）", flush=True)

    cb = CurveCallback(env_kwargs=env_kwargs)
    model.learn(total_timesteps=total, reset_num_timesteps=True,
                callback=cb, progress_bar=False)

    np.savez(os.path.join(curve_dir, f"{prefix}_curve_seed{seed}.npz"),
             steps=np.array(cb.steps), reward=np.array(cb.rewards),
             shortage=np.array(cb.shortages))

    lr_end = float(model.policy.optimizer.param_groups[0]["lr"])
    assert lr_end >= 0.0, f"末步学习率为负（{lr_end:.3e}），请检查总步数是否对齐 rollout 边界"

    model.save(os.path.join(model_dir, f"{prefix}_seed{seed}"))
    meta = {"seed": seed, "declared_steps": steps,
            "actual_steps": int(model.num_timesteps),
            "lr_end": lr_end, "sec": round(time.time() - t0, 1)}
    print(f"  seed{seed} 完成：{model.num_timesteps} 步，末步学习率 {lr_end:.2e}，"
          f"耗时 {meta['sec']}s", flush=True)
    del model, venv
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="PPO 主实验训练")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--steps", type=int, default=TOTAL_STEPS)
    ap.add_argument("--out", default=MODEL_DIR, help="模型与曲线输出目录")
    args = ap.parse_args()

    t0 = time.time()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    metas = []
    for seed in seeds:
        print(f"\n===== PPO 训练 seed={seed} =====", flush=True)
        metas.append(train_one(seed, args.steps, model_dir=args.out, curve_dir=BASE_DIR))
    with open(os.path.join(args.out, "train_meta.json"), "w", encoding="utf-8") as f:
        json.dump(metas, f, ensure_ascii=False, indent=1)
    print(f"\n全部训练完成，共 {len(metas)} 个种子，总耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
