# -*- coding: utf-8 -*-
"""参数迁移分析：把在基准场景训练好的策略直接放进参数改变后的环境评估。

注意本实验**不重训**，衡量的是策略的分布外迁移能力，而非"针对该参数重新优化"
后的性能。若需要后者，见 ``retrain_extremes.py`` 与 ``retrain_weights.py``。

扫描两个维度：
    需求强度倍率 demand_scale ∈ {0.5, 0.75, 1.0, 1.5, 2.0, 2.5}
    库存倍率     inventory_scale ∈ {0.6, 0.8, 1.0, 1.2, 1.4}

人力成本权重不进观测，固定策略下改权重只会改变奖励标量、不会改变动作分布，
因此该维度放在 ``retrain_weights.py`` 用重训方式检验。
"""
from __future__ import annotations

import json
import os

import numpy as np
from stable_baselines3 import PPO

from evaluate import evaluate_policy, make_policy_fn
from policies import GreedyNoBurst, GreedyPolicy, StaticPolicy
from train_ppo import MODEL_DIR

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = BASE_DIR
N_EVAL = 100
SEEDS = [0, 1, 2, 3, 4]


def ppo_policy_fn(seed: int):
    model = PPO.load(os.path.join(MODEL_DIR, f"ppo_seed{seed}"), device="cpu")
    return lambda obs, m=model: m.predict(obs, deterministic=True)[0]


def eval_all(env_kwargs: dict) -> dict:
    """给定环境参数，返回 {策略: 指标均值}，PPO 额外给出种子间标准差"""
    out: dict = {}
    for policy in (StaticPolicy(), GreedyPolicy(), GreedyNoBurst()):
        s, _ = evaluate_policy(make_policy_fn(policy), n_episodes=N_EVAL,
                               env_kwargs=env_kwargs)
        out[policy.name] = {k: v[0] for k, v in s.items()}

    per_seed = []
    for seed in SEEDS:
        s, _ = evaluate_policy(ppo_policy_fn(seed), n_episodes=N_EVAL,
                               env_kwargs=env_kwargs)
        per_seed.append({k: v[0] for k, v in s.items()})
    out["PPO"] = {k: float(np.mean([x[k] for x in per_seed])) for k in per_seed[0]}
    out["PPO_sd_seed"] = {k: float(np.std([x[k] for x in per_seed], ddof=1)) for k in per_seed[0]}
    return out


def main() -> None:
    sweep = {"demand": [], "inventory": []}

    print("== 维度1：需求强度 ==")
    for ds in (0.5, 0.75, 1.0, 1.5, 2.0, 2.5):
        r = eval_all(dict(demand_scale=ds))
        sweep["demand"].append({"value": ds, **r})
        print(f"  ds={ds}: 缺口 PPO {r['PPO']['shortage']:.0f} vs "
              f"贪婪 {r['贪婪调配']['shortage']:.0f} vs 静态 {r['静态均分']['shortage']:.0f}")

    print("== 维度2：库存倍率 ==")
    for iv in (0.6, 0.8, 1.0, 1.2, 1.4):
        r = eval_all(dict(inventory_scale=iv))
        sweep["inventory"].append({"value": iv, **r})
        print(f"  iv={iv}: 缺口 PPO {r['PPO']['shortage']:.0f} vs "
              f"贪婪 {r['贪婪调配']['shortage']:.0f} vs 静态 {r['静态均分']['shortage']:.0f}")

    out = {
        "protocol": {
            "n_episodes": N_EVAL,
            "seed0": 1000,
            "mode": "固定策略、不重训；衡量分布外迁移而非重新优化后的性能",
        },
        **sweep,
    }
    with open(os.path.join(OUT_DIR, "results_transfer.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("已保存 results_transfer.json")


if __name__ == "__main__":
    main()
