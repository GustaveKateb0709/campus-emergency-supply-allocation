# -*- coding: utf-8 -*-
"""监测信号漏报下的鲁棒性评估（不重训，评估时令环境按概率漏报信号）。

漏报由环境内部实现：漏报分区的信号归零，且上报需求率回落为未放大值，
但真实需求仍按爆发倍数发生。漏报掩码使用与需求抽样独立的随机流，
因此同一回合种子下，不同漏报率、不同策略面对的是完全相同的需求实现，
可以做逐回合配对比较。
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
DROP_PROBS = [0.0, 0.15, 0.30, 0.50]
SEEDS = [0, 1, 2, 3, 4]


def main() -> None:
    results = []
    for p in DROP_PROBS:
        ek = dict(signal_loss_prob=p)
        row: dict = {"drop_prob": p}
        for policy in (StaticPolicy(), GreedyPolicy(), GreedyNoBurst()):
            s, _ = evaluate_policy(make_policy_fn(policy), n_episodes=N_EVAL,
                                   env_kwargs=ek)
            row[policy.name] = {"service": s["service"][0], "shortage": s["shortage"][0]}

        for seed in SEEDS:
            model = PPO.load(os.path.join(MODEL_DIR, f"ppo_seed{seed}"), device="cpu")
            fn = lambda obs, m=model: m.predict(obs, deterministic=True)[0]
            s, _ = evaluate_policy(fn, n_episodes=N_EVAL, env_kwargs=ek)
            row[f"PPO_s{seed}"] = {"service": s["service"][0], "shortage": s["shortage"][0]}

        row["PPO"] = {
            "service": float(np.mean([row[f"PPO_s{i}"]["service"] for i in SEEDS])),
            "shortage": float(np.mean([row[f"PPO_s{i}"]["shortage"] for i in SEEDS])),
        }
        results.append(row)
        print(f"漏报率 {p:.0%}: 保障率 静态 {row['静态均分']['service']:.3f} | "
              f"贪婪 {row['贪婪调配']['service']:.3f} | PPO {row['PPO']['service']:.3f}")

    out = {"protocol": {"n_episodes": N_EVAL, "seed0": 1000,
                        "signal_model": "漏报区信号归零且上报需求率回落，真实需求不变"},
           "sweep": results}
    with open(os.path.join(OUT_DIR, "results_robustness.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("已保存 results_robustness.json")


if __name__ == "__main__":
    main()
