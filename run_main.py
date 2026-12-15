# -*- coding: utf-8 -*-
"""主实验：5 种策略 × 100 评估回合。

策略：静态均分 / 贪婪调配 / 贪婪调配(去加成) / 分解式 Q-learning / PPO。
所有策略共用同一评估种子序列（1000–1099），统计量口径统一：
``mean`` 为策略均值，``sd_episode`` 为回合间标准差，``sd_seed`` 为种子间标准差。
"""
from __future__ import annotations

import json
import os

import numpy as np

from campus_env import CampusSupplyEnv
from evaluate import evaluate_policy, make_policy_fn, summarize_seeds
from policies import GreedyNoBurst, GreedyPolicy, StaticPolicy
from qlearning import train_qlearning
from train_ppo import MODEL_DIR

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = BASE_DIR
N_EVAL = 100
SEEDS_PPO = [0, 1, 2, 3, 4]
SEEDS_QL = list(range(10))
QL_EPISODES = 12_000


def ppo_policy_fn(seed: int):
    from stable_baselines3 import PPO
    model = PPO.load(os.path.join(MODEL_DIR, f"ppo_seed{seed}"), device="cpu")
    return lambda obs, m=model: m.predict(obs, deterministic=True)[0]


def main() -> None:
    results: dict = {}
    per_seed: dict = {}
    detail_npz: dict[str, np.ndarray] = {}

    # ---------- 规则基线（含“去确认爆发加成”的调优版本）----------
    for policy in (StaticPolicy(), GreedyPolicy(), GreedyNoBurst()):
        s, d = evaluate_policy(make_policy_fn(policy), n_episodes=N_EVAL)
        results[policy.name] = summarize_seeds([d])
        for m, arr in d.items():
            detail_npz[f"{policy.name}_{m}"] = arr
        print(f"{policy.name}: " + " | ".join(
            f"{k}={v[0]:.1f}±{v[1]:.1f}" for k, v in s.items()))

    # ---------- Q-learning ----------
    print(f"\n训练 Q-learning（{len(SEEDS_QL)} 个种子 × {QL_EPISODES} 回合）")
    ql_env = CampusSupplyEnv()
    ql_details = []
    for qs in SEEDS_QL:
        agent, _ = train_qlearning(ql_env, episodes=QL_EPISODES, seed=qs, log_every=0)
        agent.epsilon = 0.0
        fn = lambda obs, ag=agent: ag.act(obs)
        fn.reset = lambda: None
        _, d = evaluate_policy(fn, n_episodes=N_EVAL)
        ql_details.append(d)
        print(f"  seed{qs}: 缺口 {d['shortage'].mean():.1f} 保障率 {d['service'].mean():.3f}")
    results["Q-learning"] = summarize_seeds(ql_details)
    ql_means = [float(d["shortage"].mean()) for d in ql_details]
    per_seed["Q-learning"] = {"n_seeds": len(SEEDS_QL), "shortage": ql_means,
                              "median_shortage": float(np.median(ql_means)),
                              "min_shortage": float(np.min(ql_means)),
                              "max_shortage": float(np.max(ql_means))}
    for i, d in enumerate(ql_details):
        for m, arr in d.items():
            detail_npz[f"Q-learning_s{i}_{m}"] = arr

    # ---------- PPO ----------
    ppo_details = []
    for seed in SEEDS_PPO:
        _, d = evaluate_policy(ppo_policy_fn(seed), n_episodes=N_EVAL)
        ppo_details.append(d)
        print(f"PPO(seed{seed}): 缺口 {d['shortage'].mean():.1f} "
              f"保障率 {d['service'].mean():.3f}")
    results["PPO"] = summarize_seeds(ppo_details)
    ppo_means = [float(d["shortage"].mean()) for d in ppo_details]
    per_seed["PPO"] = {"n_seeds": len(SEEDS_PPO), "shortage": ppo_means,
                       "median_shortage": float(np.median(ppo_means)),
                       "min_shortage": float(np.min(ppo_means)),
                       "max_shortage": float(np.max(ppo_means))}
    for i, d in enumerate(ppo_details):
        for m, arr in d.items():
            detail_npz[f"PPO_s{i}_{m}"] = arr

    out = {
        "protocol": {
            "n_episodes": N_EVAL,
            "seed0": 1000,
            "seeds_ppo": SEEDS_PPO,
            "seeds_qlearning": SEEDS_QL,
            "qlearning_train_episodes": QL_EPISODES,
            "note": "mean/sd_episode/sd_seed 三种统计量口径统一，见 README",
        },
        "policies": results,
        "per_seed": per_seed,
    }
    with open(os.path.join(OUT_DIR, "results_main.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.join(OUT_DIR, "results_main_episodes.npz"), **detail_npz)

    print("\n===== 主结果 =====")
    for name, r in results.items():
        s = r["shortage"]
        print(f"{name:12} 缺口 {s['mean']:8.1f} (回合SD {s['sd_episode']:6.1f}"
              f"{', 种子SD %.1f' % s['sd_seed'] if s['sd_seed'] is not None else ''})"
              f" 成本 {r['cost']['mean']:7.1f} 保障率 {r['service']['mean']:.4f}")
    print("已保存 results_main.json 与 results_main_episodes.npz")


if __name__ == "__main__":
    main()
