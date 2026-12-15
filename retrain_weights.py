# -*- coding: utf-8 -*-
"""训练阶段改变人力成本权重 w ∈ {0.1, 0.5}，检验策略是否随权重调整行为。

评估时沿用同一权重，贪婪规则一并评估作为参照。
人力成本权重不进观测，只有在训练阶段改变它才可能改变策略，因此这里重训而不是扫描。
"""
from __future__ import annotations

import json
import os

import numpy as np
from stable_baselines3 import PPO

from evaluate import evaluate_policy, make_policy_fn
from policies import GreedyNoBurst, GreedyPolicy
from train_ppo import BASE_DIR, MODEL_DIR, TOTAL_STEPS, train_one

OUT_MODEL = os.path.join(MODEL_DIR, "weights")
N_EVAL = 100
SEEDS = [0, 1, 2, 3, 4]
GRID = [0.1, 0.5]


def slug(x: float) -> str:
    return str(x).replace(".", "p")


def main() -> None:
    os.makedirs(OUT_MODEL, exist_ok=True)
    res: dict = {}

    for w in GRID:
        print(f"\n===== 训练权重 w={w} =====", flush=True)
        ek = {"transport_weight": w}
        s_greedy, _ = evaluate_policy(make_policy_fn(GreedyPolicy()),
                                      n_episodes=N_EVAL, env_kwargs=ek)
        s_tuned, _ = evaluate_policy(make_policy_fn(GreedyNoBurst()),
                                     n_episodes=N_EVAL, env_kwargs=ek)

        prefix = f"ppo_w{slug(w)}"
        short, cost, service = [], [], []
        for seed in SEEDS:
            train_one(seed, TOTAL_STEPS, model_dir=OUT_MODEL,
                      curve_dir=OUT_MODEL, env_kwargs=ek, prefix=prefix)
            model = PPO.load(os.path.join(OUT_MODEL, f"{prefix}_seed{seed}"), device="cpu")
            s, _ = evaluate_policy(lambda obs, m=model: m.predict(obs, deterministic=True)[0],
                                   n_episodes=N_EVAL, env_kwargs=ek)
            short.append(s["shortage"][0])
            cost.append(s["cost"][0])
            service.append(s["service"][0])
            print(f"  seed{seed}: 缺口 {s['shortage'][0]:.1f} 成本 {s['cost'][0]:.1f}",
                  flush=True)

        res[str(w)] = {
            "shortage": float(np.mean(short)),
            "shortage_sd": float(np.std(short, ddof=1)),
            "cost": float(np.mean(cost)),
            "cost_sd": float(np.std(cost, ddof=1)),
            "service": float(np.mean(service)),
            "greedy_cost": s_greedy["cost"][0],
            "greedy_shortage": s_greedy["shortage"][0],
            "tuned_shortage": s_tuned["shortage"][0],
            "tuned_cost": s_tuned["cost"][0],
            "seeds": [float(x) for x in short],
        }
        r = res[str(w)]
        print(f"  => 缺口 {r['shortage']:.1f}±{r['shortage_sd']:.1f} | "
              f"成本 {r['cost']:.1f}±{r['cost_sd']:.1f} | 保障率 {r['service']:.4f}", flush=True)

    with open(os.path.join(BASE_DIR, "results_weights.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\n已保存 results_weights.json")


if __name__ == "__main__":
    main()
