# -*- coding: utf-8 -*-
"""需求强度两端（0.5 / 2.5）重训 PPO，检验迁移分析中的趋势是否来自分布外效应。"""
from __future__ import annotations

import json
import os

import numpy as np
from stable_baselines3 import PPO

from evaluate import evaluate_policy, make_policy_fn
from policies import GreedyNoBurst, GreedyPolicy, StaticPolicy
from train_ppo import BASE_DIR, MODEL_DIR, TOTAL_STEPS, train_one

OUT_MODEL = os.path.join(MODEL_DIR, "extremes")
N_EVAL = 100
SEEDS = [0, 1, 2, 3, 4]
GRID = [0.5, 2.5]


def slug(x: float) -> str:
    return str(x).replace(".", "p")


def main() -> None:
    os.makedirs(OUT_MODEL, exist_ok=True)
    res: dict = {}

    for ds in GRID:
        print(f"\n===== 需求强度 ds={ds} 重训 =====", flush=True)
        ek = {"demand_scale": ds}
        s_static, _ = evaluate_policy(make_policy_fn(StaticPolicy()),
                                      n_episodes=N_EVAL, env_kwargs=ek)
        s_greedy, _ = evaluate_policy(make_policy_fn(GreedyPolicy()),
                                      n_episodes=N_EVAL, env_kwargs=ek)
        s_tuned, _ = evaluate_policy(make_policy_fn(GreedyNoBurst()),
                                     n_episodes=N_EVAL, env_kwargs=ek)

        prefix = f"ppo_ds{slug(ds)}"
        short, service, cost = [], [], []
        for seed in SEEDS:
            train_one(seed, TOTAL_STEPS, model_dir=OUT_MODEL,
                      curve_dir=OUT_MODEL, env_kwargs=ek, prefix=prefix)
            model = PPO.load(os.path.join(OUT_MODEL, f"{prefix}_seed{seed}"), device="cpu")
            s, _ = evaluate_policy(lambda obs, m=model: m.predict(obs, deterministic=True)[0],
                                   n_episodes=N_EVAL, env_kwargs=ek)
            short.append(s["shortage"][0])
            service.append(s["service"][0])
            cost.append(s["cost"][0])
            print(f"  seed{seed}: 缺口 {s['shortage'][0]:.1f} 保障率 {s['service'][0]:.4f}",
                  flush=True)

        res[str(ds)] = {
            "static_shortage": s_static["shortage"][0],
            "greedy_shortage": s_greedy["shortage"][0],
            "tuned_shortage": s_tuned["shortage"][0],
            "tuned_cost": s_tuned["cost"][0],
            "ppo_shortage_mean": float(np.mean(short)),
            "ppo_shortage_sd": float(np.std(short, ddof=1)),
            "ppo_service_mean": float(np.mean(service)),
            "ppo_cost_mean": float(np.mean(cost)),
            "ppo_seeds": [float(x) for x in short],
        }
        r = res[str(ds)]
        print(f"  => 静态 {r['static_shortage']:.1f} | 贪婪 {r['greedy_shortage']:.1f} | "
              f"重训PPO {r['ppo_shortage_mean']:.1f}±{r['ppo_shortage_sd']:.1f}", flush=True)

    with open(os.path.join(BASE_DIR, "results_extremes.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\n已保存 results_extremes.json")


if __name__ == "__main__":
    main()
