# -*- coding: utf-8 -*-
"""补充统计：行为克隆零样本基线 + 策略层面的配对检验。

符号约定：所有 ``mean_diff`` 均为 ``对比策略 − 基准策略``，负值表示对比策略更优。

推断单位说明：同一策略的 100 个回合共享同一套评估场景，回合间并不独立；
5 个训练种子才是相互独立的重复。因此正文采用**策略层面**检验（n = 5 个种子均值），
回合级 pooling 只作为参考一并输出。
"""
from __future__ import annotations

import json
import os

import numpy as np
from stable_baselines3 import PPO

from evaluate import evaluate_policy, make_policy_fn
from policies import GreedyPolicy
from stats import describe, paired_test
from train_ppo import MODEL_DIR

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
N_EVAL = 100
SEEDS = [0, 1, 2, 3, 4]


def main() -> None:
    supp: dict = {"protocol": {"n_episodes": N_EVAL, "seed0": 1000,
                               "sign_convention": "mean_diff = 对比策略 − 基准策略，负值更优"}}

    # 行为克隆零样本
    bc_model = PPO.load(os.path.join(MODEL_DIR, "bc_policy.zip"), device="cpu")
    s_bc, d_bc = evaluate_policy(lambda obs: bc_model.predict(obs, deterministic=True)[0],
                                 n_episodes=N_EVAL)
    supp["BC_zero_shot"] = {k: {"mean": v[0], "sd_episode": v[1]} for k, v in s_bc.items()}

    # 贪婪与 PPO 的逐回合明细
    _, d_g = evaluate_policy(make_policy_fn(GreedyPolicy()), n_episodes=N_EVAL)
    supp["Greedy_detail"] = {k: v.tolist() for k, v in d_g.items()}

    ppo_details = {}
    for seed in SEEDS:
        model = PPO.load(os.path.join(MODEL_DIR, f"ppo_seed{seed}"), device="cpu")
        fn = lambda obs, m=model: m.predict(obs, deterministic=True)[0]
        _, d = evaluate_policy(fn, n_episodes=N_EVAL)
        ppo_details[seed] = d
    supp["PPO_per_episode"] = {f"seed{s}": {k: v.tolist() for k, v in d.items()}
                               for s, d in ppo_details.items()}

    # 配对检验
    paired: dict = {}
    for seed in SEEDS:
        paired[f"seed{seed}"] = paired_test(d_g["shortage"], ppo_details[seed]["shortage"],
                                            "greedy", f"PPO_seed{seed}")
    paired["BC_vs_greedy"] = paired_test(d_g["shortage"], d_bc["shortage"],
                                         "greedy", "BC")

    g_all = np.tile(d_g["shortage"], len(SEEDS))
    p_all = np.concatenate([ppo_details[s]["shortage"] for s in SEEDS])
    pooled = paired_test(g_all, p_all, "greedy", "PPO")
    pooled["note"] = "回合级 pooling，忽略同策略内回合相关性，仅作参考"

    seed_means = np.array([float(ppo_details[s]["shortage"].mean()) for s in SEEDS])
    greedy_mean = float(d_g["shortage"].mean())
    strategy = paired_test(np.full(len(SEEDS), greedy_mean), seed_means,
                           "greedy", "PPO")
    strategy.update({
        "n_seeds": len(SEEDS),
        "greedy_mean": greedy_mean,
        "ppo_seed_means": [float(x) for x in seed_means],
        "ppo_seed_stats": describe(seed_means),
    })
    paired["strategy_level"] = strategy
    paired["pooled_round_level_caution"] = pooled
    supp["paired_tests"] = paired

    with open(os.path.join(BASE_DIR, "results_supplement.json"), "w", encoding="utf-8") as f:
        json.dump(supp, f, ensure_ascii=False, indent=1)

    print(f"BC 零样本: 缺口 {s_bc['shortage'][0]:.1f} | 保障率 {s_bc['service'][0]:.4f}")
    print(f"策略层面: PPO − 贪婪 = {strategy['mean_diff']:+.1f} 箱, "
          f"t={strategy['t']:.2f}, p={strategy['p_t']:.3g}（n=5, df=4）")
    print(f"回合级 pooling（仅参考）: {pooled['mean_diff']:+.1f} 箱, p={pooled['p_t']:.3g}")
    print("已保存 results_supplement.json")


if __name__ == "__main__":
    main()
