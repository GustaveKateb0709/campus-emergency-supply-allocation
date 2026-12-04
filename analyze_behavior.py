# -*- coding: utf-8 -*-
"""策略行为分析：固定典型爆发场景，逐日记录调运决策与库存轨迹。

场景：宿舍 A 区第 8 天爆发、教学区第 15 天爆发（与随机采样出的常见情形一致），
三条策略在同一需求实现下运行，便于逐日对比"是否提前预置、预置多少"。
"""
from __future__ import annotations

import json
import os

import numpy as np
from stable_baselines3 import PPO

from campus_env import (BURST_LEN, EPISODE_DAYS, N_ZONES, TRANSFER_OPTIONS,
                        TRANSPORT_FIXED, TRANSPORT_UNIT, CampusSupplyEnv)
from evaluate import make_policy_fn
from policies import GreedyPolicy, StaticPolicy
from train_ppo import MODEL_DIR

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCEN = {"bursts": [(0, 8), (2, 15)]}
SEED = 1234


def trace_policy(policy_name: str, act_fn, seed: int = SEED) -> dict:
    env = CampusSupplyEnv()
    obs, _ = env.reset(seed=seed)
    env.bursts = list(SCEN["bursts"])
    if hasattr(act_fn, "reset"):
        act_fn.reset()

    trace = {"days": [], "transfers": [], "zone_stock": [], "shortage": [],
             "demand": [], "bursts": SCEN["bursts"]}
    done, day = False, 0
    while not done:
        a = np.asarray(act_fn(obs), dtype=int).ravel()
        trace["days"].append(day)
        trace["transfers"].append([TRANSFER_OPTIONS[a[z]] for z in range(N_ZONES)])
        obs, _, term, trunc, info = env.step(a)
        trace["zone_stock"].append(env.zone_stock.tolist())
        trace["shortage"].append(info["shortage"])
        trace["demand"].append(info["demand"])
        day += 1
        done = term or trunc

    trace["total_shortage"] = float(np.sum(trace["shortage"]))
    # 与 env.step 的成本口径一致：只有当日实际发出调运才计固定成本
    trace["total_cost"] = float(sum(
        (TRANSPORT_FIXED + TRANSPORT_UNIT * sum(t)) if sum(t) > 0 else 0.0
        for t in trace["transfers"]))

    metrics: dict[str, float] = {}
    for bz, bs in SCEN["bursts"]:
        pre = range(max(0, bs - 2), bs)
        metrics[f"波次{bs}_爆区{bz}_预警期调运"] = float(
            sum(trace["transfers"][d][bz] for d in pre))
        metrics[f"波次{bs}_爆区{bz}_爆发前3日调运"] = float(
            sum(trace["transfers"][d][bz] for d in range(bs, min(bs + 3, EPISODE_DAYS))))
        metrics[f"波次{bs}_爆区{bz}_爆发前一日库存"] = float(trace["zone_stock"][bs - 1][bz])
        metrics[f"波次{bs}_爆区{bz}_爆发期缺口"] = float(
            sum(trace["shortage"][d] for d in range(bs, min(bs + BURST_LEN, EPISODE_DAYS))))
    trace["metrics"] = metrics
    print(f"{policy_name}: 总缺口 {trace['total_shortage']:.0f} 总成本 {trace['total_cost']:.0f}")
    return trace


def main() -> None:
    out = {}
    out["静态均分"] = trace_policy("静态均分", make_policy_fn(StaticPolicy()))
    out["贪婪调配"] = trace_policy("贪婪调配", make_policy_fn(GreedyPolicy()))
    model = PPO.load(os.path.join(MODEL_DIR, "ppo_seed0"), device="cpu")
    out["PPO"] = trace_policy("PPO", lambda obs, m=model: m.predict(obs, deterministic=True)[0])

    keys = list(out["PPO"]["metrics"].keys())
    print("\n行为指标：")
    print("  " + "指标".ljust(24) + "静态".rjust(10) + "贪婪".rjust(10) + "PPO".rjust(10))
    for k in keys:
        print("  " + k.ljust(24) + "".join(f"{out[n]['metrics'][k]:>10.0f}"
                                            for n in ("静态均分", "贪婪调配", "PPO")))

    with open(os.path.join(BASE_DIR, "behavior_trace.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("已保存 behavior_trace.json")


if __name__ == "__main__":
    main()
