# -*- coding: utf-8 -*-
"""统一评估协议：所有策略在相同的评估回合种子序列下比较。

指标：累计物资缺口、累计调运人力成本、缺货天数、物资保障率。
评估种子固定为 1000 起，与训练种子区间完全隔离。
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from campus_env import CampusSupplyEnv

METRICS = ("shortage", "cost", "stockout_days", "service")


def make_policy_fn(policy) -> Callable:
    """把规则策略包装成 ``obs -> 动作向量`` 的统一接口，并透传 reset"""
    def fn(obs, info=None):
        return policy.act(obs, env=None)

    fn.reset = policy.reset
    fn.name = getattr(policy, "name", policy.__class__.__name__)
    return fn


def evaluate_policy(policy_fn, n_episodes: int = 100, seed0: int = 1000,
                    env_kwargs: dict | None = None, reset_each: bool = True):
    """评估策略。

    Args:
        policy_fn: ``obs -> MultiDiscrete 动作``；可选 ``.reset()`` 在每回合开始调用。
        n_episodes: 评估回合数。
        seed0: 首个评估回合的种子。
        env_kwargs: 传给 ``CampusSupplyEnv`` 的参数。
        reset_each: 是否每回合重置有状态策略。

    Returns:
        (summary, detail)。summary 为 ``{指标: (均值, 标准差)}``，
        detail 为逐回合数组字典。
    """
    env = CampusSupplyEnv(**(env_kwargs or {}))
    ep_shortage, ep_cost, ep_stockout, ep_service = [], [], [], []

    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed0 + i)
        if reset_each and hasattr(policy_fn, "reset"):
            policy_fn.reset()
        total_shortage, total_cost, total_demand, stockout_days = 0.0, 0.0, 0.0, 0
        done = False
        while not done:
            a = policy_fn(obs)
            obs, _, term, trunc, info = env.step(np.asarray(a, dtype=int).ravel())
            total_shortage += info["shortage"]
            total_cost += info["transport_cost"]
            total_demand += info["demand"]
            stockout_days += int(info["stockout_day"])
            done = term or trunc
        ep_shortage.append(total_shortage)
        ep_cost.append(total_cost)
        ep_stockout.append(stockout_days)
        ep_service.append(1.0 - total_shortage / max(total_demand, 1e-9))

    detail = {"shortage": np.array(ep_shortage), "cost": np.array(ep_cost),
              "stockout_days": np.array(ep_stockout), "service": np.array(ep_service)}
    # 统一用样本标准差（ddof=1），与 stats.py 的配对检验口径一致
    summary = {k: (float(v.mean()), float(v.std(ddof=1))) for k, v in detail.items()}
    return summary, detail


def summarize_seeds(details: list[dict]) -> dict:
    """把多个种子的逐回合明细汇总成统一口径的统计量。

    - ``mean``：各种子回合均值的平均（等权）
    - ``sd_episode``：各种子回合内标准差的平均（同口径的回合间离散度）
    - ``sd_seed``：各种子回合均值的标准差（单种子时为 None）

    Args:
        details: 每个元素是 ``evaluate_policy`` 返回的 detail 字典。

    Returns:
        ``{指标: {"mean": float, "sd_episode": float, "sd_seed": float | None}}``
    """
    out: dict[str, dict] = {}
    for m in METRICS:
        means = np.array([float(np.mean(d[m])) for d in details])
        sds = np.array([float(np.std(d[m], ddof=1)) for d in details])
        out[m] = {
            "mean": float(means.mean()),
            "sd_episode": float(sds.mean()),
            "sd_seed": float(means.std(ddof=1)) if len(details) > 1 else None,
        }
    return out
