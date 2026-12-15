# -*- coding: utf-8 -*-
"""消融实验：拆分贪婪调配的两个信号加成项。

贪婪规则按 ``deficit = max(0, 上报需求率 − 库存) + 信号 × 上报需求率`` 下单：
    信号 = 1（预警期）→ 额外补 1 天量，即"预警加成"
    信号 = 2（确认爆发）→ 额外补 2 天量，即"确认加成"
本脚本分别关闭其中一项，检验两项加成各自的边际贡献。

    greedy    原策略（两项加成都在）
    no_warn   只关预警加成（信号 1 → 0）
    no_burst  只关确认加成（信号 2 → 0）
    no_signal 两项都关

协议：100 回合（评估种子 1000–1099），逐回合配对，t 检验 df = n − 1。
"""
from __future__ import annotations

import json
import os

import numpy as np

from campus_env import N_ZONES
from evaluate import evaluate_policy, make_policy_fn
from policies import GreedyPolicy
from stats import paired_test

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
N_EVAL = 100
SEED0 = 1000


class _Masked(GreedyPolicy):
    """把指定的信号取值置 0 后再交给原贪婪规则决策"""

    drop_flags: tuple = ()

    def act(self, obs, env=None):
        obs = np.array(obs, dtype=np.float64, copy=True)
        sl = slice(2 * N_ZONES, 3 * N_ZONES)
        flags = obs[sl]
        for f in self.drop_flags:
            flags = np.where(flags == float(f), 0.0, flags)
        obs[sl] = flags
        return super().act(obs, env=env)


class NoWarn(_Masked):
    name = "no_warn"
    drop_flags = (1,)


class NoBurst(_Masked):
    name = "no_burst"
    drop_flags = (2,)


class NoSignal(_Masked):
    name = "no_signal"
    drop_flags = (1, 2)


def main() -> None:
    res: dict = {"protocol": {"n_episodes": N_EVAL, "seed0": SEED0}}
    base = None
    variants = [("greedy", GreedyPolicy), ("no_warn", NoWarn),
                ("no_burst", NoBurst), ("no_signal", NoSignal)]

    for key, cls in variants:
        s, d = evaluate_policy(make_policy_fn(cls()), n_episodes=N_EVAL, seed0=SEED0)
        res[key] = {"shortage": [float(s["shortage"][0]), float(s["shortage"][1])],
                    "service": [float(s["service"][0]), float(s["service"][1])]}
        if base is None:
            base = d["shortage"]
        else:
            res[key]["vs_greedy"] = paired_test(base, d["shortage"],
                                                "greedy", key)
        print(f"{key:10} 缺口 {s['shortage'][0]:8.2f} ± {s['shortage'][1]:7.2f} | "
              f"保障率 {s['service'][0]:.4f}")

    for k in ("no_warn", "no_burst", "no_signal"):
        v = res[k]["vs_greedy"]
        print(f"  {k} 相对贪婪: {v['mean_diff']:+.2f} 箱, "
              f"t={v['t']:.2f}, p={v['p_t']:.3g}, "
              f"95%CI[{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}]")

    with open(os.path.join(BASE_DIR, "results_ablation.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("已保存 results_ablation.json")


if __name__ == "__main__":
    main()
