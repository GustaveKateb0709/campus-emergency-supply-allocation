# -*- coding: utf-8 -*-
"""两种规则基线：静态均分预置与贪婪调配。

两个规则都只使用观测中的"当前库存""当日需求率""信号状态"与"中央库存"，
不使用在途调运量——这既是人工规则的固有短视，也是学习型策略可利用的状态优势。
"""
from __future__ import annotations

import numpy as np

from campus_env import N_ZONES, TRANSFER_OPTIONS


class StaticPolicy:
    """静态均分预置：回合初把中央库存等量铺向各分区，此后不再动态调配。

    每日对各区发运**同一档位**，档位取"每区剩余额度"与"中央库存每区均摊量"中的较小者，
    因此各区累计发运严格相等（直到余额不足一档，余量留在中央仓库）。
    这样不会出现旧实现中"末日按区号顺序耗尽、首个分区多拿一整档"的偏置。
    对应"疫情前一次性预置、缺乏动态调度"的传统模式。
    """

    name = "静态均分"

    def __init__(self, per_zone_daily: float = 240.0) -> None:
        self.per_zone_daily = per_zone_daily
        self.reset()

    def reset(self) -> None:
        self.target: float | None = None
        self.shipped = np.zeros(N_ZONES)

    def act(self, obs, env=None):
        central = float(obs[15]) * 1000.0
        if self.target is None:
            self.target = central / N_ZONES
        a = np.zeros(N_ZONES, dtype=int)
        # 所有区今日能否各拿同一档：受"最少剩余额度"与"中央库存均摊"共同约束
        amt = min(self.per_zone_daily,
                  max(0.0, self.target - self.shipped.min()),
                  central / N_ZONES)
        idx = 0
        for i, opt in enumerate(TRANSFER_OPTIONS):
            if opt <= amt + 1e-9:
                idx = i
        if idx == 0:
            return a
        a[:] = idx
        self.shipped += TRANSFER_OPTIONS[idx]
        return a


class GreedyPolicy:
    """贪婪就近调配：按"次日需求率 − 当前库存"逐区补货，缺多少补多少。

    受调运档位限制，按缺口从大到小依次分配中央库存，不预留安全库存（短视）。
    预警期（信号 1）额外补 1 天量、确认爆发（信号 2）额外补 2 天量，
    两项加成的独立作用由消融实验单独检验。
    """

    name = "贪婪调配"

    def __init__(self) -> None:
        pass

    def reset(self) -> None:
        pass

    def act(self, obs, env=None):
        stock = obs[0:N_ZONES] * 100.0
        rate = obs[N_ZONES:2 * N_ZONES] * 50.0          # 当日上报需求率
        central = obs[15] * 1000.0
        signal = obs[2 * N_ZONES:3 * N_ZONES]

        # 按当日需求率做 1 天前瞻，再叠加信号加成
        deficit = np.maximum(0.0, rate - stock) + signal * rate
        order = np.argsort(-deficit)                     # 缺口大的优先分配
        act = np.zeros(N_ZONES, dtype=int)
        remaining = central
        for z in order:
            if deficit[z] <= 0 or remaining < TRANSFER_OPTIONS[1]:
                continue
            amount = 0.0
            for opt in TRANSFER_OPTIONS[1:]:
                if opt <= deficit[z] + 1e-9 and opt <= remaining:
                    amount = opt
            if amount == 0.0 and remaining >= TRANSFER_OPTIONS[1]:
                amount = TRANSFER_OPTIONS[1]             # 最小档兜底
            if amount > 0:
                act[z] = TRANSFER_OPTIONS.index(amount)
                remaining -= amount
        return act


class GreedyNoBurst(GreedyPolicy):
    """贪婪调配（只关确认爆发加成）：信号 2 置 0，其余与贪婪规则一致。

    与 ``run_ablation.py`` 的 ``no_burst`` 定义完全相同，
    作为主结果的正式基线之一，避免只与自带有害加成的贪婪规则比较。
    """

    name = "贪婪调配(去加成)"

    def act(self, obs, env=None):
        obs = np.array(obs, dtype=np.float64, copy=True)
        sl = slice(2 * N_ZONES, 3 * N_ZONES)
        obs[sl] = np.where(obs[sl] == 2.0, 0.0, obs[sl])
        return super().act(obs, env=env)
