# -*- coding: utf-8 -*-
"""两种规则基线：静态均分预置与贪婪调配。

两个规则都只使用观测中的"当前库存""当日需求率""信号状态"与"中央库存"，
不使用在途调运量——这既是人工规则的固有短视，也是学习型策略可利用的状态优势。
"""
from __future__ import annotations

import numpy as np

from campus_env import N_ZONES, TRANSFER_OPTIONS


def _tier(amount: float) -> int:
    """返回不超过 amount 的最大调运档位下标（不足最小档返回 0）"""
    idx = 0
    for i, opt in enumerate(TRANSFER_OPTIONS):
        if opt <= amount + 1e-9:
            idx = i
    return idx


class StaticPolicy:
    """静态均分预置：回合初把中央库存等量铺向各分区，此后不再动态调配。

    每日每区按最大档位（240 箱）发运，发运天数由开局中央库存决定
    （``ceil(库存 / (240 × 5))``），因此库存水平提高时该规则也能把冗余物资前置出去，
    对应"疫情前一次性预置、缺乏动态调度"的传统模式。
    """

    name = "静态均分"

    def __init__(self, per_zone_daily: float = 240.0) -> None:
        self.per_zone_daily = per_zone_daily
        self.day = 0
        self.days = 0

    def reset(self) -> None:
        self.day = 0
        self.days = 0

    def act(self, obs, env=None):
        if self.days == 0:
            central = float(obs[15]) * 1000.0
            budget = max(self.per_zone_daily * N_ZONES, 1.0)
            self.days = max(1, int(np.ceil(central / budget)))
        if self.day < self.days:
            a = np.full(N_ZONES, TRANSFER_OPTIONS.index(self.per_zone_daily), dtype=int)
        else:
            a = np.zeros(N_ZONES, dtype=int)
        self.day += 1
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
            if deficit[z] <= 0 or remaining <= TRANSFER_OPTIONS[1]:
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
