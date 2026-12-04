# -*- coding: utf-8 -*-
"""校园突发公共卫生事件应急物资调配模拟环境（Gymnasium 接口）。

场景：一个中央仓库向 5 个功能分区（宿舍 A/B 区、教学区、餐饮区、医疗与隔离区）
调运应急物资。需求由"基础需求 × 疫情日曲线 × 爆发冲击"生成，调运次日到达，
总库存按期望总需求的固定覆盖率投放，构成资源稀缺下的序贯决策问题。
"""
from __future__ import annotations

from functools import lru_cache

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# ---------- 场景常量 ----------
ZONES = ["宿舍A区", "宿舍B区", "教学区", "餐饮区", "医疗与隔离区"]
N_ZONES = 5
EPISODE_DAYS = 30                       # 每回合模拟一轮 30 天疫情周期
BASE_DEMAND = np.array([30.0, 30.0, 20.0, 15.0, 25.0])   # 各分区基础日均需求（箱）
BURST_MULT = 5.0                        # 爆发期需求倍数
BURST_LEN = 10                          # 爆发持续天数
BURST_WARNING = 2                       # 监测预警提前量（天）：信号早于确认爆发出现
BURST_N = 2                             # 每回合爆发波次数
TRANSFER_OPTIONS = [0.0, 40.0, 120.0, 240.0]             # 调运量档位（箱/日/区）
TRANSPORT_FIXED = 2.0                   # 每次调运固定人力成本
TRANSPORT_UNIT = 0.15                   # 每箱变动人力成本（调运、装卸、押运）
INVENTORY_COVERAGE = 0.65               # 总库存对期望总需求的覆盖比例（资源稀缺）

OBS_DIM = 3 * N_ZONES + 2 + N_ZONES     # 库存 + 需求率 + 信号 + 中央库存 + 进度 + 在途


def demand_curve(t: np.ndarray | float, peak_day: float = 15.0,
                 width: float = 6.0) -> np.ndarray | float:
    """疫情日需求曲线：单峰型，中期达到高峰（相对基础需求最高 2.5 倍）"""
    return 1.0 + 1.5 * np.exp(-((np.asarray(t, dtype=float) - peak_day) / width) ** 2)


@lru_cache(maxsize=None)
def expected_total_demand(demand_scale: float = 1.0, n_sim: int = 2000,
                          seed: int = 12345) -> float:
    """蒙特卡洛估计单回合期望总需求（含日曲线放大与多波次爆发冲击）。

    结果只依赖 demand_scale，缓存后避免每次构造环境都重算。
    """
    rng = np.random.default_rng(seed)
    lam0 = BASE_DEMAND * demand_scale
    totals = np.empty(n_sim, dtype=float)
    for i in range(n_sim):
        zs = rng.choice(N_ZONES, size=BURST_N, replace=False)
        starts = sorted(rng.integers(5, 10, size=BURST_N) + np.arange(BURST_N) * 5)
        bursts = [(int(z), int(s)) for z, s in zip(zs, starts)]
        total = 0.0
        for t in range(EPISODE_DAYS):
            lam = lam0 * demand_curve(t)
            for bz, bs in bursts:
                if bs <= t < bs + BURST_LEN:
                    lam[bz] *= BURST_MULT
            total += float(lam.sum())
        totals[i] = total
    return float(totals.mean())


class CampusSupplyEnv(gym.Env):
    """校园应急物资调配环境。

    动作空间：``MultiDiscrete([4] * 5)``，每个分区独立选择当日调运量档位。

    观测空间（22 维 float32）::

        [0:5]    各分区库存 / 100
        [5:10]   各分区当日上报需求率 / 50（监测漏报时为未放大值）
        [10:15]  各分区信号状态：0 无 / 1 预警期 / 2 确认爆发
        [15]     中央仓库库存 / 1000
        [16]     回合进度 t / 30
        [17:22]  各分区在途调运量 / 100（次日晨到达）

    在途量是决定"今日是否还要再下单"的关键状态，缺少它会使观测不满足马尔可夫性。

    Args:
        demand_scale: 需求强度倍率，同时按比例重标定总库存，保证覆盖率不变。
        inventory_scale: 库存倍率，直接缩放总库存。
        transport_weight: 奖励中人力成本的权重 w。
        signal_loss_prob: 监测信号漏报率，按分区独立生效；漏报区的信号归零，
            且上报需求率回落为未放大值（真实需求不受影响）。
    """

    metadata = {"render_modes": []}

    def __init__(self, demand_scale: float = 1.0, inventory_scale: float = 1.0,
                 transport_weight: float = 0.3, signal_loss_prob: float = 0.0,
                 **kwargs) -> None:
        super().__init__()
        self.demand_scale = float(demand_scale)
        self.inventory_scale = float(inventory_scale)
        self.transport_weight = float(transport_weight)
        self.signal_loss_prob = float(signal_loss_prob)

        # 总库存 = 覆盖率 × 期望总需求，保证不同 demand_scale 下可比
        self.total_inventory = float(
            expected_total_demand(self.demand_scale) * INVENTORY_COVERAGE
            * self.inventory_scale
        )

        self.action_space = spaces.MultiDiscrete([len(TRANSFER_OPTIONS)] * N_ZONES)
        self.observation_space = spaces.Box(low=0.0, high=np.inf,
                                            shape=(OBS_DIM,), dtype=np.float32)

    # ---------- 内部工具 ----------
    def _get_obs(self) -> np.ndarray:
        obs = np.concatenate([
            self.zone_stock / 100.0,
            self.demand_rate / 50.0,
            self.burst_flag,
            [self.central_stock / 1000.0],
            [self.t / EPISODE_DAYS],
            self.in_transit / 100.0,
        ])
        return obs.astype(np.float32)

    def _sample_demand_rate(self) -> np.ndarray:
        """采样当日真实需求率，并生成可观测的"上报"需求率。

        信号状态三态：0=无信号，1=预警期（确认爆发前 BURST_WARNING 天），
        2=确认爆发中。监测漏报时该区信号置 0，上报需求率退回未放大值，
        但真实需求仍然按爆发倍数发生——这正是漏报造成缺口的机制。

        Returns:
            各分区真实需求率 λ（用于泊松采样），长度 N_ZONES。
        """
        base = BASE_DEMAND * demand_curve(self.t) * self.demand_scale
        lam = base.copy()
        reported = base.copy()
        self.burst_flag[:] = 0.0

        for bz, bs in self.bursts:
            if bs - BURST_WARNING <= self.t < bs + BURST_LEN:
                self.burst_flag[bz] = 1.0 if self.t < bs else 2.0
                if self.t >= bs:
                    lam[bz] *= BURST_MULT
                    reported[bz] *= BURST_MULT

        if self.signal_loss_prob > 0.0:
            # 独立随机流：漏报掩码不影响需求抽样，便于不同漏报率之间逐回合配对
            miss = self.sig_rng.random(N_ZONES) < self.signal_loss_prob
            self.burst_flag[miss] = 0.0
            reported[miss] = base[miss]

        self.demand_rate = reported
        return lam

    # ---------- Gymnasium 接口 ----------
    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        # 漏报用独立随机流，种子与主随机流错开
        self.sig_rng = np.random.default_rng(
            None if seed is None else (int(seed) * 2654435761) % (2 ** 32)
        )

        self.t = 0
        self.zone_stock = np.zeros(N_ZONES)      # 开局各分区无库存
        self.in_transit = np.zeros(N_ZONES)      # 在途调运量（次日晨入账）
        self.central_stock = float(self.total_inventory)
        self.pending: list[tuple[int, int, float]] = []

        # 多波次爆发：BURST_N 个不同分区先后爆发（首波第 5—9 天，次波第 10—14 天）
        bz = self.rng.choice(N_ZONES, size=BURST_N, replace=False)
        starts = sorted(self.rng.integers(5, 10, size=BURST_N)
                        + np.arange(BURST_N) * 5)
        self.bursts = [(int(z), int(s)) for z, s in zip(bz, starts)]

        self.burst_flag = np.zeros(N_ZONES)
        self.demand_rate = BASE_DEMAND * self.demand_scale * demand_curve(0.0)
        return self._get_obs(), {}

    def step(self, action):
        # 1) 在途调运到达（转运延迟 1 天：前一日发出，当日晨间入账）
        remaining = []
        for (day, z, amt) in self.pending:
            if day <= self.t:
                self.zone_stock[z] += amt
                self.in_transit[z] = max(0.0, self.in_transit[z] - amt)
            else:
                remaining.append((day, z, amt))
        self.pending = remaining

        # 2) 当日需求发生与满足
        lam = self._sample_demand_rate()
        demand = self.rng.poisson(lam).astype(np.float64)
        served = np.minimum(self.zone_stock, demand)
        shortage = demand - served
        self.zone_stock -= served

        # 3) 调运决策（当日发出，次日晨到达）
        action = np.asarray(action, dtype=int).ravel()
        transport_cost = 0.0
        for z in range(N_ZONES):
            amount = TRANSFER_OPTIONS[action[z]]
            if amount > 0:
                amount = min(amount, self.central_stock)
                if amount > 0:
                    self.central_stock -= amount
                    self.pending.append((self.t + 1, z, amount))
                    self.in_transit[z] += amount
                    transport_cost += TRANSPORT_FIXED + TRANSPORT_UNIT * amount

        # 4) 奖励与推进
        reward = -(float(shortage.sum()) + self.transport_weight * transport_cost)
        self.t += 1
        # 30 天到点是时间上限而非任务终态，用 truncated 让价值函数正确自举
        terminated = False
        truncated = self.t >= EPISODE_DAYS
        info = {
            "shortage": float(shortage.sum()),
            "demand": float(demand.sum()),
            "transport_cost": float(transport_cost),
            "stockout_day": bool(shortage.sum() > 0),
            "fill_rate": float(served.sum() / max(demand.sum(), 1.0)),
        }
        return self._get_obs(), reward, terminated, truncated, info
