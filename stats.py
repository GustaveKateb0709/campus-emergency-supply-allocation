# -*- coding: utf-8 -*-
"""配对检验工具（不依赖 scipy，便于在最小环境中复现）。"""
from __future__ import annotations

import math

import numpy as np


def _betacf(a: float, b: float, x: float, itmax: int = 300, eps: float = 3e-16) -> float:
    """正则化不完全贝塔函数的连分式展开（Lentz 算法）"""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1e-30 if abs(d) < 1e-30 else d
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1e-30 if abs(d) < 1e-30 else d
        c = 1.0 + aa / c
        c = 1e-30 if abs(c) < 1e-30 else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1e-30 if abs(d) < 1e-30 else d
        c = 1.0 + aa / c
        c = 1e-30 if abs(c) < 1e-30 else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """正则化不完全贝塔函数 I_x(a, b)"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lnbt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
            + a * math.log(x) + b * math.log1p(-x))
    bt = math.exp(lnbt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: float) -> float:
    """t 检验双侧 p 值：P(|T_df| >= |t|) = I_{df/(df+t^2)}(df/2, 1/2)"""
    t = abs(t)
    return _betainc(df / 2.0, 0.5, df / (df + t * t))


def t_critical(df: int, alpha: float = 0.05) -> float:
    """双侧 t 临界值（二分法反解，避免引入 scipy）"""
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def paired_test(a, b, label_a: str = "A", label_b: str = "B") -> dict:
    """配对 t 检验，差值定义为 ``b - a``（负值表示 b 更小）。

    Args:
        a: 基准策略的逐回合指标序列。
        b: 对比策略的逐回合指标序列，长度与 a 相同。
        label_a: 基准策略名称。
        label_b: 对比策略名称。

    Returns:
        含样本量、差值均值/标准差、t 统计量、双侧 p 值与 95% 置信区间的字典。
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"配对样本长度不一致：{a.shape} vs {b.shape}")
    d = b - a
    n = len(d)
    md = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    t = md / se if se > 0 else 0.0
    crit = t_critical(n - 1)
    return {
        "baseline": label_a,
        "compared": label_b,
        "n": n,
        "mean_diff": md,
        "sd_diff": sd,
        "se_diff": se,
        "t": float(t),
        "p_t": float(t_two_sided_p(t, n - 1)),
        "ci95": [md - crit * se, md + crit * se],
        "cohens_dz": float(md / sd) if sd > 0 else 0.0,
    }


def describe(x) -> dict:
    """描述性统计：均值、标准差、中位数、四分位距、极值"""
    x = np.asarray(x, dtype=float)
    q1, q3 = np.percentile(x, [25, 75])
    return {"n": int(len(x)), "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
            "median": float(np.median(x)), "iqr": float(q3 - q1),
            "min": float(x.min()), "max": float(x.max())}
