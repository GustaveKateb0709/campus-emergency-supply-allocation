# -*- coding: utf-8 -*-
"""论文图表生成，输出 TIFF（600 dpi）+ PDF。"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(os.path.dirname(BASE_DIR), "Figures")

plt.rcParams.update({
    # 依次尝试：macOS → Windows → Linux 常见中文字体，避免换平台重绘时出现方块
    "font.sans-serif": ["PingFang SC", "Heiti SC", "Arial Unicode MS", "Hiragino Sans GB",
                        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                        "Source Han Sans SC", "WenQuanYi Zen Hei"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "savefig.dpi": 600,
})

# Okabe-Ito 色盲安全配色
C_PPO, C_GREEDY, C_STATIC, C_QL = "#0072B2", "#E69F00", "#7F7F7F", "#009E73"
C_TUNED = "#CC79A7"          # 去加成规则（调优基线）
C_WARN, C_BURST = "#F0E442", "#D55E00"

FIG, RES = DEFAULT_OUT, BASE_DIR


def style_ax(ax, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis="y", alpha=0.25, linewidth=0.5)
        ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    os.makedirs(FIG, exist_ok=True)
    tmp = os.path.join(FIG, name + "_tmp.png")
    fig.savefig(tmp, dpi=600, facecolor="white")
    try:
        from PIL import Image
        Image.open(tmp).convert("RGB").save(
            os.path.join(FIG, name + ".tiff"), dpi=(600, 600), compression="tiff_lzw")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    print(name, "完成")


def fig1_env() -> None:
    """图 1：环境结构示意 + 需求曲线（含爆发放大）"""
    from campus_env import BURST_MULT, demand_curve

    fig = plt.figure(figsize=(170 / 25.4, 112 / 25.4), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.9, 1.0])

    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    box = FancyBboxPatch((3, 33), 26, 21, boxstyle="round,pad=0.6",
                         fc="#E6F1FB", ec="#0072B2", lw=1.3)
    ax.add_patch(box)
    ax.text(16, 49, "中央仓库", ha="center", va="center",
            fontsize=11, weight="bold", color="#0C447C")
    ax.text(16, 42, "总库存 =\n期望需求的 65%", ha="center", va="center",
            fontsize=7.5, color="#333333", linespacing=1.5)

    zones = [("宿舍 A 区", 30), ("宿舍 B 区", 30), ("教学区", 20),
             ("餐饮区", 15), ("医疗与隔离区", 25)]
    ys = np.linspace(57, 23, len(zones))
    for (z, lam), y in zip(zones, ys):
        ax.add_patch(FancyBboxPatch((70, y - 3.4), 28, 6.8, boxstyle="round,pad=0.5",
                                    fc="#E8F3EC", ec="#009E73", lw=1.0))
        ax.text(77, y, z, ha="center", va="center", fontsize=8.5, color="#0B5138")
        ax.text(91, y, f"λ={lam}", ha="center", va="center", fontsize=7.5, color="#41684F")
        ax.add_patch(FancyArrowPatch((29.8, 43.5), (69.2, y), arrowstyle="-|>",
                                     mutation_scale=10, color="#9A9A9A", lw=0.9))

    ax.plot([0, 100], [17, 17], color="#CCCCCC", lw=0.7)
    infos = [
        (12.5, "#0072B2", "调运", "每日每区独立选择 0/40/120/240 箱，次日到达；"
                                  "人力成本 = 2 + 0.15 × 运量"),
        (7.5, "#D55E00", "预警", "确认爆发前 2 天晨检预警（三态 0/1/2）；"
                                 "爆发区需求 ×5，持续 10 天，每回合两波"),
        (2.5, "#666666", "奖励", "r = −( 物资缺口 + 0.3 × 人力成本 )；"
                                 "总库存 = 期望需求的 65%"),
    ]
    for y, c, tag, txt in infos:
        ax.add_patch(Rectangle((2, y - 1.4), 2.6, 2.8, fc=c, ec="none"))
        ax.text(7.5, y, tag, ha="left", va="center", fontsize=7.5, weight="bold", color=c)
        ax.text(16, y, txt, ha="left", va="center", fontsize=7, color="#444444")

    ax2 = fig.add_subplot(gs[1])
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    t = np.linspace(0, 30, 601)
    base = demand_curve(t)
    amp0 = np.where((t >= 8) & (t < 18), base * BURST_MULT, base)
    amp2 = np.where((t >= 15) & (t < 25), base * BURST_MULT, base)

    ax2.axvspan(6, 8, color=C_WARN, alpha=0.55)

    # 爆发放大：主曲线与放大曲线之间做半透明填充，两波重叠段为两层填充叠加、
    # 颜色自然加深；不再叠加全高底色，避免双重编码与图例对不上的第三种颜色
    ax2.fill_between(t, base, amp0, color=C_BURST, alpha=0.30, lw=0.0)
    ax2.fill_between(t, base, amp2, color="#0072B2", alpha=0.22, lw=0.0)
    ax2.plot(t, base, color="#0072B2", lw=1.6)
    ax2.axhline(1.0, color="#999999", lw=0.6, ls=":")

    ax2.text(7, 13.7, "预警窗口", ha="center", va="center", fontsize=6.8,
             color="#7a6a00")
    ax2.text(11.5, 13.7, "爆发①", ha="center", va="center", fontsize=6.8,
             color="#a04a10")
    ax2.text(16.5, 13.7, "两波重叠", ha="center", va="center", fontsize=6.8,
             weight="bold", color="#8C2D00")
    ax2.text(21.5, 13.7, "爆发②", ha="center", va="center", fontsize=6.8,
             color="#0C447C")

    ax2.set_xlim(0, 30)
    ax2.set_ylim(0, 14.6)
    ax2.set_yticks([0, 5, 10])
    ax2.set_xticks(range(0, 31, 5))
    ax2.set_xlabel("回合时间（天）")
    ax2.set_ylabel("需求倍率")
    style_ax(ax2)
    handles = [Line2D([0], [0], color="#0072B2", lw=1.6,
                      label="日需求曲线（未爆发分区，峰值 2.5 倍）"),
               Patch(fc=C_BURST, alpha=0.30, label="爆发分区①（第 8 天启动，×5）"),
               Patch(fc="#0072B2", alpha=0.22, label="爆发分区②（第 15 天启动，×5）")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False,
               fontsize=6.8)

    save(fig, "Fig1 Env")


def fig2_main() -> None:
    """图 2：主结果对比（误差棒为回合间标准差）"""
    with open(os.path.join(RES, "results_main.json"), encoding="utf-8") as f:
        res = json.load(f)["policies"]

    names = ["静态均分", "贪婪调配", "贪婪调配(去加成)", "Q-learning", "PPO"]
    colors = [C_STATIC, C_GREEDY, C_TUNED, C_QL, C_PPO]
    metrics = [("shortage", "累计物资缺口（箱）"),
               ("cost", "累计调运人力成本"),
               ("service", "物资保障率")]

    fig, axes = plt.subplots(1, 3, figsize=(170 / 25.4, 56 / 25.4), layout="constrained")
    for ax, (m, label) in zip(axes, metrics):
        means = [res[n][m]["mean"] for n in names]
        sds = [res[n][m]["sd_episode"] for n in names]
        bars = ax.bar(range(len(names)), means, yerr=sds, capsize=2.5, color=colors,
                      width=0.62, error_kw=dict(lw=0.8, ecolor="#444444"))
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(["静态\n均分", "贪婪\n调配", "去加成\n规则", "Q-\nlearning", "PPO"], fontsize=7)
        ax.set_title(label, fontsize=8.5)
        style_ax(ax)

        top_all = max(mn + sd for mn, sd in zip(means, sds))
        if m == "service":
            ax.set_ylim(0, 0.85)
            pad = 0.012
        else:
            ax.set_ylim(0, top_all * 1.20)
            pad = top_all * 0.022
        for b, mv, sd in zip(bars, means, sds):
            ax.text(b.get_x() + b.get_width() / 2, mv + sd + pad,
                    f"{mv:.2f}" if m == "service" else f"{mv:.0f}",
                    ha="center", va="bottom", fontsize=7)

    save(fig, "Fig2 Main")


def fig3_training() -> None:
    """图 3：PPO 训练曲线（5 个种子）"""
    curves = [np.load(os.path.join(RES, f"ppo_curve_seed{s}.npz")) for s in range(5)]
    steps = curves[0]["steps"] / 1000.0
    arr = np.array([c["reward"] for c in curves])

    fig, ax = plt.subplots(figsize=(89 / 25.4, 62 / 25.4), layout="constrained")
    mean, sd = arr.mean(axis=0), arr.std(axis=0)
    ax.fill_between(steps, mean - sd, mean + sd, color=C_PPO, alpha=0.18,
                    label="种子间均值 ± SD")
    ax.plot(steps, mean, color=C_PPO, lw=1.8, label="5 种子均值")
    for i in range(5):
        ax.plot(steps, arr[i], color=C_PPO, lw=0.5, alpha=0.3)
    ax.plot([steps[0]], [arr[:, 0].mean()], marker="o", ms=4.2, mfc="white",
            mec="#444444", mew=1.0, zorder=6)

    ax.set_xlabel("训练步数（×10³）")
    ax.set_ylabel("评估回合累计奖励")
    fig.legend(loc="outside upper center", ncol=2, frameon=False)
    style_ax(ax)
    save(fig, "Fig3 Training")


def fig4_transfer() -> None:
    """图 4：参数迁移（固定策略，不重训）"""
    with open(os.path.join(RES, "results_transfer.json"), encoding="utf-8") as f:
        sw = json.load(f)

    series = [("静态均分", C_STATIC, "s", "--"), ("贪婪调配", C_GREEDY, "^", "-."),
              ("贪婪调配(去加成)", C_TUNED, "D", ":"), ("PPO", C_PPO, "o", "-")]

    fig, axes = plt.subplots(1, 2, figsize=(170 / 25.4, 62 / 25.4), layout="constrained")
    for ax, (dim, xlabel, title) in zip(
            axes, [("demand", "需求强度倍率", "(a) 需求强度迁移"),
                   ("inventory", "库存倍率", "(b) 库存水平迁移")]):
        d = sw[dim]
        xs = [x["value"] for x in d]
        for n, c, mk, ls in series:
            ax.plot(xs, [x[n]["shortage"] for x in d], marker=mk, ls=ls,
                    color=c, lw=1.5, ms=4.5, label=n)
        ax.axvline(1.0, color="#999999", lw=0.8, ls=":")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("累计物资缺口（箱）")
        ax.set_title(title, loc="left", fontsize=8.5)
        style_ax(ax)

    # 标注由数据现算，避免硬编码与结果脱节
    d = sw["demand"]
    base = next(x for x in d if abs(x["value"] - 1.0) < 1e-9)
    top = d[-1]
    pct = lambda x: (x["PPO"]["shortage"] - x["静态均分"]["shortage"]) \
        / x["静态均分"]["shortage"] * 100
    axes[0].text(1.28, axes[0].get_ylim()[1] * 0.93,
                 f"PPO 较静态缺口\n基准 {pct(base):+.1f}%\n{top['value']:g}× {pct(top):+.1f}%",
                 fontsize=7.2, color=C_PPO, va="top", linespacing=1.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    save(fig, "Fig4 Transfer")


def fig5_robustness() -> None:
    """图 5：监测信号漏报下的保障率"""
    with open(os.path.join(RES, "results_robustness.json"), encoding="utf-8") as f:
        res = json.load(f)["sweep"]

    xs = np.array([r["drop_prob"] * 100 for r in res])
    fig, ax = plt.subplots(figsize=(89 / 25.4, 62 / 25.4), layout="constrained")

    seeds = np.array([[r[f"PPO_s{i}"]["service"] for r in res] for i in range(5)])
    ax.fill_between(xs, seeds.min(axis=0), seeds.max(axis=0), color=C_PPO, alpha=0.15)
    ax.plot(xs, seeds.mean(axis=0), "o-", color=C_PPO, lw=1.8, ms=5,
            label="PPO（均值）")
    ax.plot(xs, [r["贪婪调配"]["service"] for r in res], "^--", color=C_GREEDY,
            lw=1.5, ms=5, label="贪婪调配")
    ax.plot(xs, [r["贪婪调配(去加成)"]["service"] for r in res], "D:", color=C_TUNED,
            lw=1.5, ms=4.5, label="贪婪调配(去加成)")
    ax.plot(xs, [r["静态均分"]["service"] for r in res], "s:", color=C_STATIC,
            lw=1.5, ms=5, label="静态均分")

    ax.set_xticks(xs)
    ax.set_xlabel("监测信号漏报率（%）")
    ax.set_ylabel("物资保障率")
    lo = min(min(r["静态均分"]["service"] for r in res), seeds.min()) - 0.015
    hi = max(max(r["贪婪调配(去加成)"]["service"] for r in res),
             max(r["贪婪调配"]["service"] for r in res), seeds.max()) + 0.022
    ax.set_ylim(lo, hi)
    fig.legend(loc="outside upper center", ncol=2, frameon=False, fontsize=6.8)
    style_ax(ax)
    save(fig, "Fig5 Robustness")


def main() -> None:
    global FIG, RES
    ap = argparse.ArgumentParser(description="论文图表生成（TIFF + PDF）")
    ap.add_argument("--out", default=DEFAULT_OUT, help="图输出目录")
    ap.add_argument("--data", default=BASE_DIR, help="数据目录")
    args = ap.parse_args()
    FIG, RES = args.out, args.data

    fig1_env()
    fig2_main()
    fig3_training()
    fig4_transfer()
    fig5_robustness()
    print("全部图表生成完毕")


if __name__ == "__main__":
    main()
