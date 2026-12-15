# -*- coding: utf-8 -*-
"""生成论文表格（CSV）：主结果对比表 + 参数迁移汇总表。"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(os.path.dirname(BASE_DIR), "Tables")
NAMES = ["静态均分", "贪婪调配", "贪婪调配(去加成)", "Q-learning", "PPO"]


def main() -> None:
    ap = argparse.ArgumentParser(description="论文表格生成（CSV）")
    ap.add_argument("--out", default=DEFAULT_OUT, help="表输出目录")
    ap.add_argument("--data", default=BASE_DIR, help="数据目录")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with open(os.path.join(args.data, "results_main.json"), encoding="utf-8") as f:
        res = json.load(f)["policies"]

    rows = []
    for n in NAMES:
        r = res[n]
        rows.append({
            "策略": n,
            "累计物资缺口(箱)": round(r["shortage"]["mean"], 1),
            "缺口SD(回合)": round(r["shortage"]["sd_episode"], 1),
            "缺口SD(种子)": ("—" if r["shortage"]["sd_seed"] is None
                           else round(r["shortage"]["sd_seed"], 1)),
            "累计调运成本": round(r["cost"]["mean"], 1),
            "成本SD(回合)": round(r["cost"]["sd_episode"], 1),
            "物资保障率": round(r["service"]["mean"], 3),
            "保障率SD(回合)": round(r["service"]["sd_episode"], 3),
            "缺货天数": round(r["stockout_days"]["mean"], 1),
        })
    df = pd.DataFrame(rows)
    base_gap = df.loc[df["策略"] == "贪婪调配", "累计物资缺口(箱)"].values[0]
    base_cost = df.loc[df["策略"] == "贪婪调配", "累计调运成本"].values[0]
    tuned_gap = df.loc[df["策略"] == "贪婪调配(去加成)", "累计物资缺口(箱)"].values[0]
    df["缺口较贪婪改善%"] = ((base_gap - df["累计物资缺口(箱)"]) / base_gap * 100).round(1)
    df["成本较贪婪改善%"] = ((base_cost - df["累计调运成本"]) / base_cost * 100).round(1)
    df["缺口较调优基线改善%"] = ((tuned_gap - df["累计物资缺口(箱)"]) / tuned_gap * 100).round(1)
    df.to_csv(os.path.join(args.out, "table1_main.csv"), index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))

    with open(os.path.join(args.data, "results_transfer.json"), encoding="utf-8") as f:
        sw = json.load(f)
    rows = []
    for dim, label in (("demand", "需求强度倍率"), ("inventory", "库存倍率")):
        for d in sw[dim]:
            rows.append({
                "维度": label, "取值": d["value"],
                "静态缺口": round(d["静态均分"]["shortage"], 1),
                "贪婪缺口": round(d["贪婪调配"]["shortage"], 1),
                "调优规则缺口": round(d["贪婪调配(去加成)"]["shortage"], 1),
                "PPO缺口": round(d["PPO"]["shortage"], 1),
                "PPO较贪婪改善%": round((d["贪婪调配"]["shortage"] - d["PPO"]["shortage"])
                                    / d["贪婪调配"]["shortage"] * 100, 1),
                "PPO较调优规则改善%": round((d["贪婪调配(去加成)"]["shortage"] - d["PPO"]["shortage"])
                                     / d["贪婪调配(去加成)"]["shortage"] * 100, 1),
                "静态成本": round(d["静态均分"]["cost"], 1),
                "贪婪成本": round(d["贪婪调配"]["cost"], 1),
                "调优规则成本": round(d["贪婪调配(去加成)"]["cost"], 1),
                "PPO成本": round(d["PPO"]["cost"], 1),
            })
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "table2_transfer.csv"),
                              index=False, encoding="utf-8-sig")
    print("\n迁移分析表已保存")


if __name__ == "__main__":
    main()
