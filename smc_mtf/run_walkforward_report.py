"""读 walk-forward 窗口 CSV → OOS 期望汇总(带CI) + IS-OOS 落差 + 参数漂移 + 裁决。"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .param_study import bootstrap_ci

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "walkforward_output")


def _R(rows: pd.DataFrame) -> np.ndarray:
    arrs = []
    for s in rows["oos_R_json"]:
        try:
            arrs.append(np.array(json.loads(s), dtype=float))
        except Exception:
            pass
    return np.concatenate(arrs) if arrs else np.array([])


def _agg(rows: pd.DataFrame, label: str) -> str:
    R = _R(rows)
    if len(R) == 0:
        return f"  {label:38s}: OOS 无成交"
    lo, hi = bootstrap_ci(R)
    tag = "  ★CI跨0(无法区分零edge)" if lo < 0 < hi else ("  ◀显著为负" if hi < 0 else "  ▶显著为正")
    return f"  {label:38s}: OOS_N={len(R):3d}  E[R]={R.mean():+.3f}  95%CI=[{lo:+.3f},{hi:+.3f}]{tag}"


def main() -> None:
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    df = pd.read_csv(os.path.join(OUT, "walkforward_windows.csv"))
    df["oos_r_num"] = pd.to_numeric(df["oos_r"], errors="coerce")
    df["is_r_num"] = pd.to_numeric(df["is_r"], errors="coerce")
    valid = df[df["oos_n"] > 0]

    # IS-OOS 落差
    pair = df[df["oos_r_num"].notna() & df["is_r_num"].notna()]
    gap = float((pair["is_r_num"] - pair["oos_r_num"]).mean()) if len(pair) else float("nan")

    is2020 = df[df["oos_start"] < "2020-01-01"]
    is2023 = df[df["oos_start"] >= "2020-01-01"]

    lines = ["=" * 78, "Walk-forward OOS 汇总（最终裁决：只看 OOS，不看 IS）", "=" * 78,
             _agg(df, "全部合并 (EUR+XAU)"),
             _agg(df[df["symbol"] == "EURUSD"], "EURUSD"),
             _agg(df[df["symbol"] == "XAUUSD"], "XAUUSD"),
             _agg(is2020, "OOS 落在 2015-2019 (平淡regime)"),
             _agg(is2023, "OOS 落在 2020-2023 (趋势友好regime)"),
             "-" * 78,
             f"  IS→OOS 平均落差 (IS_r - OOS_r) = {gap:+.3f}   (落差大 = IS 过拟合)",
             f"  窗口数={len(df)}  其中 OOS 有成交={len(valid)}",
             "-" * 78,
             "  IS 最优参数序列（漂移大 = 过拟合信号）：",
             ]
    for _, r in df.iterrows():
        oos = r["oos_r"] if str(r["oos_r"]) not in ("", "nan") else "—"
        lines.append(f"     {r['symbol']} {r['oos_start']}: best={r['best']}  IS_r={r['is_r']}→OOS_r={oos} (N{r['oos_n']})")

    R_all = _R(df)
    if len(R_all):
        lo, hi = bootstrap_ci(R_all)
        if hi < 0:
            v = "(A) 无稳健 edge —— OOS 显著为负。"
        elif lo < 0 < hi:
            v = "(A/C) 无可证实 edge —— OOS CI 跨0，与零 edge 不可区分。"
        else:
            v = "(B) OOS 显著为正 —— 存在潜在稳健 edge，需进一步验证。"
        lines += ["-" * 78, f"  ★ 裁决：{v}"]
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(OUT, "walkforward_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")


if __name__ == "__main__":
    main()
