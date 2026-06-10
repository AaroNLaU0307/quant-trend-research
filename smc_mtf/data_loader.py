"""
data_loader.py —— 真实历史数据加载器（HistData.com M1 xlsx）
================================================================
严格按已核实的格式读取（不猜）：
  - 每年一个 .xlsx，工作表名=年份；**无表头**；恰好 6 列：
      datetime(py datetime), open, high, low, close, volume(=0 忽略)。
  - openpyxl read_only；HistData 的 dimension 标签常为 1×1（错误）→ 必须 reset_dimensions()。
  - **时区**：HistData 时间戳是 **EST 固定偏移 (UTC-5)，常年不切夏令时**
      （可验证：每年首根约 2020-01-01 17:00）。本加载器：
        1) 显式按固定 UTC-5 本地化（不用会切 DST 的 US/Eastern）；
        2) 统一转 UTC 存储；
        3) 打印转换前后样本时间戳供人工核对。

聚合：M1 → M5/H1/D1 复用与 DataHandler 一致的右对齐约定（label='left', closed='left'，
open=首/high=max/low=min/close=末），缺口处不插值、不前向填充，仅保证索引单调去重。
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# HistData 原始时区：EST 固定 UTC-5（**不**做夏令时）。
EST_FIXED = dt.timezone(dt.timedelta(hours=-5), name="EST_fixed")

_OHLC = ["open", "high", "low", "close"]
# M1 → 目标周期的 pandas 频率
_TF_RULE = {"M1": "1min", "M5": "5min", "H1": "1h", "H4": "4h", "D1": "1D"}


def _xlsx_path(data_dir: str, symbol: str, year: int) -> str:
    """HISTDATA_COM_XLSX_<SYM>_M1<YEAR>/DAT_XLSX_<SYM>_M1_<YEAR>.xlsx"""
    folder = os.path.join(data_dir, f"HISTDATA_COM_XLSX_{symbol}_M1{year}")
    inner = os.path.join(folder, f"DAT_XLSX_{symbol}_M1_{year}.xlsx")
    if os.path.exists(inner):
        return inner
    # 兜底：folder 内任一 .xlsx
    cands = glob.glob(os.path.join(folder, "*.xlsx"))
    if not cands:
        raise FileNotFoundError(f"找不到 {symbol} {year} 的 xlsx（{folder}）")
    return cands[0]


def read_year_xlsx(path: str) -> pd.DataFrame:
    """读取单个年份 xlsx → naive(无tz) DataFrame[open,high,low,close]，索引为原始(EST)时间戳。"""
    import openpyxl
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "no default style" 警告可忽略
        wb = openpyxl.load_workbook(path, read_only=True)
        ws = wb[wb.sheetnames[0]]
        ws.reset_dimensions()            # HistData dimension 常为 1×1 → 必须重置
        ts: List = []
        o: List = []; h: List = []; l: List = []; c: List = []
        for row in ws.iter_rows(values_only=True):
            if row[0] is None:
                continue
            ts.append(row[0]); o.append(row[1]); h.append(row[2])
            l.append(row[3]); c.append(row[4])  # 第6列 volume 忽略
        wb.close()
    idx = pd.DatetimeIndex(ts)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)


def load_instrument_m1(
    data_dir: str,
    symbol: str,
    years: Tuple[int, ...] = (2020, 2021, 2022, 2023),
    cache_dir: Optional[str] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """按时间顺序拼接多年 M1，EST→UTC，去重排序。返回 tz-aware(UTC) M1 DataFrame。"""
    cache = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache = os.path.join(cache_dir, f"{symbol}_M1_UTC_{years[0]}_{years[-1]}.pkl")
        if os.path.exists(cache):
            df = pd.read_pickle(cache)
            if verbose:
                print(f"[{symbol}] 命中缓存 {cache}  bars={len(df)}")
            return df

    frames = []
    sample_raw = None
    for y in years:
        path = _xlsx_path(data_dir, symbol, y)
        fy = read_year_xlsx(path)
        if sample_raw is None and len(fy):
            sample_raw = fy.index[0]
        frames.append(fy)
        if verbose:
            print(f"[{symbol}] 读取 {y}: {len(fy)} 根 M1  ({path.split(os.sep)[-1]})")

    raw = pd.concat(frames, axis=0)
    raw = raw[~raw.index.duplicated(keep="first")].sort_index()

    # 时区：EST 固定 UTC-5 → UTC（显式本地化为固定偏移，不切 DST）
    utc_idx = raw.index.tz_localize(EST_FIXED).tz_convert("UTC")
    df = raw.copy()
    df.index = utc_idx

    if verbose:
        print(f"[{symbol}] 时区核对： 原始(EST) {sample_raw}  →  UTC {df.index[0]}")
        print(f"[{symbol}] 拼接后 M1：bars={len(df)}  范围 {df.index[0]} → {df.index[-1]}")

    if cache:
        df.to_pickle(cache)
    return df


def aggregate(m1: pd.DataFrame, tf: str) -> pd.DataFrame:
    """M1 → 目标周期（右对齐 label='left'/closed='left'，open=首/high=max/low=min/close=末）。
    缺口处不插值、不 ffill：resample 自然留空 → dropna 删除无成交桶，索引仍单调。"""
    rule = _TF_RULE[tf]
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    res = (m1.resample(rule, label="left", closed="left")
           .agg(agg).dropna(how="any", subset=_OHLC))
    return res


def detect_gaps(m1: pd.DataFrame, normal_minutes: int = 1) -> Dict[str, int]:
    """缺口数量级统计（不修补，仅报告）。"""
    deltas = m1.index.to_series().diff().dropna()
    sec = deltas.dt.total_seconds()
    one = normal_minutes * 60
    return {
        "intra_gt_5min": int((sec > 5 * 60).sum()),       # 盘中 >5min 缺口
        "session_gt_1h": int((sec > 3600).sum()),          # >1h（含每日休市间隙）
        "weekend_gt_24h": int((sec > 24 * 3600).sum()),    # 周末/长假级缺口
        "max_gap_hours": float(sec.max() / 3600.0),
    }


def summarize(m1: pd.DataFrame) -> Dict[str, object]:
    """各周期 bar 数 + 时间范围 + 缺口数量级。"""
    out: Dict[str, object] = {}
    for tf in ("M1", "M5", "H1", "D1"):
        frame = m1 if tf == "M1" else aggregate(m1, tf)
        out[f"n_{tf}"] = len(frame)
    out["range"] = (m1.index[0], m1.index[-1])
    out["gaps"] = detect_gaps(m1)
    return out


def load_for_backtest(
    data_dir: str,
    symbol: str,
    years: Tuple[int, ...] = (2020, 2021, 2022, 2023),
    cache_dir: Optional[str] = None,
    verbose: bool = True,
    ltf_tf: str = "M5",
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """返回 (LTF DataFrame 供 Backtester, summary)。Backtester 内部再 LTF→ITF/HTF。

    ltf_tf 指定 LTF 周期（V1=M5；**V2=H4**，使 ITF=LTF=H4，进/出场都在 H4）。
    """
    m1 = load_instrument_m1(data_dir, symbol, years, cache_dir, verbose)
    summary = summarize(m1)
    ltf = aggregate(m1, ltf_tf)
    if verbose:
        s = summary
        print(f"[{symbol}] bar 数： M1={s['n_M1']}  M5={s['n_M5']}  H1={s['n_H1']}  D1={s['n_D1']}")
        print(f"[{symbol}] LTF={ltf_tf}: {len(ltf)} 根  缺口： {s['gaps']}")
    return ltf, summary
