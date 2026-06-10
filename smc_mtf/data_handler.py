"""
data_handler.py —— §3 DataHandler：加载、时区统一、MTF 重采样与 **右对齐**
============================================================================
无前视的灵魂（§2.1）：高周期(HTF/ITF)在低周期(LTF)上引用时，**只能用已收盘的高
周期K线**。本模块实现 spec 明确要求的 ``resample(...).shift(1)`` 语义：

    1) 以 *bar 起始时间* 为标签重采样 LTF → HTF/ITF（label='left', closed='left'）；
    2) 把整张高周期表 **shift(1)**（整体右移一根）；
    3) reindex 到 LTF 索引并 ffill。

结果：LTF 第 t 根只看到 "在当前高周期K线之前、且已收盘" 的那根 HTF/ITF 数据。
对高周期周期边界采取保守滞后（宁可晚一根，绝不偷看未来）。

约定：所有 K 线索引时间戳 = **该 K 线的起始(开盘)时间**。内部统一存为 tz-aware UTC。
"""
from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from .config import StrategyConfig, tf_to_minutes, tf_to_pandas_freq

_OHLC = ["open", "high", "low", "close"]
_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


class DataHandler:
    """单品种、单一 LTF 源 → 提供对齐后的多周期视图与 as-of 已收盘高周期切片。"""

    def __init__(
        self,
        ltf_df: pd.DataFrame,
        cfg: StrategyConfig,
        data_tz: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.tz = data_tz or cfg.backtest.data_tz
        self.ltf: pd.DataFrame = self._normalize(ltf_df)
        self._resample_cache: Dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------ #
    # 规范化：列名、排序、去重、时区 → UTC
    # ------------------------------------------------------------------ #
    def _normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError("DataHandler 需要 DatetimeIndex（K线起始时间）。")
        out = df.copy()
        out.columns = [str(c).lower() for c in out.columns]
        missing = [c for c in _OHLC if c not in out.columns]
        if missing:
            raise ValueError(f"缺少 OHLC 列: {missing}（需要 {_OHLC}）")

        idx = out.index
        if idx.tz is None:
            idx = idx.tz_localize(self.tz)
        out.index = idx.tz_convert("UTC")

        out = out[~out.index.duplicated(keep="first")]
        out = out.sort_index()

        # 轻量完整性校验（无前视无关，但防脏数据）
        bad = (out["high"] < out["low"]) | (out["high"] < out["close"]) | \
              (out["low"] > out["close"]) | (out["high"] < out["open"]) | \
              (out["low"] > out["open"])
        if bool(bad.any()):
            n = int(bad.sum())
            raise ValueError(f"OHLC 完整性校验失败：{n} 根 K 线 high/low 与 open/close 不一致。")
        keep = _OHLC + (["volume"] if "volume" in out.columns else [])
        return out[keep]

    # ------------------------------------------------------------------ #
    # 重采样（label/closed = 'left' → 标签为起始时间）
    # ------------------------------------------------------------------ #
    def resample(self, tf_alias: str) -> pd.DataFrame:
        """把 LTF 上采样到目标周期；返回以 *起始时间* 为索引的 OHLC(+volume) 表。"""
        if tf_alias in self._resample_cache:
            return self._resample_cache[tf_alias]
        rule = tf_to_pandas_freq(tf_alias)
        agg = {k: v for k, v in _AGG.items() if k in self.ltf.columns}
        res = (
            self.ltf.resample(rule, label="left", closed="left")
            .agg(agg)
            .dropna(how="any", subset=_OHLC)
        )
        self._resample_cache[tf_alias] = res
        return res

    # ------------------------------------------------------------------ #
    # 右对齐：shift(1) + reindex.ffill 到 LTF 索引（无前视核心）
    # ------------------------------------------------------------------ #
    def align_to_ltf(
        self,
        htf_frame: pd.DataFrame,
        columns: List[str],
        prefix: str,
        shift: int = 1,
    ) -> pd.DataFrame:
        """把高周期某些列右移 ``shift`` 根后 ffill 到 LTF 索引。

        shift=1（默认）= spec 的 "整体右移一根"：LTF 第 t 根只看到当前高周期K线
        *之前* 那根已收盘的高周期值。返回列名加 ``prefix_`` 前缀。
        """
        cols = [c for c in columns if c in htf_frame.columns]
        shifted = htf_frame[cols].shift(shift)
        aligned = shifted.reindex(self.ltf.index, method="ffill")
        aligned.columns = [f"{prefix}_{c}" for c in cols]
        return aligned

    # ------------------------------------------------------------------ #
    # as-of 已收盘切片（供 POIEngine / StructureAnalyzer 在 LTF 时刻 t 上取用）
    # ------------------------------------------------------------------ #
    def closed_asof(self, frame: pd.DataFrame, tf_alias: str, ts: pd.Timestamp) -> pd.DataFrame:
        """返回在时间 ts（含）之前 **已完整收盘** 的高周期K线切片。

        bar_close = bar_start + 周期时长。仅保留 bar_close <= ts 的行。
        这是给逐根事件循环的无前视保证：在 LTF 时刻 ts 只能看到已收盘高周期结构。
        """
        if frame.empty:
            return frame
        dur = pd.Timedelta(minutes=tf_to_minutes(tf_alias))
        mask = (frame.index + dur) <= ts
        return frame.loc[mask]

    # ------------------------------------------------------------------ #
    # 便捷：直接给出 HTF/ITF 已对齐到 LTF 的列（不含指标，仅 OHLC）
    # ------------------------------------------------------------------ #
    def build_aligned_ohlc(self) -> pd.DataFrame:
        """返回 LTF 表 + 对齐后的 itf_/htf_ OHLC 列（指标由 IndicatorEngine 另加）。"""
        htf = self.resample(self.cfg.timeframes.htf)
        itf = self.resample(self.cfg.timeframes.itf)
        out = self.ltf.copy()
        out = out.join(self.align_to_ltf(htf, _OHLC, prefix="htf"))
        out = out.join(self.align_to_ltf(itf, _OHLC, prefix="itf"))
        return out
