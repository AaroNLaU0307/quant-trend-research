"""
execution.py —— §2.3/§2.4 ExecutionSimulator：成交价 / 滑点 / 点差 / 佣金 / swap / 跳空
=========================================================================================
显式成交假设（不得隐式理想成交）：
  - 进场：多头吃 ask、空头吃 bid（半个点差 + 滑点的不利成交）。
  - 出场：多头卖 bid、空头买 ask（同样不利）。
  - 跳空：止损被跳空穿过 → 以该K线 **开盘价** 成交（更差，保守）；
          止盈/限价被跳空穿过 → **不给价格改善**（保守，避免高估收益）。
  - 佣金按手/边计；swap 按持仓跨夜数计息。

所有参数集中在 ExecParams；点差模型复用 filters.model_spread_pips（§7.5 占位/近似）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd

from .config import StrategyConfig
from .filters import model_spread_pips
from .instrument import InstrumentSpec


@dataclass
class FillCheck:
    hit: bool
    price: float   # 原始成交价（未叠加点差/滑点；由 exit_fill 再处理）


class ExecutionSimulator:
    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg

    # ------------------------------------------------------------------ #
    # 不利成交幅度（价格）
    # ------------------------------------------------------------------ #
    def _adverse_price(self, instrument: InstrumentSpec, ts: pd.Timestamp) -> float:
        spread = model_spread_pips(instrument, ts, self.cfg)
        half = spread / 2.0 if self.cfg.execution.half_spread_each_side else spread
        return (half + self.cfg.execution.slippage_pips) * instrument.pip_size

    def spread_cost_money(self, instrument: InstrumentSpec, ts: pd.Timestamp, lots: float) -> float:
        """一边的点差成本（货币）。进出场各调用一次 → 合计一个完整点差。"""
        spread = model_spread_pips(instrument, ts, self.cfg)
        half = spread / 2.0 if self.cfg.execution.half_spread_each_side else spread
        return half * instrument.pip_size * instrument.money_per_price_unit_per_lot * lots

    # ------------------------------------------------------------------ #
    # 进 / 出场成交价
    # ------------------------------------------------------------------ #
    def entry_fill(self, ref_price: float, direction: str,
                   instrument: InstrumentSpec, ts: pd.Timestamp) -> float:
        adv = self._adverse_price(instrument, ts)
        return ref_price + adv if direction == "long" else ref_price - adv

    def exit_fill(self, raw_price: float, direction: str,
                  instrument: InstrumentSpec, ts: pd.Timestamp) -> float:
        adv = self._adverse_price(instrument, ts)
        return raw_price - adv if direction == "long" else raw_price + adv

    def commission_per_side(self, instrument: InstrumentSpec, lots: float) -> float:
        return instrument.commission_per_lot_per_side * lots

    # ------------------------------------------------------------------ #
    # 跨夜计息
    # ------------------------------------------------------------------ #
    @staticmethod
    def count_nights(entry_ts: pd.Timestamp, exit_ts: pd.Timestamp) -> int:
        """跨越的 UTC 日界数（持仓跨夜夜数）。"""
        return max(0, (exit_ts.normalize() - entry_ts.normalize()).days)

    def swap_cost(self, instrument: InstrumentSpec, lots: float, direction: str,
                  entry_ts: pd.Timestamp, exit_ts: pd.Timestamp) -> Tuple[float, int]:
        nights = self.count_nights(entry_ts, exit_ts)
        return instrument.swap_for_nights(lots, direction, nights), nights

    # ------------------------------------------------------------------ #
    # 跳空感知的触发解析（原始价，未含点差）
    # ------------------------------------------------------------------ #
    def resolve_stop(self, direction: str, sl: float,
                     o: float, h: float, l: float) -> FillCheck:
        """止损是否被触发；跳空穿过则以开盘价成交（更差）。"""
        gap_open = self.cfg.execution.gap_through_sl_fills_at_open
        if direction == "long":
            if l <= sl:
                price = o if (gap_open and o < sl) else sl
                return FillCheck(True, price)
        else:
            if h >= sl:
                price = o if (gap_open and o > sl) else sl
                return FillCheck(True, price)
        return FillCheck(False, sl)

    def resolve_tp(self, direction: str, tp: float,
                   o: float, h: float, l: float) -> FillCheck:
        """止盈是否被触发；保守起见跳空不给价格改善（成交在 tp）。"""
        if direction == "long":
            if h >= tp:
                return FillCheck(True, tp)
        else:
            if l <= tp:
                return FillCheck(True, tp)
        return FillCheck(False, tp)

    def resolve_limit_entry(self, direction: str, limit: float,
                            o: float, h: float, l: float) -> FillCheck:
        """限价进场是否成交（价格触及限价位）。保守：成交在限价位（不给跳空改善）。"""
        if direction == "long":
            if l <= limit:
                return FillCheck(True, limit)
        else:
            if h >= limit:
                return FillCheck(True, limit)
        return FillCheck(False, limit)
