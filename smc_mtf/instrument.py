"""
instrument.py —— §3 / §4 单品种元数据与货币换算
===================================================
``InstrumentSpec`` 用 *broker-like* 的 (tick_size, tick_value, contract_size) 模型，
让外汇 / 贵金属 / 指数 / 美股共享同一套货币数学（MT5 口径）：

    money_per_price_unit_per_lot = tick_value / tick_size           # "每点价值"
    money_pnl = price_delta * money_per_price_unit_per_lot * lots

§4 默认品种的具体数值由数据 / 经纪商决定 —— 这里给出 **合理占位值，全部可配置**。
XAUUSD / NAS100 的 "point" 定义已显式写出（pip_size 字段），GBPJPY pip=0.01。
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class AssetClass(str, Enum):
    FX = "fx"
    METAL = "metal"
    EQUITY = "equity"
    INDEX = "index"


@dataclass
class InstrumentSpec:
    """单品种规格。所有数值可配置；货币换算走 tick_size/tick_value。"""
    symbol: str
    asset_class: AssetClass

    # 价格刻度
    pip_size: float            # "pip/point" 定义（XAUUSD/NAS100 显式；GBPJPY=0.01）
    tick_size: float           # 最小价格变动
    tick_value: float          # 每 tick 每手的货币价值（账户货币）
    contract_size: float       # 每手单位数（参考用）

    # 手数
    min_lot: float = 0.01
    max_lot: float = 100.0
    lot_step: float = 0.01

    # 成本（账户货币）
    commission_per_lot_per_side: float = 0.0
    swap_long_per_lot: float = 0.0     # 每日跨夜计息（多头）
    swap_short_per_lot: float = 0.0    # 每日跨夜计息（空头）

    # 时段 / 时区
    session_tz: str = "UTC"
    is_24h: bool = True                       # 外汇/金属 24h；美股/指数 False
    rth_open: Optional[dt.time] = None        # 美股常规时段开（session_tz 本地）
    rth_close: Optional[dt.time] = None
    allow_asia_session: bool = False          # 仅 GBPJPY=True（§9.1 特例）

    # 点差（普通 OHLC 不含点差 → 见 §7.5 占位/近似建模）
    base_spread_pips: float = 1.0
    max_spread_pips: float = 3.0              # §7.5 最大点差过滤（按品种）

    quote_currency: str = "USD"

    # ------------------------------------------------------------------ #
    # 派生量
    # ------------------------------------------------------------------ #
    @property
    def money_per_price_unit_per_lot(self) -> float:
        """每 1.0 价格变动、每 1 手的货币价值（"每点价值"的连续版）。"""
        return self.tick_value / self.tick_size

    @property
    def pip_value_per_lot(self) -> float:
        """每 1 pip、每 1 手的货币价值。"""
        return self.pip_size * self.money_per_price_unit_per_lot

    @property
    def is_equity_group(self) -> bool:
        """§4 美股组（处理隔夜跳空、仅 RTH 运行）。"""
        return self.asset_class in (AssetClass.EQUITY, AssetClass.INDEX)

    # ------------------------------------------------------------------ #
    # 价格 / pip 换算
    # ------------------------------------------------------------------ #
    def pips_to_price(self, pips: float) -> float:
        return pips * self.pip_size

    def price_to_pips(self, price_distance: float) -> float:
        return price_distance / self.pip_size

    def round_to_tick(self, price: float) -> float:
        return round(price / self.tick_size) * self.tick_size

    # ------------------------------------------------------------------ #
    # 货币盈亏
    # ------------------------------------------------------------------ #
    def money_pnl(self, entry: float, exit_: float, lots: float, direction: str) -> float:
        """方向化货币盈亏（不含成本）。direction ∈ {'long','short'}。"""
        sign = 1.0 if direction == "long" else -1.0
        return (exit_ - entry) * sign * self.money_per_price_unit_per_lot * lots

    def commission_round_turn(self, lots: float) -> float:
        return 2.0 * self.commission_per_lot_per_side * lots

    def swap_for_nights(self, lots: float, direction: str, nights: int) -> float:
        """跨夜计息（负值=支出）。nights=持仓跨越的夜数。"""
        per = self.swap_long_per_lot if direction == "long" else self.swap_short_per_lot
        return per * lots * max(0, nights)

    # ------------------------------------------------------------------ #
    # 手数（§7.1）
    # ------------------------------------------------------------------ #
    def round_lot(self, lots: float) -> float:
        """向下取整到 lot_step，并夹在 [min_lot, max_lot]。"""
        if lots <= 0:
            return 0.0
        stepped = math.floor(lots / self.lot_step + 1e-9) * self.lot_step
        stepped = round(stepped, 8)
        if stepped < self.min_lot:
            return 0.0  # 不足最小手数 → 放弃（由风控判定为拒绝）
        return min(stepped, self.max_lot)

    def lots_for_risk(self, risk_money: float, stop_distance_price: float) -> float:
        """由风险金额与 SL 距离反解手数（未取整）。"""
        if stop_distance_price <= 0:
            return 0.0
        denom = stop_distance_price * self.money_per_price_unit_per_lot
        if denom <= 0:
            return 0.0
        return risk_money / denom

    def risk_money_at_stop(self, stop_distance_price: float, lots: float) -> float:
        """给定手数与 SL 距离时，触发 SL 的货币损失（用于风险核对/测试）。"""
        return stop_distance_price * self.money_per_price_unit_per_lot * lots


# --------------------------------------------------------------------------- #
# §4 默认品种注册表（占位数值，全部可配置）
# --------------------------------------------------------------------------- #
def _default_specs() -> Dict[str, InstrumentSpec]:
    NY = "America/New_York"
    rth_open = dt.time(9, 30)
    rth_close = dt.time(16, 0)
    specs: List[InstrumentSpec] = [
        # ---- 外汇 / 贵金属组（24h, GMT/UTC）---- #
        InstrumentSpec(
            symbol="EURUSD", asset_class=AssetClass.FX,
            pip_size=0.0001, tick_size=0.0001, tick_value=10.0, contract_size=100_000,
            commission_per_lot_per_side=3.5, swap_long_per_lot=-2.0, swap_short_per_lot=0.5,
            base_spread_pips=0.6, max_spread_pips=2.0, quote_currency="USD",
        ),
        InstrumentSpec(
            symbol="GBPUSD", asset_class=AssetClass.FX,
            pip_size=0.0001, tick_size=0.0001, tick_value=10.0, contract_size=100_000,
            commission_per_lot_per_side=3.5, swap_long_per_lot=-2.5, swap_short_per_lot=0.3,
            base_spread_pips=0.9, max_spread_pips=2.5, quote_currency="USD",
        ),
        InstrumentSpec(
            symbol="GBPJPY", asset_class=AssetClass.FX,
            pip_size=0.01, tick_size=0.01, tick_value=6.6, contract_size=100_000,
            commission_per_lot_per_side=3.5, swap_long_per_lot=1.5, swap_short_per_lot=-4.0,
            base_spread_pips=1.5, max_spread_pips=4.0, quote_currency="JPY",
            allow_asia_session=True,  # §9.1 特例：GBPJPY 允许亚洲盘
        ),
        InstrumentSpec(
            symbol="XAUUSD", asset_class=AssetClass.METAL,
            # 显式 point：1 pip = 0.1 价格单位；tick=0.01；每手=100 oz
            pip_size=0.1, tick_size=0.01, tick_value=1.0, contract_size=100,
            commission_per_lot_per_side=3.5, swap_long_per_lot=-6.0, swap_short_per_lot=-3.0,
            base_spread_pips=2.0, max_spread_pips=6.0, quote_currency="USD",
        ),
        # ---- 美股 / 指数组（RTH, America/New_York, 处理跳空）---- #
        InstrumentSpec(
            symbol="NAS100", asset_class=AssetClass.INDEX,
            # 显式 point：1 pip = 1.0 指数点；tick=0.1；每手=$1/点
            pip_size=1.0, tick_size=0.1, tick_value=0.1, contract_size=1,
            commission_per_lot_per_side=0.0, swap_long_per_lot=-5.0, swap_short_per_lot=-5.0,
            base_spread_pips=1.0, max_spread_pips=4.0, quote_currency="USD",
            session_tz=NY, is_24h=False, rth_open=rth_open, rth_close=rth_close,
            min_lot=0.1, lot_step=0.1,
        ),
        InstrumentSpec(
            symbol="TSLA", asset_class=AssetClass.EQUITY,
            pip_size=0.01, tick_size=0.01, tick_value=0.01, contract_size=1,
            commission_per_lot_per_side=0.005, swap_long_per_lot=-0.02, swap_short_per_lot=-0.03,
            base_spread_pips=2.0, max_spread_pips=10.0, quote_currency="USD",
            session_tz=NY, is_24h=False, rth_open=rth_open, rth_close=rth_close,
            min_lot=1.0, lot_step=1.0, max_lot=100_000.0,
        ),
        InstrumentSpec(
            symbol="NVDA", asset_class=AssetClass.EQUITY,
            pip_size=0.01, tick_size=0.01, tick_value=0.01, contract_size=1,
            commission_per_lot_per_side=0.005, swap_long_per_lot=-0.02, swap_short_per_lot=-0.03,
            base_spread_pips=2.0, max_spread_pips=10.0, quote_currency="USD",
            session_tz=NY, is_24h=False, rth_open=rth_open, rth_close=rth_close,
            min_lot=1.0, lot_step=1.0, max_lot=100_000.0,
        ),
    ]
    return {s.symbol: s for s in specs}


DEFAULT_INSTRUMENTS: Dict[str, InstrumentSpec] = _default_specs()

FX_METAL_GROUP: List[str] = ["XAUUSD", "GBPUSD", "GBPJPY", "EURUSD"]
EQUITY_GROUP: List[str] = ["TSLA", "NVDA", "NAS100"]


def get_default_instrument(symbol: str) -> InstrumentSpec:
    if symbol not in DEFAULT_INSTRUMENTS:
        raise KeyError(f"无默认配置的品种: {symbol!r}（可用: {sorted(DEFAULT_INSTRUMENTS)}）")
    return DEFAULT_INSTRUMENTS[symbol]


def default_universe() -> List[str]:
    return FX_METAL_GROUP + EQUITY_GROUP
