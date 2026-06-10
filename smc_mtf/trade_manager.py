"""
trade_manager.py —— §8 出场管理 FSM：保本 → 结构性追踪 → 核心止盈
====================================================================
裁决（精确化）：
  1. **保本**：浮盈达 **2R** 或 价格触及 **1.618 延伸**，**以先到者为准**（两者并列竞速；
     be_trigger 仅标注主锚点）。触发后无条件把 SL 移至 `entry ± be_buffer`（1 tick + 成本），
     不做大比例减仓。保本前不追踪。
  2. **结构性追踪**（保本后才启动；trail_only_after_be）：单选 trailing_mode
     m5_swing(默认) / h1_swing / ema55_m5 / ema55_h1。只收紧、不放松（趋势不破即持有）。
  3. **核心止盈 TP**：tp_mode=hybrid(默认) → 取 (4.236 延伸) 与 (最近 D1 未清扫流动性池)
     **距离更近者**；fixed_4236 / liquidity_only 为备选。4.236 是目标而非唯一出口
     （都未触及则由追踪止损带到底）。

本模块只产出 SL/TP 更新；SL/TP 的 *命中与成交* 由 ExecutionSimulator + Backtester 负责。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .config import BETrigger, StrategyConfig, TPMode, TrailingMode
from .instrument import InstrumentSpec
from .positions import Position, PositionState


@dataclass
class TradeContext:
    """Backtester 每根 LTF K线计算并传入的（无前视）参考量。"""
    atr: float = float("nan")
    m5_swing_low: Optional[float] = None
    m5_swing_high: Optional[float] = None
    h1_swing_low: Optional[float] = None
    h1_swing_high: Optional[float] = None
    ema55_m5: Optional[float] = None
    ema55_h1: Optional[float] = None
    ema_slow_m5: Optional[float] = None        # LTF/ITF EMA144（V2 EMA 反向并列出场用）
    liquidity_long: Optional[float] = None    # 最近未清扫的上方 D1 流动性（多头目标）
    liquidity_short: Optional[float] = None   # 最近未清扫的下方 D1 流动性（空头目标）


class TradeManager:
    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg

    # ------------------------------------------------------------------ #
    # 保本
    # ------------------------------------------------------------------ #
    def be_trigger_price(self, pos: Position) -> float:
        """2R 与 1.618 延伸中 **先到者**（多头=更近的上方价，空头=更近的下方价）。"""
        two_r = pos.entry_price + pos.signed() * 2.0 * pos.risk_distance
        ext = pos.ext_be
        if pos.direction == "long":
            return min(two_r, ext)
        return max(two_r, ext)

    def be_stop_price(self, pos: Position, instrument: InstrumentSpec) -> float:
        """保本位 = entry ± (be_buffer_ticks·tick + 成本价)。覆盖点差+佣金 → 净≈0。"""
        buffer_price = self.cfg.exit.be_buffer_ticks * instrument.tick_size
        fee_price = 0.0
        if self.cfg.exit.be_include_fee:
            mpp = instrument.money_per_price_unit_per_lot
            comm_price = (2.0 * instrument.commission_per_lot_per_side) / mpp if mpp > 0 else 0.0
            fee_price = comm_price + instrument.base_spread_pips * instrument.pip_size
        return pos.entry_price + pos.signed() * (buffer_price + fee_price)

    # ------------------------------------------------------------------ #
    # 追踪候选
    # ------------------------------------------------------------------ #
    def trail_candidate(self, pos: Position, ctx: TradeContext,
                        instrument: InstrumentSpec) -> Optional[float]:
        mode = self.cfg.exit.trailing_mode
        tick = instrument.tick_size
        if mode == TrailingMode.M5_SWING:
            sw = ctx.m5_swing_low if pos.direction == "long" else ctx.m5_swing_high
            return None if sw is None else (sw - tick if pos.direction == "long" else sw + tick)
        if mode == TrailingMode.H1_SWING:
            sw = ctx.h1_swing_low if pos.direction == "long" else ctx.h1_swing_high
            return None if sw is None else (sw - tick if pos.direction == "long" else sw + tick)
        if mode == TrailingMode.EMA55_M5:
            return ctx.ema55_m5
        if mode == TrailingMode.EMA55_H1:
            return ctx.ema55_h1
        raise ValueError(f"未知 trailing_mode: {mode!r}")

    # ------------------------------------------------------------------ #
    # 止盈目标
    # ------------------------------------------------------------------ #
    def compute_tp(self, pos: Position, ctx: TradeContext) -> Optional[float]:
        mode = self.cfg.exit.tp_mode
        liq = ctx.liquidity_long if pos.direction == "long" else ctx.liquidity_short
        # 保护：TP 必须在盈利方向之外（多头>进场 / 空头<进场）。否则忽略该流动性目标，
        # 防止"当前价上方/下方最近流动性"漂到进场价错侧而产生亏损的 tp 退出。
        if liq is not None and (
            (pos.direction == "long" and liq <= pos.entry_price) or
            (pos.direction == "short" and liq >= pos.entry_price)
        ):
            liq = None
        if mode == TPMode.FIXED_4236:
            return pos.ext_tp
        if mode == TPMode.LIQUIDITY_ONLY:
            return liq
        if mode == TPMode.HYBRID:
            if liq is None:
                return pos.ext_tp
            # 距离更近者（多头=更小的上方价；空头=更大的下方价）
            return min(pos.ext_tp, liq) if pos.direction == "long" else max(pos.ext_tp, liq)
        raise ValueError(f"未知 tp_mode: {mode!r}")

    # ------------------------------------------------------------------ #
    # 只收紧不放松
    # ------------------------------------------------------------------ #
    @staticmethod
    def _tighten(pos: Position, new_sl: float) -> float:
        if pos.direction == "long":
            return max(pos.sl_price, new_sl)
        return min(pos.sl_price, new_sl)

    # ------------------------------------------------------------------ #
    # 每根K线管理：更新 BE / 追踪 / TP（mutate position）
    # ------------------------------------------------------------------ #
    def manage(self, pos: Position, ctx: TradeContext, instrument: InstrumentSpec) -> None:
        # 1) 保本（用 MFE：一旦到达即粘住）
        if not pos.be_done:
            trig = self.be_trigger_price(pos)
            reached = (pos.mfe_price >= trig) if pos.direction == "long" else (pos.mfe_price <= trig)
            if reached:
                pos.sl_price = self._tighten(pos, self.be_stop_price(pos, instrument))
                pos.be_done = True
                pos.state = PositionState.TRAILING

        # 2) 结构性追踪（保本后才启动，除非 trail_only_after_be=False）
        if pos.be_done or not self.cfg.exit.trail_only_after_be:
            cand = self.trail_candidate(pos, ctx, instrument)
            if cand is not None:
                before = pos.sl_price
                pos.sl_price = self._tighten(pos, cand)
                if pos.be_done and pos.sl_price != before:
                    pos.trailed = True

        # 3) 硬 TP（§8.3）在进场时一次性确定后 **固定**，不再逐根重算 —— 否则
        #    "当前价上方/下方最近 D1 流动性"会随价格回落漂到进场价错侧，产生亏损的 tp 退出。
        #    （TP 由 _open_from_signal 在进场用进场时 ctx 设定。）

    # ------------------------------------------------------------------ #
    # V2 出场：结构性追踪（进场即启动，无 BE 前置）
    # ------------------------------------------------------------------ #
    def trail_v2(self, pos: Position, ctx: TradeContext, instrument: InstrumentSpec) -> None:
        """跟随最近一个 **已确认** 的 ITF 摆动低(多)/高(空) 向盈利方向收紧，只移不退。
        摆动点经 ctx 传入（由 StructureAnalyzer.confirmed_levels 保证 index+swing_lookback<=当前bar，
        无前视）。SL 一旦移过初始结构止损即标记 trailed（用于区分 trail_stop / stop）。"""
        cand = self.trail_candidate(pos, ctx, instrument)
        if cand is None:
            return
        new_sl = self._tighten(pos, cand)
        if new_sl == pos.sl_price:
            return
        pos.sl_price = new_sl
        beyond_init = (new_sl > pos.initial_sl_price) if pos.direction == "long" \
            else (new_sl < pos.initial_sl_price)
        if beyond_init:
            pos.trailed = True
            pos.state = PositionState.TRAILING

    @staticmethod
    def ema_reverse_cross(pos: Position, ctx: TradeContext) -> bool:
        """ITF EMA 反向并列（收盘判定）：多头 EMA55<EMA144 / 空头 EMA55>EMA144 → 趋势结构反转出场。"""
        f, s = ctx.ema55_m5, ctx.ema_slow_m5
        if f is None or s is None:
            return False
        return (f < s) if pos.direction == "long" else (f > s)

    # ------------------------------------------------------------------ #
    # 退出原因归类（供 Backtester 在 SL 命中时调用）
    # ------------------------------------------------------------------ #
    @staticmethod
    def stop_exit_reason(pos: Position) -> str:
        if not pos.be_done:
            return "stop"
        return "trail_stop" if pos.trailed else "be_stop"

    @staticmethod
    def v2_stop_reason(pos: Position) -> str:
        """V2 止损命中归类：已追踪过(锁利)→trail_stop，否则初始结构止损→stop。"""
        return "trail_stop" if pos.trailed else "stop"
