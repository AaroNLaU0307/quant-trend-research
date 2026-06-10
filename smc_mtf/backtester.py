"""
backtester.py —— §3 Backtester：事件循环编排 + 账本 + trade log
================================================================
逐根 LTF 事件驱动（成交/持仓管理走逐根；形态/信号检测可一次性向量化但 **因果使用**）：

每根 LTF K线顺序：
  1. 日界滚动（日熔断口径）。
  2. 计算无前视 TradeContext（ATR / 已确认 M5·H1 摆动 / EMA55 / D1 流动性目标）。
  3. 管理在场持仓：先判 SL（跳空感知），再判 TP，否则交 TradeManager 更新 BE/追踪/TP。
  4. 处理限价挂单的成交 / TTL 撤单。
  5. 由对齐后的 HTF Vegas 列得到方向偏置（无偏置则禁开）。
  6. POI 生命周期：到龄激活 → 刺入转监控 → 监控窗口内 M5 MSS 触发 → 过滤/风控 → 开仓。
  7. 记录权益曲线。
末尾：以最后收盘价平掉残余持仓（reason=end）。

无前视论证：信号/POI 用 smc_structure 与 POIEngine 的因果检测（摆动需确认、MSS 在收盘判定）；
引擎仅在 K线 i 到达其 break_index 时才据该事件开仓，绝不提前使用未来事件。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import EntryMode, StrategyConfig, tf_to_minutes
from .data_handler import DataHandler
from .execution import ExecutionSimulator
from .filters import Filters, model_spread_pips
from .indicators import IndicatorEngine
from .instrument import InstrumentSpec
from .poi import POI, POIEngine, POIState
from .portfolio import Portfolio
from .positions import ClosedTrade, Position, PositionState
from .risk import RiskManager
from .signals import Signal, SignalEngine
from .structure import StructureAnalyzer
from .trade_manager import TradeContext, TradeManager


@dataclass
class PendingOrder:
    signal: Signal
    instrument: InstrumentSpec
    place_index: int
    limit_price: float


@dataclass
class BacktestResult:
    symbol: str
    trade_log: pd.DataFrame
    equity_curve: pd.DataFrame
    portfolio: Portfolio
    cfg: StrategyConfig
    meta: Dict = field(default_factory=dict)


class Backtester:
    def __init__(self, cfg: StrategyConfig, calendar=None) -> None:
        self.cfg = cfg
        self.ind = IndicatorEngine(cfg)
        self.sa = StructureAnalyzer(cfg)
        self.poi_engine = POIEngine(cfg)
        self.sig_engine = SignalEngine(cfg)
        self.risk = RiskManager(cfg)
        self.tm = TradeManager(cfg)
        self.exec = ExecutionSimulator(cfg)
        self.filters = Filters(cfg, calendar)
        self._d1_high: List[Tuple] = []   # run() 内填充；进场时算流动性 TP 用
        self._d1_low: List[Tuple] = []

    # ================================================================== #
    # 单品种回测
    # ================================================================== #
    def run(self, ltf_df: pd.DataFrame, instrument: InstrumentSpec,
            portfolio: Optional[Portfolio] = None) -> BacktestResult:
        cfg = self.cfg
        dh = DataHandler(ltf_df, cfg)
        ltf = self.ind.add_indicators(dh.ltf)
        htf = self.ind.add_indicators(dh.resample(cfg.timeframes.htf))
        itf = self.ind.add_indicators(dh.resample(cfg.timeframes.itf))

        # ---- 对齐 HTF/ITF（shift(1) 无前视）---- #
        al_htf = dh.align_to_ltf(htf, ["close", "ema_fast", "ema_slow"], "htf")
        al_itf_ema = dh.align_to_ltf(itf, ["ema_fast"], "itf")
        # H1 已确认摆动 → 对齐
        h1_low, h1_high = self.sa.confirmed_levels(itf)
        h1conf = pd.DataFrame({"low": h1_low, "high": h1_high}, index=itf.index)
        al_h1conf = dh.align_to_ltf(h1conf, ["low", "high"], "h1")
        # M5 已确认摆动（同周期，无需 shift）
        m5_low, m5_high = self.sa.confirmed_levels(ltf)

        # ---- BOS + M5 FVG（双向，仅用于信号漏斗计数/诊断）---- #
        import smc_structure
        n_bos = len(self.sa.detect_bos(itf, "long")) + len(self.sa.detect_bos(itf, "short"))
        n_m5_fvgs = len(smc_structure.detect_fvgs(ltf, ltf["atr"], cfg.to_structure_config()))

        # ---- POI（双向）---- #
        # V2 改动一：entry_strategy=="donchian_breakout" 时**完全绕过 POI/MSS 形态机制**
        # （结构性替换进场，不只是关开关）；仅 poi_formation 才构建 POI。
        breakout_mode = cfg.signal.entry_strategy == "donchian_breakout"
        if breakout_mode:
            pois: List[POI] = []
        else:
            pois = (self.poi_engine.build_pois(itf, "long")
                    + self.poi_engine.build_pois(itf, "short"))
            pois.sort(key=lambda p: p.created_ts)

        # ---- D1 流动性池（已确认 D1 摆动）---- #
        d1_sh, d1_sl = self.sa.swings(htf)
        L = cfg.structure.swing_lookback
        d1_high_levels = sorted((htf.index[s.index + L], s.price)
                                for s in d1_sh if s.index + L < len(htf))
        d1_low_levels = sorted((htf.index[s.index + L], s.price)
                               for s in d1_sl if s.index + L < len(htf))
        self._d1_high = d1_high_levels   # 供 _open_from_signal 进场时即时算流动性 TP
        self._d1_low = d1_low_levels

        # ---- numpy 化主循环数据 ---- #
        idx = ltf.index
        o = ltf["open"].to_numpy(); h = ltf["high"].to_numpy()
        lo = ltf["low"].to_numpy(); c = ltf["close"].to_numpy()
        atr = ltf["atr"].to_numpy(); ema_m5 = ltf["ema_fast"].to_numpy()
        ema_slow_a = ltf["ema_slow"].to_numpy()   # LTF/ITF EMA144（V2 EMA 反向并列出场用）
        htf_c = al_htf["htf_close"].to_numpy()
        htf_ef = al_htf["htf_ema_fast"].to_numpy(); htf_es = al_htf["htf_ema_slow"].to_numpy()
        ema_h1 = al_itf_ema["itf_ema_fast"].to_numpy()
        h1_low_a = al_h1conf["h1_low"].to_numpy(); h1_high_a = al_h1conf["h1_high"].to_numpy()
        n = len(idx)

        # ---- V2 改动一：Donchian 突破水平（防前视：rolling(N).shift(1) → 只用过去 N 根已收盘，
        #       不含当前 bar）。改动三：ADX 数组（Wilder 递归，已是因果）。---- #
        adx_a = ltf["adx"].to_numpy()
        dperiod = cfg.signal.donchian_period
        if cfg.signal.donchian_use_high:
            up_src, dn_src = ltf["high"], ltf["low"]
        else:
            up_src, dn_src = ltf["close"], ltf["close"]
        donch_hi = up_src.rolling(dperiod).max().shift(1).to_numpy()
        donch_lo = dn_src.rolling(dperiod).min().shift(1).to_numpy()

        pf = portfolio if portfolio is not None else Portfolio(cfg)
        pending: List[PendingOrder] = []
        equity_rows: List[Tuple] = []
        itf_min = tf_to_minutes(cfg.timeframes.itf)
        ltf_min = tf_to_minutes(cfg.timeframes.ltf)
        poi_ptr = 0
        live_pois: List[POI] = []
        meta = {"n_htf_bias_bars": 0, "n_bos": n_bos, "n_m5_fvgs": n_m5_fvgs,
                "n_pois": len(pois), "n_pierced": 0, "n_candidates": 0, "n_signals": 0,
                "n_filtered": 0, "n_risk_reject": 0,
                # 突破法漏斗计数（改动一/三）
                "n_breakout_raw": 0, "n_adx_blocked": 0, "n_breakout_signals": 0,
                "entry_strategy": cfg.signal.entry_strategy}

        for i in range(n):
            ts = idx[i]
            pf.roll_day(ts)
            ctx = self._context(instrument, ts, c[i], atr[i], m5_low[i], m5_high[i],
                                h1_low_a[i], h1_high_a[i], ema_m5[i], ema_h1[i], ema_slow_a[i])

            # 3) 管理在场持仓（仅本品种）
            self._manage_open(pf, instrument, ts, i, o[i], h[i], lo[i], c[i], ctx)

            # 4) 限价挂单
            self._process_pending(pf, pending, ts, i, o[i], h[i], lo[i], ctx)

            # 5) 方向偏置
            bias = self.ind.vegas_bias(htf_c[i], htf_ef[i], htf_es[i])
            if bias is not None:
                meta["n_htf_bias_bars"] += 1

            # 6) 进场：突破法（改动一）或 POI 形态法
            if breakout_mode:
                self._breakout_entry(pf, pending, instrument, bias, ts, i,
                                     c[i], donch_hi[i], donch_lo[i], atr[i], adx_a[i], ctx, meta)
            else:
                while poi_ptr < len(pois) and pois[poi_ptr].created_ts <= ts:
                    live_pois.append(pois[poi_ptr]); poi_ptr += 1
                self._process_pois(pf, pending, live_pois, ltf, instrument, bias, ts, i,
                                   h[i], lo[i], c[i], atr[i], itf_min, ltf_min, ctx, meta)

            # 7) 权益曲线
            equity = pf.balance + pf.floating_pnl({instrument.symbol: c[i]})
            equity_rows.append((ts, pf.balance, equity))

        # 末尾平仓
        if pf.open_positions:
            self._close_all(pf, instrument, idx[-1], n - 1, c[-1], reason="end")

        eq = pd.DataFrame(equity_rows, columns=["ts", "balance", "equity"]).set_index("ts")
        trade_log = trades_to_frame(pf.closed_trades)
        meta["n_trades"] = len(pf.closed_trades)
        return BacktestResult(instrument.symbol, trade_log, eq, pf, cfg, meta)

    # ================================================================== #
    # 多品种（共享一个 Portfolio：组合/相关组/熔断跨品种生效）
    # ================================================================== #
    def run_multi(self, data: Dict[str, pd.DataFrame],
                  instruments: Dict[str, InstrumentSpec]) -> Dict[str, BacktestResult]:
        """逐品种串行跑、共享 Portfolio。注：Phase 1 为简化，按品种顺序执行（非跨品种
        同一时间轴交错）；组合风险约束通过共享 Portfolio 的在场持仓生效。"""
        pf = Portfolio(self.cfg)
        results: Dict[str, BacktestResult] = {}
        for sym, df in data.items():
            results[sym] = self.run(df, instruments[sym], portfolio=pf)
        return results

    # ------------------------------------------------------------------ #
    # 无前视 TradeContext
    # ------------------------------------------------------------------ #
    def _context(self, instrument, ts, price, atr_v, m5l, m5h, h1l, h1h, e_m5, e_h1,
                 e_slow=float("nan")) -> TradeContext:
        # 性能：D1 流动性仅在 *开仓* 时需要（hybrid/liquidity TP），逐根管理(BE/追踪)不用它。
        # 故此处不再逐根扫描 D1 levels（O(n) per bar）；改为 _open_from_signal 进场时即时计算。
        return TradeContext(
            atr=atr_v,
            m5_swing_low=_nan_to_none(m5l), m5_swing_high=_nan_to_none(m5h),
            h1_swing_low=_nan_to_none(h1l), h1_swing_high=_nan_to_none(h1h),
            ema55_m5=_nan_to_none(e_m5), ema55_h1=_nan_to_none(e_h1),
            ema_slow_m5=_nan_to_none(e_slow),
        )

    # ------------------------------------------------------------------ #
    # 持仓管理（先 SL 再 TP，否则更新 BE/追踪/TP）
    # ------------------------------------------------------------------ #
    def _manage_open(self, pf, instrument, ts, i, o, h, l, c, ctx: TradeContext) -> None:
        mode = self.cfg.exit.exit_mode
        for pos in list(pf.open_positions):
            if pos.symbol != instrument.symbol:
                continue
            pos.update_excursion(h, l)

            # ============================================================ #
            # V2 出场族（统一执行顺序，逐根 ITF K线）：
            #   ① 盘中查 SL(结构追踪/初始) 是否触及 → 触及即出（trail_stop/stop）；
            #   ② 收盘查 ITF EMA 反向并列（仅含 EMA 的模式）→ 收盘出场（ema_cross）；
            #   ③ 用本根 *已确认* 摆动收紧追踪 SL（仅含 trail 的模式；只作用下一根，无前视）。
            # 三种模式：
            #   trail_only            —— ① + ③（纯结构追踪，price action 出场；**封板默认**）
            #   trail_plus_ema_cross  —— ① + ② + ③（追踪 ⊕ EMA 反向，谁先到）
            #   ema_cross_only        —— ① + ②（仅初始SL + EMA，不追踪；对照项）
            # ============================================================ #
            if mode in ("trail_only", "trail_plus_ema_cross", "ema_cross_only"):
                has_ema = mode in ("trail_plus_ema_cross", "ema_cross_only")
                has_trail = mode in ("trail_only", "trail_plus_ema_cross")
                # ① 盘中：追踪/初始结构止损（任意触及即出）
                fc = self.exec.resolve_stop(pos.direction, pos.sl_price, o, h, l)
                if fc.hit:
                    self._close(pf, instrument, pos, ts, fc.price, self.tm.v2_stop_reason(pos))
                    continue
                # ② 收盘：ITF EMA55/EMA144 反向并列 → 以收盘价出场
                if has_ema and self.tm.ema_reverse_cross(pos, ctx):
                    self._close(pf, instrument, pos, ts, c, "ema_cross")
                    continue
                # ③ 用本根已确认摆动收紧追踪
                if has_trail:
                    self.tm.trail_v2(pos, ctx, instrument)
                continue

            # ---------------------- V1 默认路径 ---------------------- #
            # SL
            fc = self.exec.resolve_stop(pos.direction, pos.sl_price, o, h, l)
            if fc.hit:
                reason = self.tm.stop_exit_reason(pos)
                self._close(pf, instrument, pos, ts, fc.price, reason)
                continue
            # TP
            if pos.tp_price is not None:
                ftp = self.exec.resolve_tp(pos.direction, pos.tp_price, o, h, l)
                if ftp.hit:
                    self._close(pf, instrument, pos, ts, ftp.price, "tp")
                    continue
            # 更新 BE / 追踪 / TP
            self.tm.manage(pos, ctx, instrument)

    # ------------------------------------------------------------------ #
    # 限价挂单
    # ------------------------------------------------------------------ #
    def _process_pending(self, pf, pending: List[PendingOrder], ts, i, o, h, l,
                         ctx: TradeContext) -> None:
        ttl = self.cfg.execution.limit_order_ttl_ltf_bars
        still: List[PendingOrder] = []
        for po in pending:
            inst = po.instrument
            # 一品种一持仓（可配置）：默认有持仓即撤未成交挂单
            if (not self.cfg.risk.allow_multiple_positions_per_instrument
                    and pf.has_open(inst.symbol)):
                continue
            fc = self.exec.resolve_limit_entry(po.signal.direction, po.limit_price, o, h, l)
            if fc.hit:
                self._open_from_signal(pf, inst, po.signal, ts, i, fc.price, ctx)
            elif i - po.place_index <= ttl:
                still.append(po)               # 仍在有效期
            # 超 TTL → 丢弃（踏空）
        pending[:] = still

    # ------------------------------------------------------------------ #
    # POI 生命周期 + 触发
    # ------------------------------------------------------------------ #
    def _process_pois(self, pf, pending, live_pois: List[POI], ltf, instrument,
                      bias, ts, i, bar_h, bar_l, bar_c, atr_v, itf_min, ltf_min, ctx, meta) -> None:
        tol = self.cfg.poi.poi_pierce_tol_atr * (atr_v if not np.isnan(atr_v) else 0.0)
        survivors: List[POI] = []
        for poi in live_pois:
            if poi.state in (POIState.CONSUMED, POIState.EXPIRED):
                continue

            # WAITING：结构性失效(收盘穿越) / 安全上限回收 / 刺入转监控
            if poi.state == POIState.WAITING:
                # 问题2：结构性失效 —— 收盘穿越 POI 区即作废（多头收盘跌破下沿 / 空头升破上沿）
                if self.cfg.poi.poi_invalidate_on_close_through and (
                    (poi.direction == "long" and bar_c < poi.zone_low) or
                    (poi.direction == "short" and bar_c > poi.zone_high)
                ):
                    poi.state = POIState.EXPIRED
                    continue
                # 防无限累积安全上限（非策略过滤器）：始终未刺入也未穿越时才回收
                age_itf = (ts - poi.created_ts).total_seconds() / 60.0 / itf_min
                if age_itf > self.cfg.poi.poi_max_age_itf_bars:
                    poi.state = POIState.EXPIRED
                    continue
                if bias == poi.direction and poi.is_pierced(bar_h, bar_l, tol):
                    poi.state = POIState.MONITORING
                    poi.pierce_ts = ts
                    poi.meta["monitor_start"] = i
                    poi.meta["candidates"] = self._poi_candidates(ltf, poi, i)
                    meta["n_pierced"] += 1
                    meta["n_candidates"] += len(poi.meta["candidates"])

            # MONITORING：窗口内检查 M5 MSS 触发（含与刺入同根的情形）
            if poi.state == POIState.MONITORING:
                if i - poi.meta["monitor_start"] > self.cfg.signal.monitor_window_ltf_bars:
                    poi.state = POIState.EXPIRED
                    continue
                fired = [s for s in poi.meta["candidates"] if s.trigger_index == i]
                if fired and bias == poi.direction:
                    self._try_enter(pf, pending, instrument, fired[0], ts, i, ctx, meta)
                    if pf.has_open(instrument.symbol) or any(
                        p.signal.poi is poi for p in pending):
                        poi.state = POIState.CONSUMED
                        continue

            survivors.append(poi)

        live_pois[:] = survivors

    def _poi_candidates(self, ltf, poi: POI, i: int) -> List[Signal]:
        """刺入时在 **有界近端切片** 上扫描该 POI 的 M5 MSS 触发（含 poi_zone 门槛），
        把相对下标偏移回绝对下标，过滤到 [i, i+window] 窗口。

        有界上下文（warmup 根历史）兼顾性能与"刺入后只关注近端结构"的实盘语义；
        切片保留原始时间索引，故 trigger_ts / 成交价均为绝对正确，仅 trigger_index 需偏移。"""
        window = self.cfg.signal.monitor_window_ltf_bars
        warmup = self.cfg.signal.ltf_context_bars   # 可配置（原硬编码 300）
        s0 = max(0, i - warmup)
        s1 = min(len(ltf), i + window + 1)
        sub = ltf.iloc[s0:s1]
        sigs = self.sig_engine.scan(sub, poi.direction, poi)
        out = []
        for s in sigs:
            abs_idx = s0 + s.trigger_index
            if i <= abs_idx <= i + window:
                s.trigger_index = abs_idx
                s.symbol = None
                out.append(s)
        return out

    # ------------------------------------------------------------------ #
    # V2 改动一：Donchian/海龟式客观突破进场（替换主观形态进场）
    # ------------------------------------------------------------------ #
    def _breakout_entry(self, pf, pending, instrument, bias, ts, i,
                        close, dhi, dlo, atr_v, adx_v, ctx, meta) -> None:
        """顺 HTF 方向的客观突破：收盘价突破过去 N 根(已收盘, 不含当前)的最高/最低 → 进场。

        防前视：dhi/dlo 由 rolling(N).shift(1) 生成，只含 [i-N, i-1] 的已收盘 K 线。
        初始 SL：默认 ATR（海龟 entry∓k×ATR）；可选结构止损。出场沿用 V2 追踪+EMA 框架。
        """
        sp = self.cfg.signal
        if bias is None or np.isnan(atr_v):
            return
        # 一品种一持仓：在场则跳过（突破在持仓期间不另开；漏斗只计可执行突破）
        if (not self.cfg.risk.allow_multiple_positions_per_instrument
                and pf.has_open(instrument.symbol)):
            return
        long_break = (bias == "long") and (not np.isnan(dhi)) and (close > dhi)
        short_break = (bias == "short") and (not np.isnan(dlo)) and (close < dlo)
        if not (long_break or short_break):
            return
        direction = "long" if long_break else "short"
        meta["n_breakout_raw"] += 1
        # 改动三：ADX regime 过滤（客观惯例阈值；默认关）
        if sp.enable_adx_filter:
            if np.isnan(adx_v) or adx_v < sp.adx_threshold:
                meta["n_adx_blocked"] += 1
                return
        meta["n_breakout_signals"] += 1
        # 初始 SL
        if sp.breakout_sl_mode == "structural":
            sw = ctx.m5_swing_low if direction == "long" else ctx.m5_swing_high
            if sw is None:
                return
            buf = sp.atr_buffer * atr_v
            sl = (sw - buf) if direction == "long" else (sw + buf)
        else:  # "atr"（海龟默认）
            k = sp.atr_stop_mult * atr_v
            sl = (close - k) if direction == "long" else (close + k)
        if abs(close - sl) <= 0:
            return
        sig = Signal(
            direction=direction, poi=None, mss=None, trigger_index=i, trigger_ts=ts,
            entry_mode=EntryMode.MARKET_ON_FVG, entry_ref_price=close, is_pending=False,
            sl_price=sl, fvg_zone=(float("nan"), float("nan")),
            risk_distance=abs(close - sl), ext_be=float("nan"), ext_tp=float("nan"),
            atr_at_trigger=atr_v,
            reason=f"donchian{sp.donchian_period}_{direction}_break",
        )
        self._try_enter(pf, pending, instrument, sig, ts, i, ctx, meta)

    # ------------------------------------------------------------------ #
    # 进场：过滤 → 风控 → 市价/限价
    # ------------------------------------------------------------------ #
    def _try_enter(self, pf, pending, instrument, signal: Signal, ts, i, ctx, meta) -> None:
        meta["n_signals"] += 1
        # 一品种一持仓（可配置）：默认有持仓即不再开新仓
        if (not self.cfg.risk.allow_multiple_positions_per_instrument
                and pf.has_open(instrument.symbol)):
            return
        spread = model_spread_pips(instrument, ts, self.cfg)
        fr = self.filters.check(instrument, ts, spread)
        if not fr.passed:
            meta["n_filtered"] += 1
            return
        if signal.is_pending:   # 限价挂单
            pending.append(PendingOrder(signal, instrument, i, signal.entry_ref_price))
            return
        # 市价：当根成交
        self._open_from_signal(pf, instrument, signal, ts, i, signal.entry_ref_price, ctx, meta)

    def _open_from_signal(self, pf, instrument, signal: Signal, ts, i, ref_price,
                          ctx: Optional[TradeContext], meta=None) -> None:
        entry_price = self.exec.entry_fill(ref_price, signal.direction, instrument, ts)
        risk_distance = abs(entry_price - signal.sl_price)
        if risk_distance <= 0:
            return
        sized_signal = _with_risk_distance(signal, risk_distance)
        decision = self.risk.size(sized_signal, instrument, pf)
        if not decision.accepted:
            if meta is not None:
                meta["n_risk_reject"] += 1
            return
        lots = decision.lots
        pos = Position(
            symbol=instrument.symbol, direction=signal.direction, entry_ts=ts,
            entry_index=i, entry_price=entry_price, lots=lots,
            sl_price=signal.sl_price, initial_sl_price=signal.sl_price,
            risk_distance=risk_distance, risk_money=decision.risk_money,
            money_per_point=instrument.money_per_price_unit_per_lot,
            ext_be=signal.ext_be, ext_tp=signal.ext_tp,
            group=pf.group_of(instrument.symbol),
            entry_reason=signal.reason,
            poi_zone=(signal.poi.zone if signal.poi is not None else None),
            commission=self.exec.commission_per_side(instrument, lots),
            spread_cost=self.exec.spread_cost_money(instrument, ts, lots),
        )
        pos.update_excursion(entry_price, entry_price)
        if ctx is not None:
            # 进场时即时计算 D1 流动性（仅此一次）。用 ref_price(=进场K线收盘) 与原"逐根用 c[i]"
            # 口径完全一致（市价模式 ref_price=c[break_index]），保证结果与优化前 bit-一致。
            import dataclasses as _dc
            ctx_tp = _dc.replace(
                ctx,
                liquidity_long=_nearest_above(self._d1_high, ts, ref_price),
                liquidity_short=_nearest_below(self._d1_low, ts, ref_price),
            )
            pos.tp_price = self.tm.compute_tp(pos, ctx_tp)
        else:
            pos.tp_price = signal.ext_tp if self.cfg.exit.tp_mode.value != "liquidity_only" else None
        pf.register_open(pos)

    # ------------------------------------------------------------------ #
    # 平仓
    # ------------------------------------------------------------------ #
    def _close(self, pf, instrument, pos: Position, ts, raw_exit_price, reason) -> None:
        exit_price = self.exec.exit_fill(raw_exit_price, pos.direction, instrument, ts)
        pos.commission += self.exec.commission_per_side(instrument, pos.lots)
        pos.spread_cost += self.exec.spread_cost_money(instrument, ts, pos.lots)
        swap, nights = self.exec.swap_cost(instrument, pos.lots, pos.direction, pos.entry_ts, ts)
        pos.swap += swap
        trade = ClosedTrade.from_position(pos, ts, exit_price, reason, nights)
        pf.register_close(trade, pos)

    def _close_all(self, pf, instrument, ts, i, c, reason) -> None:
        for pos in list(pf.open_positions):
            if pos.symbol == instrument.symbol:
                pos.update_excursion(c, c)
                self._close(pf, instrument, pos, ts, c, reason)


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _nan_to_none(x):
    return None if (x is None or (isinstance(x, float) and np.isnan(x))) else float(x)


def _nearest_above(levels: List[Tuple[pd.Timestamp, float]], ts, price) -> Optional[float]:
    best = None
    for cts, p in levels:
        if cts > ts:
            break
        if p > price and (best is None or p < best):
            best = p
    return best


def _nearest_below(levels: List[Tuple[pd.Timestamp, float]], ts, price) -> Optional[float]:
    best = None
    for cts, p in levels:
        if cts > ts:
            break
        if p < price and (best is None or p > best):
            best = p
    return best


def _with_risk_distance(signal: Signal, risk_distance: float) -> Signal:
    import dataclasses
    return dataclasses.replace(signal, risk_distance=risk_distance)


def trades_to_frame(trades: List[ClosedTrade]) -> pd.DataFrame:
    cols = ["symbol", "direction", "entry_ts", "exit_ts", "entry_price", "exit_price",
            "lots", "entry_reason", "exit_reason", "initial_sl_price", "final_sl_price",
            "poi_zone_low", "poi_zone_high", "initial_risk_money", "realized_pnl",
            "realized_r", "mae_price", "mfe_price", "mae_r", "mfe_r",
            "commission", "swap", "spread_cost", "nights"]
    if not trades:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame([{k: getattr(t, k) for k in cols} for t in trades])
