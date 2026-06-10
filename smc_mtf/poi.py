"""
poi.py —— §6.3 POIEngine：H1 兴趣区（OB / Breaker / FVG + Fib + 汇聚打分 + 缓解追踪）
======================================================================================
流程（沿 HTF 方向，在 ITF=H1 上）：
  1. 取 StructureAnalyzer 的 **BOS** → impulse 腿（Fib 0–1 锚）。
  2. 深度回撤区 = 腿的 0.618–0.786（OTE，多头折价 / 空头溢价）。
  3. PD Array：
       - **OB**：impulse 启动前最后一根反向收盘K线（多头=阴线），区间默认 [open, low]
         （ob_use_wick=True → [high, low]）。
       - **Breaker**：被反向 BOS 转化的失败 OB（标准定义；这里取被突破前高/低处的
         反向 OB，price 已收盘穿越 → 翻转为顺势 PD Array）。
       - **FVG**：复用 smc_structure.detect_fvgs（H1，3根位移缺口）。
  4. **未缓解 (unmitigated)** 追踪：形成后价格尚未回到其区间 → 只用未缓解的 PD Array。
  5. **汇聚量化**：深度Fib区与某未缓解 PD Array 满足
       重叠 ≥ confluence_overlap_pct  *或*  中点间距 ≤ confluence_atr_dist×ATR。
     score = min(3, 1[深度Fib] + 命中的不同 PD 种类数)；要求 ≥ min_confluence_score。
  6. POI 成立 → "等待狙击" 状态；**绝不左侧挂单**，等价格刺入后于 LTF 监控（见 SignalEngine）。

无前视：每个 POI 携带 created_index = 腿末端摆动确认时刻；引擎只在 bar >= created_index
使用它。缓解状态按 (formed, created] 窗口在 created 时刻评估。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

import smc_structure  # 复用层：detect_fvgs

from .config import StrategyConfig
from .fib import FibLeg
from .indicators import IndicatorEngine
from .structure import BOSEvent, StructureAnalyzer


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
class PDArrayKind(str, Enum):
    OB = "ob"
    BREAKER = "breaker"
    FVG = "fvg"


class POIState(str, Enum):
    WAITING = "waiting"        # 已成立，等价格刺入深度回撤区
    MONITORING = "monitoring"  # 价格已刺入，正在 LTF 监控 MSS 触发
    CONSUMED = "consumed"      # 已产出进场信号
    EXPIRED = "expired"        # 超时未刺入 / 未触发，作废


@dataclass
class PDArray:
    kind: PDArrayKind
    direction: str
    upper: float
    lower: float
    formed_index: int
    mitigated: bool = False

    @property
    def midpoint(self) -> float:
        return (self.upper + self.lower) / 2.0

    @property
    def zone(self) -> Tuple[float, float]:
        return (self.lower, self.upper)


@dataclass
class POI:
    direction: str
    leg: FibLeg
    zone: Tuple[float, float]          # 深度回撤(OTE)价带 —— 刺入/监控用
    created_index: int                 # 无前视使用门槛（腿末端确认时刻）
    created_ts: pd.Timestamp
    origin_index: int
    confluence_score: int
    factors: List[PDArray]
    ext_be: float                      # 1.618 延伸（保本锚点之一，也是 TP 参考）
    ext_tp: float                      # 4.236 延伸（核心止盈）
    ext_tp_mid: float = 0.0            # 2.618 延伸（中段 TP 参考；修正4 补齐）
    # ---- 生命周期（由 Backtester 驱动）---- #
    state: POIState = POIState.WAITING
    pierce_ts: Optional[pd.Timestamp] = None
    expire_ts: Optional[pd.Timestamp] = None
    meta: dict = field(default_factory=dict)

    @property
    def zone_low(self) -> float:
        return self.zone[0]

    @property
    def zone_high(self) -> float:
        return self.zone[1]

    def is_pierced(self, bar_high: float, bar_low: float, tol: float = 0.0) -> bool:
        """K 线区间是否触及深度回撤区（含容差 tol，价格意义上的放宽）。"""
        lo, hi = self.zone_low - tol, self.zone_high + tol
        return (bar_low <= hi) and (bar_high >= lo)


# --------------------------------------------------------------------------- #
# 引擎
# --------------------------------------------------------------------------- #
class POIEngine:
    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg
        self._sa = StructureAnalyzer(cfg)
        self._ind = IndicatorEngine(cfg)

    # ------------------------------------------------------------------ #
    # 主入口
    # ------------------------------------------------------------------ #
    def build_pois(
        self,
        df: pd.DataFrame,
        direction: str,
        atr: Optional[pd.Series] = None,
    ) -> List[POI]:
        """在 H1 df 上沿 direction 生成所有满足汇聚阈值的 POI（带 created_index 门槛）。"""
        if atr is None:
            atr = self._ind.atr(df, self.cfg.indicator.atr_period)
        n = len(df)
        bos_events = self._sa.detect_bos(df, direction)
        struct_cfg = self.cfg.to_structure_config()
        all_fvgs = [
            f for f in smc_structure.detect_fvgs(df, atr, struct_cfg)
            if f.direction.value == direction
        ]

        pois: List[POI] = []
        for ev in bos_events:
            created = ev.confirm_index
            if created >= n:
                continue  # 腿尚未在数据范围内确认
            atr_val = float(atr.iat[created]) if created < len(atr) else np.nan

            # 修正2：进场区 = 折价区 [min_retracement, 1.0]（不再锁死 0.618–0.786）。
            # 多头：retracement(1.0)=腿低, retracement(min_ret)=较浅折价上沿 → zone=[低, 上沿]。
            fib_zone = ev.leg.retracement_zone(self.cfg.poi.min_retracement, 1.0)

            arrays: List[PDArray] = []
            ob = self._find_ob(df, ev)
            if ob is not None:
                arrays.append(ob)
            breaker = self._find_breaker(df, ev)
            if breaker is not None:
                arrays.append(breaker)
            for f in all_fvgs:
                if ev.origin_index <= f.confirm_index <= created:  # 腿内 FVG
                    arrays.append(PDArray(PDArrayKind.FVG, direction,
                                          upper=f.upper, lower=f.lower,
                                          formed_index=f.confirm_index))

            # 缓解追踪：只保留 created 时刻仍未缓解的 PD Array
            for a in arrays:
                a.mitigated = self._is_mitigated(df, a, created)
            unmitigated = [a for a in arrays if not a.mitigated]

            score, contributing = self._confluence(fib_zone, unmitigated, atr_val)
            if score < self.cfg.poi.min_confluence_score:
                continue

            pois.append(POI(
                direction=direction,
                leg=ev.leg,
                zone=fib_zone,
                created_index=created,
                created_ts=df.index[created],
                origin_index=ev.origin_index,
                confluence_score=score,
                factors=contributing,
                ext_be=ev.leg.extension(self.cfg.poi.fib_ext_be),
                ext_tp=ev.leg.extension(self.cfg.poi.fib_ext_tp),
                ext_tp_mid=ev.leg.extension(self.cfg.poi.fib_ext_tp_mid),
            ))
        return pois

    # ------------------------------------------------------------------ #
    # PD Array：OB
    # ------------------------------------------------------------------ #
    def _find_ob(self, df: pd.DataFrame, ev: BOSEvent) -> Optional[PDArray]:
        """impulse 启动前最后一根反向收盘K线。多头=最后一根阴线，区间 [open, low]
        （ob_use_wick → [high, low]）；空头对称。"""
        o = df["open"].to_numpy(); h = df["high"].to_numpy()
        l = df["low"].to_numpy(); c = df["close"].to_numpy()
        use_wick = self.cfg.poi.ob_use_wick
        start = min(ev.origin_index, len(df) - 1)
        for j in range(start, -1, -1):
            if ev.direction == "long" and c[j] < o[j]:        # 阴线
                upper = float(h[j]) if use_wick else float(o[j])
                lower = float(l[j])
                return PDArray(PDArrayKind.OB, "long", upper, lower, j)
            if ev.direction == "short" and c[j] > o[j]:       # 阳线
                lower = float(l[j]) if use_wick else float(o[j])
                upper = float(h[j])
                return PDArray(PDArrayKind.OB, "short", upper, lower, j)
        return None

    # ------------------------------------------------------------------ #
    # PD Array：Breaker（被反向 BOS 转化的失败 OB，标准定义的务实实现）
    # ------------------------------------------------------------------ #
    def _find_breaker(self, df: pd.DataFrame, ev: BOSEvent) -> Optional[PDArray]:
        """被突破前高/前低附近的反向 OB —— 该供给/需求被本次 impulse 收盘穿越后翻转，
        成为顺势 PD Array。多头 breaker = 前高前最后一根阳线（失败的供给），翻转为需求。"""
        o = df["open"].to_numpy(); h = df["high"].to_numpy()
        l = df["low"].to_numpy(); c = df["close"].to_numpy()
        start = min(ev.broken_index, len(df) - 1)
        for j in range(start, -1, -1):
            if ev.direction == "long" and c[j] > o[j]:        # 前高处的阳线（失败供给上沿）
                # 翻转为需求区：取该 K 线实体 [open, close] 下沿到 low
                return PDArray(PDArrayKind.BREAKER, "long",
                               upper=float(max(o[j], c[j])), lower=float(l[j]), formed_index=j)
            if ev.direction == "short" and c[j] < o[j]:       # 前低处的阴线
                return PDArray(PDArrayKind.BREAKER, "short",
                               upper=float(h[j]), lower=float(min(o[j], c[j])), formed_index=j)
        return None

    # ------------------------------------------------------------------ #
    # 缓解追踪
    # ------------------------------------------------------------------ #
    @staticmethod
    def _is_mitigated(df: pd.DataFrame, a: PDArray, upto_index: int) -> bool:
        """形成后到 upto_index（含）之间，是否有K线区间回到该 PD Array 区间内。"""
        lo_i = a.formed_index + 1
        hi_i = min(upto_index, len(df) - 1)
        if lo_i > hi_i:
            return False
        seg = df.iloc[lo_i:hi_i + 1]
        inter = (seg["low"].to_numpy() <= a.upper) & (seg["high"].to_numpy() >= a.lower)
        return bool(inter.any())

    # ------------------------------------------------------------------ #
    # 汇聚量化
    # ------------------------------------------------------------------ #
    def _confluence(
        self,
        fib_zone: Tuple[float, float],
        arrays: List[PDArray],
        atr_val: float,
    ) -> Tuple[int, List[PDArray]]:
        fmid = (fib_zone[0] + fib_zone[1]) / 2.0
        dist_thresh = self.cfg.poi.confluence_atr_dist * atr_val if not np.isnan(atr_val) else None
        kinds: set = set()
        contributing: List[PDArray] = []
        for a in arrays:
            overlap = zone_overlap_pct(fib_zone, a.zone)
            near = (dist_thresh is not None) and (abs(fmid - a.midpoint) <= dist_thresh)
            if overlap >= self.cfg.poi.confluence_overlap_pct or near:
                kinds.add(a.kind)
                contributing.append(a)
        score = min(3, 1 + len(kinds))  # 1 = 深度 Fib 本身
        return score, contributing


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def zone_overlap_pct(z1: Tuple[float, float], z2: Tuple[float, float]) -> float:
    """两价带重叠长度 / 较窄者宽度。无重叠→0；零宽度→0。"""
    lo1, hi1 = min(z1), max(z1)
    lo2, hi2 = min(z2), max(z2)
    inter = max(0.0, min(hi1, hi2) - max(lo1, lo2))
    w = min(hi1 - lo1, hi2 - lo2)
    if w <= 0:
        return 0.0
    return inter / w
