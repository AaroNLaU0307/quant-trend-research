"""
smc_structure.py

M5 进场触发识别层：FVG(强制门槛) + 结构方向确认(MSS 或 CB/DB 二选一)
======================================================================
本模块是 SMC / MTF 趋势跟踪系统的"灵魂"层：在更高级别 (HTF/ITF) 的方向偏置
与兴趣区 (POI) 成立的前提下，于执行级别 (M5) 精确识别进场触发。

【v2 逻辑修正（作者最新交易思路）】
  进场触发的硬性必要条件 **只有一个**：必须存在合格 FVG（fvg_min_atr_mult + 位移定义）。
  方向确认改为"满足其一即可"：
        SMC 的 M5 MSS/CHoCH 成立  【或】  TK 式 CB/DB 突破成立。
  即： **触发 = FVG(必须) AND (MSS OR CB_DB)**。
  - require_fvg            : 固定 True（FVG 为唯一强制门槛）。
  - structure_confirm_mode : "any"(默认, MSS 或 CB/DB 任一) / "mss_only" / "cbdb_only"(供 ablation)。
  - require_fvg_from_breaking_displacement : 默认放宽为 False（不再要求"造 FVG 的位移K线"
        必须就是引发突破的那一根）；改用 fvg_assoc_window 作宽松关联窗口。

它只负责"形态识别 / 信号标记"，不含下单、风控、手数计算（那些属于执行/风控层）。

无重绘 / 无前视 (No look-ahead, no repaint) —— **底线，绝不放宽**：
  - 摆动点 (swing) 需左右各 N 根已收盘K线确认；一经确认不再变动。
  - FVG 与位移在"第三根K线"收盘确认。
  - MSS 在收盘价突破参考结构那根K线收盘确认。
  - CB/DB 同样 **以收盘价为准、绝不引用未来K线**（IB 取过去窗口极值，突破取收盘）。
  所有判定只使用"截至当前已收盘"的数据。放宽的只是"过滤强度"，绝非"防前视"。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# 枚举与配置
# --------------------------------------------------------------------------- #
class Direction(str, Enum):
    LONG = "long"
    SHORT = "short"


@dataclass
class StructureConfig:
    """所有形态识别阈值集中于此——这些就是需要确认的'决策点'。"""

    # 摆动点：左右各需 swing_lookback 根更低(更高)的K线来确认(分形强度)
    swing_lookback: int = 2

    # ATR（用于把'位移'与'FVG尺寸'标准化，避免不同品种写死点数）
    atr_period: int = 14

    # 位移K线 (Displacement)：区间 >= disp_atr_mult * ATR 且 实体/区间 >= disp_body_ratio
    disp_atr_mult: float = 1.5
    disp_body_ratio: float = 0.50

    # FVG 最小尺寸 >= fvg_min_atr_mult * ATR（过滤掉微小的、无意义的缺口）
    fvg_min_atr_mult: float = 0.10

    # ---- v2：FVG 为唯一强制门槛；结构确认二选一 ---- #
    require_fvg: bool = True                  # 固定 True：FVG 是进场的硬性必要条件
    structure_confirm_mode: str = "any"       # "any" | "mss_only" | "cbdb_only"

    # 严格 SMC（最严）：要求"制造 FVG 的位移K线"就是引发本次突破的那一根。
    # v2 默认放宽为 False —— 与硬绑定解耦，避免合成/真实数据上触发恒为 0。
    require_fvg_from_breaking_displacement: bool = False
    # 严格模式下，在突破K线处向前回看多少根寻找 displacement+FVG
    breaking_lookback: int = 3
    # 宽松模式（默认）下，允许关联"突破前 fvg_assoc_window 根内已确认"的同向 FVG
    fvg_assoc_window: int = 12

    # ---- TK 式 CB/DB 参数 ---- #
    cbdb_lookback: int = 12                   # IB 极值的回看窗口（根）
    cbdb_dominant_min: int = 3                # IB 被 >= 该根数才突破 → DB（直接入场）


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class SwingPoint:
    index: int
    timestamp: pd.Timestamp
    price: float
    kind: str  # "high" 或 "low"


@dataclass
class FVG:
    direction: Direction
    disp_index: int       # 位移(中间)K线下标
    confirm_index: int    # 第三根K线下标（FVG 在此根收盘确认）
    upper: float          # 入场区间上沿
    lower: float          # 入场区间下沿  -> 区间 = [lower, upper]

    @property
    def size(self) -> float:
        return self.upper - self.lower

    @property
    def midpoint(self) -> float:  # 50% 入场常用
        return (self.upper + self.lower) / 2.0


@dataclass
class MSSEvent:
    """统一的进场触发事件（结构确认 = MSS 或 CB/DB；附带强制 FVG）。"""
    direction: Direction
    break_index: int            # 收盘突破参考结构的那根K线
    break_timestamp: pd.Timestamp
    broken_level: float         # 被突破的参考位（摆动高/低 或 CB/DB 点位）
    protective_swing: float     # 反向保护位（多头=结构低点）；风控层加 ATR 缓冲做 SL
    fvg: Optional["FVG"]        # 执行级别入场兴趣区（require_fvg=True 时必非空）
    displacement_index: int
    kind: str = "mss"           # "mss" | "cb" | "db" —— 哪种结构确认触发


@dataclass
class CBDBEvent:
    """TK 式 CB/DB 结构突破（独立于 FVG；收盘为准、防前视）。"""
    direction: Direction
    break_index: int
    break_timestamp: pd.Timestamp
    broken_level: float         # 被收盘突破的点位（CB=左侧突破口高/低；DB=IB实体位）
    protective_swing: float     # IB 极值（多头=IB低 / 空头=IB高）
    kind: str                   # "cb" | "db"
    ib_index: int               # Initial Break 极值K线下标


# --------------------------------------------------------------------------- #
# 基础计算
# --------------------------------------------------------------------------- #
def compute_atr(df: pd.DataFrame, period: int) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def detect_swings(df: pd.DataFrame, lookback: int) -> Tuple[List[SwingPoint], List[SwingPoint]]:
    """分形摆动点。一根K线为摆动高 = 其 high 是 [i-L, i+L] 窗口内的唯一最大值。
    左右各需 L 根确认 -> 该点直到第 i+L 根收盘后才'可知'（在扫描中据此防前视）。"""
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    ts = df.index
    n = len(df)
    swing_highs: List[SwingPoint] = []
    swing_lows: List[SwingPoint] = []
    for i in range(lookback, n - lookback):
        wh = highs[i - lookback: i + lookback + 1]
        wl = lows[i - lookback: i + lookback + 1]
        if highs[i] == wh.max() and (wh == highs[i]).sum() == 1:
            swing_highs.append(SwingPoint(i, ts[i], float(highs[i]), "high"))
        if lows[i] == wl.min() and (wl == lows[i]).sum() == 1:
            swing_lows.append(SwingPoint(i, ts[i], float(lows[i]), "low"))
    return swing_highs, swing_lows


def _is_displacement(df: pd.DataFrame, c: int, atr: pd.Series, cfg: StructureConfig) -> bool:
    """逐根版（保留以兼容外部调用）；内部 detect_fvgs 走 numpy 数组版以避免 pandas .iat 开销。"""
    return _disp_arr(df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(),
                     df["close"].to_numpy(), atr.to_numpy(), c, cfg)


def _disp_arr(o, h, l, cl, atr_a, c: int, cfg: StructureConfig) -> bool:
    a = atr_a[c]
    if np.isnan(a) or a <= 0:
        return False
    rng = h[c] - l[c]
    if rng <= 0:
        return False
    body = abs(cl[c] - o[c])
    return (rng >= cfg.disp_atr_mult * a) and (body / rng >= cfg.disp_body_ratio)


def detect_fvgs(df: pd.DataFrame, atr: pd.Series, cfg: StructureConfig) -> List[FVG]:
    """3根K线 FVG，且中间(位移)K线必须满足 displacement 条件、缺口尺寸达标。
    看涨: low[c+1] > high[c-1] ；看跌: high[c+1] < low[c-1]。c 为中间(位移)K线。
    （全 numpy 标量访问，避免 pandas .iat 的逐根开销——纯性能，逻辑不变。）"""
    o = df["open"].to_numpy(); highs = df["high"].to_numpy()
    lows = df["low"].to_numpy(); cl = df["close"].to_numpy()
    atr_a = atr.to_numpy()
    n = len(df)
    fvgs: List[FVG] = []
    for c in range(1, n - 1):
        a = atr_a[c]
        if np.isnan(a):
            continue
        # 看涨 FVG
        if lows[c + 1] > highs[c - 1]:
            size = lows[c + 1] - highs[c - 1]
            if size >= cfg.fvg_min_atr_mult * a and _disp_arr(o, highs, lows, cl, atr_a, c, cfg):
                fvgs.append(FVG(Direction.LONG, c, c + 1,
                                upper=float(lows[c + 1]), lower=float(highs[c - 1])))
        # 看跌 FVG
        if highs[c + 1] < lows[c - 1]:
            size = lows[c - 1] - highs[c + 1]
            if size >= cfg.fvg_min_atr_mult * a and _disp_arr(o, highs, lows, cl, atr_a, c, cfg):
                fvgs.append(FVG(Direction.SHORT, c, c + 1,
                                upper=float(lows[c - 1]), lower=float(highs[c + 1])))
    return fvgs


def _latest_confirmed_swing(swings: List[SwingPoint], i: int, lookback: int) -> Optional[SwingPoint]:
    """返回截至第 i 根'已确认且形成于 i 之前'的最近摆动点（防前视核心）。"""
    res: Optional[SwingPoint] = None
    for s in swings:
        if s.index < i and s.index + lookback <= i:
            res = s
        elif s.index >= i:
            break
    return res


def _in_zone(price: float, zone: Tuple[float, float]) -> bool:
    lo, hi = min(zone), max(zone)
    return lo <= price <= hi


# --------------------------------------------------------------------------- #
# 结构确认 1：纯 MSS（收盘突破最近已确认摆动极值）—— 不含 FVG
# --------------------------------------------------------------------------- #
def _mss_structural_breaks(
    direction: Direction, cfg: StructureConfig,
    swing_highs: List[SwingPoint], swing_lows: List[SwingPoint],
    closes: np.ndarray, atr: pd.Series, n: int,
) -> List[Tuple[int, float, float, str]]:
    """返回 (break_index, broken_level, protective_price, kind='mss') 列表。
    保留原始防前视：仅用 _latest_confirmed_swing；首次收盘突破；按 ref 去重。"""
    L = cfg.swing_lookback
    out: List[Tuple[int, float, float, str]] = []
    last_ref = -1
    for i in range(1, n):
        if np.isnan(atr.iat[i]):
            continue
        if direction == Direction.LONG:
            ref = _latest_confirmed_swing(swing_highs, i, L)
            if ref is None or ref.index == last_ref:
                continue
            if closes[i] > ref.price and closes[i - 1] <= ref.price:
                prot = _latest_confirmed_swing(swing_lows, i, L)
                if prot is None:
                    continue
                out.append((i, ref.price, prot.price, "mss"))
                last_ref = ref.index
        else:
            ref = _latest_confirmed_swing(swing_lows, i, L)
            if ref is None or ref.index == last_ref:
                continue
            if closes[i] < ref.price and closes[i - 1] >= ref.price:
                prot = _latest_confirmed_swing(swing_highs, i, L)
                if prot is None:
                    continue
                out.append((i, ref.price, prot.price, "mss"))
                last_ref = ref.index
    return out


# --------------------------------------------------------------------------- #
# 结构确认 2：TK 式 CB/DB（收盘为准、防前视）
# --------------------------------------------------------------------------- #
def detect_cbdb_events(
    df: pd.DataFrame,
    direction: str,
    cfg: Optional[StructureConfig] = None,
) -> List[CBDBEvent]:
    """TK 式 CB/DB 结构突破检测（与 MSS 并列，二者取 OR）。

    **IB 锚定**：IB = **最近一个已确认摆动点**（多头=已确认摆动低 / 空头=已确认摆动高，
    复用 detect_swings + _latest_confirmed_swing，右侧确认K线已收盘）。**有效性仅由"是否
    为已确认摆动点 + 右侧已确认"决定，不附加任何收盘位置过滤。**
    IB 区域上沿/下沿 = 该摆动K线实体边（多头 max(open,close)，空头 min(open,close)）；
    保护位 = 摆动极值（多头=摆动低，空头=摆动高）。

    定义（多头，空头对称；一律以 **收盘价** 为准，不看影线极值）：
      · DB(Dominant Break)：IB 实体上沿被 **首次** 收盘突破，且发生在距 IB **>= cbdb_dominant_min 根**
        之后（gap = 当前K线到 IB 那根的距离）→ 形成 DB，可直接作为入场信号。
      · CB(Candle Break)：IB 确认后向 **左** 找最近、**不同点位** 的突破口（其 high 高于 IB 实体上沿），
        收盘突破该 CB 点位即成立；CB 不与 IB 同K线/同点位。

    无前视：IB 由已确认摆动点锚定（index+lookback<=i 才可见）；突破用 close[i]/close[i-1]；
    CB 点位取自 IB **左侧** 已收盘K线。全部仅依赖下标 <= i 的数据。
    """
    cfg = cfg or StructureConfig()
    d = Direction(direction)
    o = df["open"].to_numpy(); h = df["high"].to_numpy()
    l = df["low"].to_numpy(); c = df["close"].to_numpy()
    ts = df.index
    n = len(df)
    L = cfg.swing_lookback
    W = cfg.cbdb_lookback
    DBmin = cfg.cbdb_dominant_min
    swing_highs, swing_lows = detect_swings(df, L)

    events: List[CBDBEvent] = []
    cur_e = -1                 # 当前 IB 摆动点下标
    cur_broken = False         # IB 实体边是否已被收盘突破过（用于 DB 的"首次"约束）
    cur_emitted = False        # 当前 IB 是否已发信号（去重）
    level = ib_ext = float("nan")
    cb_level: Optional[float] = None

    for i in range(1, n):
        ib = (_latest_confirmed_swing(swing_lows, i, L) if d == Direction.LONG
              else _latest_confirmed_swing(swing_highs, i, L))
        if ib is None:
            continue
        e = ib.index
        if e != cur_e:
            # 切到"最近已确认摆动点"作为新 IB → 重算区域、保护位、左侧突破口
            # IB 有效性 = 仅"已确认摆动点 + 右侧确认K线已收盘"（_latest_confirmed_swing 保证），
            # 不再附加任何收盘位置过滤。
            cur_e = e; cur_broken = False; cur_emitted = False
            cb_level = None
            if d == Direction.LONG:
                level = float(max(o[e], c[e]))          # IB 实体上沿（DB 突破位）
                ib_ext = float(ib.price)                # 摆动低（保护位）
                for j in range(e - 1, max(-1, e - 1 - W), -1):
                    if h[j] > level:
                        cb_level = float(h[j]); break    # 左侧突破口
            else:
                level = float(min(o[e], c[e]))          # IB 实体下沿
                ib_ext = float(ib.price)                # 摆动高（保护位）
                for j in range(e - 1, max(-1, e - 1 - W), -1):
                    if l[j] < level:
                        cb_level = float(l[j]); break

        if cur_emitted:
            continue

        if d == Direction.LONG:
            # DB：实体上沿"首次"收盘突破，且 gap>=DBmin
            if c[i] > level and c[i - 1] <= level:
                if not cur_broken:
                    cur_broken = True
                    if (i - e) >= DBmin:
                        events.append(CBDBEvent(d, i, ts[i], level, ib_ext, "db", e))
                        cur_emitted = True
                        continue
            # CB：左侧突破口收盘突破（不同点位）
            if (cb_level is not None and cb_level != level
                    and c[i] > cb_level and c[i - 1] <= cb_level):
                events.append(CBDBEvent(d, i, ts[i], cb_level, ib_ext, "cb", e))
                cur_emitted = True
        else:
            if c[i] < level and c[i - 1] >= level:
                if not cur_broken:
                    cur_broken = True
                    if (i - e) >= DBmin:
                        events.append(CBDBEvent(d, i, ts[i], level, ib_ext, "db", e))
                        cur_emitted = True
                        continue
            if (cb_level is not None and cb_level != level
                    and c[i] < cb_level and c[i - 1] >= cb_level):
                events.append(CBDBEvent(d, i, ts[i], cb_level, ib_ext, "cb", e))
                cur_emitted = True

    return events


# --------------------------------------------------------------------------- #
# 统一进场触发：FVG(强制) AND (MSS OR CB/DB)
# --------------------------------------------------------------------------- #
def detect_mss_events(
    df: pd.DataFrame,
    direction: str,
    cfg: Optional[StructureConfig] = None,
    poi_zone: Optional[Tuple[float, float]] = None,
) -> List[MSSEvent]:
    """
    统一进场触发识别（v2）：

        触发 = 合格 FVG（require_fvg=True，硬门槛）  AND  ( MSS  OR  CB/DB )

    structure_confirm_mode 控制方向确认来源："any"(默认) / "mss_only" / "cbdb_only"。
    poi_zone 给定时，要求保护位落在该区内（价格已刺入 POI 后才在 M5 触发）。

    返回的 MSSEvent.kind ∈ {"mss","cb","db"} 标注哪种结构确认触发。
    """
    cfg = cfg or StructureConfig()
    d = Direction(direction)
    atr = compute_atr(df, cfg.atr_period)
    swing_highs, swing_lows = detect_swings(df, cfg.swing_lookback)
    fvgs = [f for f in detect_fvgs(df, atr, cfg) if f.direction == d]
    closes = df["close"].to_numpy()
    ts = df.index
    n = len(df)
    mode = cfg.structure_confirm_mode

    # 1) 结构方向确认（MSS 和/或 CB/DB）
    struct_breaks: List[Tuple[int, float, float, str]] = []
    if mode in ("any", "mss_only"):
        struct_breaks += _mss_structural_breaks(d, cfg, swing_highs, swing_lows, closes, atr, n)
    if mode in ("any", "cbdb_only"):
        for ev in detect_cbdb_events(df, direction, cfg):
            struct_breaks.append((ev.break_index, ev.broken_level, ev.protective_swing, ev.kind))
    # 按突破K线升序；同根优先 MSS
    struct_breaks.sort(key=lambda x: (x[0], 0 if x[3] == "mss" else 1))

    # 2) FVG 关联（硬门槛）：宽松默认 = 突破前 fvg_assoc_window 根内已确认的同向 FVG
    def assoc_fvg(i: int) -> Optional[FVG]:
        cand: Optional[FVG] = None
        for f in fvgs:
            if cfg.require_fvg_from_breaking_displacement:
                ok = (i - cfg.breaking_lookback) <= f.confirm_index <= i
            else:
                ok = (i - cfg.fvg_assoc_window) <= f.confirm_index <= i
            if ok:
                cand = f  # 列表有序 -> 自然保留最近的
        return cand

    # 3) 组装事件：FVG 硬门槛 + poi_zone 门槛 + 同根去重
    events: List[MSSEvent] = []
    seen: set = set()
    for (i, broken_level, prot_price, kind) in struct_breaks:
        if i in seen or i >= n or np.isnan(atr.iat[i]):
            continue
        fvg = assoc_fvg(i)
        if cfg.require_fvg and fvg is None:        # FVG 为唯一强制门槛
            continue
        if poi_zone is not None and not _in_zone(prot_price, poi_zone):
            continue
        disp_idx = fvg.disp_index if fvg is not None else -1
        events.append(MSSEvent(d, i, ts[i], broken_level, prot_price, fvg, disp_idx, kind))
        seen.add(i)

    events.sort(key=lambda e: e.break_index)
    return events


def detect_latest(
    df: pd.DataFrame,
    direction: str,
    cfg: Optional[StructureConfig] = None,
    poi_zone: Optional[Tuple[float, float]] = None,
) -> Optional[MSSEvent]:
    """实盘/逐根调用便捷封装：仅当触发恰好在最后一根已收盘K线发生时返回事件。"""
    evs = detect_mss_events(df, direction, cfg, poi_zone)
    if evs and evs[-1].break_index == len(df) - 1:
        return evs[-1]
    return None


# --------------------------------------------------------------------------- #
# 自检 Demo：随机游走数据，验证流水线可运行（不保证一定出信号，仅证明无报错）
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(7)
    n = 2000
    base = 100 + np.cumsum(rng.normal(0, 1, n)) * 0.4
    idx = pd.date_range("2024-01-01", periods=n, freq="5min")
    o = base + rng.normal(0, 0.05, n)
    c = base + rng.normal(0, 0.05, n)
    h = np.maximum(o, c) + np.abs(rng.normal(0, 0.10, n))
    l = np.minimum(o, c) - np.abs(rng.normal(0, 0.10, n))
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)

    cfg = StructureConfig()
    atr = compute_atr(df, cfg.atr_period)
    sh, sl = detect_swings(df, cfg.swing_lookback)
    fvgs = detect_fvgs(df, atr, cfg)
    cb_long = detect_cbdb_events(df, "long", cfg)
    longs = detect_mss_events(df, "long", cfg)        # FVG AND (MSS OR CB/DB)
    shorts = detect_mss_events(df, "short", cfg)

    print(f"bars={len(df)}  swing_highs={len(sh)}  swing_lows={len(sl)}  fvgs={len(fvgs)}")
    print(f"CB/DB(long)={len(cb_long)}  "
          f"[cb={sum(e.kind=='cb' for e in cb_long)}, db={sum(e.kind=='db' for e in cb_long)}]")
    print(f"entry triggers (long)={len(longs)} "
          f"[mss={sum(e.kind=='mss' for e in longs)}, "
          f"cb={sum(e.kind=='cb' for e in longs)}, db={sum(e.kind=='db' for e in longs)}]   "
          f"(short)={len(shorts)}")
    if longs:
        e = longs[0]
        print(f"example long trigger @ {e.break_timestamp} | kind={e.kind} "
              f"| broke {round(e.broken_level, 3)} "
              f"| FVG {round(e.fvg.lower, 3)}->{round(e.fvg.upper, 3)} "
              f"| SL ref {round(e.protective_swing, 3)}")
