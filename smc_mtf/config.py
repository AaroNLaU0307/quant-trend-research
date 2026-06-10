"""
config.py —— 配置驱动核心（§12.1 "杜绝魔法数字"）
====================================================
§10 参数总表的全部可变项集中在此。**只改参数，不改逻辑。**

结构：一棵 ``StrategyConfig`` 数据类树，按职责分组的子配置（指标 / 结构 / POI /
信号 / 风险 / 出场 / 过滤 / 成交 / 回测）。提供：
    - ``StrategyConfig.default()``      —— §10 默认值
    - ``cfg.to_structure_config()``     —— 生成 smc_structure.StructureConfig（复用层）
    - ``cfg.to_dict()`` / ``cfg.save()``—— 每次运行落盘 config 快照（§2.5 复现性）
    - ``cfg.override(**dotted)``         —— 供 Robustness 网格扫描安全改参（不改逻辑）

所有标 ★ 的参数（建议纳入敏感性网格）在文档串里注明。
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


# --------------------------------------------------------------------------- #
# 枚举（用受限字符串消除口语歧义）
# --------------------------------------------------------------------------- #
class EntryMode(str, Enum):
    MARKET_ON_FVG = "market_on_fvg"   # 默认：刺入 FVG 即市价进
    LIMIT_50 = "limit_50"             # FVG 50% 挂限价
    LIMIT_FAR = "limit_far"           # FVG 远端挂限价


class TrailingMode(str, Enum):
    M5_SWING = "m5_swing"             # 默认：跟随 M5 最新已确认摆动
    H1_SWING = "h1_swing"
    EMA55_M5 = "ema55_m5"
    EMA55_H1 = "ema55_h1"


class TPMode(str, Enum):
    HYBRID = "hybrid"                 # 默认：min(4.236 延伸, 最近 D1 未清扫流动性)
    FIXED_4236 = "fixed_4236"
    LIQUIDITY_ONLY = "liquidity_only"


class BETrigger(str, Enum):
    R2 = "2R"                         # 默认：浮盈 2R
    EXT_1618 = "1.618"                # 价格触及 1.618 延伸
    # 注：§8.1 规定 "2R 或 1.618 先到者为准"。该枚举仅选择 *主* 锚点；
    #     另一锚点始终作为 "先到即触发" 的并列条件参与（见 TradeManager）。


class ConsecutiveLossAction(str, Enum):
    STOP = "stop"                     # 默认：连亏达阈值后当日停止新开仓
    REDUCE = "reduce"                 # 减档：手数乘以 reduce_factor


# --------------------------------------------------------------------------- #
# 时间框架别名 → pandas 重采样频率 / 分钟数
# --------------------------------------------------------------------------- #
_TF_TO_PANDAS: Dict[str, str] = {
    "M1": "1min", "M5": "5min", "M15": "15min", "M30": "30min",
    "H1": "1h", "H4": "4h", "D1": "1D", "W1": "1W",
}
_TF_TO_MINUTES: Dict[str, int] = {
    "M1": 1, "M5": 5, "M15": 15, "M30": 30,
    "H1": 60, "H4": 240, "D1": 1440, "W1": 10080,
}


def tf_to_pandas_freq(tf: str) -> str:
    if tf not in _TF_TO_PANDAS:
        raise ValueError(f"未知时间框架别名: {tf!r}（支持: {sorted(_TF_TO_PANDAS)}）")
    return _TF_TO_PANDAS[tf]


def tf_to_minutes(tf: str) -> int:
    if tf not in _TF_TO_MINUTES:
        raise ValueError(f"未知时间框架别名: {tf!r}")
    return _TF_TO_MINUTES[tf]


# --------------------------------------------------------------------------- #
# 子配置
# --------------------------------------------------------------------------- #
@dataclass
class TimeframeConfig:
    """§5 时间框架三元组（逻辑与周期解耦）。"""
    htf: str = "D1"   # HTF 宏观趋势（备选 W1）
    itf: str = "H1"   # ITF 结构与兴趣区（备选 H4）
    ltf: str = "M5"   # LTF 执行触发（备选 M15）

    def as_tuple(self) -> Tuple[str, str, str]:
        return (self.htf, self.itf, self.ltf)


@dataclass
class IndicatorParams:
    """§6.1 Vegas 隧道 + ATR。"""
    ema_fast: int = 55
    ema_slow: int = 144
    atr_period: int = 14


@dataclass
class StructureParams:
    """映射到 smc_structure.StructureConfig（复用层）的形态阈值。
    ★ swing_lookback / disp_atr_mult / disp_body_ratio / fvg_min_atr_mult。
    atr_period 不在此重复，统一取自 IndicatorParams（避免漂移）。"""
    swing_lookback: int = 2                                  # ★ 分形强度
    disp_atr_mult: float = 1.5                               # ★ 位移区间阈值
    disp_body_ratio: float = 0.50                            # ★ 位移实体占比
    fvg_min_atr_mult: float = 0.10                           # ★ FVG 最小尺寸
    # ---- v2 进场逻辑修正（修正1）---- #
    require_fvg: bool = True                                 # FVG 为唯一强制门槛（固定 True）
    structure_confirm_mode: str = "any"                     # any / mss_only / cbdb_only（ablation）
    # 严格"造FVG的位移即引发突破"约束——默认放宽为 False（与硬绑定解耦，避免触发恒为0）；
    # 宽松模式改用 fvg_assoc_window 关联突破前近端 FVG。
    require_fvg_from_breaking_displacement: bool = False
    breaking_lookback: int = 3                               # 严格模式下的突破回看窗口
    fvg_assoc_window: int = 12                               # 宽松模式：突破前 N 根内的同向 FVG
    # ---- TK 式 CB/DB（修正1 新增检测器）---- #
    cbdb_lookback: int = 12                                  # IB 极值回看窗口
    cbdb_dominant_min: int = 3                               # IB 被 >=N 根才突破 → DB


@dataclass
class POIParams:
    """§6.3 POI 形成（ITF=H1）：Fib 锚定 + OB/Breaker/FVG + 汇聚打分。"""
    # ---- 修正2：进场回撤区放宽，不锁死 0.618/0.786 ---- #
    # 进场允许的回撤下限（discount zone 起点）。默认 0.5：价格进入折价区(>=0.5)即合格，
    # 上不封顶到 1.0 之前 → 进场区 = 回撤 [min_retracement, 1.0]（价格在 leg 下半部）。
    min_retracement: float = 0.5        # ★ 进场回撤下限（替代锁死的 0.618/0.786）
    fib_poi_low: float = 0.618          # （保留供 ablation；进场区现由 min_retracement 控制）
    fib_poi_high: float = 0.786         # （保留供 ablation）
    # ---- 修正4：止盈 Fib 延伸区（1.618 / 2.618 / 4.236）---- #
    fib_ext_be: float = 1.618           # 保本/部分目标延伸位（也是 TP 参考之一）
    fib_ext_tp_mid: float = 2.618       # 中段止盈参考（补齐）
    fib_ext_tp: float = 4.236           # 核心止盈延伸位（hybrid 与 D1 流动性取近）
    confluence_overlap_pct: float = 0.50    # ★ 汇聚重叠比例阈值
    confluence_atr_dist: float = 0.5        # ★ 汇聚间距阈值（×ATR）
    min_confluence_score: int = 2           # ★ 最少汇聚因子（深度Fib + ≥1 PD Array）
    ob_use_wick: bool = False               # OB 取实体[open,low] / 含影[high,low]
    # ---- 问题2：POI 失效 = 结构性失效（收盘穿越 POI 区），非固定 bar 过期 ---- #
    # 正常失效靠"收盘穿越 POI 区"：多头 POI 收盘跌破区间下沿 / 空头收盘升破上沿 → 作废。
    poi_invalidate_on_close_through: bool = True
    # poi_max_age_itf_bars：**防无限累积的安全上限，不是策略过滤器**。
    # 仅当 POI 始终未被刺入也未被收盘穿越时，超过该 ITF 根数后回收，避免 live 列表无界增长。
    # 默认 240（实测 POI 首次触及中位约 90 根 H1 → 取其 ~2.7×，足以覆盖正常深回撤，不扼杀信号）。
    poi_max_age_itf_bars: int = 240
    # 价格 "刺入" POI 的判定容差（×ATR）：允许轻微未达即视为进入监控
    poi_pierce_tol_atr: float = 0.0


@dataclass
class SignalParams:
    """§6.4 LTF 精确狙击。"""
    entry_mode: EntryMode = EntryMode.MARKET_ON_FVG
    atr_buffer: float = 0.5             # ★ 初始 SL 缓冲（×ATR）
    # 监控窗口：价格刺入 POI 后，在 LTF 上最多等待多少根 M5 出现触发。
    # 默认 96（约 8 小时）：价格进 POI 后常盘整数小时才给 LTF 触发，过紧会扼杀合理信号。
    monitor_window_ltf_bars: int = 96
    # LTF 触发扫描的上下文回看根数（刺入前看多少根 M5 供检测 swing/MSS/CB-DB/FVG）。
    # **非策略过滤器**，仅界定检测上下文；从硬编码 300 提取为可配置（值不变）。
    ltf_context_bars: int = 300
    # ---- V2 改动一：客观突破进场（Donchian/海龟式），结构性替换"主观形态"进场 ---- #
    # entry_strategy: "poi_formation"(V1/V2 形态法) | "donchian_breakout"(本轮新机制)。
    # 默认 poi_formation 保持既有行为与全部测试绿；run_v2/v3 显式切 donchian_breakout。
    entry_strategy: str = "poi_formation"
    donchian_period: int = 20           # 突破回看根数（惯例值，不精调）
    donchian_use_high: bool = True      # True=突破过去N根最高/最低价(海龟); False=最高/最低收盘
    breakout_sl_mode: str = "atr"       # "atr"(海龟传统 entry∓k×ATR) | "structural"
    atr_stop_mult: float = 2.0          # ATR 止损倍数（海龟 2N 惯例）
    # ---- V2 改动三：ADX regime 过滤（客观，惯例阈值，不精调；默认关，对照实验显式开）---- #
    enable_adx_filter: bool = False
    adx_period: int = 14                # Wilder 标准周期
    adx_threshold: float = 25.0         # 惯例阈值（ADX>25 视为趋势）


@dataclass
class RiskParams:
    """§7 风险管理（含冲突裁决新增项）。"""
    risk_per_trade: float = 0.005       # 单笔 0.5% 总权益
    max_portfolio_risk: float = 0.02    # 组合在场同时风险之和上限
    max_corr_group_risk: float = 0.01   # 相关组同向合计风险上限
    max_daily_loss: float = 0.02        # 日熔断（当日触发后停开新仓）
    max_consecutive_losses: int = 5     # 连亏熔断（阈值本身不变）
    consecutive_loss_action: ConsecutiveLossAction = ConsecutiveLossAction.STOP
    consecutive_reduce_factor: float = 0.5  # action=REDUCE 时手数乘子
    # 连亏熔断 **复位策略**（与日内亏损熔断对称，修永久停摆 bug）：
    #   - True（默认）：跨日(roll_day)时连亏计数归零、停摆解除（按日复位）；
    #   - 始终保留"出现盈利交易即归零"路径。
    # 触发当下仍立即停止开仓（保护不变），只是增加了跨日/盈利两条恢复路径。
    consecutive_loss_reset_daily: bool = True
    # 相关组：静态分组（§7.3 预留滚动相关性接口给 Phase 2）
    correlation_groups: Dict[str, List[str]] = field(
        default_factory=lambda: {"fx_majors_eur_gbp": ["EURUSD", "GBPUSD"]}
    )
    # 手数合理性上限（§7.1：防 SL 极小时爆仓）。绝对手数硬顶，叠加在品种 max_lot 之上。
    max_lots_per_trade: float = 50.0
    # 同品种是否允许多仓。默认 False = 保持"一品种一持仓"（把原隐式硬规则显式化为开关，
    # 行为不变）；置 True 可日后测试同品种多仓的影响。
    allow_multiple_positions_per_instrument: bool = False


@dataclass
class ExitParams:
    """§8 出场管理（含冲突裁决）。"""
    be_trigger: BETrigger = BETrigger.R2        # 主锚点；另一锚点并列 "先到即触发"
    be_buffer_ticks: float = 1.0                # 保本缓冲（tick 数）
    be_include_fee: bool = True                 # 缓冲再加进出场成本（1 tick + fee）
    trailing_mode: TrailingMode = TrailingMode.M5_SWING  # ★（V2 中 LTF=ITF=H4 → 即 H4 摆动）
    tp_mode: TPMode = TPMode.HYBRID
    # 结构性追踪只在保本触发后启动（§8.2）
    trail_only_after_be: bool = True
    # ---- V2 出场模式（默认 v1_default 保持 V1 行为与全部测试绿）----
    #   "v1_default"           : V1 —— BE → 结构追踪 → hybrid TP
    #   "trail_only"           : V2 **封板默认** —— 纯结构追踪(跟最近"已确认"摆动)，跌破/升破即出；
    #                            删除 EMA 反向并列那条腿，出场只剩纯 price action 结构。
    #   "trail_plus_ema_cross" : V2 —— 进场即结构追踪 + ITF EMA 反向并列，谁先到（保留作对照）
    #   "ema_cross_only"       : V2 对比项 —— 仅初始 SL + ITF EMA 反向并列（不追踪）
    # 执行顺序(每根 ITF K线)：① 盘中查追踪/初始SL是否触及 → ②(含EMA的模式)收盘查 EMA 反向并列
    #   → ③(含trail的模式)用本根已确认摆动收紧追踪。退出原因 trail_stop/stop/ema_cross/end。
    exit_mode: str = "v1_default"


@dataclass
class FilterParams:
    """§9 实战过滤器（时段 / 新闻占位 / 点差）。"""
    enable_session_filter: bool = True
    # 外汇组亚洲盘禁开窗口（GMT），(start_hour, end_hour)
    asia_session_gmt: Tuple[int, int] = (0, 8)
    enable_equity_open_blackout: bool = True
    equity_open_blackout_min: int = 15          # 美股开盘前 N 分钟禁开
    # 新闻黑窗（默认关闭，因 Phase 1 多无历史经济日历；接口预留）
    enable_news_filter: bool = False
    news_pre_min: int = 60
    news_post_min: int = 30
    enable_spread_filter: bool = True           # 实盘点差过滤器（回测中为占位/近似）


@dataclass
class ExecParams:
    """§2.3 / §2.4 成交假设显式化。"""
    # 进场成交：多头吃 ask、空头吃 bid（点差买卖价差）
    half_spread_each_side: bool = True          # 进出场各付半个点差
    slippage_pips: float = 0.0                  # 固定滑点（pip），可配置
    # 点差建模（普通 OHLC 不含点差）：base + 时段乘子（§7.5 占位/近似）
    base_spread_pips_override: Optional[float] = None   # None=用品种自带 base_spread
    session_spread_multiplier: Dict[str, float] = field(
        default_factory=lambda: {"asia": 1.5, "london": 1.0, "ny": 1.0, "off": 2.0}
    )
    # 跳空：以隔日/隔根开盘价结算穿过入场区/止损（§2.3 美股隔夜跳空）
    gap_through_sl_fills_at_open: bool = True
    gap_through_entry_fills_at_open: bool = True
    # 限价单（entry_mode=limit_*）有效期：N 根 LTF 内未成交则撤单（踏空）
    limit_order_ttl_ltf_bars: int = 12


@dataclass
class BacktestParams:
    initial_equity: float = 100_000.0
    account_currency: str = "USD"
    seed: int = 7                               # §2.5 固定随机种子
    data_tz: str = "UTC"                        # 输入数据统一时区
    # 样本外 holdout 比例（§11.2：从不用于任何调参）。0 表示不切分（由 Robustness 控制）。
    holdout_frac: float = 0.30
    low_confidence_min_trades: int = 100        # pooled N < 此值标 "低置信"


# --------------------------------------------------------------------------- #
# 主配置
# --------------------------------------------------------------------------- #
@dataclass
class StrategyConfig:
    """§10 参数总表的单一聚合配置。"""
    timeframes: TimeframeConfig = field(default_factory=TimeframeConfig)
    indicator: IndicatorParams = field(default_factory=IndicatorParams)
    structure: StructureParams = field(default_factory=StructureParams)
    poi: POIParams = field(default_factory=POIParams)
    signal: SignalParams = field(default_factory=SignalParams)
    risk: RiskParams = field(default_factory=RiskParams)
    exit: ExitParams = field(default_factory=ExitParams)
    filters: FilterParams = field(default_factory=FilterParams)
    execution: ExecParams = field(default_factory=ExecParams)
    backtest: BacktestParams = field(default_factory=BacktestParams)

    # ---- 工厂 ---- #
    @classmethod
    def default(cls) -> "StrategyConfig":
        """§10 全默认值。Phase 1 结论必须基于此 + holdout，不优化。"""
        return cls()

    # ---- 复用层桥接 ---- #
    def to_structure_config(self):
        """生成 smc_structure.StructureConfig（atr_period 取自 IndicatorParams）。"""
        import smc_structure  # 延迟导入；包 __init__ 已确保可导入
        return smc_structure.StructureConfig(
            swing_lookback=self.structure.swing_lookback,
            atr_period=self.indicator.atr_period,
            disp_atr_mult=self.structure.disp_atr_mult,
            disp_body_ratio=self.structure.disp_body_ratio,
            fvg_min_atr_mult=self.structure.fvg_min_atr_mult,
            require_fvg=self.structure.require_fvg,
            structure_confirm_mode=self.structure.structure_confirm_mode,
            require_fvg_from_breaking_displacement=(
                self.structure.require_fvg_from_breaking_displacement
            ),
            breaking_lookback=self.structure.breaking_lookback,
            fvg_assoc_window=self.structure.fvg_assoc_window,
            cbdb_lookback=self.structure.cbdb_lookback,
            cbdb_dominant_min=self.structure.cbdb_dominant_min,
        )

    # ---- 序列化 / 快照（§2.5）---- #
    def to_dict(self) -> Dict[str, Any]:
        return _asdict_jsonable(self)

    def save(self, path: str) -> None:
        """落盘 config 快照（每次运行一份，复现保证）。"""
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)

    # ---- 网格扫描安全改参（不改逻辑，仅改参数）---- #
    def override(self, **dotted: Any) -> "StrategyConfig":
        """返回改写若干点路径参数后的*新* config（深拷贝，原对象不变）。
        例: cfg.override(**{"structure.disp_atr_mult": 2.0, "signal.atr_buffer": 0.75})
        供 Robustness 的参数网格 / walk-forward 使用。"""
        new = _deepcopy_config(self)
        for dotted_key, value in dotted.items():
            parts = dotted_key.split(".")
            target = new
            for p in parts[:-1]:
                target = getattr(target, p)
            leaf = parts[-1]
            if not hasattr(target, leaf):
                raise AttributeError(f"override: 未知参数路径 {dotted_key!r}")
            cur = getattr(target, leaf)
            # 维持枚举类型（传字符串时自动转回枚举）
            if isinstance(cur, Enum) and not isinstance(value, Enum):
                value = type(cur)(value)
            setattr(target, leaf, value)
        return new


# --------------------------------------------------------------------------- #
# 序列化辅助
# --------------------------------------------------------------------------- #
def _asdict_jsonable(obj: Any) -> Any:
    """dataclasses.asdict 的 JSON 安全版（枚举→值、time→isoformat、tuple→list）。"""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _asdict_jsonable(getattr(obj, f.name))
                for f in dataclasses.fields(obj)}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (dt.time, dt.date, dt.datetime)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _asdict_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_asdict_jsonable(v) for v in obj]
    return obj


def _deepcopy_config(cfg: StrategyConfig) -> StrategyConfig:
    """对 StrategyConfig 做结构化深拷贝（dataclasses.replace 逐层重建）。"""
    return replace(
        cfg,
        timeframes=replace(cfg.timeframes),
        indicator=replace(cfg.indicator),
        structure=replace(cfg.structure),
        poi=replace(cfg.poi),
        signal=replace(cfg.signal),
        risk=replace(
            cfg.risk,
            correlation_groups={k: list(v) for k, v in cfg.risk.correlation_groups.items()},
        ),
        exit=replace(cfg.exit),
        filters=replace(cfg.filters),
        execution=replace(
            cfg.execution,
            session_spread_multiplier=dict(cfg.execution.session_spread_multiplier),
        ),
        backtest=replace(cfg.backtest),
    )
