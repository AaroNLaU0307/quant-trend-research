"""
smc_mtf —— SMC / MTF 趋势跟踪系统 · Phase 1 去摩擦无前视回测引擎
================================================================
按 `strategy_spec_for_build.md` (Build Spec v1) 严格搭建。

设计铁律（优先级，见 §12 结尾）：
    正确性(无前视/无重绘) > 成本真实 > 复现性 > 性能

复用层
------
执行级别 (M5) 的 "位移驱动 + FVG 的 MSS" 识别复用用户已有模块 ``smc_structure.py``
（位于本包父目录），**不重写**。本文件在导入时把父目录加入 ``sys.path``，
保证 ``import smc_structure`` 始终指向同一份源文件（单一事实来源）。
"""
from __future__ import annotations

import os
import sys

# --- 复用 smc_structure.py：把包的父目录放入 sys.path（单一源，不复制不改写）--- #
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_PKG_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

try:  # 友好报错：缺少被复用模块时给出明确指引，而非晦涩的 ImportError
    import smc_structure as _smc  # noqa: F401
except ModuleNotFoundError as exc:  # pragma: no cover - 仅在部署错误时触发
    raise ModuleNotFoundError(
        "无法导入被复用模块 smc_structure.py —— 它必须位于 smc_mtf 包的父目录 "
        f"({_PARENT_DIR})。本系统复用该模块做 M5 MSS+FVG 识别，不重写。"
    ) from exc

__version__ = "0.1.0"
