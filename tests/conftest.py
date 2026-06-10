"""pytest 引导：把项目根（含 smc_mtf 包与被复用的 smc_structure.py）放上 sys.path。"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
