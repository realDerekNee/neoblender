"""The only new dispatch is the previously rejected linked world with compositor."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'bench/integrated/compat'))
from project_mode14 import choose as native
from compat_math import choose as additional


def choose(info):
    return additional(info, native)
