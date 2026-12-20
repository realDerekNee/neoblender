"""Confirm independently of the four historical windows. Preserve the four-seed CSV."""

from session8 import base, align, slot
import windows
import sys, shutil
from pathlib import Path


def run(tag):
    align("perfume")
    d = base / tag / "windows"
    if not (d / "four.csv").exists():
        shutil.copyfile(d / "energy.csv", d / "four.csv")
    windows.points = windows.points[:2]
    windows.seeds = [1237 + 3343 * j for j in range(16)]
    windows.run(tag)
    shutil.copyfile(d / "energy.csv", d / "sixteen.csv")
    shutil.copyfile(d / "four.csv", d / "energy.csv")


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        run(tag)
