"""Linear-energy validation. Keep 128-pixel window and fixed independent seeds from R6."""

import session8 as s
from pathlib import Path
import sys, windows

s.align("perfume")
# Use the same photons for each change. Only the inner 12x12 enters the comparison.
for tag in sys.argv[1:]:
    windows.run(tag)
