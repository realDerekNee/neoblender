"""Internal run.py entry point. The parent holds the lease until this process exits."""

import json
import sys
from pathlib import Path

from run import parent_has_lease, render_one

if __name__ == "__main__":
    if not parent_has_lease():
        raise RuntimeError("use run.py for a standalone layer render")
    src, job, spp, seed = sys.argv[1:]
    render_one(Path(src), json.loads(job), int(spp), int(seed))
