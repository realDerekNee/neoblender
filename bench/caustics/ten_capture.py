"""Run the integrated exporter unchanged and report its original compositor switch."""

import json
import runpy
import sys
from pathlib import Path

root = Path.cwd()
sys.path.insert(0, str(root / "bench/integrated"))
exported = runpy.run_path(str(root / "bench/huge/instanced.py"), run_name="__main__")
post = exported["project_post"] and exported["sc"].compositing_node_group is not None
print("ORIGINAL_COMPOSITOR", json.dumps(post), flush=True)
