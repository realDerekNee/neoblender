"""Submit one short native R6 suite via the official queue. Cycles references are CPU only."""

from pathlib import Path
import sys
import os
import subprocess as sp
import json

p = Path(__file__).resolve().parent
root = p.parents[2]
folder = root / ".experiment/r14/physics"
tools = folder / "tools" / "bench/physics"
sys.path.insert(0, str(tools))
import accept  # noqa: E402

if sys.argv[1] == "probe":
    name, out = sys.argv[2:4]
    accept.execute(name, Path(out), ["physics", "product", "control"], parent_lease=True)
else:
    from run14 import b, ticket

    def group(binary, dest, modes, dark, mirror):
        assert modes == ["physics", "product", "control"] and not dark and not mirror
        os.environ["NB_BENCH_LOCK"] = "/Users/dereknee/Documents/flowith/.gpu-bench.lock"
        with ticket("r6-audit") as (fd, receipt):
            sp.run(
                [sys.executable, str(p / "audit14.py"), "probe", binary, dest.resolve()],
                pass_fds=(fd,),
                check=True,
                timeout=220,
            )
        b.save(p / "physics/lease.json", receipt)

    accept.execute = group
    for profile in ("physics", "product", "control"):
        assert not accept.plan(profile).get("metal", False)
    lock = tools / "lock.sh"
    lock.write_text(
        '#!/bin/sh\nset -eu\ntest "$2" = "--background"\ntest "$3" = "--factory-startup"\nexec "$@"\n'
    )
    sys.argv[1:] = [
        "--repo",
        str(root),
        "--ref",
        "ac289c15c148aaeda46cf32fe8d2882dce9c17bd",
        "--out",
        str(folder / "accept"),
        "--profile",
        "both",
    ]
    code = accept.main()
    print(json.dumps({"accept_exit": code}))
    sys.exit(code)
