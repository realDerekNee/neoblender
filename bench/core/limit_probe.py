"""Tiny positive controls in an archived benchmark build only. No live switches."""

import sys
from pathlib import Path

host = Path(sys.argv[1]) / "crates/neoblender-render/src/metal_pt.rs"
text = host.read_text()
insert = "        dev.newLibraryWithSource_options_error("
assert text.count(insert) == 1
host.write_text(
    text.replace(
        insert,
        '''        let src = if std::env::var("BENCH_TINY_LIMITS").as_deref() == Ok("1") {
            src.replace("QUERY_LIMIT = 4096u", "QUERY_LIMIT = 1u")
               .replace("BOUNCE_LIMIT = 64u", "BOUNCE_LIMIT = 2u")
        } else { src };
'''
        + insert,
    )
)
