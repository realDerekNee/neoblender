"""Perturb seeds between consecutive stills. Render code and final seed stay unchanged."""
from pathlib import Path
import sys
examples=Path(sys.argv[1])/'crates/neoblender-render/examples'
for name,a,b in [('gpu_bench','                for i in 0..runs.max(1) {','''                for i in 0..runs.max(1) {
                    let mut opts = opts.clone();
                    opts.seed += 41 * (runs - 1 - i) as u64;
                    eprintln!("LAB frame seed={}", opts.seed);'''),
    ('production','''                } else if chunks > 1 {
                    i
                } else {
                    0
                },''','''                } else if chunks > 1 {
                    i
                } else {
                    41 * (runs - 1 - i)
                },''')]:
    p=examples/(name+'.rs')
    text=p.read_text()
    assert text.count(a)==1
    p.write_text(text.replace(a,b))
