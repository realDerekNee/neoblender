"""Run small opaque grid regressions inside the host GPU queue. Never opens a project."""
from pathlib import Path
import array
import csv
import hashlib
import math
import os
import re
import struct
import subprocess
import sys

W, H = 131, 83
CAP = 80
SEED = 9029
FRAMES = 2


def fixture():
    lines = ['env("dark_studio", strength=0.1)',
             'floor = plane(30,30) | mat("ceramic",color=#292938,roughness=0.65)']
    # Parallel subpixel wires plus a second perpendicular layer without coplanar faces.
    for i in range(-7, 8):
        x = i * .024
        lines.append(f'a{i+7}=box(0.004,0.42,0.003) | move({x:.4f},0,0.1) | mat("emissive_warm",emission_strength=4)')
        lines.append(f'b{i+7}=box(0.42,0.004,0.003) | move(0,{x:.4f},0.109) | mat("emissive_warm",emission_strength=4)')
    lines.extend(['light_area("key",pos=(-1,-1,4),target=(0,0,0),size=(2,2),energy=80,color=#fff5ec)',
                  'cam("grid",pos=(0,-1,4),target=(0,0,0.1),lens=50)'])
    return '\n'.join(lines) + '\n'


def check_commands(log, compact, first):
    # Each new pass covers all of its logical rows once. The last row can be partial.
    expected = 0
    stop = row = lanes = live = 0
    submissions = []
    durations = []
    seen = []
    submitted = None
    for line in log.splitlines():
        if 'nb: submit tile=' in line:
            assert submitted is None
            tile, start, end, n, size, base, rows, groups = map(int, re.findall(r'\d+', line))
            assert tile == len(submissions) + 1 and start == expected
            assert end > start and rows > 0 and base == row
            if row == 0:
                stop, lanes, live = end, size, n
            assert (end, size, n) == (stop, lanes, live)
            assert size == (n if compact and n <= W * H * 3 // 4 else W * H)
            assert row + rows <= (lanes + W - 1) // W
            paths = min(rows * W, size - base * W) * (end - start)
            assert 0 < paths <= 65536 and groups == (paths + 63) // 64
            row += rows
            if row * W >= size:
                expected, row = end, 0
            submitted = tile, paths
        if 'nb: completed tile=' in line:
            tile, paths, next_count, shadow, current = map(int, re.findall(r'\d+', line)[:5])
            assert submitted == (tile, paths) and max(next_count, shadow, current) <= paths
            elapsed = float(line.split('gpu_ms=')[1])
            assert 0 <= elapsed <= 20
            durations.append(elapsed)
            submissions.append(paths)
            submitted = None
        if 'nb: verified emitter indices after ' in line:
            seen.append(tuple(map(int, re.findall(r'\d+', line))))
    assert submitted is None and expected == CAP and row == 0
    checks = [(int(step), int(n)) for n, total, step in re.findall(r'nb: active (\d+)/(\d+) after (\d+)', log)
              if int(total) == W * H]
    assert [k for k, _ in checks] == list(range(first, CAP, 16))
    assert all(0 < live <= W * H * 3 // 4 for _, live in checks)
    assert seen == (checks if compact else [])
    return len(submissions), max(submissions), checks, max(durations)


def main(binary, dest):
    if not __debug__:
        raise RuntimeError('Validation requires Python assertions')
    assert 'LEASE' in os.environ, 'Run through the shared GPU queue'
    dest.mkdir(parents=True, exist_ok=False)
    scene = dest / 'emitter_grid.nb'
    scene.write_text(fixture())
    out = []
    for minimum in [16, 32]:
        for paced in [0, 1]:
            baseline = None
            for compact in [0, 1]:
                tag = f'm{minimum}-paced{paced}-compact{compact}'
                run = dest / tag
                run.mkdir()
                env = {k: v for k, v in os.environ.items()
                       if not k.startswith(('NB_', 'HB_', 'BENCH_', 'MTL_', 'SEED', 'DENOISE'))}
                env.update(NB_DEVICE='gpu', BENCH_DEVICE='gpu', BENCH_REQUIRE_GPU='1', NB_BENCH_STOP_ON_RESET='1',
                           NB_DEBUG='1', MTL_DEBUG_LAYER='1', NB_CORE_DIAGNOSTICS='encoders', SEED=str(SEED),
                           NB_CORE_PACED=str(paced), NB_CORE_TRACE_PATHS='65536', NB_RENDER_CORE='0', NB_CORE_TRACE='0',
                           NB_CORE_PACK=str(compact), NB_STILL_EMITTER_COVERAGE='1', NB_WAVEFRONT='1',
                           NB_ADAPTIVE='0.12', NB_ADAPTIVE_MIN=str(minimum), NB_DENOISER='quality',
                           NB_OIDN_DEVICE='metal', NB_BENCH_LINEAR='1', DENOISE='1',
                           NB_DUMP_AOV=str(run / 'last'))
                with (run / 'log').open('w') as f:
                    subprocess.run([binary, 'still', scene, str(W), str(H), str(CAP), str(FRAMES), run],
                                   env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
                log = (run / 'log').read_text(errors='replace')
                assert 'Metal API Validation Enabled' in log and 'tracking camera-visible emitters' in log
                assert 'wavefront per-stage encoder diagnostics' in log and 'oidn-quality-metal' in log
                assert not re.search(r'Metal retry|kIOGPU|GPU Hang|CPU fallback|MTLCommandBufferError|MTLDebug.*error', log, re.I)
                # Exercise the second frame in the same process with reused queues.
                # The benchmark saves the final linear frame and auxiliary inputs.
                parts = log.split('nb: tracking camera-visible emitters')[1:]
                assert len(parts) == FRAMES
                checks = [check_commands(part, compact, minimum + 16) for part in parts]
                active = checks[0][2]
                assert all(check[2] == active for check in checks)
                aov = (run / 'last.aov').read_bytes()
                assert struct.unpack_from('<II', aov) == (W, H) and len(aov) == 8 + W * H * 36
                assert all(map(math.isfinite, array.array('f', aov[8:])))
                raw = hashlib.sha256(aov[8:8 + W * H * 12]).hexdigest()
                data = next(run.glob('*.f32')).read_bytes()
                rgb = array.array('f', data)
                assert len(rgb) == W * H * 3 and all(map(math.isfinite, rgb)) and max(rgb) > 0
                digest = hashlib.sha256(data).hexdigest()
                if compact:
                    assert baseline == (raw, digest, active), 'dense and compact frames or active counts differ'
                else:
                    baseline = raw, digest, active
                record = dict(name=tag, commands=sum(x[0] for x in checks), per_frame=[x[0] for x in checks],
                              max_paths=max(x[1] for x in checks), max_gpu_ms=max(x[3] for x in checks),
                              active=active, raw_sha=raw, linear_sha=digest,
                              log_sha=hashlib.sha256((run / 'log').read_bytes()).hexdigest())
                out.append(record)
                print(record, flush=True)
    with (dest / 'emitter-smoke.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=out[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(out)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
