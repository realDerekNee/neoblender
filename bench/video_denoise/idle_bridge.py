"""Optional, logged idle-listener check for Mac benchmarks."""
from pathlib import Path
import json
import subprocess
import time


class IdleBridge:
    """Verify the bridge is sleeping with just its listening socket open.

    Conservatively report overlap on a connected client, a CPU spike, a
    socket inspection failure, or any other Blender command. Avoid writing
    unrelated command lines or socket paths to a public timing log.
    """
    def __init__(self):
        self.last = {}

    def check(self, pid, log):
        try:
            fields = subprocess.check_output(
                ['ps', '-ww', '-p', pid, '-o', 'time=,%cpu=,state=,command='],
                stderr=subprocess.DEVNULL, text=True, timeout=2).split(None, 3)
            clock, percent, state, command = fields
            signature = '/neoblender_bridge/worker.py -- --socket '
            if signature not in command or '--background --factory-startup --python ' not in command:
                return False
            path = command.rstrip().split(signature, 1)[1]
            if Path(path).name != 'neoblender_blender_daemon.sock':
                return False
            entries = subprocess.check_output(
                ['/usr/sbin/lsof', '-nP', '-a', '-p', pid, '-U', '-Fpn'],
                stderr=subprocess.DEVNULL, text=True, timeout=2).splitlines()
            only_listener = (len(entries) == 3 and entries[0] == 'p' + pid and
                             entries[1].startswith('f') and entries[2] == 'n' + path)
            minutes, seconds = clock.split(':')
            cpu = int(minutes)*60 + float(seconds)
            prev = self.last.get(pid)
            now = time.monotonic()
            # macOS rounds CPU time to 1/100 s. Permit one tick for the
            # socket timeout, and cap sustained activity over the window.
            start, base = (now, cpu) if prev is None or now-prev[0] > 3 else prev[2:]
            idle = (only_listener and state[0] in ('S', 'I') and float(percent) == 0
                    and (prev is None or 0 <= round(cpu-prev[1], 2) <= .01)
                    and 0 <= round(cpu-base, 2) <= .01 + .001*(now-start))
            self.last[pid] = (now, cpu, start, base) if idle else (now, cpu, now, cpu)
        except (subprocess.SubprocessError, ValueError, IndexError, OSError):
            return False
        with Path(log).open('a') as stream:
            print(json.dumps(dict(monotonic=now, pid=pid, state=state, cpu_s=cpu,
                                  cpu_pct=float(percent), listener_only=only_listener,
                                  idle=idle)), file=stream)
        return idle
