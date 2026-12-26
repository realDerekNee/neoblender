"""Run an offline build on the Studio with a live free-space check."""
import os
import shutil
import signal
import subprocess
import sys
import time


def enough():
    return shutil.disk_usage(".").free >= 25_000_000_000


if __name__ == "__main__":
    subprocess.run(["df", "-k", "."], check=True)
    if not enough():
        sys.exit(25)
    proc = subprocess.Popen(sys.argv[1:], start_new_session=True)
    try:
        while proc.poll() is None:
            if not enough():
                print("Build stopped below 25 GB", flush=True)
                sys.exit(25)
            time.sleep(.5)
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                proc.wait()
    sys.exit(proc.returncode)
