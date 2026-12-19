from contextlib import closing
from common11 import b
import time
import os
import select


def released(delay):
    # Use vnode notifications when a lock holder hands off by unlink.
    try:
        with open(b.lock_path, "rb") as file, closing(select.kqueue()) as q:
            key = select.kevent(
                file.fileno(),
                filter=select.KQ_FILTER_VNODE,
                flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                fflags=select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME,
            )
            if q.control([key], 1, 0):
                return
            if os.fstat(file.fileno()).st_ino != b.lock_path.stat().st_ino:
                return
            q.control(None, 1, min(delay, 1.0))
    except FileNotFoundError:
        pass
    except OSError:
        time.sleep(delay)


b.sleep = released
