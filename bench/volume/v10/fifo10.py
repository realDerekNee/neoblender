"""Studio FIFO around the existing ownership, memory, disk and device guards."""

from contextlib import contextmanager
from pathlib import Path
import os, sys, time, json, re
import slot


def live(pid):
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def first(ticket):
    for entry in sorted(ticket.parent.iterdir()):
        if entry == ticket:
            return True
        if not re.fullmatch(r"\d{20}-\d+", entry.name):
            continue
        try:
            peer = json.loads(entry.read_text())
            if not isinstance(peer, dict):
                return False
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            return False
        if live(peer.get("pid")) and live(peer.get("waiter")):
            return False
    raise RuntimeError("FIFO ticket lost")


claim = slot.turn


@contextmanager
def fifo(candidate):
    queue = slot.quiet.LOCK.parent / ".gpu-queue"
    assert slot.quiet.LOCK.name == ".gpu-bench.lock" and queue.is_dir()
    pid = os.getpid()
    ticket = queue / f"{time.time_ns():020d}-{pid}"
    tmp = ticket.with_name("." + ticket.name)
    info = dict(
        pid=pid, waiter=pid, cwd=os.getcwd(), cmd="volume/" + Path(sys.argv[0]).name, since=time.time()
    )
    try:
        tmp.write_text(json.dumps(info))
        tmp.replace(ticket)
        slot.note("FIFO", ticket.name)
        while not slot.stop.exists():
            if not first(ticket):
                time.sleep(0.14)
                continue
            with claim(candidate) as pair:
                if not first(ticket):
                    continue
                assert slot.quiet.owns(pair[0])
                ticket.unlink()
                slot.note("GRANT", ticket.name)
                yield pair
                return
        raise SystemExit("stopped before next batch")
    finally:
        tmp.unlink(missing_ok=True)
        ticket.unlink(missing_ok=True)


def install(base):
    base.mkdir(exist_ok=True, parents=True)
    slot.base = base
    slot.stop = base / "stop"
    slot.turn = fifo
