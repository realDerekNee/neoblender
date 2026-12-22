"""R27b. Keep reference progress distinct from disposable, whole-scene timing attempts."""
from copy import copy
import math
import time

import leases
import reference_cache
from plan import check, checksum, data, digest, write

REFERENCE_SECONDS = 90 * 60


def interrupted_device_check(ticket):
    """An interrupt must never turn a device fault into a retry."""
    receipt = ticket/"lease.json"
    if receipt.is_file():
        r = data(receipt)
        if r.get("device") or r.get("events") or r.get("diagnostic_error"):
            raise leases.StopDevice("device or diagnostic failure in "+str(ticket))
        return
    for p in ticket.glob("*.log"):
        if leases.FAIL.search(p.read_text(errors="replace")):
            raise leases.StopDevice("device failure in "+str(p))
    marker = ticket/"claimed.json"
    if marker.exists():
        claim = data(marker)
        begin = claim["take"]
        try:
            events = leases.device_messages(begin, min(time.time(), begin+claim["reserved"]))
        except Exception as exc:
            raise leases.StopDevice("cannot check interrupted lease "+str(ticket)) from exc
        if events:
            raise leases.StopDevice("device events during "+str(ticket)+": "+str(events[:2]))


class ReferenceBudget:
    """Count every raw and display lease, including failed and orphaned attempts."""
    def __init__(self, root):
        self.root = root

    def spent(self):
        durations = []
        for path in self.root.rglob("lease.json"):
            r = data(path)
            if r.get("device") or r.get("events") or r.get("diagnostic_error"):
                raise leases.StopDevice("device failure in "+str(path))
            if "take" in r:
                value = r["held"]
                check(math.isfinite(value) and value >= 0, "invalid held time")
                durations.append(value)
        for p in self.root.rglob("claimed.json"):
            if not (p.parent/"lease.json").is_file():
                # A killed process cannot certify actual time. Never grant the lease again.
                value = data(p)["reserved"]
                check(0 < value <= leases.LIMIT, "invalid outstanding reservation")
                durations.append(value)
        return math.fsum(durations)

    def remaining(self):
        return REFERENCE_SECONDS - self.spent()


class SealedEntry(reference_cache.Entry):
    """Private to this scored run. Not importable, and not part of the 32 ordinary keys."""
    def __init__(self, output, ctx, identity, source):
        check("size_bytes" in ctx.job and ctx.instance and ctx.frame == 0,
              "holdout reference requires a sealed still")
        keys = dict(run=identity, job=checksum(ctx.job), source=source)
        self._locate(output/".holdout-refs", ctx, keys)
        self.budget = ReferenceBudget(output/".holdout-refs"/ctx.job["id"])

    def orphaned(self, ctx):
        for ticket in self.tickets.iterdir():
            interrupted_device_check(ticket)
        before = set(self.path.glob("interrupted-*"))
        super().orphaned(ctx)
        for dest in set(self.path.glob("interrupted-*")) - before:
            write(dest/"interruption.json", dict(key=self.key, valid=False, reason="断点外的参考票作废",
                  tickets=sorted(t.name for t in dest.iterdir() if t.is_dir())))


def holdout_reference(ctx, output, run, source):
    """Called only after select_stage (or authorised memory supplement)."""
    store = SealedEntry(output, ctx, checksum(run), source)
    job = ctx.job["id"]
    binding = output/"holdout-progress"/(job+".json")
    binding.parent.mkdir(exist_ok=True)
    if binding.exists():
        check(data(binding)["key"] == store.key, "changed sealed source or registration")
    else:
        write(binding, dict(key=store.key, state="building"))
    producer = copy(ctx)
    producer.queue = copy(ctx.queue)
    producer.queue.reference_budget = store.budget
    try:
        reference_cache.prepare(producer, store, run["host"], run["revision"], None)
        if store.budget.remaining() < 0:
            raise leases.ReferenceLimit()
        store.load(ctx, materialize=True)
    finally:
        saved = store.folder/"reference.json" if store.manifest.is_file() else store.checkpoint
        hist = data(saved)["history"] if saved.is_file() else []
        spent = store.budget.spent()
        write(binding,dict(key=store.key, reference_held_s=spent, limit_s=REFERENCE_SECONDS,
                           state="ready" if store.manifest.is_file() else "pending",
                           rounds=len(hist), last=hist[-1] if hist else None))
    ctx.capture()


def archive(output, name, identity, job=None, cause="previous process interrupted"):
    """Move a *bound*, unfinished attempt and all its timing tickets. Move its scene last."""
    scene = output/name
    if job is not None:
        record = scene/"input.json"
        if not record.exists():
            record = output/".active"/(name+".json")
        check(record.exists() and data(record).get("run") == identity
              and data(record).get("job") == checksum(job), "unbound partial prior job "+name)
        check(not (scene/"done.json").exists() and not (scene/"failure.json").exists(),
              "refuse to replay a terminal scene")
    tickets = sorted((output/"tickets").glob(name+"-*"))
    for path in tickets:
        interrupted_device_check(path)
    root = output/"interrupted"/name
    root.mkdir(parents=True,exist_ok=True)
    dest = root/str(time.time_ns())
    dest.mkdir()
    (dest/"tickets").mkdir()
    write(dest/"interruption.json",dict(run=identity,scene=name,valid=False,
          reason="中断作废",cause=cause,tickets=[p.name for p in tickets]))
    for path in tickets:
        path.rename(dest/"tickets"/path.name)
    if job is not None:
        for tmp in (output/".scratch").glob(name+"-*"):
            tmp.rename(dest/tmp.name)
        scene.rename(dest/"scene")
    else:
        for p in ("product-common","product-needle","physics-common","physics-needle"):
            csv = output/(p+".csv")
            if csv.exists():
                csv.rename(dest/csv.name)
    print("INTERRUPTED", name, dest, flush=True)


def stop(output, exc):
    if not (output/"STOP.json").exists():
        write(output/"STOP.json", dict(reason=str(exc),at=time.time()))


def run_scene(job, assets, options, queue, run, render):
    output = options.output
    name = job["id"]
    scene = output/name
    active = output/".active"/(name+".json")
    pending = output/"pending"/(name+".json")
    identity = checksum(run)
    if scene.exists():
        if (scene/"done.json").exists() or (scene/"failure.json").exists():
            return
        archive(output, name, identity, job)
    active.parent.mkdir(exist_ok=True)
    write(active,dict(run=identity,job=checksum(job)))
    pending.unlink(missing_ok=True)
    for attempt in range(2):
        scene.mkdir()
        try:
            render(job, assets, output, queue, run, options.blender)
        except leases.StopDevice:
            raise
        except (leases.WorkerInterrupted, KeyboardInterrupt) as exc:
            archive(output, name, identity, job, str(exc) or type(exc).__name__)
            if attempt or isinstance(exc, KeyboardInterrupt):
                raise
            continue
        except Exception as exc:
            write(scene/"failure.json",dict(error=str(exc) or type(exc).__name__,
                  type=type(exc).__name__, run=identity, job=checksum(job)))
            print(name,"unscored",exc,flush=True)
        active.unlink(missing_ok=True)
        return
