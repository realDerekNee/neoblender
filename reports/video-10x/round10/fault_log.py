"""Run the separate recovery control. The frozen summary only captured 'panicked', not its next line."""

from pathlib import Path
import runpy
import paths

original = paths.run


def logged(*args, **kw):
    job, lines = original(*args, **kw)
    if job["code"] and "NB_ANIM_TRANSPORT_REJECT" in kw:
        job["errors"] += [line for line in lines if "test rejection after path generation" in line]
    return job, lines


if __name__ == "__main__":
    paths.run = logged
    runpy.run_path(str(Path(__file__).with_name("recovery.py")), run_name="__main__")
