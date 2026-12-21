from factorial import group
import sys

grid = ["fixed", "adaptive", "no-prior"]


def run(job):
    if job == "zero":
        group(
            [
                (16, 0, grid[2:] + ["plain-fixed", "plain-adaptive"]),
                (36, 0, grid[2:] + ["plain-fixed", "plain-adaptive"]),
            ],
            "cross0",
        )
    elif job.startswith("seed"):
        s = int(job[4:])
        group([(16, s, grid), (36, s, grid)], "cross" + str(s))
    else:
        raise ValueError(job)


for job in sys.argv[1:]:
    run(job)
