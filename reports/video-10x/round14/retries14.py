"""Attribute observed retries to frames/groups without reconstructing missing time or sample counts."""

import sys
from zipfile import ZipFile

from score14 import counts13, delivery, g, keys, p, q


def events(k, candidate, jobs, lines_for):
    rows = []
    for job in jobs:
        first = job["first"]
        log = f"{first // 20 * 20:03}/{job['file']}"
        lines = lines_for(log)
        common = dict(scene=k, stream="new" if candidate else "base", log=log, first=first)
        if candidate:
            assert counts13.parse(lines) == job["counters"]
            if job["finished"]:
                assert job["code"] == 0
                continue
            confirmed = sum(c["done"] for c in job["counters"])
            rows.append(
                dict(
                    **common,
                    action="restart_group",
                    frame="",
                    attempt_sample="",
                    failed_process_s=job["seconds"],
                    discarded_readbacks=confirmed,
                    reason=" ".join(job["errors"]),
                )
            )
        else:
            retries = []
            index = first
            for line in lines:
                if line.startswith("frame ") and " at " in line:
                    assert index == int(line.split()[1])
                    index += 1
                if "retrying Metal shutter" in line:
                    retries.append(line[:350])
                    sample = line.partition(" at sample ")[2].split(" ")[0]
                    rows.append(
                        dict(
                            **common,
                            action="restart_frame",
                            frame=index,
                            attempt_sample=sample,
                            failed_process_s="",
                            discarded_readbacks="",
                            reason=line,
                        )
                    )
            assert retries == job["retries"]
            assert index == first + job["finished"]
            if job["code"]:
                # This process can include accepted frames. Its whole time is already in the ticket.
                rows.append(
                    dict(
                        **common,
                        action="process_exit",
                        frame=index,
                        attempt_sample="",
                        failed_process_s=job["seconds"],
                        discarded_readbacks="",
                        reason=" ".join(job["errors"]),
                    )
                )
    return rows


def audit(k):
    result = []
    (scores,) = q.table(p / (k + "-result.csv"))
    for candidate in (False, True):
        tag = k if candidate else k + "-64"
        info, _ = delivery(k, tag)
        with ZipFile(p / (tag + "-logs.zip")) as logs:
            records = events(
                k,
                candidate,
                info["jobs"],
                lambda name: logs.read(name).decode("utf8", "replace").splitlines(),
            )
        assert len(records) == int(scores["retries" if candidate else "base_retries"])
        print(
            tag, len(records), [(x["action"], x["frame"] if not candidate else x["first"]) for x in records]
        )
        result.extend(records)
    return result


if __name__ == "__main__":
    cases = [k for k in keys if k in sys.argv] or keys
    result = [row for k in cases for row in audit(k)]
    if cases == list(keys) or cases == keys:
        g.store("retries.csv", result, "--verify" in sys.argv)
