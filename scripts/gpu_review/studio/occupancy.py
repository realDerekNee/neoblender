"""Conservative Studio timing admission. No adjustment of GPU clocks or veto of images."""

import json
from collections import defaultdict

QUIET_PCT = 25
MAX_GAP_NS = 400_000_000


def counters(s, workers):
    # Exclude renderer subprocesses as well as the process launched by the ticket.
    parents = {p['pid']:p['ppid'] for p in s['processes']}
    groups = defaultdict(list)
    for row in s['clients']:
        pid, value = row['pid'], row['accumulatedGPUTime']
        if pid is None or row['client_id'] is None or value is None:
            return None
        ancestor = pid
        seen = set()
        while ancestor in parents and ancestor not in workers and ancestor not in seen:
            seen.add(ancestor)
            ancestor = parents[ancestor]
        if ancestor not in workers:
            groups[(pid, row['client_id'], row['creator'])].append(value)
    return {k:sorted(v) for k,v in groups.items()}


def bracket(a, b, workers):
    if a.get('registry') is None or a['registry'] != b['registry']:
        return None
    elapsed = b['begin']['uptime_ns'] - a['begin']['uptime_ns']
    if not 0 < elapsed <= MAX_GAP_NS:
        return None
    first, second = counters(a, workers), counters(b, workers)
    if not first or not second or first.keys()!=second.keys():
        return None
    delta = 0
    for k,left in first.items():
        right=second[k]
        if len(left)!=len(right) or any(y<x for x,y in zip(left,right)):
            return None
        delta += sum(right)-sum(left)
    # A sampling heuristic on the shared Studio, not a measure of preemption.
    return delta * 100 <= elapsed * QUIET_PCT


def qualify(events, workers):
    samples = [e for e in events if e['kind']=='sample']
    values = [bracket(a,b,workers) for a,b in zip(samples,samples[1:])]
    missing = sum(e['kind']=='gap' for e in events) + values.count(None)
    load = samples[0]['utilization'] if samples else None
    return dict(quiet=bool(values and not missing and load is not None and 0 <= load <= QUIET_PCT
                           and all(values)), entry_pct=load, gaps=missing, busy_intervals=values.count(False))


def check_timing(path, ticket):
    workers = {cmd['pid'] for cmd in ticket['commands']}
    with path.open() as f:
        events = [json.loads(line) for line in f]
    result = qualify(events, workers)
    if (not result['quiet'] or ticket['competitors'] or not workers or
            events[0]['kind']!='start' or events[-1]['kind']!='stop' or
            events[-1].get('gaps') or not ticket['valid']):
        raise ValueError("timing invalid: GPU busy or incomplete Studio observations")
    return result


def classify(events, workers, lo, hi):
    """Only attribute a slow interval if it is covered by comparable samples."""
    samples = [e for e in events if e['kind']=='sample']
    if (len(samples)<2 or samples[0]['begin']['uptime_ns']>lo or samples[-1]['end']['uptime_ns']<hi
            or any(e['kind']=='gap' for e in events)):
        return '未能归因'
    result = [bracket(a,b,workers) for a,b in zip(samples,samples[1:])
              if a['begin']['uptime_ns'] <= hi and b['end']['uptime_ns'] >= lo]
    if False in result:
        return '被占用'
    return '安静时超线' if result and all(result) else '未能归因'
