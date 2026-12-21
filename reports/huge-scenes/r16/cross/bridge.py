"""Use a frame FIFO to time from dispatch to final Blender image without changing either kernel."""
import json, os, sys, time
from pathlib import Path
job = json.loads(sys.argv[-1])
src = Path(job['source'])
gate = Path(job['gate'])
packet = json.dumps(dict(camera=job['pose'], placements={}, meshes=[])).encode()
size = job['width'] * job['height'] * 48
def begin(i):
    global start_ns
    film = src / f'trial-{i}.film'
    assert not film.exists() and not (src / f'{i}.film').exists()
    fd = os.open(gate / f'{i}.json', os.O_WRONLY)
    start_ns = time.perf_counter_ns()
    n = os.write(fd, packet)
    os.close(fd)
    assert n == len(packet)
    while not film.exists() or film.stat().st_size != size:
        if time.perf_counter_ns() - start_ns > 60_000_000_000:
            raise TimeoutError('incomplete film')
        time.sleep(.0005)
    film.replace(src / f'{i}.film')
def stop(i):
    end_ns = time.perf_counter_ns()
    print('WALL',json.dumps([i,start_ns,end_ns]),flush=True)
    (src / f'{i}.film').unlink()
script = Path(job['script'])
code = script.read_text()
if script.name == 'composite.py':
    a,b = '    handle = (', '    done = time.perf_counter()'
    pad = '    '
else:
    assert script.name == 'plain_output13.py'
    a,b = '        item=transfer(', "        dest=Path(job['out'])/str(i)"
    pad = '        '
assert code.count(a) == code.count(b) == 1
code = code.replace(a,pad+'begin(i)\n'+a).replace(b,pad+'stop(i)\n'+b)
exec(compile(code,str(script),'exec'),dict(__name__='__main__',__file__=str(script),begin=begin,stop=stop))
