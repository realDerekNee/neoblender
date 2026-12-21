from tables import D,R,save,digest
import statistics,re,json
def main():
    data=[]
    for q in sorted((D/'profile/s').glob('sample-*/request.json')):
        folder=q.parent
        info=json.loads(q.read_text())
        log=(folder/'log').read_text()
        r=json.loads((folder/'stats.json').read_text())
        assert r['output']==digest(next(folder.glob('*.f32')))
        assert 'reuse=true' not in log
        assert info['flags']['NB_STILL_EXACT_GUIDES']==0
        assert info['flags']['NB_OIDN_PREFILTER']=='accurate' and info['flags']['NB_DENOISER']=='quality'
        execs=re.findall(r'oidn\[metal\]: execute ([.0-9]+)ms',log)
        stamps=re.findall(r'oidn\[metal\]: filter ([012]) ([.0-9]+)ms',log)
        assert len(execs)==4 and [i for i,_ in stamps]==list('012'*4)
        for j,t in enumerate(execs):
            parts=[float(x[1]) for x in stamps[3*j:3*j+3]]
            vals=[r[first] if j==0 else r['hot'][k][j-1] for first,k in [('first_ms','ms'),('first_trace_ms','trace'),('first_denoise_ms','denoise')]]
            data.append(dict(ticket=r['ticket'],scene='s',seed=r['seed'],frame=j,wall_ms=vals[0],trace_ms=vals[1],denoise_ms=vals[2],execute_ms=t,albedo_ms=parts[0],normal_ms=parts[1],beauty_ms=parts[2],buffers_and_host_ms=float(t)-sum(parts),after_filter_ms=vals[2]-float(t)))
    assert len(data)==12
    print('OIDN hot',[(k,round(statistics.median(float(d[k])for d in data if d['frame']),3))for k in data[0] if k.endswith('_ms')])
    save('oidn-stages',data)
if __name__=='__main__':main()
