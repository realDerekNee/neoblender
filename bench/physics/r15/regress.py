"""Old shader must reject the new regression case. Both executables use the same test source."""
from trial import *
name="layered_transmission_keeps_unlit_samples_and_their_neighbours"
existing=["core_metal_"+s for s in (
    "caustic_mask","reflected_detail_mask","glass_margins_require_a_span_and_dark_neighbours",
    "bright_glass_keeps_dark_gaps_and_mixed_primary_samples","stable_glass_requires_uniform_guides_and_both_error_checks",
    "budget_masks")]+["core_metal_caustic_mask_density"]
def main():
    lease()
    records=[]
    for label,tests in (("base",[name]),("guard",[name]),("guard",existing)):
        exe=U/(label+"-unit")
        info=get(E/(label+"-gpu_bench.json"))
        src=U/label/"crates/neoblender-render/src"
        assert sha(src/"metal_pt.metal")==info["shader"]
        assert (src/"metal_pt.metal").read_bytes() in exe.read_bytes()
        result=sp.run([exe,"--ignored","--test-threads=1",*tests],env={**env(),"NB_BENCH_STOP_ON_RESET":"1"},cwd=U,
                      capture_output=True,text=True)
        log=result.stdout+result.stderr
        print(log[-600:],flush=True)
        assert not re.search("Hang|[Rr]eset|ideal guide ",log)
        if label=="base":
            assert result.returncode and "1 failed" in log and "left: 0" in log and "right: 9" in log
        else:
            assert not result.returncode and f"{len(tests)} passed" in log
        records.append(dict(label=label,tests=tests,exit=result.returncode,program=sha(exe),
           shader=info["shader"],host=sha(src/"metal_pt.rs"),summary=log.replace(str(U),"target/r15")))
    assert len(set(r["host"] for r in records))==1
    save(E/"regression.json",records)
    lease()
if __name__=="__main__":main()
