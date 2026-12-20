"""Replay the same cohort with only the Metal directional guard restored."""
import sys
from pathlib import Path
import prepare

R9 = "9536ff2de708c64cb764219a4c589afef4f9a85a"
prepare.RENDERER=R9
prepare.WORK=prepare.ROOT/"target/r9/corrected"
prepare.WORK.mkdir(exist_ok=True)
import campaign
from campaign import draw, check_lease, measure, DATA

campaign.HERE=Path(__file__).resolve()
original_signature=campaign.signature
def version():
    return dict(**original_signature(),driver=prepare.sha(Path(campaign.__file__)))
campaign.signature=version

if __name__=="__main__":
    if sys.argv[1]=="build":
        assert prepare.git("diff","--name-only","168d461f",R9).decode().splitlines()==[
            "crates/neoblender-render/src/metal_pt.metal"]
        sys.modules.pop("build",None)  # use the audit adapter, not the frozen generator build
        prepare.build_probe()
    elif sys.argv[1]=="child":
        check_lease()
        mode,phase,*names=sys.argv[2:]
        base=draw()
        cases={k:dict(base[k],spp=64 if phase=="screen" else 1024) for k in names}
        measure(DATA/mode/phase/(names[0]+".json"),mode,cases,phase)
    elif sys.argv[1]=="report":
        import cohort_report as report
        report.OUT/= "corrected"
        report.OUT.mkdir(exist_ok=True)
        base=draw()
        for key in campaign.PROFILES:
            report.proof(base,key,"--final" in sys.argv)
    else:
        campaign.run(sys.argv[2:] or ("r6","r5"),int(sys.argv[1]))
