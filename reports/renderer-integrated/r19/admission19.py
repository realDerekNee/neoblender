"""Do not promote a private tree just because a specialised run passed."""
from pathlib import Path
import csv,json
r=Path(__file__).resolve().parent
refs=list(csv.DictReader((r/'commits.csv').open()))
notes={
 'fc8f3541':('borrow','Replaces equivalent local borrowing expression'),
 '9cecf4a9':('emitter','Adds two-frame owner and buffer reuse probe, no default emitter switch'),
 '2ae36d9c':('compiler','R17, before, after and full candidate in the two product tickets'),
 '14a9719e':('scene3','Only upstream Hosek, attenuation and shared displacement on primary path'),
 '455863b0':('policy','32-cap adaptive plan isolated, explicit 12 does not request it'),
 '97c24b58':('s79','Medium roulette clamp and HDR spike changes included upstream'),
 '79e0bd36':('s79','Differentiation, pre-variance control'),
 '73b85e53':('s73','Seven-stage test passes, Scanlands second seed device recovery'),
 '2a9e9853':('s2a','Six Scanlands frames at 12 with guides, no accepted Cycles pair'),
 '9987a6d3':('fusion','Merge against 362d9d26, no cherry-pick of its second parent'),
 '26ebaff4':('filter','Indirect outlier handling on camera statistics'),
 '157f149c':('candidate','Includes 455863b0; retain primary fixed-budget rule for comparability')}
with (r/'admission.csv').open('w') as f:
    out=csv.writer(f,lineterminator='\n')
    out.writerow(['lane','sha','stage','paired_ten_checked','default_enable','decision'])
    for row in refs:
        c=row['sha'][:8]
        if c in notes:
            stage,why=notes[c]
            assert row['code_patch_id']!='-'
            out.writerow([row['branch'],c,stage,'no','no',why])
        else:
            assert row['code_patch_id']=='-' and c in ('90037585','cb02d557','7bf87cd3')
            out.writerow([row['branch'],c,'-','n/a','no','Reports or probes outside bench and crates'])
    out.writerow(['explore/lagging-speed','e07d71f8','exactOff','no','no','Post-snapshot isolated tests only. Both cache prefixes must be disabled in paired runs.'])
    for name,why in [('visibleSerial','Restore per-object hidden ray mask in incremental BVH. Isolated verification only.'),('loose','Spring non-wave cost isolation only'),('density','Flat lamp MIS on new shader'),('sensor','Single-slot capture for temporal checks'),('probe','Unmodified film diagnostic'),('checked','Density-corrected film diagnostic'),('guideFast','Device hang waiting for FILM 1, rejected'),('tailProbe','Same-input filter only, no subsequent tracing. Never score as a frame.')]:
        out.writerow(['integrated','-',name,'no','no',why])
