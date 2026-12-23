"""Extract common product and tiny-lamp gates without pretending to have the control run.
Use exactly the checks in R6 accept.report, including its separately paired Cornell images.
"""

from pathlib import Path
import hashlib, sys, json, subprocess as sp

repo = Path.cwd()
base = repo / "target/vol7"
src = base / "upstream-r6"
out = Path(sys.argv[1]).resolve()
sha = sp.check_output(["git", "rev-parse", "f47e883"], text=True).strip()
dest = base / ("accept-" + sha[:12])
(rec,) = json.loads((dest / "manifest.json").read_text())
name = rec["binary"]
assert rec["revision"] == sha and rec["adapter"] == "native-r6"
assert rec["probe_sha256"] == hashlib.sha256((src / ".audit" / name).read_bytes()).hexdigest()
group = dest / name / "product"
assert (group / "complete").read_text() == sha
d = group / name
assert (d / "revision.txt").read_text().strip() == sha
settings = json.loads((d / "settings.json").read_text())
settings.pop("NB_BENCH_LOCK", None)
assert settings == {"NB_RENDER_CORE": "1", "NB_WAVEFRONT": "1"}
sys.path.insert(0, str(src / "bench/physics"))
from accept import check_run, mean_img, rgb
from fixtures import build
from profiles import PORT60, plan, needle_cases, validate_transport
from score import metrics, save

validate_transport(rec["adapter"], ["product"])
a = check_run(d)
ref = dest / "cycles/product"
kw = {}
if (ref / "actual.json").is_file():
    job = plan("product")
    assert json.loads((ref / "plan.json").read_text()) == json.loads(json.dumps(job))
    actual = json.loads((ref / "actual.json").read_text())
    b = {}
    for k, c in job["cases"].items():
        assert actual[k]["settings"] == dict(job["cycles"], samples=c["spp"], seed=c["seed"])
        b[k] = rgb(ref, k, c)
    kw["cornell_pair"] = (mean_img(a, "cornell"), mean_img(b, "cornell"))
checks = metrics(d, selected=set(build()["cases"]) - {"cornell"}, port_control=PORT60, **kw)
needle = [r for r in metrics(d, selected=set(needle_cases())) if not r["check"].startswith("recip_")]
assert len(checks) == (45 if kw else 41) and len(needle) == 6
out.mkdir(exist_ok=True, parents=True)
for k, rows in (("product-checks", checks), ("product-needle", needle)):
    save(out / (k + ".csv"), rows)
    print(k, sum(r["passed"] for r in rows), len(rows))
