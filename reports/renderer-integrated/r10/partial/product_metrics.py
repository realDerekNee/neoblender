"""Apply the existing product metrics in memory to the 6144-sample diagnostic only."""
import json,sys,csv,io
from pathlib import Path
from PIL import Image
import numpy as np
q=Path(__file__).resolve().parent
o=q.parent
sys.path.insert(0,'bench/core')
sys.argv=[sys.argv[0],str(o.parents[1]/'core')]
from product_score import Ref
buf=io.BytesIO()
Image.fromarray(np.load(q/'perfume6144-analysis.npy')).save(buf,format='PNG')
buf.seek(0)
ref=Ref(buf)
data=[]
for p in sorted((o/'stills').glob('perfume_glass-*/pending.json')):
    row=json.loads(p.read_text())['row']
    data.append(dict(trial=p.parent.name.removeprefix('perfume_glass-'),ms=row['warm_ms'],**ref.measure(row['png']),diagnostic_only=True))
with (q/'perfume6144.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
    w.writeheader()
    w.writerows(data)
