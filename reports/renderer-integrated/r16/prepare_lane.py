from pathlib import Path
import shutil
r=Path(__file__).resolve().parent;w=Path('.integrate/rr16')
v=w.parent/'rr15'
shutil.copyfile(r/'studio_guard16.py',w/'studio_guard16.py')
shutil.copyfile(r/'peer16.py',w/'peer16.py')
s=(v/'lane13.py').read_text().replace('import locked as api','''sys.path.insert(1,str(root/'.integrate/rr15'))
import locked as api
from studio_guard16 import Monitor
api.workers=Monitor()
from peer16 import observe
api.competitors=observe(api.competitors)''').replace("Path(__file__).with_name('pixels14.py')","root/'.integrate/rr15/pixels14.py'")
(w/'lane16.py').write_text(s)
