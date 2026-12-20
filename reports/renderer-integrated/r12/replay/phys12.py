"""Independent R1 inputs, fixed R1 reference data and scoring. Use the same native R7 measurement probe."""
import sys, os, json, hashlib
sys.path.insert(0,'bench/integrated')
import physical as p
from nonscore12 import validation
p.locked=validation
o=p.REPORT/'integrated/r12'
p.TEMP=p.ROOT/'.integrate/r1-r12'
p.PKG=p.TEMP/'bench/physics'
p.WORK=p.TEMP/'.audit'
assert hashlib.sha256(p.binary('candidate').read_bytes()).hexdigest()==json.loads((o/'receipt.json').read_text())['sha256']
(o/'physics').mkdir(exist_ok=True)
p.primary(o/'physics',sys.argv[1]=='metal',reference=True)
