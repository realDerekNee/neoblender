"""Count literal spellings in the sealed scripts. This is not a semantic parser."""
from hashlib import sha256
from pathlib import Path
import csv
import re

patterns = {'short_hex':r'#[0-9a-fA-F]{3}(?![a-zA-Z0-9_])','literal_mat':r'\bmat(?:erial)?\(\s*#','shot':r'\bshot\(','aspect':r'\baspect\s*=','tint':r'\btint\s*=','must_see':r'must_see','relation':r'\bexpect\s*\(\s*["\x27](?:supported|offset|straight|connected)["\x27]','through':r'\bthrough\s*=','invalid_color':r'(?:color|mat(?:erial)?\()\s*=?\s*#(?![a-fA-F0-9]{3}(?:[a-fA-F0-9]{3})?\b)\w+'}
with open('inputs.tsv') as file:
    authors = {(r['effort'], r['id'], r['sha256']): r['author']
               for r in csv.DictReader(file, delimiter='\t')}

rows = [['effort', 'arm', 'author', 'id', *patterns.keys()]]
for effort in ('amber', 'river'):
    for arm in ('old', 'new'):
        for i in range(1, 21):
            ident = f'U{i:02}'
            source = (Path('U') / effort / ident / (arm+'.nb')).read_bytes()
            author = authors[effort, ident, sha256(source).hexdigest()]
            text = source.decode('utf-8')
            counts = [len(re.findall(p, text)) for p in patterns.values()]
            rows.append([effort, arm, author, ident, *counts])
with open('usage.tsv', 'w') as file:
    csv.writer(file, delimiter='\t', lineterminator='\n').writerows(rows)
