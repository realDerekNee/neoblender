"""Run at the root of the extracted bundles with the corresponding release CLI paths."""
import argparse
from pathlib import Path
import json
from render import render
import csv
p=argparse.ArgumentParser()
p.add_argument('kind',choices=['U','diagnostic','compat'])
p.add_argument('binary')
p.add_argument('arm',choices=['new','old','matte','coat','retained','combined','upstream'])
p.add_argument('output',type=Path)
p.add_argument('--only',default='')
args=p.parse_args()
def replay(src,frame,check,w=768,h=768,spp=8):
    filename=args.output/src.with_suffix('')/args.arm/f'{frame}.png'
    filename.parent.mkdir(parents=True,exist_ok=True)
    report=render(args.binary,src,filename,frame,size=h,width=w,spp=spp)
    filename.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False))
    if check is not None:
        print(src,frame,'match' if check==report.get('rgb','') else 'different',str(report.get('error',''))[:120],flush=True)
def read(file):
    with open(file) as f:return list(csv.DictReader(f,delimiter='\t'))
if args.kind=='U':
    for row in read('frames.tsv'):
        if row['arm']==args.arm and args.only in row['id']:
            replay(Path('U')/row['effort']/row['id']/(args.arm+'.nb'),int(row['frame']),row['rgb'])
elif args.kind=='diagnostic':
    if args.arm=='coat':
        for row in read('coat/points.tsv'):
            if args.only in row['id'] and row['source']=='coat_off':replay(Path('coat')/row['id']/'scene.nb',0,row['rgb'])
    else:
        for row in read('diag-measure.tsv'):
            if args.only not in row['id']:continue
            src=Path('diag')/(row['id']+'.nb') if args.arm=='matte' else Path('T/river')/row['id']/(args.arm+'.nb')
            if args.arm=='old':
                from hashlib import sha256
                replay(src,int(row['frame']),None)
                dest=args.output/src.with_suffix('')/args.arm/(row['frame']+'.png')
                print('PNG hash match',sha256(dest.read_bytes()).hexdigest()==row['old_png'])
            else:
                replay(src,int(row['frame']),row['matte_rgb' if args.arm=='matte' else 'orig_rgb'])
else:
    table='compat/retained.tsv' if args.arm=='retained' else 'compat/new.tsv'
    latest=args.arm in ('upstream','combined')
    if latest:table='compat/combined.tsv'
    for row in read(table):
        if args.only not in row['path']:continue
        src=Path('latest' if latest else 'compat')/row['id'].zfill(2)/'scene.nb'
        replay(src,0,row['old_rgb' if args.arm in ('old','upstream') else 'new_rgb'],int(row['width']),int(row['height']),2)
