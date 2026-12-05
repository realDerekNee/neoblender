#!/usr/bin/env python3
"""Render the actual 1920×1080 source captures with NeoBlender/Cycles, plus
matching video demos. No source edits. Requires Pillow, ffmpeg, Blender bridge.
"""
import argparse, json, os, re, subprocess, time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
p=argparse.ArgumentParser(); p.add_argument('root',type=Path);p.add_argument('--bin',type=Path,default=Path('target/release/neoblender'));p.add_argument('--samples',type=int,default=12);p.add_argument('--video-samples',type=int,default=8);p.add_argument('--only',default='');p.add_argument('--still-only',action='store_true');p.add_argument('--videos-only',action='store_true');p.add_argument('--results-file',default='renders.json');a=p.parse_args()
root=a.root.resolve();binary=a.bin.resolve();env=os.environ.copy(); env.setdefault('NEOBLENDER_BLENDER_SOCKET',f'/tmp/neoblender-r7-three-{os.getpid()}.sock')
result_path=root/a.results_file; results=json.loads(result_path.read_text()) if result_path.exists() else []
cases=json.loads((root/'captures.json').read_text()); selected=a.only.split(',') if a.only else []
def run(cmd,log):
 t=time.perf_counter(); cp=subprocess.run([str(x) for x in cmd],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,text=True);ms=(time.perf_counter()-t)*1000
 log.write_text(cp.stdout);res={'ok':cp.returncode==0,'wall_ms':ms}
 if cp.returncode:res['error']=cp.stdout[-3000:]
 for pat,name in [(r'in ([\d.]+)ms','render_ms'),(r'trace ([\d.]+)ms','trace_ms'),(r'denoise ([\d.]+)ms','denoise_ms'),(r'(\d+) frames \((\d+)x(\d+)\)','fps_hint')]:
  m=re.search(pat,cp.stdout)
  if m and name!='fps_hint':res[name]=float(m.group(1))
 return res
fontpath=Path('/System/Library/Fonts/Supplemental/Arial.ttf')
font=ImageFont.truetype(str(fontpath),32) if fontpath.exists() else ImageFont.load_default()
small=ImageFont.truetype(str(fontpath),16) if fontpath.exists() else ImageFont.load_default()
def still(d,item):
 src=d/'capture.json';common=[binary,'render',src,'--frame','0','-s',a.samples]
 item['native']=run(common+['--pathtrace',d/'native.png'],d/'native.log')
 item['cycles']=run(common+['--cycles',d/'cycles.png'],d/'cycles.log')
 files=[d/'browser/frame-00000.png',d/'native.png',d/'cycles.png']; headings=['Original WebGL • 1920×1080','NeoBlender • '+str(a.samples)+' spp','Cycles • '+str(a.samples)+' spp']
 if all(f.exists() for f in files) and item['native']['ok'] and item['cycles']['ok']:
  sheet=Image.new('RGB',(5760,1144),'#20242c');draw=ImageDraw.Draw(sheet)
  for i,(f,header) in enumerate(zip(files,headings)):
   im=Image.open(f).convert('RGB');assert im.size==(1920,1080),(item['id'],str(f),im.size);sheet.paste(im,(1920*i,64));draw.text((1920*i+16,16),header,font=font,fill='white')
  sheet.save(d/'comparison-full.jpg',quality=95);sheet.resize((1920,381)).save(d/'comparison.jpg',quality=93)
def videos(d,item,case):
 src=d/'capture.json'; fps=case['fps']; count=case['frames'];name=case['id']
 if not case.get('demo') or count<180: return
 item['webgl_video']=run(['ffmpeg','-y','-framerate',str(fps),'-i',d/'browser/frame-%05d.png','-frames:v',str(count),'-c:v','libx264','-preset','fast','-crf','17','-pix_fmt','yuv420p',d/'webgl.mp4'],d/'webgl-video.log')
 item['native_video']=run([binary,'render',src,'--mp4',d/'native.mp4','--mp4-pathtrace','-s',a.video_samples],d/'native-video.log')
 if not all(item.get(x,{}).get('ok') for x in ['webgl_video','native_video']):return
 overlay=Image.new('RGBA',(1920,1080),(0,0,0,0));draw=ImageDraw.Draw(overlay);draw.text((42,220),'ORIGINAL WEBGL',font=font,fill='white');draw.text((1002,220),'NEOBLENDER PATH TRACE',font=font,fill='white');draw.text((42,842),'Original scene sampled at 1920 × 1080 · 24 fps',font=small,fill='#c2d4e4');draw.text((1002,842),f'Native path tracing · {a.video_samples} spp · 1920 × 1080',font=small,fill='#c2d4e4');overlay.save(d/'demo-labels.png')
 filt='[0:v]scale=960:540[l];[1:v]scale=960:540[r];[l][r]hstack=inputs=2,pad=1920:1080:0:270:0x111820[stack];[stack][2:v]overlay=0:0'
 item['side_by_side']=run(['ffmpeg','-y','-i',d/'webgl.mp4','-i',d/'native.mp4','-i',d/'demo-labels.png','-filter_complex',filt,'-frames:v',str(count),'-c:v','libx264','-preset','fast','-crf','17','-pix_fmt','yuv420p',d/'demo-1080p.mp4'],d/'side-by-side.log')
 item['full_dual_resolution']=run(['ffmpeg','-y','-i',d/'webgl.mp4','-i',d/'native.mp4','-filter_complex','[0:v][1:v]hstack=inputs=2','-frames:v',str(count),'-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p',d/'demo-3840x1080.mp4'],d/'side-by-side-full.log')
 for key,name in [('native_video','native.mp4'),('webgl_video','webgl.mp4'),('side_by_side','demo-1080p.mp4'),('full_dual_resolution','demo-3840x1080.mp4')]:
  probe=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,r_frame_rate,duration','-of','json',str(d/name)],capture_output=True,text=True)
  if probe.returncode==0:
   item[key]['probe']=json.loads(probe.stdout).get('streams',[{}])[0]
try:
 for case in cases:
  if case['status']!='captured' or selected and case['id'] not in selected:continue
  d=root/case['id'];item=next((x for x in results if x['id']==case['id']),None)
  if item is None:item={'id':case['id']};results.append(item)
  if not a.videos_only: still(d,item)
  if not a.still_only: videos(d,item,case)
  result_path.write_text(json.dumps(results,indent=2));print(case['id'],json.dumps(item),flush=True)
finally:
 if not a.videos_only:subprocess.run([binary,'blender','shutdown'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=env)
# Medium-sized contact sheets; full-resolution comparisons remain in each case.
rows=[(c['id'],root/c['id']/'comparison.jpg') for c in cases if (root/c['id']/'comparison.jpg').exists()]
for start in range(0,len(rows),4):
 section=rows[start:start+4];sheet=Image.new('RGB',(1920,len(section)*413),'#171c24');draw=ImageDraw.Draw(sheet)
 for i,(id,png) in enumerate(section):draw.text((12,413*i+5),id,font=small,fill='white');sheet.paste(Image.open(png).convert('RGB'),(0,413*i+30))
 sheet.save(root/f'comparison-{start//4+1:02d}.jpg',quality=94)
