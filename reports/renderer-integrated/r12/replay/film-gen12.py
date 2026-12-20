from pathlib import Path
b=Path('bench/integrated')
d=Path('.integrate/film12')
for f in ('phone.py','film_control.py','film_parts.py','stability.py'):
    s=(b/f).read_text()
    s=s.replace('import sys\n','import sys\nsys.path.append("bench/integrated")\n',1)
    if f=='phone.py':
        s=s.replace('src = REPORT / "round1/film"','src = REPORT / "integrated/r12/v13"')
        s=s.replace('target/intbin/','target/intbin12/').replace('from_file(out.parent, "film")','from_file(src, "film")')
        s=s.replace('control = REPORT / "video-denoise/phone-64-reference.mp4"','control = out / "still64.mp4"')
        s=s.replace('"bench/video_denoise/cycles.py"','".integrate/film12/cycles.py"')
        s=s.replace('resident = psnr(decode(control, 90), ref)','resident = psnr(decode(control, 90), ref) if control.exists() else psnr(rgb(out / "still090.png"),ref)')
        s=s.replace('row["binary_sha256"] =','row["head"]=(out.parent/"revision.txt").read_text().strip()\n    row["source_sha256"]=digest(src/"film.nb")\n    row["binary_sha256"] =')
        s=s.replace('    dest = out / "temporal.mp4"', '    dest = out / "temporal.mp4"\n    assert not dest.exists() and not (out/"temporal.log").exists()')
    elif f=='film_control.py':
        s=s.replace('saved = from_file(root.parent, "film") if (root.parent / "saved-controls.json").exists() else None','saved = from_file(root.parent / "v13","film")')
    (d/f).write_text(s)
s=Path('bench/video_denoise/cycles.py').read_text().replace('integrated = out.parent / "saved-controls.json"','integrated = out.parent / "v13/saved-controls.json"\nassert integrated.is_file()\nsys.path.insert(0,str(Path.cwd()/"bench/integrated"))')
s=s.replace("from_file(out.parent, 'film')","from_file(integrated.parent, 'film')").replace('started=started, ended=', 'transport=receipt(scene,prefs),started=started, ended=')
(d/'cycles.py').write_text(s)
