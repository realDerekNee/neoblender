"""Real Blender save/reload test with a newly created VIDEO .blend. Never renders."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import engine
from plan import HERE, clean_env, digest


class OutputTests(unittest.TestCase):
    def test_workers_install_prelude_before_loading_any_project(self):
        class Args:
            def call(_, tag, argv, env):
                self.assertLess(argv.index(HERE/"still_output.py"), argv.index(script))
                raise StopIteration
        for script in [engine.HUGE/name for name in
                       ("project.py", "instanced.py", "composite.py", "plain_output.py")]+[HERE/"blender_job.py"]:
            with self.assertRaises(StopIteration):
                engine.blender(Args(), "blender", "test", script, {}, {})

    def test_video_reopen(self):
        exe = os.environ.get("R27B_TEST_BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
        if not Path(exe).is_file():
            self.skipTest("set R27B_TEST_BLENDER to run the Blender integration case")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            scene = folder/"synthetic.blend"
            env = dict(clean_env(), TMPDIR=tmp)
            flags = [exe, "-b", "--factory-startup", "-Y", "--offline-mode", "-t", "1",
                     "--python-exit-code", "1", "--python-expr", engine.STAMP]

            def launch(*args):
                p = subprocess.run([*flags,*args], cwd=folder, env=env, text=True, timeout=60,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                self.assertEqual(p.returncode, 0, p.stdout)
                return p.stdout

            launch("--python-expr", f"""
import bpy
r=bpy.context.scene.render.image_settings
r.media_type='VIDEO'
r.file_format='FFMPEG'
bpy.context.scene.view_settings.exposure=0.75
bpy.ops.wm.save_as_mainfile(filepath={str(scene)!r})
""")
            before = digest(scene)
            load = f"""
import bpy
assert bpy.ops.wm.open_mainfile(filepath={str(scene)!r},load_ui=False,use_scripts=False)=={{'FINISHED'}}
sc=bpy.context.scene
assert sc.view_settings.exposure==0.75
r=sc.render.image_settings
"""
            launch("--python-expr", load+"""
assert r.media_type=='VIDEO' and r.file_format=='FFMPEG'
try:
    r.file_format='PNG'
except TypeError as e:
    assert 'FFMPEG' in str(e)
else:
    raise RuntimeError('expected the unguarded Blender 5.3 enum error')
""")
            fixed = load+"""
assert r.media_type=='IMAGE'
for fmt in ('PNG','OPEN_EXR','PNG','TARGA_RAW','HDR'):
    r.file_format=fmt
    assert r.file_format==fmt
"""
            launch("-P",HERE/"still_output.py","--python-expr",fixed,"--python-expr",fixed)
            self.assertEqual(digest(scene), before)


if __name__ == "__main__":
    unittest.main()
