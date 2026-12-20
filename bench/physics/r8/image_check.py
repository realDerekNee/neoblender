"""Apply the missing-file regression to any compiled node exporter's source root."""
import sys
from types import SimpleNamespace as Obj
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).resolve() / "bench/production"))
from node_graph import Compiler, Unsupported

graph = Compiler(Path("."), {})
image = Obj(source="FILE", size=(0, 0), name="absent.jpg", has_data=False,
            is_float=False, colorspace_settings=Obj(name="sRGB"))
tex = Obj(image=image)
assert graph.image(tex, graph.zero, False) == graph.literal((1., 0., 1., 1.))
assert graph.image(tex, graph.zero, True) == graph.one
assert len(graph.issues) == 1 and "absent.jpg" in graph.issues[0]
assert not graph.images
image.source = "GENERATED"
try:
    graph.image(tex, graph.zero, True)
except Unsupported:
    pass
else:
    raise AssertionError("invalid generated image accepted")
print(sys.argv[1], "OK")
