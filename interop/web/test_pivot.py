"""python3 interop/web/test_pivot.py (numpy only)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pivot import centre_distance  # noqa: E402

ROOM = [2.0, 3, 4, 5, 6, 7, 8, 9, 10, 11]
# a room: its middle is among what the frame shows
assert centre_distance(7.0, None, ROOM, ROOM[3:]) is None
assert centre_distance(7.0, 3.3, ROOM, ROOM[3:]) is None
# hills behind the camera pull the middle back to it: the lens says what the picture is about
assert centre_distance(-0.3, 6.6, ROOM, ROOM[3:]) == 6.6
# a lens focused on nothing in the frame says nothing
assert abs(centre_distance(-0.3, 200.0, ROOM, [4, 5, 6, 7, 8]) - 5) < 1e-9
# hills far ahead push it past everything
assert abs(centre_distance(490.0, None, ROOM, [4, 5, 6, 7, 8]) - 5) < 1e-9
# nothing much in view (open sky): the viewer's own rule
assert centre_distance(-1.0, None, [4.0], []) is None
print("pivot ok")
