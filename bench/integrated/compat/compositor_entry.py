"""Legacy launch hook. Native pass resolution now lives in huge/composite.py.

Keep this entry point for callers that supply two Blender -P arguments.
Never rewire Render Layers to a projected grid or to another socket.
"""
