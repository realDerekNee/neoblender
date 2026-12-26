"""Blender command-line prelude for the unified still-frame workers.

The primary .blend is opened *inside* the worker. A command-line format
override before that load would simply be discarded. Leave the source file,
the output nodes, the view transform and both reference producers alone.
"""
import bpy


@bpy.app.handlers.persistent
def select_image_output(*_):
    settings = bpy.context.scene.render.image_settings
    if getattr(settings, "media_type", "IMAGE") == "VIDEO":
        settings.media_type = "IMAGE"


select_image_output()
bpy.app.handlers.load_post.append(select_image_output)
