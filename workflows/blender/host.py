"""Runs one Blender program: reads it from standard input, calls build(), renders with Cycles and writes movie.mp4."""
import os
import random
import subprocess
import sys

import bpy
import numpy as np

random.seed(17)
np.random.seed(17)
bpy.ops.wm.read_factory_settings(use_empty=True)
program = {"__name__": "submission"}
exec(compile(sys.stdin.read(), "program.py", "exec"), program)
program["build"]()

scene = bpy.context.scene
assert scene.camera is not None
scene.frame_start = 1
scene.frame_end = int(os.environ.get("NBB_FRAMES", "120"))
scene.frame_step = 1

scene.cycles.device = "CPU"
scene.cycles.samples = 10
scene.cycles.use_adaptive_sampling = False
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 4

render = scene.render
render.engine = "CYCLES"
render.use_persistent_data = True
render.threads_mode = "FIXED"
render.threads = 64
render.fps = 24
render.resolution_x = render.resolution_y = 1024
render.resolution_percentage = 100
render.image_settings.file_format = "PNG"
render.image_settings.color_mode = "RGB"
render.image_settings.color_depth = "8"
render.image_settings.compression = 1
render.use_file_extension = True
render.filepath = os.path.abspath("F###")
bpy.ops.render.render(animation=True)

subprocess.run(["ffmpeg", "-loglevel", "error", "-framerate", "24", "-start_number", "1", "-i", "F%03d.png",
                "-frames:v", "120", "-c:v", "libx264", "-threads", "2", "-crf", "13", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", "movie.mp4"], check=True)
