"""Runs one Pure Code program: reads it from standard input, calls frame(0) to frame(119) and writes movie.mp4.

The checks hold the program to the rules of the workflow. They are not a security boundary: use a sandbox.
"""
import ast
import random
import subprocess
import sys

import numpy as np

MODULES = {"math", "random", "numpy"}
FORBIDDEN = {"open", "exec", "eval", "compile", "getattr", "setattr", "globals", "locals", "vars", "breakpoint",
             "system", "popen", "ctypes", "ctypeslib", "load_library",
             "fromfile", "tofile", "load", "loadtxt", "savez", "save", "savetxt", "memmap"}

tree = ast.parse(sys.stdin.read())
for node in ast.walk(tree):
    if isinstance(node, ast.Import) and any(alias.name not in MODULES for alias in node.names):
        raise ValueError("import outside Pure Code")
    if isinstance(node, ast.ImportFrom) and (node.module not in MODULES or node.level):
        raise ValueError("import outside Pure Code")
    if isinstance(node, (ast.Name, ast.Attribute)):
        name = node.id if isinstance(node, ast.Name) else node.attr
        if name.startswith("__") or name in FORBIDDEN:
            raise ValueError("operation outside Pure Code: " + name)

random.seed(17)
np.random.seed(17)
program = {"__name__": "submission"}
exec(compile(tree, "submission.py", "exec"), program)

with subprocess.Popen(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1024x1024", "-r", "24",
                       "-i", "-", "-an", "-c:v", "libx264", "-threads", "4", "-crf", "13", "-pix_fmt", "yuv420p",
                       "-movflags", "+faststart", "movie.mp4"], stdin=subprocess.PIPE) as ffmpeg:
    for i in range(120):
        image = program["frame"](i)
        assert isinstance(image, np.ndarray) and image.shape == (1024, 1024, 3) and image.dtype == np.uint8, \
            ("Frame format", i, getattr(image, "shape", None), getattr(image, "dtype", None))
        ffmpeg.stdin.write(image.tobytes())
assert ffmpeg.returncode == 0
