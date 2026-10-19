# -*- coding: utf-8 -*-
"""
Choice of the graphics card that draws the viewer window.

On a laptop with hybrid graphics (an Intel GPU drives the screen, an NVIDIA GPU is used for
compute), OpenGL contexts are created on the Intel GPU unless the process asks for NVIDIA
PRIME render offload through two environment variables.  On the Intel GPU, CUDA cannot share
the window's vertex buffers (CUDA error 999 in wp_cuda_graphics_register_gl_buffer), and Warp
falls back to copying the particle transforms through host memory on every frame.

prefer_nvidia() tries the offload in a child process first: it opens a hidden window with the
two variables set and reads GL_RENDERER.  Only if that renderer is the NVIDIA GPU are the
variables set in this process; a failed or foreign probe leaves the default card in place, so
a machine without the NVIDIA GL library still gets a window.  The variables must be set before
pyglet opens its first window, so this module imports nothing from pyglet or Warp.
"""
import os
import subprocess
import sys

_OFFLOAD = {"__NV_PRIME_RENDER_OFFLOAD": "1", "__GLX_VENDOR_LIBRARY_NAME": "nvidia"}

_PROBE = """
import ctypes, pyglet
from pyglet import gl
w = pyglet.window.Window(16, 16, visible=False)
print(ctypes.cast(gl.glGetString(gl.GL_RENDERER), ctypes.c_char_p).value.decode())
w.close()
"""


def prefer_nvidia(timeout=30.0):
    """Ask for PRIME render offload if it gives an NVIDIA context.

    Returns (ok, message): ok is True when the window will be drawn on the NVIDIA GPU.
    """
    if any(k in os.environ for k in _OFFLOAD):
        return True, "graphics card chosen by the environment (__NV_PRIME_RENDER_OFFLOAD / __GLX_VENDOR_LIBRARY_NAME)"

    # Probe the default context first without offload variables. If the default graphics card
    # is already an NVIDIA GPU (e.g. on desktops or discrete-display laptops), setting PRIME
    # offload breaks GLX presentation to the native display and produces a black window.
    try:
        res = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True,
                             text=True, timeout=timeout)
        out = res.stdout.strip().splitlines()
        renderer = out[-1] if out else ""
        if res.returncode == 0 and "NVIDIA" in renderer.upper():
            return True, f"window drawn on {renderer}"
    except (OSError, subprocess.TimeoutExpired):
        pass

    # If the default card is not NVIDIA (e.g. Intel/AMD on a hybrid laptop), attempt PRIME offload.
    env = dict(os.environ, **_OFFLOAD)
    try:
        res = subprocess.run([sys.executable, "-c", _PROBE], env=env, capture_output=True,
                             text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"the NVIDIA OpenGL probe did not finish ({e})"
    out = res.stdout.strip().splitlines()
    renderer = out[-1] if out else ""
    if res.returncode == 0 and "NVIDIA" in renderer.upper():
        os.environ.update(_OFFLOAD)
        return True, f"window drawn on {renderer}"
    err = res.stderr.strip().splitlines()
    if renderer:
        reason = f"with offload requested, the context still came up on {renderer}"
    else:
        reason = err[-1] if err else f"exit code {res.returncode}"
    return False, f"the NVIDIA GPU cannot open an OpenGL window here ({reason})"
