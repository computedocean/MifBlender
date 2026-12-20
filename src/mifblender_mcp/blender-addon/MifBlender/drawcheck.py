# Copyright 2026 Mifsopo. All Rights Reserved.
"""Can this Blender draw with a graphics driver? Asked BEFORE a draw, never by drawing here.

WHY (filed from use, 2026-12-15). EEVEE and Workbench need a graphics driver even for a background render. On a machine
without one Blender does not raise: the process ends ("Couldn't open libEGL.so.1"), and unsaved work goes with it. No
try/except can catch that, so the question is answered first and somewhere else:

  a windowed Blender       has a driver, or it would not be open. Nothing is checked.
  macOS                    every Mac that runs Blender has Metal. Nothing is checked.
  Windows, background      a display adapter with a driver of its own is enough. With none, or with Microsoft's basic
                           one only, a second Blender tries.
  Linux, background        libEGL.so.1 missing is an answer. When it is there, a second Blender tries.

THE SECOND BLENDER is this same program (or the same bpy module in the same Python) with factory settings. It draws one
8 x 8 Workbench frame and says so. If it dies, that is the answer and this session is untouched. It runs once per
session, a few seconds, and only on the machines named above, so a Windows or Mac computer with a card does nothing new.

WITHOUT A DRIVER an op that draws calls engine(): the scene renders with Cycles on the CPU at a small sample count, the
reply names the engine asked for, the one used and why, and every setting is put back. noGpu "refuse" refuses instead.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import subprocess
import sys

import bpy

from . import childproc
from .ops_common import MifOpError

SAMPLES = 16            # the fallback's sample count when the scene's own engine asks for more
CHOICES = ("cycles", "refuse")
_TIMEOUT = 180.0
_START, _MARK = "MIF_ABOUT_TO_DRAW", "MIF_DREW_A_FRAME"
_PROBE = ("import bpy\n"
          "s = bpy.context.scene\n"
          "s.render.engine = 'BLENDER_WORKBENCH'\n"
          "s.render.resolution_x = s.render.resolution_y = 8\n"
          "s.render.resolution_percentage = 100\n"
          "print('%s', flush=True)\n"
          "bpy.ops.render.render(write_still=False)\n"
          "print('%s', flush=True)\n" % (_START, _MARK))
_BASIC_ADAPTERS = ("microsoft basic display", "microsoft basic render")
_STATE = {}


def _windows_adapters():
    """The names of the display adapters Windows lists."""
    class _Device(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("name", ctypes.c_wchar * 32), ("text", ctypes.c_wchar * 128),
                    ("flags", ctypes.c_uint32), ("id", ctypes.c_wchar * 128), ("key", ctypes.c_wchar * 128)]
    found = []
    i = 0
    while i < 64:
        dev = _Device()
        dev.cb = ctypes.sizeof(dev)
        if not ctypes.windll.user32.EnumDisplayDevicesW(None, i, ctypes.byref(dev), 0):
            break
        if dev.text:
            found.append(dev.text)
        i += 1
    return found


def _child_path(paths):
    """sys.path for a second Python that imports the bpy module. NOT the module's own scripts/modules: importing bpy puts
    that folder on sys.path, and its bpy package is the half that needs the compiled one. First in PYTHONPATH it was the
    one the second Python found (seen on Linux, 2026-12-15)."""
    return os.pathsep.join(p for p in paths if p and not os.path.isfile(os.path.join(p, "bpy", "__init__.py")))


def _child_command():
    """(command, environment) that runs _PROBE in a second Blender, or (None, None) when there is no way to start one."""
    exe = bpy.app.binary_path
    if exe and os.path.isfile(exe) and not getattr(bpy.app, "module", False):
        cmd = [exe, "-b", "--factory-startup", "-noaudio"]
        # the backend this session was started with: another one could answer differently
        if "--gpu-backend" in sys.argv[:-1]:
            cmd += ["--gpu-backend", sys.argv[sys.argv.index("--gpu-backend") + 1]]
        return cmd + ["--python-expr", _PROBE], None
    if not sys.executable or not os.path.isfile(sys.executable):
        return None, None
    env = dict(os.environ, PYTHONPATH=_child_path(sys.path))
    return [sys.executable, "-c", _PROBE], env


def _ask_child():
    """(True | False | None, why). None: the second Blender gave no answer."""
    cmd, env = _child_command()
    if cmd is None:
        return None, "no second Blender could be started to try a draw"
    try:
        done = subprocess.run(cmd, **childproc.hidden(dict(stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                                           stderr=subprocess.STDOUT, timeout=_TIMEOUT, env=env)))
    except subprocess.TimeoutExpired:
        return None, "a second Blender had not finished one 8 x 8 frame after %d s" % _TIMEOUT
    except OSError as exc:
        return None, "a second Blender could not be started (%s)" % exc
    text = done.stdout.decode("utf-8", "replace")
    if _MARK in text:
        return True, "a second Blender drew a frame"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if _START not in text:
        return None, ("a second Blender ended before it tried to draw (code %s: %s)"
                      % (done.returncode, (lines or ["nothing said"])[-1][:200]))
    lines = [ln for ln in lines if ln != _START]
    told = [ln for ln in lines if any(w in ln.lower() for w in ("egl", "opengl", "vulkan", "gpu", "graphics", "display"))]
    said = (told or lines or ["nothing"])[-1]
    return False, ("a second Blender that tried to draw one frame ended with code %s and said: %s"
                   % (done.returncode, said[:200]))


def _find_out():
    if not bpy.app.background:
        return True, "this Blender has a window"
    if sys.platform == "darwin":
        return True, "macOS"
    if sys.platform.startswith("win"):
        try:
            names = _windows_adapters()
        except (OSError, AttributeError):
            names = []
        if any(not n.lower().startswith(_BASIC_ADAPTERS) for n in names):
            return True, "a display adapter with its own driver"
        return _ask_child()
    try:
        ctypes.CDLL("libEGL.so.1")
    except OSError:
        return False, "the graphics library libEGL.so.1 is not installed"
    return _ask_child()


def state():
    """{"canDraw": True | False | None, "reason"} for this session, found once. None: no answer, so nothing is changed."""
    if not _STATE:
        can, why = _find_out()
        _STATE.update(canDraw=can, reason=why)
    return dict(_STATE)


def can_draw():
    """False only when it is known that a draw would end this Blender."""
    return state()["canDraw"] is not False


def choice(value):
    """A noGpu parameter, checked."""
    got = "cycles" if value is None else value
    if not isinstance(got, str) or got.lower() not in CHOICES:
        raise MifOpError("noGpu is \"cycles\" (the default: on a machine with no graphics driver, render with Cycles on "
                         "the CPU) or \"refuse\", not %r. NOTHING was rendered." % (value,))
    return got.lower()


def draws(engine):
    return "EEVEE" in engine or "WORKBENCH" in engine


def grease_pencil(sc):
    return [o for o in sc.objects if o.type in ("GPENCIL", "GREASEPENCIL") and not o.hide_render]


def _compositor_on_gpu(sc):
    if getattr(sc.render, "compositor_device", "CPU") != "GPU" or not sc.render.use_compositing:
        return False
    return (getattr(sc, "compositing_node_group", None) or getattr(sc, "node_tree", None)) is not None


def needs_driver(sc):
    """What in this scene's render draws with the graphics driver, as words; empty when nothing does. Grease pencil and a
    GPU compositor do so under Cycles too."""
    out = []
    if draws(sc.render.engine):
        out.append("the engine %s" % sc.render.engine)
    if grease_pencil(sc):
        out.append("grease pencil objects")
    if _compositor_on_gpu(sc):
        out.append("the compositor, set to the GPU")
    return out


def refusal(what, tail="NOTHING was rendered."):
    return MifOpError("%s needs a graphics driver and this machine has none that Blender can use: %s. Drawing anyway "
                      "would end Blender and lose unsaved work. Install a driver (on Linux without a card, Mesa's "
                      "software driver: the packages libegl1 and libgl1-mesa-dri), or leave noGpu at \"cycles\" to "
                      "render on the CPU. %s" % (what[:1].upper() + what[1:], state()["reason"], tail))


def use_cycles(sc, undo):
    """Switch `sc` to Cycles on the CPU for one render; every write adds its way back to undo (run newest first)."""
    def put(holder, attr, value):
        if hasattr(holder, attr) and getattr(holder, attr) != value:
            undo.append(lambda h=holder, a=attr, v=getattr(holder, attr): setattr(h, a, v))
            setattr(holder, attr, value)

    count = SAMPLES
    eevee = getattr(sc, "eevee", None)
    if "EEVEE" in sc.render.engine and eevee is not None:
        count = min(SAMPLES, max(1, int(getattr(eevee, "taa_render_samples", SAMPLES))))
    switching = draws(sc.render.engine)
    if switching:
        before = sc.render.engine
        try:
            sc.render.engine = "CYCLES"
        except TypeError:
            import addon_utils                                  # noqa: PLC0415
            addon_utils.enable("cycles")
            try:
                sc.render.engine = "CYCLES"
            except TypeError:
                raise refusal("the engine %s" % before + " (and this Blender has no Cycles to use instead)")
        undo.append(lambda: setattr(sc.render, "engine", before))
        put(sc.cycles, "samples", count)
    put(sc.cycles, "device", "CPU")
    put(sc.cycles, "denoising_use_gpu", False)
    put(sc.render, "compositor_device", "CPU")
    hidden = [o.name for o in grease_pencil(sc)]
    for o in grease_pencil(sc):
        put(o, "hide_render", True)
    return hidden


def put_back(undo):
    while undo:
        step = undo.pop()
        try:
            step()
        except (ReferenceError, TypeError, AttributeError, RuntimeError):      # noqa: PERF203 - put back what can be
            pass


def report(asked, used, hidden=()):
    """The reply fields that say a render did not run as asked."""
    out = {"engineAsked": asked, "engineUsed": used,
           "engineReason": "no graphics driver here: %s" % state()["reason"],
           "engineNote": "rendered with Cycles on the CPU, which is slower than %s and does not look exactly the same. "
                         "The scene's engine was put back. noGpu \"refuse\" refuses instead." % asked
                         if asked != used else "rendered on the CPU; the scene's settings were put back."}
    if hidden:
        out["notDrawn"] = list(hidden)[:50]
        out["notDrawnNote"] = "grease pencil is drawn with a graphics driver whatever the engine, so it is missing here"
    return out


@contextlib.contextmanager
def engine(sc, no_gpu="cycles", tail="NOTHING was rendered.", also=None):
    """Around a render of `sc`: yields None and changes nothing where the render can draw, or needs no driver. Elsewhere
    the scene is on Cycles and the CPU until the block ends, and the reply fields are yielded. `also` is the engine the
    caller is about to switch to itself, when the scene does not say so yet."""
    need = needs_driver(sc) + (["the engine %s" % also] if also else [])
    if not need or can_draw():
        yield None
        return
    if no_gpu == "refuse":
        raise refusal(" and ".join(need), tail)
    asked, undo = also or sc.render.engine, []
    try:
        hidden = use_cycles(sc, undo)
        yield report(asked, sc.render.engine, hidden)
    finally:
        put_back(undo)


def child_script():
    """Python for a second Blender (render_animation) that makes the same switch there, on its active scene."""
    return ("import bpy\n"
            "s = bpy.context.scene\n"
            "if 'CYCLES' not in s.render.engine:\n"
            "    n = getattr(s.eevee, 'taa_render_samples', %d) if 'EEVEE' in s.render.engine else %d\n"
            "    s.render.engine = 'CYCLES'\n"
            "    s.cycles.samples = max(1, min(n, %d))\n"
            "s.cycles.device = 'CPU'\n"
            "if hasattr(s.render, 'compositor_device'):\n"
            "    s.render.compositor_device = 'CPU'\n"
            "for o in s.objects:\n"
            "    if o.type in ('GPENCIL', 'GREASEPENCIL'):\n"
            "        o.hide_render = True\n"
            "print('no graphics driver: rendering with Cycles on the CPU, %%d samples' %% s.cycles.samples, flush=True)\n"
            % (SAMPLES, SAMPLES, SAMPLES))
