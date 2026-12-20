"""MifBlender ops: game-asset bakes - vertex animation textures, Pivot Painter 2 data, hair cards, and a whole bake set out
of process (1.3 gap audit, 2026-10-19).

THE GAP. Unreal's bake_vertex_animation bakes SKELETAL animation only, so a cloth, a fluid surface or a destruction made in
Blender reached the engine only as Alembic; a tree built here reached Unreal with no per-branch wind data for the engine's
Pivot Painter 2 functions; a groom had no route to cards; and a bake set ran map by map on the main thread, where a 4K
multi-map bake passes the bridge's ceiling and reports a timeout while it keeps running.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
import time

import bpy

from . import childproc
from .ops_common import (MifOpError, caller_deadline, caller_gave_up, check_output_path, check_writable_dir, finite_float, get_object,
                         reject_unknown, remove_objects, require_editable, set_data_colorspace, take, take_bool, take_float,
                         take_int)


def _folder(params, tail):
    raw = take(params, "folder", required=True, kind=str)
    d = os.path.abspath(bpy.path.abspath(raw))
    try:
        check_writable_dir(d)
    except (OSError, ValueError) as exc:   # ValueError: a NUL in the path
        raise MifOpError("the folder '%s' cannot be written (%s). %s" % (d, exc, tail))
    return d


def _write_image(np, name, rgba, path, fmt):
    """A float Non-Color image from (h, w, 4), saved through save_image as EXR 32 or PNG 16; removed after."""
    from .ops_image import op_save_image                       # noqa: PLC0415
    h, w = rgba.shape[:2]
    im = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True)
    try:
        set_data_colorspace(im.colorspace_settings)
        im.pixels.foreach_set(np.ascontiguousarray(rgba, dtype=np.float32).ravel())
        im.update()
        req = {"image": im.name, "filepath": path, "format": fmt, "colorDepth": 32 if fmt == "OPEN_EXR" else 16}
        saved = op_save_image(req)
    finally:
        bpy.data.images.remove(im)
    return saved


# --------------------------------------------------------------------------------------------- bake_vertex_animation

_VAT_KEYS = ("object", "frameRange", "folder", "name", "format", "normals", "unrealAxes", "maxFrames")


def op_bake_vertex_animation(params):
    """Bake a deforming mesh over a frame range into vertex animation textures - a position-offset texture and a normal
    texture, one row per frame and one column per vertex - and a rest mesh whose UV channel VAT_UV gives each vertex its
    column; for the engine's vertex-animation material path. The pair of Unreal's bake_vertex_animation (skeletal only).

    params:
      object (str)          a mesh deformed by its modifiers (cloth, a fluid surface of fixed topology, shape keys,
                            geometry nodes, an armature) - evaluated per frame
      frameRange ([s, e])   default the scene's; maxFrames (default 1000) caps it
      folder (str), name    the files <name>_Offset.<ext>, <name>_Normal.<ext> (name default VAT_<object>)
      format (str)          OPEN_EXR (default: 32-bit float offsets, exact) | PNG (16-bit, offsets normalized to the bounds)
      normals (bool)        write the normal texture (default true)
      unrealAxes (bool)     default true: offsets in Unreal's frame - centimeters, Y negated - as every send here
    A changing vertex count is refused, naming the frame (remesh to fixed topology, or use Alembic). The rest mesh is a new
    object <name>_Rest at the first frame's shape. Reply: vertices, frames, the offset bounds (min / max per axis) a PNG
    is normalized to, the files and the rest object.
    """
    reject_unknown(params, _VAT_KEYS, "bake_vertex_animation")
    tail = "NOTHING was written."
    import numpy as np                                          # noqa: PLC0415
    obj = get_object(take(params, "object", required=True, kind=str), want_mesh=True)
    sc = bpy.context.scene
    fr = params.get("frameRange") or [sc.frame_start, sc.frame_end]
    if not isinstance(fr, list) or len(fr) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in fr) \
            or fr[1] < fr[0]:
        raise MifOpError("frameRange is [start, end] whole frames, got %r. %s" % (fr, tail))
    nf = fr[1] - fr[0] + 1
    if nf > take_int(params, "maxFrames", default=1000):
        raise MifOpError("%d frames is over maxFrames (default 1000) - one texture row per frame. %s" % (nf, tail))
    fmt = str(take(params, "format", default="OPEN_EXR", kind=str)).upper()
    if fmt not in ("OPEN_EXR", "PNG"):
        raise MifOpError("format is OPEN_EXR or PNG, got %r. %s" % (fmt, tail))
    folder = _folder(params, tail)
    name = take(params, "name", default="VAT_%s" % obj.name, kind=str)
    ue = take_bool(params, "unrealAxes", default=True)
    want_n = take_bool(params, "normals", default=True)
    # THE FILE NAMES ARE CHECKED BEFORE THE BAKE (2026-10-28, the version matrix's corrupted-value pass): a name holding
    # a control character was refused by save_image only after the frames were evaluated and the rest mesh made, and
    # the refusal left that mesh in the file.
    ext = ".exr" if fmt == "OPEN_EXR" else ".png"
    for part in ("_Offset",) + (("_Normal",) if want_n else ()):
        check_output_path(name + part, os.path.join(folder, name + part + ext), "baked")
    saved_frame = sc.frame_current
    pos, nrm, counts = [], [], []
    rest_mesh = None
    try:
        for k, f in enumerate(range(fr[0], fr[1] + 1)):
            sc.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            ev = obj.evaluated_get(dg)
            me = ev.to_mesh()
            try:
                n = len(me.vertices)
                counts.append(n)
                if counts[0] != n:
                    raise MifOpError("the mesh has %d vertices at frame %d and %d at frame %d - a vertex animation texture "
                                     "needs one topology; remesh to a fixed one, or send it as Alembic. %s"
                                     % (counts[0], fr[0], n, f, tail))
                if n > 16384:
                    raise MifOpError("%d vertices is over 16384, the widest texture this writes. %s" % (n, tail))
                a = np.empty(n * 3, dtype=np.float32)
                me.vertices.foreach_get("co", a)
                pos.append(a.reshape(n, 3))
                if want_n:
                    b = np.empty(n * 3, dtype=np.float32)
                    me.vertices.foreach_get("normal", b)
                    nrm.append(b.reshape(n, 3))
                if k == 0:
                    rest_mesh = bpy.data.meshes.new_from_object(ev, depsgraph=dg)
            finally:
                ev.to_mesh_clear()
    except Exception:
        if rest_mesh is not None:
            bpy.data.meshes.remove(rest_mesh)
        raise
    finally:
        sc.frame_set(saved_frame)
    P = np.stack(pos)                       # (frames, verts, 3)
    off = P - P[0]
    # IN THE REST ASSET'S FRAME (cross-tool audit X-15, 2026-12-11): the rest object takes the source's world matrix and
    # a send writes it round its origin with location and rotation out and SCALE KEPT (export_mesh localSpace, Blender's
    # decompose), so a vertex moving 1 BU in the mesh of an object scaled 2 moves 2 BU in the asset - the texture held 1.
    # The material carries the offset from local to world, which brings the rotation back. Each axis is scaled by the
    # object's decomposed scale (non-uniform too), and the scene's unit scale goes in with the metres (X-10).
    obj_scale = list(obj.matrix_world.decompose()[2])
    if ue:
        cm = 100.0 * float(sc.unit_settings.scale_length)
        off = off * np.array([cm * obj_scale[0], -cm * obj_scale[1], cm * obj_scale[2]], dtype=np.float32)
    lo, hi = off.reshape(-1, 3).min(axis=0), off.reshape(-1, 3).max(axis=0)
    rgba = np.ones((nf, P.shape[1], 4), dtype=np.float32)
    if fmt == "PNG":
        span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
        rgba[..., :3] = (off - lo) / span
    else:
        rgba[..., :3] = off
    files = {}
    try:
        s = _write_image(np, name + "_Offset", rgba, os.path.join(folder, name + "_Offset" + ext), fmt)
        files["offset"] = s["file"]
        if want_n:
            N = np.stack(nrm)
            if ue:
                # a normal goes through a scale by its inverse (the inverse transpose of a diagonal), then unit length
                inv = [1.0 / v if abs(v) > 1e-12 else 0.0 for v in obj_scale]
                N = N * np.array([inv[0], -inv[1], inv[2]], dtype=np.float32)
                N = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-12)
            rn = np.ones((nf, P.shape[1], 4), dtype=np.float32)
            rn[..., :3] = N * 0.5 + 0.5
            s = _write_image(np, name + "_Normal", rn, os.path.join(folder, name + "_Normal" + ext), fmt)
            files["normal"] = s["file"]
    except Exception:
        # nothing is linked yet: the rest mesh is the one datablock this call has made
        bpy.data.meshes.remove(rest_mesh)
        raise
    # THE REST MESH: the first frame's shape, with VAT_UV holding each vertex's column (and row 0)
    nv = P.shape[1]
    uv = rest_mesh.uv_layers.new(name="VAT_UV")
    loops_v = np.empty(len(rest_mesh.loops), dtype=np.int32)
    rest_mesh.loops.foreach_get("vertex_index", loops_v)
    co = np.zeros((len(loops_v), 2), dtype=np.float32)
    co[:, 0] = (loops_v + 0.5) / nv
    co[:, 1] = 0.5 / nf
    uv.data.foreach_set("uv", co.ravel())
    rest = bpy.data.objects.new(name + "_Rest", rest_mesh)
    rest.matrix_world = obj.matrix_world.copy()
    for c in obj.users_collection:
        c.objects.link(rest)
    moved = float(np.abs(off).max())
    out = {"object": obj.name, "vertices": nv, "frames": nf, "frameRange": fr, "format": fmt, "files": files,
           "fps": round(sc.render.fps / sc.render.fps_base, 6),
           "restObject": rest.name, "uvLayer": "VAT_UV", "uvLayerIndex": len(rest_mesh.uv_layers) - 1,
           "objectScale": [round(v, 6) for v in obj_scale],
           "bounds": {"min": [round(float(c), 6) for c in lo], "max": [round(float(c), 6) for c in hi]},
           "units": "cm, Unreal axes (Y negated)" if ue else "Blender units, Blender axes",
           "encoding": ("offset = position - first frame, raw floats" if fmt == "OPEN_EXR" else
                        "offset normalized to bounds: value = (offset - min) / (max - min)"),
           "maxOffset": round(moved, 6)}
    if moved < 1e-6:
        out["warning"] = "no vertex moved over the range - the mesh is not animated there"
    return out


# --------------------------------------------------------------------------------------------- bake_pivot_painter

_PP_KEYS = ("object", "collection", "folder", "name", "format", "uvLayer", "parentIndexEncoding")


def _int_as_float(i):
    return struct.unpack("<f", struct.pack("<i", int(i)))[0]


def op_bake_pivot_painter(params):
    """Bake each element of a model - each loose part of a mesh, or each object of a collection - to Pivot Painter 2 data:
    a pivot position + parent index texture, an X axis + X extent texture, and a UV channel holding each element's pixel.

    params:
      object (str)              a mesh whose LOOSE PARTS are the elements (a tree built with build_tree / build_plant:
                                trunk, branches, leaves) - the hierarchy is inferred: each part's parent is the larger part
                                nearest its pivot, its pivot the part's point nearest that parent (the root part: its
                                lowest point); or
      collection (str)          objects as elements, the hierarchy from their parenting, each pivot its origin and its X
                                axis its local X
      folder (str), name        <name>_PivotPos_ParentIndex.exr and <name>_XVector_XExtent.<ext> (name default PP_<model>)
      format (str)              OPEN_EXR (default; the pivot texture is always 32-bit float EXR) - the X-vector texture
                                is written PNG 16 when format is PNG
      uvLayer (str)             default "PivotPainter"
      parentIndexEncoding (str) INT_AS_FLOAT (default: Pivot Painter 2's - the index's integer bits read as a float) |
                                FLOAT (the index as a plain number)
    Encoding (Unreal units: centimeters, Y negated): pivot texture RGB = pivot position, A = the parent's index (an element
    with no parent points at itself); X texture RGB = the X axis * 0.5 + 0.5, A = the X extent / 2048 cm. Reply: elements,
    hierarchy depth, per element its parent and extent, the textures and the UV layer.
    """
    reject_unknown(params, _PP_KEYS, "bake_pivot_painter")
    tail = "NOTHING was written."
    if (params.get("object") is None) == (params.get("collection") is None):
        raise MifOpError("give object (loose parts are the elements) or collection (objects are). %s" % tail)
    enc = str(take(params, "parentIndexEncoding", default="INT_AS_FLOAT", kind=str)).upper()
    if enc not in ("INT_AS_FLOAT", "FLOAT"):
        raise MifOpError("parentIndexEncoding is INT_AS_FLOAT or FLOAT, got %r. %s" % (enc, tail))
    fmt = str(take(params, "format", default="OPEN_EXR", kind=str)).upper()
    if fmt not in ("OPEN_EXR", "PNG"):
        raise MifOpError("format is OPEN_EXR or PNG, got %r. %s" % (fmt, tail))
    folder = _folder(params, tail)
    uv_name = take(params, "uvLayer", default="PivotPainter", kind=str)
    # AFTER THE REFUSALS: a call that is refused must not need numpy or mathutils (the offline refusal sweep has neither).
    import numpy as np                                          # noqa: PLC0415
    from mathutils import Vector                               # noqa: PLC0415
    from mathutils.kdtree import KDTree                        # noqa: PLC0415
    to_ue = Vector((100.0, -100.0, 100.0))
    elements = []      # dicts: pivot (world), xaxis (world unit), extent (world), parent index, verts or object

    if params.get("object") is not None:
        obj = get_object(take(params, "object", kind=str), want_mesh=True)
        me = obj.data
        model = obj.name
        import bmesh                                            # noqa: PLC0415
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        seen, parts = set(), []
        for v in bm.verts:
            if v.index in seen:
                continue
            stack, comp = [v], []
            seen.add(v.index)
            while stack:
                x = stack.pop()
                comp.append(x.index)
                for e in x.link_edges:
                    o = e.other_vert(x)
                    if o.index not in seen:
                        seen.add(o.index)
                        stack.append(o)
            parts.append(comp)
        bm.free()
        mw = obj.matrix_world
        wco = [mw @ v.co for v in me.vertices]
        parts.sort(key=len, reverse=True)
        trees = []
        for comp in parts:
            t = KDTree(len(comp))
            for i in comp:
                t.insert(wco[i], i)
            t.balance()
            trees.append(t)
        for k, comp in enumerate(parts):
            parent = k
            pivot = min((wco[i] for i in comp), key=lambda p: p.z)
            if k > 0:
                best = None
                for j in range(k):                 # larger parts only: the hierarchy runs from big to small
                    for i in comp:
                        co, _idx, d = trees[j].find(wco[i])
                        if best is None or d < best[0]:
                            best = (d, j, wco[i])
                parent, pivot = best[1], best[2]
            far = max((wco[i] for i in comp), key=lambda p: (p - pivot).length)
            xa = far - pivot
            elements.append({"name": "part %d" % k, "verts": comp, "parent": parent, "pivot": pivot,
                             "xaxis": xa.normalized() if xa.length > 1e-9 else Vector((1, 0, 0)), "extent": xa.length})
        targets = [(obj, {i: k for k, comp in enumerate(parts) for i in comp})]
    else:
        coll = bpy.data.collections.get(take(params, "collection", kind=str))
        if coll is None:
            raise MifOpError("no collection named '%s'. %s" % (params["collection"], tail))
        objs = [o for o in coll.all_objects if o.type == "MESH"]
        if not objs:
            raise MifOpError("collection '%s' holds no mesh. %s" % (coll.name, tail))
        objs.sort(key=lambda o: len(o.parent_recursive) if hasattr(o, "parent_recursive") else 0)
        index = {o.name: k for k, o in enumerate(objs)}
        model = coll.name
        for o in objs:
            mw = o.matrix_world
            xa = (mw.to_3x3() @ Vector((1, 0, 0)))
            ext = max(((mw @ v.co) - mw.translation).dot(xa.normalized()) for v in o.data.vertices) if len(
                o.data.vertices) else 0.0
            p = o.parent
            while p is not None and p.name not in index:
                p = p.parent
            elements.append({"name": o.name, "parent": index[p.name] if p is not None else index[o.name],
                             "pivot": mw.translation.copy(), "xaxis": xa.normalized(), "extent": max(ext, 0.0)})
        targets = [(o, {i: index[o.name] for i in range(len(o.data.vertices))}) for o in objs]
    n = len(elements)
    w = int(math.ceil(math.sqrt(n)))
    h = int(math.ceil(n / float(w)))
    piv = np.zeros((h, w, 4), dtype=np.float32)
    xv = np.zeros((h, w, 4), dtype=np.float32)
    depth = 0
    for k, el in enumerate(elements):
        x, y = k % w, k // w
        p = Vector([el["pivot"][i] * to_ue[i] for i in range(3)])
        a = Vector((el["xaxis"].x, -el["xaxis"].y, el["xaxis"].z))
        piv[y, x, :3] = list(p)
        piv[y, x, 3] = _int_as_float(el["parent"]) if enc == "INT_AS_FLOAT" else float(el["parent"])
        xv[y, x, :3] = [c * 0.5 + 0.5 for c in a]
        xv[y, x, 3] = min(1.0, el["extent"] * 100.0 / 2048.0)
        d, j = 0, k
        while elements[j]["parent"] != j and d < n:
            j = elements[j]["parent"]
            d += 1
        depth = max(depth, d)
    name = take(params, "name", default="PP_%s" % model, kind=str)
    files = {"pivotPosParentIndex": _write_image(np, name + "_PivotPos", piv,
                                                 os.path.join(folder, name + "_PivotPos_ParentIndex.exr"),
                                                 "OPEN_EXR")["file"],
             "xVectorXExtent": _write_image(np, name + "_XVector", xv,
                                            os.path.join(folder, name + "_XVector_XExtent" +
                                                         (".exr" if fmt == "OPEN_EXR" else ".png")), fmt)["file"]}
    uv_indices = set()
    for o, vmap in targets:
        me = o.data
        uv = me.uv_layers.get(uv_name) or me.uv_layers.new(name=uv_name)
        for li, lp in enumerate(me.loops):
            k = vmap[lp.vertex_index]
            uv.data[li].uv = ((k % w + 0.5) / w, (k // w + 0.5) / h)
        uv_indices.add(me.uv_layers.find(uv_name))
    rows = [{"element": el["name"], "parent": el["parent"], "extentCm": round(el["extent"] * 100.0, 4)}
            for el in elements[:200]]
    # THE MESH OBJECTS THE UVs WERE WRITTEN ON, in element order - what a send exports. model is a label: for a
    # collection it is the COLLECTION's name, and mif_send_to_unreal sent the object of that name, or failed after
    # the bake had written the UVs (cross-tool audit X-16, 2026-12-11).
    return {"model": model, "meshObjects": [o.name for o, _vmap in targets], "elements": n, "hierarchyDepth": depth,
            "textureSize": [w, h], "files": files, "uvLayer": uv_name, "parentIndexEncoding": enc, "elementsList": rows,
            # the layer's index, the UV channel it becomes in Unreal; null when the collection's meshes hold it at different ones
            "uvLayerIndex": uv_indices.pop() if len(uv_indices) == 1 else None,
            "units": "cm, Unreal axes (Y negated)", "extentEncoding": "A = X extent / 2048 cm"}


# --------------------------------------------------------------------------------------------- hair_to_cards

_HC_KEYS = ("object", "cards", "segments", "width", "taper", "name", "atlas", "iterations")


def _strands(obj):
    """World-space point lists, one per strand: a Curves object's curves, or a mesh's hair particles (evaluated)."""
    mw = obj.matrix_world
    if obj.type == "CURVES":
        cd = obj.data
        pts = [mw @ p.position for p in cd.points]
        out = []
        for c in cd.curves:
            out.append(pts[c.first_point_index:c.first_point_index + c.points_length])
        return out
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    out = []
    for ps in ev.particle_systems:
        if ps.settings.type != "HAIR":
            continue
        # co_hair gives each step of a strand as drawn (the root moved onto the surface) - hair_keys' own coordinates
        # are in the particle's hair space, which put every root at one point (measured on 5.0.1)
        steps = 2 ** ps.settings.display_step
        for i in range(len(ps.particles)):
            out.append([ps.co_hair(ev, particle_no=i, step=s).copy() for s in range(steps + 1)])
    return out


def op_hair_to_cards(params):
    """Turn hair - a Curves object (4.2+) or a mesh's hair particles - into game hair cards: strands clumped into N cards by
    their roots, a ribbon per card along its clump's mean strand, tapered toward the tip and turned to face out, each card
    in its own atlas cell (V 0 at the root to 1 at the tip).

    params:
      object (str)        the hair
      cards (int)         cards made (default 24; at most one per strand)
      segments (int)      ribbon segments along each card (default 6)
      width (float)       card width at the root, world units (default: twice the clump's spread, at least 1 mm)
      taper (float)       the tip's width as a fraction of the root's (default 0.3)
      atlas ([cols, rows])  the atlas grid (default the smallest square holding every card)
      name (str)          the new mesh object (default <object>_Cards)
    Reply: cards, triangles, the atlas grid and cell size, strands read. A strand-atlas bake (color, alpha, depth from the
    strands) is not made here - bake_texture onto the cards from the hair does it.
    """
    reject_unknown(params, _HC_KEYS, "hair_to_cards")
    tail = "NOTHING was made."
    from mathutils import Vector                               # noqa: PLC0415
    obj = get_object(take(params, "object", required=True, kind=str))
    if obj.type not in ("CURVES", "MESH"):
        raise MifOpError("'%s' is a %s - give a Curves object or a mesh with hair particles. %s" % (obj.name, obj.type, tail))
    strands = [s for s in _strands(obj) if len(s) >= 2]
    if not strands:
        raise MifOpError("'%s' has no hair strands (no curves, no hair particle system). %s" % (obj.name, tail))
    n_cards = min(take_int(params, "cards", default=24), len(strands))
    seg = take_int(params, "segments", default=6)
    if n_cards < 1 or not 1 <= seg <= 64:
        raise MifOpError("cards is 1 or more and segments 1-64. %s" % tail)
    taper = take_float(params, "taper", default=0.3)
    roots = [s[0] for s in strands]
    centre = sum(roots, Vector()) / len(roots)
    # k-means on the roots, seeded by the farthest-point rule so the clumps spread over the scalp
    seeds = [roots[0]]
    while len(seeds) < n_cards:
        seeds.append(max(roots, key=lambda r: min((r - s).length for s in seeds)))
    assign = [0] * len(roots)
    for _it in range(take_int(params, "iterations", default=8)):
        assign = [min(range(n_cards), key=lambda k: (r - seeds[k]).length) for r in roots]
        for k in range(n_cards):
            mem = [roots[i] for i, a in enumerate(assign) if a == k]
            if mem:
                seeds[k] = sum(mem, Vector()) / len(mem)

    def resample(s, m):
        L = [0.0]
        for a, b in zip(s, s[1:]):
            L.append(L[-1] + (b - a).length)
        tot = L[-1] or 1.0
        out = []
        for i in range(m + 1):
            t = tot * i / m
            j = max(0, min(len(s) - 2, next((q for q in range(len(L) - 1) if L[q + 1] >= t), len(L) - 2)))
            f = (t - L[j]) / max(L[j + 1] - L[j], 1e-12)
            out.append(s[j].lerp(s[j + 1], min(1.0, max(0.0, f))))
        return out
    atlas = params.get("atlas")
    if atlas is not None:
        if not isinstance(atlas, list) or len(atlas) != 2 or any(not isinstance(v, int) or v < 1 for v in atlas) \
                or atlas[0] * atlas[1] < n_cards:
            raise MifOpError("atlas is [cols, rows] holding every card (%d), got %r. %s" % (n_cards, atlas, tail))
        cols, rows = atlas
    else:
        cols = int(math.ceil(math.sqrt(n_cards)))
        rows = int(math.ceil(n_cards / cols))
    verts, faces, uvs = [], [], []
    made = 0
    for k in range(n_cards):
        mem = [strands[i] for i, a in enumerate(assign) if a == k]
        if not mem:
            continue
        rs = [resample(s, seg) for s in mem]
        guide = [sum((r[i] for r in rs), Vector()) / len(rs) for i in range(seg + 1)]
        spread = max(((r[0] - guide[0]).length for r in rs), default=0.0)
        w0 = take_float(params, "width", default=None) or max(2.0 * spread, 0.001)
        out_dir = (guide[0] - centre)
        out_dir = out_dir.normalized() if out_dir.length > 1e-9 else Vector((0, 0, 1))
        cell_u, cell_v = (made % cols) / cols, (made // cols) / rows
        base = len(verts)
        for i, p in enumerate(guide):
            tan = (guide[min(i + 1, seg)] - guide[max(i - 1, 0)])
            tan = tan.normalized() if tan.length > 1e-12 else Vector((0, 0, 1))
            side = tan.cross(out_dir)
            if side.length < 1e-6:
                side = tan.orthogonal()
            side.normalize()
            half = 0.5 * w0 * (1.0 + (taper - 1.0) * i / seg)
            verts += [p - side * half, p + side * half]
            v = i / seg
            uvs += [(cell_u, cell_v + v / rows), (cell_u + 1.0 / cols, cell_v + v / rows)]
        for i in range(seg):
            a = base + 2 * i
            faces.append((a, a + 1, a + 3, a + 2))
        made += 1
    card_name = take(params, "name", default="%s_Cards" % obj.name, kind=str)
    me = bpy.data.meshes.new(card_name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    uvl = me.uv_layers.new(name="UVMap")
    for f in me.polygons:
        for li in f.loop_indices:
            uvl.data[li].uv = uvs[me.loops[li].vertex_index]
    me.update()
    cards = bpy.data.objects.new(me.name, me)
    for c in obj.users_collection:
        c.objects.link(cards)
    return {"object": obj.name, "cardsObject": cards.name, "cards": made, "strands": len(strands),
            "requestedName": card_name, "nameWasSuffixed": cards.name != card_name,
            "triangles": 2 * len(faces), "segments": seg, "atlas": [cols, rows],
            "cellSize": [round(1.0 / cols, 6), round(1.0 / rows, 6)], "taper": taper,
            "note": "UV V runs 0 at the root to 1 at the tip inside each card's cell; bake_texture onto the cards bakes "
                    "the strands into the atlas"}


# --------------------------------------------------------------------------------------------- bake_texture_set

# A BAKE SMALL ENOUGH TO RUN IN PROCESS rather than wait for the heavy-job slot: at most SMALL_BAKE_SIDE squared pixels,
# SMALL_BAKE_MAPS maps and no high poly. Measured 2026-12-06: 512 px single-map bakes of one quad took ~2 s each in process.
SMALL_BAKE_SIDE = 1024
SMALL_BAKE_PIXELS = SMALL_BAKE_SIDE * SMALL_BAKE_SIDE
SMALL_BAKE_MAPS = 2

_BTS_KEYS = ("assignLink", "object", "types", "folder", "pattern", "width", "height", "samples", "margin", "uvLayer", "source",
             "extrusion", "maxRayDistance", "cage", "packOrm", "outOfProcess", "jobId", "greenChannel", "memoryLimitGB",
             "bakedMaterial", "assignBaked", "singleSlot", "computeBackend", "wait", "aoAgainst", "include",
             "pieces", "explode", "match", "fixNormals", "checkIslands", "litAgainst", "coverage", "smoothTarget",
             "allowOverlap", "series", "objects", "quality", "fromScreen")
_BTS_SUFFIX = {"AO": "AO", "NORMAL": "N", "DIFFUSE": "BC", "BASE_COLOR": "BC", "ROUGHNESS": "R", "METALLIC": "M",
               "EMIT": "E",
               "CURVATURE": "Curv", "ALPHA": "A", "MATERIAL_ID": "ID", "HEIGHT": "H", "POSITION": "Pos",
               "THICKNESS": "Thick", "COMBINED": "C", "GLOSSY": "G", "SHADOW": "S"}
_JOBS = {}
# objects [...]: while set, op_bake_texture_set plans one object's set and returns it instead of baking (_bake_set_objects)
_PLANNING = []
_JOB_SCRIPT = r'''
import json, os, sys, traceback
sys.path.insert(0, @@ADDON@@)
import bpy
from MifBlender import ops_material, ops_image, ops_render, ops_common
spec = json.load(open(@@SPEC@@, encoding="utf-8"))
# the parent's project folder, not this session copy's temp folder, is the project a target may be written in
ops_common.PROJECT_ROOT_OVERRIDE = spec.get("projectRoot")
rows = []
used = {"backend": None, "device": "CPU", "devices": [], "note": "no computeBackend asked: the default, the CPU"}
if spec.get("computeBackend"):
    _sc = bpy.context.scene
    _sc.render.engine = "CYCLES"
    used = ops_render._still_backend_apply(_sc, ops_render._still_backend(_sc, {"computeBackend": spec["computeBackend"]}))
    used.pop("note", None)
# ONE SET, OR ONE PER OBJECT (objects [...], 1.5.6): each set's maps, then its ORM; a batch's result adds `sets`
batch = bool(spec.get("sets"))
sets = spec["sets"] if batch else [{"object": None, "bakes": spec["bakes"], "orm": spec.get("orm")}]
out_sets = []


def _dump(done):
    res = {"rows": rows, "done": done, "computeUsed": used}
    if done:
        res["orm"] = None if batch else out_sets[0]["orm"]
    if batch:
        res["sets"] = out_sets
    json.dump(res, open(@@OUT@@, "w", encoding="utf-8"))


for st in sets:
    st_rows = []
    out_sets.append({"object": st["object"], "rows": st_rows, "orm": None})
    for req in st["bakes"]:
        _t0 = __import__("time").time()
        try:
            if req.get("emitScale"):
                from MifBlender import ops_gamebake
                ops_gamebake._scale_emission(**req["emitScale"])
            r = ops_material.op_bake_texture(req["params"])
            if req.get("renameImage"):
                # the packer finds each baked map by its file's name
                bpy.data.images[r["image"]].name = os.path.basename(req["params"]["filepath"])
            rows.append({"type": req["type"], "ok": True, "file": r.get("savedTo"), "signature": r.get("savedSignature"),
                         "seconds": round(__import__("time").time() - _t0, 2), "idlePieces": r.get("idlePieces"),
                         "warnings": r.get("warnings"), "islandCoverage": r.get("islandCoverage"),
                         "normalCheck": r.get("normalCheck"), "blobFix": r.get("blobFix"), "coverage": r.get("coverage")})
        except Exception as exc:
            rows.append({"type": req["type"], "ok": False, "error": str(exc)[:600]})
        if batch:
            rows[-1]["object"] = st["object"]
        st_rows.append(rows[-1])
        _dump(False)
    if st.get("orm"):
        try:
            r = ops_image.op_channel_pack_image(st["orm"])
            out_sets[-1]["orm"] = {"ok": True, "file": r.get("file"), "readBack": r.get("readBack")}
        except Exception as exc:
            out_sets[-1]["orm"] = {"ok": False, "error": str(exc)[:600]}
_dump(True)
'''


def _parse_match(match, obj, params, tail):
    """bake_texture_set match, checked with nothing made: {by: LOOSE_PARTS} (object and one source, split into their
    loose parts at bake time) or {by: NAME, lowTag, highTag} (scene objects paired now). minShare (LOOSE_PARTS): the
    share of a high part's box that must lie inside a low part's (default 0.5)."""
    if not isinstance(match, dict) or str(match.get("by", "")).upper() not in ("LOOSE_PARTS", "NAME"):
        raise MifOpError("match is {by: LOOSE_PARTS} or {by: NAME, lowTag, highTag}, got %r. %s" % (match, tail))
    by = str(match["by"]).upper()
    bad = sorted(set(match) - ({"by", "minShare"} if by == "LOOSE_PARTS" else {"by", "lowTag", "highTag"}))
    if bad:
        raise MifOpError("match %s takes no %s. %s" % (by, bad, tail))
    if by == "LOOSE_PARTS":
        src = params.get("source")
        if not isinstance(src, str):
            raise MifOpError("match LOOSE_PARTS splits object and ONE source (the joined high) into loose parts - "
                             "pass source as one name. %s" % tail)
        high = get_object(src, want_mesh=True)
        share = match.get("minShare", 0.5)
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share <= 1:
            raise MifOpError("match minShare is above 0 and at most 1, got %r. %s" % (share, tail))
        return {"by": by, "low": obj.name, "high": high.name, "minShare": float(share)}
    lt, ht = match.get("lowTag"), match.get("highTag")
    if not (isinstance(lt, str) and lt and isinstance(ht, str) and ht and lt != ht):
        raise MifOpError("match NAME pairs objects whose names differ by lowTag and highTag (e.g. '_low' and '_high'). "
                         "%s" % tail)
    if params.get("source") is not None:
        raise MifOpError("match NAME finds each low's source by name - leave source out. %s" % tail)
    lows = sorted(o.name for o in bpy.context.scene.objects if o.type == "MESH" and lt in o.name)
    pieces, unmatched = [], []
    for n in lows:
        h = bpy.data.objects.get(n.replace(lt, ht, 1))
        if h is None or h.type != "MESH":
            unmatched.append(n)
        else:
            pieces.append({"object": n, "source": h.name})
    highs = {p["source"] for p in pieces}
    lone_high = sorted(o.name for o in bpy.context.scene.objects if o.type == "MESH" and ht in o.name
                       and o.name not in highs)
    if not pieces:
        raise MifOpError("match NAME found no pair: no mesh named with '%s' has a twin named with '%s'. %s"
                         % (lt, ht, tail))
    if obj.name not in [p["object"] for p in pieces]:
        raise MifOpError("object '%s' is not one of the matched lows (%s) - it names the files and the material. %s"
                         % (obj.name, ", ".join(p["object"] for p in pieces[:10]), tail))
    pieces.sort(key=lambda p: p["object"] != obj.name)       # the named object first: bake_texture's object
    return {"by": by, "pieces": pieces, "report": {"by": by, "pairs": [[p["object"], p["source"]] for p in pieces],
                                                   "unmatchedLow": unmatched, "unmatchedHigh": lone_high}}


def _box(o):
    from mathutils import Vector                                # noqa: PLC0415
    pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
    return [min(p[i] for p in pts) for i in range(3)], [max(p[i] for p in pts) for i in range(3)]


def _split_loose(obj, tag):
    """Temporary copies of obj's loose parts, in the scene collection, named tag_NNN."""
    from .ops_common import select_only, selection_restore, selection_snapshot   # noqa: PLC0415
    cp = obj.copy()
    cp.data = obj.data.copy()
    cp.name = tag
    bpy.context.scene.collection.objects.link(cp)
    snap = selection_snapshot()
    try:
        select_only([cp])
        bpy.context.view_layer.objects.active = cp
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.separate(type="LOOSE")
        bpy.ops.object.mode_set(mode="OBJECT")
        parts = [o for o in bpy.context.view_layer.objects if o.select_get()]
    finally:
        selection_restore(snap)
    for k, o in enumerate(sorted(parts, key=lambda o: tuple(round(v, 4) for v in _box(o)[0]))):
        o.name = "%s_%03d" % (tag, k)
        o.hide_render = o.hide_viewport = False
    return sorted(parts, key=lambda o: o.name)


def _build_match(plan):
    """(pieces, temporary objects, originals hidden, the report) for a LOOSE_PARTS match; NAME's pieces as parsed."""
    if plan["by"] == "NAME":
        return plan["pieces"], [], [], plan["report"]
    low, high = bpy.data.objects[plan["low"]], bpy.data.objects[plan["high"]]
    temps = []
    try:
        lows = _split_loose(low, "MifMatchL")
        temps += lows
        highs = _split_loose(high, "MifMatchH")
        temps += highs
    except Exception:
        _drop_match(temps, [])
        raise
    boxes = {o.name: _box(o) for o in lows + highs}
    span = max(max(b[1][i] - b[0][i] for b in boxes.values()) for i in range(3)) or 1.0
    pad = 0.01 * span                                           # a flat part still has a volume

    def vol(lo, hi):
        return max(0.0, hi[0] - lo[0]) * max(0.0, hi[1] - lo[1]) * max(0.0, hi[2] - lo[2])
    got = {o.name: [] for o in lows}
    shares = {}
    for h in highs:
        hl, hh = [v - pad for v in boxes[h.name][0]], [v + pad for v in boxes[h.name][1]]
        best, best_share = None, 0.0
        for lo_ in lows:
            ll, lh = [v - pad for v in boxes[lo_.name][0]], [v + pad for v in boxes[lo_.name][1]]
            inter = vol([max(a, b) for a, b in zip(hl, ll)], [min(a, b) for a, b in zip(hh, lh)])
            share = inter / max(vol(hl, hh), 1e-18)
            if share > best_share:
                best, best_share = lo_, share
        if best is not None and best_share >= plan["minShare"]:
            got[best.name].append(h.name)
            shares[h.name] = round(best_share, 3)
    pieces = [{"object": n, "source": s} for n, s in got.items() if s]
    unmatched_low = [n for n, s in got.items() if not s]
    unmatched_high = [h.name for h in highs if h.name not in shares]
    hidden = []
    for o in (low, high):
        if not o.hide_render:
            o.hide_render = True                                 # the joined originals sit out the bake
            hidden.append(o)
    report = {"by": "LOOSE_PARTS", "lowParts": len(lows), "highParts": len(highs),
              "pairs": [[p["object"], p["source"]] for p in pieces][:200], "unmatchedLow": unmatched_low,
              "unmatchedHigh": unmatched_high, "minShare": plan["minShare"],
              "note": "the parts are temporary copies of '%s' and '%s', removed after the bake; their UVs are the low's, "
                      "so the maps are the low's" % (low.name, high.name)}
    if not pieces:
        _drop_match(temps, hidden)
        raise MifOpError("match LOOSE_PARTS paired no part: %d low and %d high parts, none of the highs lies %.0f%% "
                         "inside a low part's box. NOTHING was baked." % (len(lows), len(highs), 100 * plan["minShare"]))
    return pieces, temps, hidden, report


def _drop_match(temps, hidden):
    meshes = [o.data for o in temps]
    present = set(bpy.data.objects.keys())
    remove_objects([o for o in temps if o.name in present])
    for m in meshes:
        try:
            if m.users == 0:
                bpy.data.meshes.remove(m)
        except ReferenceError:
            pass
    for o in hidden:
        o.hide_render = False


def _sweep_bake_set_folders():
    """Remove the bake_set folders whose owner Blender (the pid in the folder's name) has gone - nothing can poll them."""
    root = os.path.join(tempfile.gettempdir(), "MifBridge", "bake_set")
    try:
        names = os.listdir(root)
    except OSError:
        return 0
    gone = 0
    for name in names:
        parts = name.split("_")
        if len(parts) < 3 or not parts[2].isdigit():
            continue
        pid = int(parts[2])
        if pid == os.getpid() or childproc.alive(pid):
            continue
        path = os.path.join(root, name)
        try:
            if time.time() - os.path.getmtime(path) < 60:
                continue
        except OSError:
            continue
        shutil.rmtree(path, ignore_errors=True)
        gone += 0 if os.path.exists(path) else 1
    return gone


def _take_slot(label, wait_s, series=None):
    """(slot id or None, seconds waited, the jobs holding every slot). With wait_s, queue for a slot that long - never
    past the caller's deadline less a margin, so the reply still reaches the caller."""
    started = time.time()
    sid, held = childproc.acquire("blender bake", label, series=series)
    if sid is not None or not wait_s:
        return sid, 0.0, held
    end = started + wait_s
    dl = caller_deadline()
    if dl is not None:
        end = min(end, dl - 20.0)
    while sid is None and time.time() < end:
        time.sleep(min(1.0, max(0.05, end - time.time())))
        sid, held = childproc.acquire("blender bake", label, series=series)
    return sid, time.time() - started, held


def _parse_wait(params, tail):
    """wait: true (up to 600 s) or seconds, for the heavy-job slot; inside the caller's deadline either way."""
    raw = params.get("wait")
    if raw is None or raw is False:
        return 0.0
    if raw is True:
        return 600.0
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not 0 < raw <= 3600:
        raise MifOpError("wait is true or the seconds to queue for the heavy-job slot (above 0, at most 3600), got %r. %s"
                         % (raw, tail))
    return float(raw)


def _parse_series(params, tail):
    """series {index, total}: this start is job `index` of `total` in a queue the caller runs. Kept on the heavy-job slot,
    so a caller refused the slot reads how many more jobs follow (childproc.holder_rows queuedAfter)."""
    raw = params.get("series")
    if raw is None:
        return None
    ok = (isinstance(raw, dict) and set(raw) == {"index", "total"}
          and all(isinstance(raw[k], int) and not isinstance(raw[k], bool) for k in raw)
          and 1 <= raw["index"] <= raw["total"] <= 100000)
    if not ok:
        raise MifOpError("series is {index, total}: this start is job index (from 1) of total in your queue, got %r. %s"
                         % (raw, tail))
    return {"index": raw["index"], "total": raw["total"]}


def _bake_set_status(job_id):
    job = _JOBS.get(job_id)
    if job is None:
        return {"ok": False, "unknownJob": True, "jobId": job_id, "knownJobs": sorted(_JOBS),
                "error": "no bake-set job '%s' in this Blender (never started here, or Blender restarted)" % job_id}
    code = job["popen"].poll()
    try:
        res = json.load(open(job["out"], encoding="utf-8"))
    except (OSError, ValueError):
        res = {"rows": [], "done": False}
    if job.get("sets") is not None:
        return _bake_sets_status(job_id, job, code, res)
    rows = res.get("rows") or []
    # mapsDone COUNTS THE MAPS THAT BAKED (FOUND 2026-11-18): it counted rows, so five failed maps read 5/5
    failed = [r for r in rows if not r.get("ok")]
    out = {"jobId": job_id, "running": code is None, "exitCode": code, "mapsExpected": len(job["types"]),
           "mapsDone": len(rows) - len(failed), "mapsTried": len(rows), "mapsFailed": [r.get("type") for r in failed],
           "maps": rows, "orm": res.get("orm"),
           "elapsedSeconds": round(time.time() - job["started"], 1), "log": job["log"],
           "computeUsed": res.get("computeUsed")}
    if job.get("watch") is not None:
        out["job"] = job["watch"].report()
    if code is not None:
        fh = job.pop("logHandle", None)
        if fh is not None:
            fh.close()
        # A FAILED ORM PACK IS NOT COMPLETE (audit blender#24): the child catches its error into orm {ok: false}, and
        # complete read the maps alone
        orm_failed = bool(job.get("ormAsked")) and not (res.get("orm") or {}).get("ok")
        out["complete"] = (bool(res.get("done")) and code == 0 and all(r.get("ok") for r in res.get("rows") or [])
                           and not orm_failed)
        if out["complete"] and job.get("baked") is not None:
            # THE BAKED MATERIAL IS MADE HERE, in this Blender, on the first status call that sees the child finish -
            # the child baked a copy of the session and its materials die with it
            if job.get("bakedResult") is None:
                from . import ops_undo                         # noqa: PLC0415
                ops_undo.poll_writes("bake_texture_set")      # this poll writes: it keeps its undo step
                try:
                    job["bakedResult"] = _wire_baked_material(job["baked"], job["files"],
                                                              (res.get("orm") or {}).get("file")
                                                              if (res.get("orm") or {}).get("ok") else None,
                                                              reload=True)
                except MifOpError as exc:
                    job["bakedResult"] = {"error": str(exc)}
            out["bakedMaterial"] = job["bakedResult"]
        if not out["complete"]:
            msg = "the bake process ended (exit %s) with %d of %d maps done%s%s" % (
                code, out["mapsDone"], len(job["types"]), "" if res.get("done") else " - read the log",
                "".join("; %s failed: %s" % (r.get("type"), str(r.get("error") or "")[:300]) for r in failed))
            if orm_failed:
                msg += "; the ORM pack failed: %s" % str((res.get("orm") or {}).get("error") or "no ORM written")[:300]
            # OUT OF MEMORY IS NAMED (1.5.6): the child's own log is read for it, since its error ("Error reading tiles
            # from file") does not say so - with the free memory now and the other heavy Blenders by PID and size.
            oom = childproc.memory_report(job.get("log"), skip=(os.getpid(), getattr(job["popen"], "pid", None)))
            if oom is not None:
                out["outOfMemory"] = oom
                gb = 1024.0 ** 3
                msg = ("OUT OF MEMORY - %s. %s free of %s now; other Blenders holding memory: %s. Stop one (or bake "
                       "smaller, or fewer maps at once) and start the bake again. " % (
                           oom["line"], "%.1f GB" % (oom["availableBytes"] / gb) if oom["availableBytes"] else "?",
                           "%.1f GB" % (oom["totalBytes"] / gb) if oom["totalBytes"] else "?",
                           ", ".join("pid %d %.1f GB" % (r["pid"], r["memoryBytes"] / gb)
                                     for r in oom["otherHeavyBlenders"]) or "none over 1 GB")) + msg
            # A FAILED JOB IS ok:false (it read ok:true with every map failed), RETURNED, NOT RAISED (1.5.6, found
            # 2026-12-06): the raise made a queue driver that reads st.get('error') between jobs crash and leave its
            # job marked running. Every status answers the same shape; only the start may refuse by raising.
            out.update(ok=False, error=msg, failedMap=failed[0].get("type") if failed else None)
            if job.get("baked") is not None and job.get("bakedResult") is None:
                # A FAILED JOB HAS NO BAKED MATERIAL TO BUILD (audit blender#22, 2026-12-11): bakedResult stayed None, so
                # open_file (ops_file._session_jobs) counted the job as still owing this session its material and
                # refused every file switch until Blender restarted - after the caller had polled, as it told them to
                job["bakedResult"] = {"built": False, "reason": "the bake did not complete - no material was made"}
            if job.get("bakedResult") is not None:
                out["bakedMaterial"] = job["bakedResult"]
    return out


_BAKE_QUALITY = {
    "background": (256, 1024, 16),
    "gameplay": (512, 2048, 32),
    "hero": (1024, 4096, 64),
    "closeInspection": (None, None, 64),
}


def _quality_bake(params):
    """Fit the actual target before the session copy. Undo the layout on a refused or failed start."""
    from . import ops_uv as uv
    profile = take(params, "quality", kind=str)
    if profile not in _BAKE_QUALITY:
        raise MifOpError("quality must be one of %s. NOTHING was baked." % ", ".join(_BAKE_QUALITY))
    density, size, samples = _BAKE_QUALITY[profile]
    if any(params.get(k) is not None for k in ("objects", "pieces", "match")):
        raise MifOpError("quality repacks one object's UVs. Pass a single object. NOTHING was baked.")
    screen = params.get("fromScreen")
    if (screen is not None) != (density is None):
        raise MifOpError("fromScreen {sizeCm, pixels} is required only for quality closeInspection. NOTHING was baked.")
    width = take_int(params, "width", default=None)
    height = take_int(params, "height", default=None)
    samples = take_int(params, "samples", default=samples)
    margin = take_int(params, "margin", default=None)
    if width is not None and height is not None and width != height:
        raise MifOpError("quality uses a square texture. NOTHING was baked.")
    side = width if width is not None else height if height is not None else size
    if (side is not None and not 1 <= side <= 8192) or not 1 <= samples <= 4096:
        raise MifOpError("quality needs a side of 1-8192 and samples of 1-4096. NOTHING was baked.")
    if margin is not None and (margin < 0 or margin * 4 >= (side or 8192)):
        raise MifOpError("margin must be nonnegative and below a quarter of the side. NOTHING was baked.")
    obj = get_object(take(params, "object", required=True, kind=str), want_mesh=True)
    require_editable(obj, "repack")
    if obj.data.users > 1:
        raise MifOpError("quality would repack shared mesh data. Make the mesh single-user first. NOTHING was baked.")
    layer = uv._uv_layer_name(obj, params, "baked")
    call = {k: v for k, v in params.items() if k not in ("quality", "fromScreen")}
    types = params.get("types")
    normal = isinstance(types, list) and any(str(t).upper() == "NORMAL" for t in types)
    if normal:
        green = take(params, "greenChannel", default="OPENGL", kind=str).upper()
        if green not in ("OPENGL", "DIRECTX"):
            raise MifOpError("greenChannel must be OPENGL or DIRECTX. NOTHING was baked.")
        call["greenChannel"] = green
    target = {"fromScreen": screen} if screen is not None else {"target": density}
    saved = uv._read_uvs(obj.data, layer)
    try:
        for px in ([side] if side is not None else [256, 512, 1024, 2048, 4096, 8192]):
            pad = max(1, round(px / 128)) if margin is None else margin
            if 4 * pad >= px:
                continue
            td = uv.op_uv_set_texel_density(dict(target, object=obj.name, uvLayer=layer, unit="PX_PER_M",
                                                textureSize=px, ladder=[px], pack=True, margin=2 * pad / px))
            if td["islandsWithoutArea"]:
                raise MifOpError("quality needs UV and world area on every island. NOTHING was baked.")
            if not td["packed"]["islandsOutside"]:
                break
            uv._write_uvs(obj.data, layer, saved)
        else:
            raise MifOpError("quality does not fit this tile with padding. Increase width or reduce density. "
                             "NOTHING was baked.")
        call.update(uvLayer=layer, width=px, height=px, samples=samples, margin=pad)
        result = op_bake_texture_set(call)
    except Exception:
        uv._write_uvs(obj.data, layer, saved)
        raise
    result["quality"] = {"profile": profile, "density": td, "size": px, "samples": samples, "margin": pad,
                         "greenChannel": call.get("greenChannel") if normal else None}
    return result


def op_bake_texture_set(params):
    """Bake several maps from one setup (high-to-low with source, or self) in one job - by default OUT OF PROCESS in a
    second Blender, so a large set does not hold this one past the bridge's ceiling - with a jobId and a status call.

    params:
      object (str), types (list)   the low poly and the maps: AO, NORMAL, DIFFUSE, ROUGHNESS, METALLIC, EMIT, CURVATURE,
                                   ALPHA, MATERIAL_ID, HEIGHT, POSITION, THICKNESS, COMBINED, GLOSSY, SHADOW
      folder (str), pattern (str)  where and how the files are named: {object} and {suffix} (default T_{object}_{suffix};
                                   suffixes BC, N, AO, R, M, E, ... ) - PNG, EXR for HEIGHT and POSITION
      width, height, samples, margin, uvLayer, source, extrusion, maxRayDistance, cage, greenChannel   once for every map,
                                   as bake_texture takes them (one of width / height alone sets both - square maps,
                                   said in sizeNote; neither is bake_texture's 512); include too, and aoAgainst for the AO map
                                   (SOURCES, the default with a source: every other geometry object hidden for it),
                                   litAgainst for the lit maps (COMBINED, DIFFUSE, GLOSSY, SHADOW: SOURCES, the default
                                   with a source, takes every other geometry object out of the light rays; SCENE keeps them)
      packOrm (bool)               also write T_{object}_ORM from the AO, ROUGHNESS and METALLIC maps (constants for a map
                                   not baked: occlusion 1, roughness 0.5, metallic 0)
      outOfProcess (bool)          default true: the session is saved as a copy to a temp .blend and a second Blender bakes
                                   it (one of the machine-wide heavy-job slots, under a memory ceiling - memoryLimitGB);
                                   false bakes here, now
      jobId (str)                  alone: the job's status - maps done, each file and its pixel signature, the ORM
      bakedMaterial (str)          also make a material of that name with the baked maps wired into its Principled
                                   inputs (BASE_COLOR / DIFFUSE to base color, ROUGHNESS, METALLIC, NORMAL, EMIT, ALPHA;
                                   EMIT's Emission Strength from the sources, bakedMaterial.emission says how) -
                                   what export_material_textures and the send to Unreal carry; a procedural material is
                                   carried as nothing. Out of process it is made by the status call that sees the job
                                   finish, or by the next save of this file once the job has ended (a save_pre
                                   handler); a job never polled or saved leaves none. assignBaked (bool) also puts it on the object;
                                   without it the material gets a fake user (fakeUser in the reply) so a save keeps it. It reads the UV layer the bake
                                   wrote: uvMap in the reply names it when that is not the render-active one.
      singleSlot (bool)            with assignBaked, default true: the object is left with ONE slot holding the baked
                                   material - every face moved to it, the other slots removed - because the bake already
                                   carries each old slot's look and a game export wants one slot. false keeps every slot
                                   (each holding the baked material) and the faces' slot indices. A mesh another object
                                   also uses keeps its slots (removing them would change that object too): singleSlotNote
      assignLink (str)             with assignBaked: OBJECT puts the baked material on THIS object's slots only (each slot
                                   linked to the object), so another object sharing the mesh keeps its own material;
                                   DATA links every slot to the mesh. Default: each slot keeps the link it has
      computeBackend (str)         the job's device, the names render_still takes (CPU, OPTIX, CUDA, HIP, ONEAPI, METAL;
                                   NONE is Blender's own word for the CPU).
                                   Default: the CPU, as before. Checked before the session copy; a backend with no device
                                   here is refused, never a quiet CPU bake. The status reply's computeUsed says what ran.
      wait (bool or seconds)       queue for the machine-wide heavy-job slot (MIF_MAX_CHILD_JOBS) instead of refusing while
                                   another job holds it: true waits up to 600 s, a number that long, never past the
                                   caller's deadline less 20 s; slotWait in the reply says how long. A pool worker takes
                                   the same slot - its bake is one more Blender's memory on the same machine.
      objects [names]              (1.5.6) 2-64 objects in ONE job: each planned and checked as a one-object call, one
                                   slot, one session copy, one child baking the sets in turn; each keeps its own files
                                   (pattern needs {object}) and baked material ({object} in bakedMaterial). A refused
                                   object is listed in refused and the rest bake; the status answers a row per object.
                                   Not with object, match, pieces or explode, nor outOfProcess false.
      series {index, total}        this start is job index of total in a queue you run: kept on the slot, so a caller
                                   refused it reads slotHolders[].queuedAfter (how many more jobs follow) and
                                   runningSeconds. A refused bake within SMALL_BAKE_SIDE (1024) px square, at most 2 maps
                                   and no high poly is told to bake in process (outOfProcess false) instead of waiting.
    quality (background, gameplay, hero, closeInspection) repacks one mesh's UV layer at target density.
    closeInspection requires fromScreen {sizeCm, pixels}. Explicit square size, samples and margin override defaults.
    allowOverlap (bool, default false): a bake onto a UV layer whose islands share UV area is refused naming the pairs
                                   (each island by its lowest face); true bakes anyway - mirrored halves stacked on
                                   purpose - and the reply's uvOverlap warns.
    BASE_COLOR is the albedo: a DIFFUSE bake is the diffuse color pass, base color x (1 - metallic), so a worn metal's
    bare edges come out black in it - bake BASE_COLOR for a metal.
    coverage (2026-12-02): BLENDER (default) or TEXEL_CENTRE, passed to every map's bake_texture - 5.3.0 bakes one ring
    of texels past each island and grows the margin from it; TEXEL_CENTRE clears the ring and grows the margin from the
    islands' texel centres, as 3.6-5.2 write them.
    A NORMAL BAKE ONTO FLAT FACES (2026-12-02) answers targetShading {targetShading FLAT | MIXED, flatFaces, warning};
    smoothTarget true shades the target smooth first (targetShading {smoothedFaces}).
    HIDDEN OBJECTS ARE REFUSED BEFORE THE SESSION COPY: the object, every source, each piece's low, high and cage, a
    match NAME's pairs and the cage - a selected one hidden from render or in the viewport, any of them outside the view
    layer - each named with the call that shows it (set_object_visibility / set_collection_visibility).
    """
    reject_unknown(params, _BTS_KEYS, "bake_texture_set")
    tail = "NOTHING was baked."
    if params.get("jobId") is not None:
        extra = [k for k in params if k != "jobId"]
        if extra:
            raise MifOpError("jobId asks a job's status and takes nothing else (got %s). %s" % (extra, tail))
        return _bake_set_status(take(params, "jobId", kind=str))
    if params.get("quality") is not None:
        return _quality_bake(params)
    if params.get("fromScreen") is not None:
        raise MifOpError("fromScreen requires quality closeInspection. NOTHING was baked.")
    if params.get("objects") is not None:
        return _bake_set_objects(params, tail)
    from .ops_material import _BAKE_TYPES                      # noqa: PLC0415
    obj = get_object(take(params, "object", required=True, kind=str), want_mesh=True)
    types = params.get("types")
    if not isinstance(types, list) or not types:
        raise MifOpError("types is a non-empty list of bake types. %s" % tail)
    types = [str(t).upper() for t in types]
    bad = [t for t in types if t not in _BAKE_TYPES or t.startswith("_")]
    if bad:
        raise MifOpError("types %s are not bake types; use %s. %s"
                         % (bad, ", ".join(t for t in _BTS_SUFFIX), tail))
    if len(set(types)) != len(types):
        raise MifOpError("types names a map twice. %s" % tail)
    if "DIFFUSE" in types and "BASE_COLOR" in types:
        raise MifOpError("DIFFUSE and BASE_COLOR both write the BC map - BASE_COLOR is the albedo (a DIFFUSE bake is "
                         "black wherever the surface is metal); pass one. %s" % tail)
    # A NORMAL BAKE ONTO FLAT FACES (2026-12-02): QuadriFlow output is flat-shaded; the bake encoded the facets, and
    # shading it smooth afterwards made the surface render faceted. Read before the session copy; smoothTarget fixes it.
    smooth_target = take_bool(params, "smoothTarget", default=False)
    if smooth_target and "NORMAL" not in types:
        raise MifOpError("smoothTarget shades the target smooth before a NORMAL bake, and types has no NORMAL. %s" % tail)
    target_shading = None
    if "NORMAL" in types:
        flat = sum(1 for p in obj.data.polygons if not p.use_smooth)
        if flat and smooth_target:
            require_editable(obj, "shade smooth")
            for p in obj.data.polygons:
                p.use_smooth = True
            obj.data.update()
            target_shading = {"smoothedFaces": flat, "faces": len(obj.data.polygons)}
        elif flat:
            target_shading = {"targetShading": "FLAT" if flat == len(obj.data.polygons) else "MIXED", "flatFaces": flat,
                              "faces": len(obj.data.polygons),
                              "warning": "%d of %d faces of '%s' are flat-shaded: a NORMAL map baked onto them encodes the "
                                         "facets, and shading them smooth later renders the facets back. Shade smooth "
                                         "first and bake again (smoothTarget true does it in this call)."
                                         % (flat, len(obj.data.polygons), obj.name)}
    # computeBackend: the job's Blender starts with factory preferences, so it bakes on the CPU unless told. The name is
    # checked here against this machine's devices, before the session copy; a device-less backend would bake on the CPU
    # in silence.
    backend = None
    if params.get("computeBackend") is not None:
        from types import SimpleNamespace                      # noqa: PLC0415
        from .ops_render import _still_backend                 # noqa: PLC0415
        if not take_bool(params, "outOfProcess", default=True):
            raise MifOpError("computeBackend is for the out-of-process job; this Blender's own device is set with "
                             "render_still computeBackend. %s" % tail)
        # a bake runs Cycles whatever the scene renders with, so the check is asked as for a Cycles scene; nothing is
        # written, and a backend with no device on this machine is refused here, naming the ones that have one
        try:
            checked = _still_backend(SimpleNamespace(render=SimpleNamespace(engine="CYCLES")),
                                     {"computeBackend": params["computeBackend"]})
        except MifOpError as exc:
            raise MifOpError(str(exc).replace("NOTHING was rendered.", "") + " " + tail) from None
        backend = checked[1]
    # A HIDDEN TARGET OR SOURCE IS REFUSED HERE, before the session copy (FOUND 2026-11-18): the job started anyway, every
    # map failed in the child after a minute and the status read ok
    # EVERY OBJECT THE CHILD SELECTS OR LOOKS UP: the source, each piece's low, high
    # and cage, a match NAME's pairs and the cage were checked only in the child, once per map, after the copy and the
    # launch. A match NAME's pairs are read from this scene now, as _parse_match will read them below.
    from .ops_material import bake_visibility_problems         # noqa: PLC0415
    raw_src = params.get("source")
    src_names = [raw_src] if isinstance(raw_src, str) else (raw_src if isinstance(raw_src, list) else [])
    cage_names = [params["cage"]] if isinstance(params.get("cage"), str) else []
    probs = bake_visibility_problems(obj, "target")
    rows_ = list(params.get("pieces")) if isinstance(params.get("pieces"), list) else []
    match_ = params.get("match")
    if isinstance(match_, dict) and str(match_.get("by", "")).upper() == "NAME":
        lt_, ht_ = match_.get("lowTag"), match_.get("highTag")
        if isinstance(lt_, str) and lt_ and isinstance(ht_, str) and ht_:
            rows_ += [{"object": o_.name, "source": o_.name.replace(lt_, ht_, 1)} for o_ in bpy.context.scene.objects
                      if o_.type == "MESH" and lt_ in o_.name]
    low_names = []
    for row in rows_:
        if isinstance(row, dict):
            low_names += [row["object"]] if isinstance(row.get("object"), str) else []
            src_names = src_names + ([row["source"]] if isinstance(row.get("source"), str) else
                                     [s for s in row.get("source") or [] if isinstance(s, str)])
            cage_names += [row["cage"]] if isinstance(row.get("cage"), str) else []
    for names_, role_ in ((low_names, "target"), (src_names, "source")):
        for n in dict.fromkeys(n for n in names_ if isinstance(n, str)):
            so = bpy.data.objects.get(n)
            if so is not None and so is not obj:
                probs += bake_visibility_problems(so, role_)
    for n in dict.fromkeys(cage_names):
        co = bpy.data.objects.get(n)
        if co is not None:
            probs += bake_visibility_problems(co, "cage", selects=False)
    if probs:
        raise MifOpError("a bake cannot use a hidden object: %s. %s" % ("; ".join(probs), tail))
    # PER-PART PAIRING (1.4, FOUND 2026-11-18): a mech of ~110 interpenetrating parts baked as one low and one high with
    # one extrusion caught its neighbours' highs (solid blocks in the normal map; a cape's red on armour), and the set
    # had no pieces. pieces and explode go to every map as bake_texture takes them; match pairs them here -
    # LOOSE_PARTS splits object and source into their loose parts (temporary copies, removed after) and gives each low
    # part the high parts that lie mostly inside its box; NAME pairs scene objects whose names differ by lowTag/highTag.
    pieces_in, match = params.get("pieces"), params.get("match")
    if pieces_in is not None or match is not None:
        clash = [k for k in ("source", "cage") if params.get(k) is not None and pieces_in is not None]
        if clash or (pieces_in is not None and match is not None):
            raise MifOpError("pieces names each low part's own source and cage; match builds the pieces - pass pieces, "
                             "or match with object and source, not %s. %s" % (clash or ["pieces", "match"], tail))
        if "HEIGHT" in types:
            raise MifOpError("a HEIGHT map is composed of three bakes of one object, not per piece. %s" % tail)
    match_plan = _parse_match(match, obj, params, tail) if match is not None else None
    if params.get("explode") is not None and pieces_in is None and match is None:
        raise MifOpError("explode moves the pieces apart for the bake - pass pieces or match too. %s" % tail)
    baked = _baked_plan(params, obj, types, tail)
    if baked is not None and "EMIT" in types:
        # THE BAKED MATERIAL'S EMISSION STRENGTH, read from what emits in the bake (FOUND 2026-11-29 from use): it was
        # left at the new Principled's 0 on 4.0+, so the parts that glowed in the source rendered dark
        baked["emission"] = _emission_plan(src_names or [obj.name])
    folder = _folder(params, tail)
    pattern = take(params, "pattern", default="T_{object}_{suffix}", kind=str)
    # coverage (2026-12-02): bake_texture's - TEXEL_CENTRE clears 5.3's ring past each island on every map of the set
    shared = {k: params[k] for k in ("width", "height", "samples", "margin", "uvLayer", "source", "extrusion",
                                     "maxRayDistance", "cage", "include", "pieces", "explode", "coverage")
              if params.get(k) is not None}
    size_note = _square_size(shared)
    overlap = _overlap_guard(params, obj, tail)
    if match_plan is not None:
        shared.pop("source", None)
    # a one-object AO map takes aoAgainst SCENE too (1.5.6, spec L11244), as bake_texture does
    if params.get("aoAgainst") is not None and "AO" not in types:
        raise MifOpError("aoAgainst chooses what the AO map's rays may hit - pass AO in types. %s" % tail)
    lit_types = [t for t in types if t in ("COMBINED", "DIFFUSE", "GLOSSY", "TRANSMISSION", "SHADOW")]
    if params.get("litAgainst") is not None and (not lit_types or not (shared.get("source") or pieces_in or match)):
        raise MifOpError("litAgainst chooses what a lit map's light rays may hit in a high-to-low bake - pass COMBINED, "
                         "DIFFUSE, GLOSSY or SHADOW in types and a source. %s" % tail)
    bakes = []
    for t in types:
        ext = ".exr" if t in ("HEIGHT", "POSITION") else ".png"
        fp = os.path.join(folder, pattern.replace("{object}", obj.name).replace("{suffix}", _BTS_SUFFIX[t]) + ext)
        # BEFORE ANY BAKE: the pattern is the caller's, and a control character in it would otherwise surface in
        # the child, after the session copy and the launch
        check_output_path(fp, fp, "baked")
        p = dict(shared, type=t, filepath=fp, imageName="MifSet_%s" % t)
        if not shared.get("pieces") and match_plan is None:
            p["object"] = obj.name
        if t == "AO" and params.get("aoAgainst") is not None:
            p["aoAgainst"] = params["aoAgainst"]
        if t in lit_types and params.get("litAgainst") is not None:
            p["litAgainst"] = params["litAgainst"]
        # EVERY MAP'S ISLANDS ARE CHECKED (1.4): whole islands came back at the background and the set answered ok
        p["checkIslands"] = take_bool(params, "checkIslands", default=True)
        fix_n = take_bool(params, "fixNormals", default=False)
        if t == "NORMAL" and fix_n:
            p["blobFix"] = True
        if t == "NORMAL" and params.get("greenChannel") is not None:
            p["greenChannel"] = params["greenChannel"]
        if t in ("HEIGHT", "POSITION"):
            p["float"] = True
        if t == "HEIGHT" and not shared.get("source"):
            raise MifOpError("a HEIGHT map measures a high poly - pass source. %s" % tail)
        entry = {"type": t, "params": p}
        if t == "EMIT" and baked is not None and baked["emission"].get("factor") is not None:
            entry["emitScale"] = {"materials": baked["emission"]["materials"], "factor": baked["emission"]["factor"]}
        bakes.append(entry)
    orm = None
    if take_bool(params, "packOrm", default=False):
        files = {b["type"]: b["params"]["filepath"] for b in bakes}
        chans = {}
        for ch, t, dflt in (("R", "AO", 1.0), ("G", "ROUGHNESS", 0.5), ("B", "METALLIC", 0.0)):
            chans[ch] = {"image": os.path.basename(files[t]), "channel": "R"} if t in files else dflt
        orm = {"channels": chans, "name": "MifSet_ORM",
               "filepath": os.path.join(folder, pattern.replace("{object}", obj.name).replace("{suffix}", "ORM") + ".png"),
               "_load": {c: files[t] for c, t in (("R", "AO"), ("G", "ROUGHNESS"), ("B", "METALLIC")) if t in files}}
        check_output_path(orm["filepath"], orm["filepath"], "baked")
    _distinct_files(dict({b["type"]: b["params"]["filepath"] for b in bakes},
                         **({"ORM": orm["filepath"]} if orm else {})), pattern, tail)
    # READ BEFORE THE CHILD STARTS: memoryLimitGB was read after Popen, so a malformed one refused with a second
    # Blender already baking and holding the child slot, and nothing told the caller its jobId
    mem = take_float(params, "memoryLimitGB", default=None)
    mem_bytes = None if mem is None else childproc.memory_limit_bytes(mem)
    wait_s = _parse_wait(params, tail)
    series = _parse_series(params, tail)
    oop = take_bool(params, "outOfProcess", default=True)
    if wait_s and not oop:
        raise MifOpError("wait queues for the out-of-process job's slot; outOfProcess false bakes here, now. %s" % tail)
    if backend is not None:
        for b in bakes:
            b["params"]["device"] = "GPU" if backend != "NONE" else "CPU"
    if _PLANNING:
        # objects [...]: this object's set, planned and checked exactly as one bake is, and nothing started
        return {"obj": obj, "types": types, "bakes": bakes, "orm": orm, "baked": baked, "backend": backend,
                "memBytes": mem_bytes, "wait": wait_s, "series": series, "sizeNote": size_note, "overlap": overlap,
                "targetShading": target_shading}
    if not take_bool(params, "outOfProcess", default=True):
        from .ops_image import op_channel_pack_image           # noqa: PLC0415
        from .ops_material import op_bake_texture              # noqa: PLC0415
        rows = []
        # PROGRESS PER MAP, IN PROCESS (FOUND 2026-11-18): five maps from a 349k-vertex source held the worker 1,106 s
        # with nothing to read. This Blender answers nothing while it bakes, so each finished map is written to a file
        # any process can read - %TEMP%/MifBridge/bake_set/inprocess_<this Blender's pid>.json - and each row has its
        # seconds.
        prog_path = os.path.join(tempfile.gettempdir(), "MifBridge", "bake_set", "inprocess_%d.json" % os.getpid())
        t_all = time.time()

        def progress(state, current=None):
            try:
                os.makedirs(os.path.dirname(prog_path), exist_ok=True)
                with open(prog_path, "w", encoding="utf-8") as fh:
                    json.dump({"object": obj.name, "state": state, "mapsExpected": len(bakes), "mapsDone": len(rows),
                               "maps": rows, "current": current, "elapsedSeconds": round(time.time() - t_all, 1),
                               "pid": os.getpid(), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, fh)
            except OSError:
                pass
        temps, hid, match_rep = [], [], None
        try:
            if match_plan is not None:
                mp, temps, hid, match_rep = _build_match(match_plan)
                for b in bakes:
                    b["params"]["pieces"] = mp
            for b in bakes:
                progress("baking", b["type"])
                t0 = time.time()
                held_e = _scale_emission(**b["emitScale"]) if b.get("emitScale") else None
                try:
                    r = op_bake_texture(b["params"])
                finally:
                    _restore_emission(held_e)
                rows.append({"type": b["type"], "ok": True, "file": r.get("savedTo"),
                             "signature": r.get("savedSignature"), "seconds": round(time.time() - t0, 2),
                             "warnings": r.get("warnings"), "islandCoverage": r.get("islandCoverage"),
                             "normalCheck": r.get("normalCheck"), "blobFix": r.get("blobFix")})
                if r.get("coverage"):
                    rows[-1]["coverage"] = r["coverage"]
                im = bpy.data.images.get(r["image"])
                if im is not None:
                    im.name = os.path.basename(b["params"]["filepath"])
                if r.get("idlePieces"):
                    rows[-1]["idlePieces"] = r["idlePieces"]
        except MifOpError as exc:
            progress("failed", str(exc)[:300])
            raise
        finally:
            _drop_match(temps, hid)
        progress("done")
        orm_r = None
        if orm is not None:
            orm.pop("_load")
            orm_r = op_channel_pack_image(orm)
            orm_r = {"ok": True, "file": orm_r.get("file"), "readBack": orm_r.get("readBack")}
        out = {"object": obj.name, "outOfProcess": False, "maps": rows, "orm": orm_r, "complete": True,
               "seconds": round(time.time() - t_all, 2), "progressFile": prog_path, "match": match_rep}
        if size_note:
            out["sizeNote"] = size_note
        if overlap:
            out["uvOverlap"] = overlap
        if baked is not None:
            out["bakedMaterial"] = _wire_baked_material(baked, {r["type"]: r["file"] for r in rows},
                                                        (orm_r or {}).get("file"))
        if target_shading is not None:
            out["targetShading"] = target_shading
        return out
    # OUT OF PROCESS: a copy of THIS session's state (not the file on disk) is what the child bakes.
    # THE SLOT IS TAKEN FIRST (FOUND 2026-11-18): the copy, job.py and spec.json were written before childproc.acquire,
    # and a busy refusal left them - one worker retrying every 20 s left 58 folders, and bake_set held 34 GB across
    # sessions. Now the slot comes first (queued for with wait), every refusal after the folder is made removes it, and
    # each start sweeps the folders whose owner Blender has gone.
    _sweep_bake_set_folders()
    sid, waited, held = _take_slot(obj.name, wait_s, series)
    if sid is None:
        px = int(shared.get("width") or 512) * int(shared.get("height") or 512)
        small = px <= SMALL_BAKE_PIXELS and len(types) <= SMALL_BAKE_MAPS and not shared.get("source")
        exc = MifOpError(childproc.busy_message("bake_texture_set", held) + (
            " Waited %.0f s for it." % waited if waited else " Pass wait true (or a number of seconds) to queue for the "
            "slot inside this call.") + (
            # A SMALL BAKE IS NAMED AS ONE (1.5.6): a 512 px single-map bake of one quad took ~2 s in process (2026-12-06)
            " This bake is small (%d x %d px, %d map(s), no high poly - within %d px and %d maps): outOfProcess false "
            "bakes it here in seconds, which costs less than waiting for the slot. " % (
                int(shared.get("width") or 512), int(shared.get("height") or 512), len(types), SMALL_BAKE_SIDE,
                SMALL_BAKE_MAPS) if small else
            " outOfProcess false bakes here, now, outside the limit - it holds this Blender for the whole bake, beside "
            "the job holding the slot, which is what the limit is there to stop. ") + tail)
        exc.payload = {"slotHolders": childproc.holder_rows(held), "smallBake": small}
        raise exc
    stamp = "%s_%d" % (time.strftime("%Y%m%d_%H%M%S"), os.getpid())
    root = os.path.join(tempfile.gettempdir(), "MifBridge", "bake_set")
    n_ = 1
    while os.path.exists(os.path.join(root, stamp)):          # two starts in one second shared a folder
        n_ += 1
        stamp = "%s_%d_%d" % (time.strftime("%Y%m%d_%H%M%S"), os.getpid(), n_)
    work = os.path.join(root, stamp)
    try:
        started = _start_bake_job(work, stamp, sid, obj, types, bakes, orm, backend, baked, mem_bytes, waited, tail,
                                  match_plan)
        if target_shading is not None:
            started["targetShading"] = target_shading
        if size_note:
            started["sizeNote"] = size_note
        if overlap:
            started["uvOverlap"] = overlap
        return started
    except BaseException:
        childproc.release(sid)
        shutil.rmtree(work, ignore_errors=True)
        raise


def _start_bake_job(work, stamp, sid, obj, types, bakes, orm, backend, baked, mem_bytes, waited, tail, match_plan=None,
                    sets=None):
    """Write the session copy and the job into `work` and start the child on slot `sid` - the caller frees the slot and
    removes the folder when this raises. `sets` (objects [...]): the planned sets, one per object, baked by one child
    from one session copy; obj, types, bakes, orm and baked are then unused."""
    os.makedirs(work, exist_ok=True)
    blend = os.path.join(work, "session.blend")
    # a LOOSE_PARTS match's temporary parts exist for the copy only: made, saved with it, and removed here
    temps, hid, match_rep = [], [], None
    try:
        if match_plan is not None:
            mp, temps, hid, match_rep = _build_match(match_plan)
            for b in bakes:
                b["params"]["pieces"] = mp
        bpy.ops.wm.save_as_mainfile(filepath=blend, copy=True)
    except RuntimeError as exc:
        raise MifOpError("could not write the session copy for the bake (%s). %s" % (exc, tail))
    finally:
        _drop_match(temps, hid)
    snapped = time.time()
    # NEVER STARTED FOR A CALLER WHO HAS GONE (FOUND 2026-11-07). The dispatcher refuses a request that arrives after its
    # caller's deadline; this asks again once the copy is on disk, because writing a large session takes seconds and the
    # caller may have given up during it - and then, told "timed out", changed the scene the child would bake.
    late = caller_gave_up(snapped)
    if late is not None:
        raise MifOpError("the caller stopped waiting %.1f s ago, while the session copy was being written - no bake was "
                         "started, and the copy was deleted. %s" % (late, tail))
    for set_orm, set_bakes in ([(p["orm"], p["bakes"]) for p in sets] if sets is not None else [(orm, bakes)]):
        if set_orm is not None:
            # the child loads the baked maps by path before packing, each map renamed to its file's name
            load = set_orm.pop("_load")
            set_orm["channels"] = {c: ({"image": os.path.basename(load[c]), "channel": "R"} if c in load else v)
                                   for c, v in set_orm["channels"].items()}
            for b in set_bakes:
                b["renameImage"] = True
    if sets is not None:
        spec = {"sets": [{"object": p["obj"].name, "bakes": p["bakes"], "orm": p["orm"]} for p in sets],
                "computeBackend": backend}
    else:
        spec = {"bakes": bakes, "orm": orm, "computeBackend": backend}
    spec["projectRoot"] = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else None
    spec_path, out_path = os.path.join(work, "spec.json"), os.path.join(work, "result.json")
    json.dump(spec, open(spec_path, "w", encoding="utf-8"))
    addon = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(work, "job.py")
    body = (_JOB_SCRIPT.replace("@@ADDON@@", repr(addon)).replace("@@SPEC@@", repr(spec_path))
            .replace("@@OUT@@", repr(out_path)))
    open(script, "w", encoding="utf-8").write(body)
    exe = bpy.app.binary_path
    log_path = os.path.join(work, "bake.log")
    try:
        log_fh = open(log_path, "wb")
        popen = subprocess.Popen([exe, "-b", blend, "--factory-startup", "--python", script],
                                 **childproc.hidden(dict(stdout=log_fh, stderr=subprocess.STDOUT,
                                                         stdin=subprocess.DEVNULL, cwd=work)))
    except Exception as exc:                                    # noqa: BLE001
        raise MifOpError("could not start %s (%s). %s" % (exe, exc, tail))
    watch = childproc.watch(popen, sid, mem_bytes, "blender bake")
    job_id = "bakeset_%s" % stamp
    advice = _bake_advice(backend, [b for p in sets for b in p["bakes"]] if sets is not None else bakes)
    if sets is not None:
        return dict(_start_bake_sets_reply(job_id, popen, watch, log_fh, log_path, out_path, blend, snapped, waited, sets),
                    **advice)
    _JOBS[job_id] = {"popen": popen, "watch": watch, "logHandle": log_fh, "log": log_path, "out": out_path,
                     "types": types, "started": time.time(), "baked": baked, "ormAsked": bool(orm),
                     "files": {b["type"]: b["params"]["filepath"] for b in bakes}}
    dl = caller_deadline()
    return {**advice, "jobId": job_id, "object": obj.name, "outOfProcess": True, "pid": popen.pid, "maps": types,
            "files": {b["type"]: b["params"]["filepath"] for b in bakes},
            "orm": orm["filepath"] if orm else None, "sessionCopy": blend, "log": log_path,
            # WHICH STATE THE JOB BAKES, said in the reply: the copy was written before this answer, so nothing the
            # caller changes after it reaches the bake
            "snapshot": {"takenBeforeReply": True, "at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(snapped)),
                         "callerDeadline": (time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(dl))
                                            if dl is not None else None),
                         "secondsToSpare": round(dl - snapped, 1) if dl is not None else None,
                         "note": "the job bakes this session as it was at 'at'; a later change is not in it. A start "
                                 "that reaches Blender after its caller's deadline is refused and starts nothing."},
            "bakedMaterial": ({"name": baked["name"], "pending": _BAKED_PENDING} if baked is not None else None),
            "slotWait": {"waitedSeconds": round(waited, 1)} if waited else None, "match": match_rep,
            "note": "baking in a second Blender from a copy of this session; poll bake_texture_set {jobId}" + (
                ". The baked material '%s' is built by the poll that sees the job finish (or by the next save of this "
                "file once it has): a job never polled or saved leaves none" % baked["name"] if baked is not None
                else "")}


# WHAT A START REPLY LEFT OUT (found in use 2026-12-15): five 2048 maps at 128 samples took 405 s on the CPU and 23 s with
# computeBackend OPTIX, and nothing said a faster device was there. The default stays the CPU.
_FLAT_MAPS = ("BASE_COLOR", "NORMAL", "ROUGHNESS", "METALLIC")          # read per texel, not integrated over light (B148)
_FLAT_MAP_SAMPLES = 8
_SAMPLES_DEFAULT = 16                                                   # bake_texture's own; said only above it


def _bake_advice(backend, bakes):
    """{fasterDevice, samplesNote}, each only when there is something to say."""
    from .ops_render import faster_backends                              # noqa: PLC0415
    out = {}
    others = faster_backends() if backend in (None, "NONE") else {}
    if others:
        best = next(iter(others))
        out["fasterDevice"] = {
            "devices": others, "argument": {"computeBackend": best},
            "note": "this job bakes on the CPU%s; %s is here, and computeBackend \"%s\" bakes on it"
                    % (", the default" if backend is None else ", as asked", ", ".join(others[best]), best)}
    over = {b["type"]: b["params"].get("samples") for b in bakes
            if b["type"] in _FLAT_MAPS and (b["params"].get("samples") or 0) > _SAMPLES_DEFAULT}
    if over:
        out["samplesNote"] = ("%s at %s samples: these maps read one value per texel, so more than a few samples buy only time - "
                              "bake them at 4 to %d, and keep the count for AO and the lit maps"
                              % (", ".join(sorted(over)), max(over.values()), _FLAT_MAP_SAMPLES))
    return out


# ONE JOB FOR MANY OBJECTS (1.5.6, spec L12982, found 2026-12-06): 111 one-object jobs on a 77 MB scene each wrote a full
# session copy and started a Blender, while the bake itself took 4-8 s of each job's 10-60 s. objects [...] plans each
# object's set exactly as a one-object call does (every check, each its own files and baked material), then takes the
# slot once, writes one session copy and starts one child that bakes the sets in turn; the status answers a row per object.
_BTS_OBJECTS_MAX = 64
_BTS_OBJECTS_REFUSED = ("object", "match", "pieces", "explode")


def _bake_set_objects(params, tail):
    names = params.get("objects")
    if not isinstance(names, list) or not 2 <= len(names) <= _BTS_OBJECTS_MAX \
            or not all(isinstance(n, str) and n for n in names):
        raise MifOpError("objects is a list of 2-%d object names (one object: pass object), got %r. %s"
                         % (_BTS_OBJECTS_MAX, names, tail))
    if len(set(names)) != len(names):
        raise MifOpError("objects names %s more than once. %s"
                         % (sorted({n for n in names if names.count(n) > 1}), tail))
    clash = [k for k in _BTS_OBJECTS_REFUSED if params.get(k) is not None]
    if clash:
        raise MifOpError("objects bakes each object's own set; %s %s one object's pairing - call once per object for "
                         "it. %s" % (" and ".join(clash), "set" if len(clash) > 1 else "sets", tail))
    if params.get("outOfProcess") is False:
        raise MifOpError("objects runs one out-of-process job for all of them - the point is one session copy; to bake "
                         "here, call once per object with outOfProcess false. %s" % tail)
    plans, failed = [], []
    _PLANNING.append(True)
    try:
        for n in names:
            try:
                plans.append(op_bake_texture_set(dict(params, object=n, objects=None)))
            except MifOpError as exc:
                failed.append({"object": n, "error": str(exc)})
    finally:
        _PLANNING.pop()
    if not plans:
        raise MifOpError("every object was refused: %s. %s"
                         % ("; ".join("%s: %s" % (f["object"], f["error"].replace(tail, "").strip()) for f in failed),
                            tail))
    paths = [b["params"]["filepath"] for p in plans for b in p["bakes"]] + \
        [p["orm"]["filepath"] for p in plans if p["orm"] is not None]
    twice = sorted({x for x in paths if paths.count(x) > 1})
    if twice:
        raise MifOpError("two objects would write the same file (%s) - pattern needs {object} so each object keeps its "
                         "own maps. %s" % (", ".join(twice[:4]), tail))
    mats = [p["baked"]["name"] for p in plans if p["baked"] is not None]
    twice = sorted({m for m in mats if mats.count(m) > 1})
    if twice:
        raise MifOpError("two objects would build one baked material %s - each object keeps its own: put {object} in "
                         "bakedMaterial (e.g. 'M_{object}_Baked'). %s" % (twice, tail))
    first = plans[0]
    _sweep_bake_set_folders()
    label = "%d objects: %s" % (len(plans), ", ".join(p["obj"].name for p in plans[:3]) + (", ..." if len(plans) > 3
                                                                                          else ""))
    sid, waited, held = _take_slot(label, first["wait"], first["series"])
    if sid is None:
        raise MifOpError(childproc.busy_message("bake_texture_set", held) + (
            " Waited %.0f s for it." % waited if waited else " Pass wait true (or a number of seconds) to queue for the "
            "slot inside this call.") + " " + tail)
    stamp = "%s_%d" % (time.strftime("%Y%m%d_%H%M%S"), os.getpid())
    root = os.path.join(tempfile.gettempdir(), "MifBridge", "bake_set")
    n_ = 1
    while os.path.exists(os.path.join(root, stamp)):
        n_ += 1
        stamp = "%s_%d_%d" % (time.strftime("%Y%m%d_%H%M%S"), os.getpid(), n_)
    work = os.path.join(root, stamp)
    try:
        started = _start_bake_job(work, stamp, sid, first["obj"], None, None, None, first["backend"], None,
                                  first["memBytes"], waited, tail, sets=plans)
    except BaseException:
        childproc.release(sid)
        shutil.rmtree(work, ignore_errors=True)
        raise
    if failed:
        started["refused"] = failed
        started["refusedNote"] = ("%d object(s) were refused before the job started and are not in it; the rest bake"
                                  % len(failed))
    return started


def _start_bake_sets_reply(job_id, popen, watch, log_fh, log_path, out_path, blend, snapped, waited, sets):
    """The objects [...] job's _JOBS entry and its start reply: a row per object."""
    rows, kept = [], []
    for p in sets:
        files = {b["type"]: b["params"]["filepath"] for b in p["bakes"]}
        kept.append({"object": p["obj"].name, "types": p["types"], "baked": p["baked"], "files": files,
                     "ormPath": p["orm"]["filepath"] if p["orm"] else None})
        row = {"object": p["obj"].name, "maps": p["types"], "files": files,
               "orm": p["orm"]["filepath"] if p["orm"] else None,
               "bakedMaterial": ({"name": p["baked"]["name"], "pending": _BAKED_PENDING}
                                 if p["baked"] is not None else None)}
        for key, val in (("sizeNote", p["sizeNote"]), ("uvOverlap", p["overlap"]), ("targetShading", p["targetShading"])):
            if val:
                row[key] = val
        rows.append(row)
    _JOBS[job_id] = {"popen": popen, "watch": watch, "logHandle": log_fh, "log": log_path, "out": out_path,
                     "types": [t for p in sets for t in p["types"]], "started": time.time(), "sets": kept,
                     # the save finisher builds a pending baked material: one marker for the whole batch
                     "baked": {"batch": True} if any(k["baked"] is not None for k in kept) else None, "files": {}}
    return {"jobId": job_id, "outOfProcess": True, "pid": popen.pid, "objects": rows, "objectCount": len(rows),
            "mapsExpected": sum(len(p["types"]) for p in sets), "sessionCopy": blend, "sessionCopies": 1, "log": log_path,
            "snapshot": {"takenBeforeReply": True,
                         "at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(snapped)),
                         "note": "the job bakes this session as it was at 'at'; a later change is not in it"},
            "slotWait": {"waitedSeconds": round(waited, 1)} if waited else None,
            "note": "one job, one session copy, %d objects baked in turn in a second Blender; poll bake_texture_set "
                    "{jobId} for a row per object" % len(rows)}


def _bake_sets_status(job_id, job, code, res):
    """An objects [...] job's status: a row per object, each object's baked material built once its own set is done and
    the job has ended. Answers ok:false, never raises, when any object's set did not finish."""
    by_obj = {r.get("object"): r for r in (res.get("sets") or [])}
    rows, built_now = [], False
    for st in job["sets"]:
        got = by_obj.get(st["object"]) or {"rows": [], "orm": None}
        maps = got.get("rows") or []
        failed = [m for m in maps if not m.get("ok")]
        orm_ok = st["ormPath"] is None or bool((got.get("orm") or {}).get("ok"))
        row = {"object": st["object"], "mapsExpected": len(st["types"]), "mapsDone": len(maps) - len(failed),
               "mapsFailed": [m.get("type") for m in failed], "maps": maps, "orm": got.get("orm"),
               "complete": len(maps) == len(st["types"]) and not failed and orm_ok}
        if code is not None and row["complete"] and st["baked"] is not None:
            if st.get("bakedResult") is None:
                if not built_now:
                    from . import ops_undo                     # noqa: PLC0415
                    ops_undo.poll_writes("bake_texture_set")  # this poll writes: it keeps its undo step
                    built_now = True
                try:
                    st["bakedResult"] = _wire_baked_material(st["baked"], st["files"], (got.get("orm") or {}).get("file")
                                                             if (got.get("orm") or {}).get("ok") else None, reload=True)
                except MifOpError as exc:
                    st["bakedResult"] = {"error": str(exc)}
            row["bakedMaterial"] = st["bakedResult"]
        rows.append(row)
    out = {"ok": True, "jobId": job_id, "running": code is None, "exitCode": code, "objects": rows,
           "objectCount": len(rows), "objectsComplete": sum(1 for r in rows if r["complete"]),
           "mapsExpected": sum(r["mapsExpected"] for r in rows), "mapsDone": sum(r["mapsDone"] for r in rows),
           "elapsedSeconds": round(time.time() - job["started"], 1), "log": job["log"],
           "computeUsed": res.get("computeUsed")}
    if job.get("watch") is not None:
        out["job"] = job["watch"].report()
    if code is not None:
        fh = job.pop("logHandle", None)
        if fh is not None:
            fh.close()
        if job.get("baked") is not None:
            job["bakedResult"] = {"objects": [r["object"] for r in rows if r.get("bakedMaterial") is not None]}
        out["complete"] = bool(res.get("done")) and code == 0 and all(r["complete"] for r in rows)
        if not out["complete"]:
            short = [r["object"] for r in rows if not r["complete"]]
            msg = "the bake process ended (exit %s) with %d of %d objects complete%s; not complete: %s" % (
                code, out["objectsComplete"], len(rows), "" if res.get("done") else " - read the log", ", ".join(short))
            oom = childproc.memory_report(job.get("log"), skip=(os.getpid(), getattr(job["popen"], "pid", None)))
            if oom is not None:
                out["outOfMemory"] = oom
                msg = "OUT OF MEMORY - %s. Bake fewer objects in one job, or smaller maps. " % oom["line"] + msg
            out.update(ok=False, error=msg, incompleteObjects=short)
    return out


# THE BAKED MATERIAL IS BUILT BY A POLL, OR BY A SAVE (1.5.6, spec L12944, found 2026-12-05): a job started and never
# polled left no material, and the start reply said only "pending". The start reply now says who builds it, and a save
# of this file finishes every job whose Blender has ended first, so a save after the bake keeps the material.
_BAKED_PENDING = ("made by the status call that sees the job finish, or by the next save of this file once the job has "
                  "ended")


def _finish_bake_sets_before_save(*_args):
    """save_pre: every bake_texture_set job with a baked material still to build whose Blender has ended gets the
    status call that builds it. Never raises: a save must not fail because a job could not be read. Returns the job
    ids finished (for the tests)."""
    done = []
    for jid, job in list(_JOBS.items()):
        if job.get("baked") is None or job.get("bakedResult") is not None:
            continue
        try:
            if job["popen"].poll() is None:
                continue
            _bake_set_status(jid)
        except Exception:                                       # noqa: BLE001 - the status rides in a refusal too
            pass
        if job.get("bakedResult") is not None:
            done.append(jid)
    return done


# ops_scene._install_run_python_reset's shape and reasons: at import, persistent, replaced by name, guarded for the stub.
def _install_save_finisher():
    handlers = getattr(getattr(bpy, "app", None), "handlers", None)
    if handlers is None or not hasattr(handlers, "save_pre"):
        return False
    for h in [h for h in handlers.save_pre if getattr(h, "__name__", "") == "_finish_bake_sets_before_save"]:
        handlers.save_pre.remove(h)
    persistent = getattr(handlers, "persistent", None)
    handlers.save_pre.append(persistent(_finish_bake_sets_before_save) if persistent
                             else _finish_bake_sets_before_save)
    return True


_install_save_finisher()


# THE BAKED MATERIAL (1.4, 2026-10-30). A procedural look - set_material_properties' weathering, a noise in the
# roughness - reaches Unreal as nothing: export_material_textures carries images and lists node chains in notCarried.
# The bake makes the images; this makes the material that reads them, so the send carries the look.
_BAKED_INPUT = {"BASE_COLOR": "baseColor", "DIFFUSE": "baseColor", "ROUGHNESS": "roughness", "METALLIC": "metallic",
                "NORMAL": "normal", "EMIT": "emissive", "ALPHA": "alpha"}


def _emission_inputs(mat):
    """(constant strength inputs, linked count) of the parts of mat that emit: each Principled BSDF whose emission color
    is not black, and each Emission shader. A strength a link drives has no constant to read and is only counted."""
    consts, linked = [], 0
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return consts, linked
    for n in mat.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            col = n.inputs.get("Emission Color") or n.inputs.get("Emission")
            if col is None or (not col.is_linked and max(list(col.default_value)[:3]) <= 0.0):
                continue
            sock = n.inputs.get("Emission Strength")
        elif n.type == "EMISSION":
            sock = n.inputs.get("Strength")
        else:
            continue
        if sock is None:
            continue
        if sock.is_linked:
            linked += 1
        else:
            consts.append((n, sock))
    return consts, linked


def _emission_plan(names):
    """The baked material's Emission Strength, from the materials of `names` (the bake's sources, or the object itself).

    MEASURED 2026-11-29 (4.4.0, a self-bake): a Cycles EMIT bake writes emission color x strength - a source of color
    (0.5, 0.25, 0.125) at strength 0.5 baked to (0.25, 0.125, 0.0625) - and an 8-bit PNG clips it at 1. So with every
    source strength at most 1 the map already holds the strength and 1.0 gives it back. Over 1, every emitting source's
    strength is divided by the largest one, K, for the EMIT bake alone (restored after), so the map holds color x
    strength / K under the clip, and the material gets K."""
    mats = []
    for n in names:
        ob = bpy.data.objects.get(n)
        for sl in (getattr(ob, "material_slots", None) or ()):
            if sl.material is not None and sl.material.name not in mats:
                mats.append(sl.material.name)
    strengths, linked, emitting = {}, [], []
    for m in mats:
        consts, n_linked = _emission_inputs(bpy.data.materials.get(m))
        if consts or n_linked:
            emitting.append(m)
        if consts:
            strengths[m] = [round(float(s.default_value), 6) for _n, s in consts]
        if n_linked:
            linked.append(m)
    top = max((v for vs in strengths.values() for v in vs), default=0.0)
    if top > 1.0:
        return {"strength": top, "factor": 1.0 / top, "materials": emitting, "sourceStrengths": strengths or None,
                "linked": linked,
                "from": ("the largest source strength, %g: the EMIT bake ran with every emitting source's strength "
                         "divided by it, so the map holds emission color x strength / %g under an 8-bit file's clip"
                         % (top, top))}
    return {"strength": 1.0, "factor": None, "materials": emitting, "sourceStrengths": strengths or None,
            "linked": linked,
            "from": ("1.0: an EMIT bake writes emission color x strength, and every source strength is at most 1, so "
                     "the map already holds it" if strengths else
                     "1.0: no source strength is a constant (none emits, or a link drives it), and the map holds "
                     "what the bake measured")}


def _scale_emission(materials, factor):
    """Multiply the emission strength of every emitting part of these materials by factor -> what _restore_emission
    puts back. Used for an EMIT bake that feeds a baked material (_emission_plan)."""
    held = []
    for m in materials:
        mat = bpy.data.materials.get(m)
        for node, sock in _emission_inputs(mat)[0]:
            held.append((m, node.name, sock.identifier, float(sock.default_value)))
            sock.default_value = float(sock.default_value) * factor
    return held


def _restore_emission(held):
    """Put back what _scale_emission changed, looked up by name (the bake adds nodes to these trees in between)."""
    for m, node_name, ident, value in held or ():
        mat = bpy.data.materials.get(m)
        node = mat.node_tree.nodes.get(node_name) if mat is not None and mat.node_tree is not None else None
        sock = next((s for s in node.inputs if s.identifier == ident), None) if node is not None else None
        if sock is not None:
            sock.default_value = value


# ONE MESH, TWO OBJECTS, TWO BAKES (2026-12-11, spec L12799: two vehicles sharing one mesh each needed their own baked
# material, and assignBaked put the material in every slot of the mesh, so both got it).
_ASSIGN_LINKS = ("OBJECT", "DATA")


def _square_size(shared):
    """A size given on one side only is the other side's too (1.5.6, spec L13140, found 2026-12-06): width 1024 alone
    baked 1024 x 512 maps with no note, because each map's bake_texture defaults height to 512 on its own. Writes the
    missing side into shared and returns the note the reply carries, or None when both or neither were given."""
    w, h = shared.get("width"), shared.get("height")
    if (w is None) == (h is None):
        return None
    given, other = ("width", "height") if w is not None else ("height", "width")
    shared[other] = shared[given]
    return "%s follows %s: %s x %s maps (pass %s to bake another shape)" % (other, given, shared["width"],
                                                                            shared["height"], other)


def _overlap_guard(params, obj, tail):
    """Refuse a bake onto a UV layer whose islands share UV area, naming the pairs; with allowOverlap true, a warning.

    FOUND 2026-12-06 on mirrored door leaves: a rim's island lay over the outer face's edge column in the bake layer, so
    the bake wrote the rim's colour over 24 mm of the visible face on 16 of 32 leaves. Every map came back complete with
    islandsEmpty 0 - nothing said two faces shared texels, though uv_info measures it. Mirrored halves stacked on purpose
    are the case allowOverlap is for: both bake into the same texels, the last one written wins."""
    allow = take_bool(params, "allowOverlap", default=False)
    me = getattr(obj, "data", None)
    layers = getattr(me, "uv_layers", None)
    if not layers:
        return None
    lay = params.get("uvLayer") or (layers.active.name if layers.active else None)
    if not isinstance(lay, str) or layers.get(lay) is None:
        return None
    from .ops_mesh import _layer_overlaps                      # noqa: PLC0415
    ov = _layer_overlaps(me, lay, want_pairs=True)
    if not ov["shared"]:
        return None
    named = ", ".join("faces %d / %d" % (a, b) for a, b in ov["pairs"][:10])
    more = " and %d more" % (ov["shared"] - 10) if ov["shared"] > 10 else ""
    if not allow:
        raise MifOpError("the bake's UV layer '%s' of '%s' has %d island pair%s sharing UV area (each island named by "
                         "its lowest face): %s%s - a bake writes both into the same texels, so one face shows the "
                         "other's colour. Separate them (bl_uv_pack, or bl_uv_unwrap on a bake layer), or pass "
                         "allowOverlap true for islands stacked on purpose (mirrored halves). %s"
                         % (lay, obj.name, ov["shared"], "" if ov["shared"] == 1 else "s", named, more, tail))
    return {"uvLayer": lay, "pairs": ov["shared"], "named": ov["pairs"][:10],
            "warning": "allowOverlap: %d island pair%s share texels in '%s' (%s%s); the last face baked wins there"
                       % (ov["shared"], "" if ov["shared"] == 1 else "s", lay, named, more)}


def _baked_plan(params, obj, types, tail):
    name = take(params, "bakedMaterial", default=None, kind=str)
    assign = take_bool(params, "assignBaked", default=False)
    link = params.get("assignLink")
    if link is not None:
        link = str(link).upper()
        if link not in _ASSIGN_LINKS:
            raise MifOpError("assignLink is OBJECT (this object's slots only) or DATA (the mesh's, shared by every object "
                             "using it), got %r. %s" % (params.get("assignLink"), tail))
        if not assign:
            raise MifOpError("assignLink says where assignBaked puts the material - pass assignBaked true too. %s" % tail)
    single = take_bool(params, "singleSlot") if params.get("singleSlot") is not None else None
    if single is not None and not assign:
        raise MifOpError("singleSlot says how assignBaked leaves the object's slots - pass assignBaked true too. %s"
                         % tail)
    if name is None:
        if assign:
            raise MifOpError("assignBaked puts the baked material on the object - pass bakedMaterial too. %s" % tail)
        return None
    name = name.strip().replace("{object}", obj.name)        # {object}: one name per object in objects [...]
    if not name:
        raise MifOpError("bakedMaterial is the new material's name, got an empty one. %s" % tail)
    if bpy.data.materials.get(name) is not None:
        raise MifOpError("a material named '%s' already exists - bakedMaterial makes a new one; pick another name. %s"
                         % (name, tail))
    wired = [t for t in types if t in _BAKED_INPUT]
    if not wired:
        raise MifOpError("bakedMaterial wires %s into a material, and types has none of them. %s"
                         % (", ".join(sorted(_BAKED_INPUT)), tail))
    green = str(params.get("greenChannel") or "OPENGL").upper()
    # THE MATERIAL READS THE LAYER THE BAKE WROTE. With no UV Map node an image follows the render-active layer, so a bake onto a lightmap
    # layer came back as stripes on any mesh whose first layer tiles
    baked_on = params.get("uvLayer") or (obj.data.uv_layers.active.name if obj.data.uv_layers.active else None)
    render_on = next((u.name for u in obj.data.uv_layers if u.active_render), None)
    return {"name": name, "object": obj.name, "assign": assign, "single": single is not False, "green": green,
            "uvMap": baked_on if baked_on != render_on else None, "link": link,
            # WHICH object, not only its name (audit blender#5): an out-of-process bake assigns on a later poll, and an
            # object made under the same name meanwhile had its slots and face indices overwritten
            "objectUid": getattr(obj, "session_uid", None)}


def _distinct_files(files, pattern, tail):
    """Refuse when two maps of one bake would be written to the same file (audit blender#25, 2026-12-11).

    `files` is {map type: path}. A caller's pattern without {suffix} named every map alike, so each bake overwrote the
    last and the material wired one file as all its maps - and the reply listed them as separate, verified files."""
    seen = {}
    for t, fp in files.items():
        seen.setdefault(os.path.normcase(os.path.abspath(fp)), []).append(t)
    clash = [ts for ts in seen.values() if len(ts) > 1]
    if clash:
        raise MifOpError("pattern '%s' gives %s the same file, so each would overwrite the last - put {suffix} in the "
                         "pattern (the default is T_{object}_{suffix}). NOTHING was baked. %s"
                         % (pattern, " and ".join(", ".join(ts) for ts in clash), tail))


def _wire_orm(mat, orm_file, plan, reload=False):
    """The ORM's G and B into Roughness and Metallic through a Separate Color node, and R, the occlusion, into the glTF
    occlusion slot (a Principled BSDF has no AO input). The image is loaded once, as data."""
    from .ops_material import _principled_of               # noqa: PLC0415
    nt = mat.node_tree
    bsdf = _principled_of(mat)
    want = os.path.normcase(os.path.abspath(orm_file))
    im = next((i for i in bpy.data.images if i.filepath and
               os.path.normcase(os.path.abspath(bpy.path.abspath(i.filepath))) == want), None)
    if im is None:
        im = bpy.data.images.load(orm_file, check_existing=True)
    elif reload:
        im.reload()                                             # a rebake's new file, not the held pixels (audit #26)
    offered = {i.identifier for i in bpy.types.ColorManagedInputColorspaceSettings.bl_rna.properties["name"].enum_items}
    data = next((w for w in ("Non-Color", "Non-Colour", "Raw", "Generic Data") if w in offered), None)
    if data is not None:
        im.colorspace_settings.name = data
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.name = tex.label = "Baked ORM"
    tex.image = im
    tex.location = (bsdf.location.x - 700, bsdf.location.y - 250)
    try:
        sep = nt.nodes.new("ShaderNodeSeparateColor")            # 3.3 and later
        outs = sep.outputs["Red"], sep.outputs["Green"], sep.outputs["Blue"]
    except RuntimeError:
        sep = nt.nodes.new("ShaderNodeSeparateRGB")
        outs = sep.outputs["R"], sep.outputs["G"], sep.outputs["B"]
    sep.name = sep.label = "Baked ORM split"
    sep.location = (bsdf.location.x - 350, bsdf.location.y - 250)
    nt.links.new(tex.outputs["Color"], sep.inputs[0])
    nt.links.new(outs[1], bsdf.inputs["Roughness"])
    nt.links.new(outs[2], bsdf.inputs["Metallic"])
    # R, the occlusion: no Principled input takes it, so it goes to the "glTF Material Output" group's Occlusion, the
    # one place a .glb carries it from (gltf_occlusion); an FBX has no occlusion slot either way
    from .ops_material import gltf_occlusion               # noqa: PLC0415
    occ = gltf_occlusion(mat, outs[0])
    if plan.get("uvMap"):
        uv = nt.nodes.new("ShaderNodeUVMap")
        uv.uv_map = plan["uvMap"]
        uv.location = (tex.location.x - 250, tex.location.y)
        nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
    return {"file": orm_file, "image": im.name, "colorSpace": im.colorspace_settings.name,
            "channels": {"R": "occlusion (glTF Occlusion, %s)" % occ, "G": "roughness", "B": "metallic"}}


def _keep_unused(mat, out):
    """A baked material nothing uses gets a fake user, and the reply says so.

    FOUND 2026-12-05: with assignBaked false the baked material had 0 users, and bl_save_file purges 0-user datablocks,
    so the bake's material was gone after the next save. A failed assign (the object gone) is the same case."""
    if mat is not None and mat.users - int(bool(getattr(mat, "use_fake_user", False))) <= 0:
        mat.use_fake_user = True
        out["fakeUser"] = True
        out["fakeUserNote"] = ("nothing uses '%s', so it was given a fake user - a save would purge it otherwise. "
                               "assignBaked true puts it on the object; clear the fake user (or delete it) when it is "
                               "not wanted" % mat.name)
    return out


def _wire_baked_material(plan, files, orm_file=None, reload=False):
    """Create plan['name'] and wire each baked file into its Principled input; assign it when asked. With orm_file, the
    material reads occlusion, roughness and metallic off the packed ORM and the separate AO, R and M maps are not referenced.
    reload (out of process): an image this Blender already holds for a file is reloaded from it first - the child wrote
    the file anew, and the held image still had the previous bake's pixels (audit blender#26)."""
    from .ops_material import op_create_material, op_set_material_texture   # noqa: PLC0415
    made = op_create_material({"name": plan["name"]})
    mat = bpy.data.materials.get(made["name"])
    wired, skipped = {}, {}
    try:
        for t, fp in files.items():
            which = _BAKED_INPUT.get(t)
            if t == "AO" and orm_file:
                # WITH A PACKED ORM ITS RED IS THE OCCLUSION (merge of the two 2026-11-26 hand-off fixes): _wire_orm
                # sends the ORM's R to the glTF occlusion slot, so the separate AO map is not referenced - one image
                # for occlusion, roughness and metallic, as the packed set was made for
                skipped[t] = "read from the packed ORM's red instead"
                continue
            if t == "AO":
                # AO INTO glTF's OCCLUSION SLOT (FOUND 2026-11-18): a Principled BSDF has no AO input, so it goes to the
                # "glTF Material Output" group, which a .glb writes as occlusionTexture (an FBX has no such slot)
                from .ops_material import gltf_occlusion                       # noqa: PLC0415
                r = op_set_material_texture({"material": mat.name, "file": fp, "nodeName": "Baked AO", "link": False,
                                             "colorspace": "Non-Color"})
                wired["ao"] = {"map": t, "file": fp, "image": r.get("image"), "colorSpace": r.get("colorSpace"),
                               "to": "glTF Occlusion (%s)" % gltf_occlusion(mat, mat.node_tree.nodes[r["imageNode"]]
                                                                        .outputs["Color"])}
                continue
            if which is None:
                skipped[t] = "no Principled input takes a %s map" % t
                continue
            if orm_file and t in ("ROUGHNESS", "METALLIC"):
                # THE MATERIAL READS THE ORM IT PACKED (FOUND 2026-11-18): it read the separate R and M maps, so the
                # first export of a packed set shipped four 2048 maps where two would do
                skipped[t] = "read from the packed ORM instead"
                continue
            call = {"material": mat.name, "file": fp, "input": which, "nodeName": "Baked %s" % t}
            if plan.get("uvMap"):
                call["uvMap"] = plan["uvMap"]
            # IN PROCESS THE BAKED IMAGE IS ALREADY HERE: wired as it is rather than loaded a second time. Found by its
            # FILE - its name is the file's only until an earlier bake of the same object holds that name
            want = os.path.normcase(os.path.abspath(fp))
            held = next((im for im in reversed(list(bpy.data.images)) if im.filepath and
                         os.path.normcase(os.path.abspath(bpy.path.abspath(im.filepath))) == want), None)
            if held is not None:
                if reload:
                    held.reload()
                call.pop("file")
                call["image"] = held.name
            if t == "NORMAL":
                call["normalConvention"] = "DIRECTX" if plan["green"] == "DIRECTX" else "OPENGL"
            if t == "ALPHA":
                # AN ALPHA BAKE IS A GRAY MASK IN THE IMAGE'S COLOR, its alpha channel opaque (it goes through an
                # emission): wired from the Alpha output as set_material_texture's alpha input does by default, every
                # pixel read 1 and a cut-out card drew as a solid quad (FOUND 2026-11-26)
                call["fromSocket"] = "Color"
            r = op_set_material_texture(call)
            wired[which] = {"map": t, "file": fp, "image": r.get("image"), "colorSpace": r.get("colorSpace")}
        orm_row = _wire_orm(mat, orm_file, plan, reload) if orm_file else None
        emission_row = None
        if "emissive" in wired and plan.get("emission"):
            from .ops_material import _principled_of               # noqa: PLC0415
            em = plan["emission"]
            sock = _principled_of(mat).inputs["Emission Strength"]
            sock.default_value = em["strength"]
            emission_row = {"strength": round(float(sock.default_value), 6), "from": em["from"],
                            "sourceStrengths": em["sourceStrengths"], "linkedStrengths": em["linked"] or None}
    except (MifOpError, RuntimeError):
        bpy.data.materials.remove(mat)
        raise
    out = {"name": mat.name, "wired": wired, "notWired": skipped or None, "assigned": None, "uvMap": plan.get("uvMap"),
           "orm": orm_row, "emission": emission_row}
    if plan["assign"]:
        obj = bpy.data.objects.get(plan["object"])
        uid = plan.get("objectUid")
        if obj is None:
            out["assigned"] = {"error": "the object '%s' is gone" % plan["object"]}
        elif uid is not None and getattr(obj, "session_uid", uid) != uid:
            out["assigned"] = {"error": "the object now named '%s' is not the one that was baked (it was replaced "
                                        "during the bake) - nothing was assigned; assign the material by hand if it "
                                        "is meant for it" % plan["object"]}
        else:
            out["assigned"] = _assign_baked(obj, mat, plan.get("single", True), plan.get("link"))
    return _keep_unused(mat, out)


def _assign_baked(obj, mat, single, link=None):
    """Put the baked material on obj: in every slot, then (single) down to ONE slot with every face on it.

    ONE SLOT BY DEFAULT (1.4, found 2026-11-19): a piece joined from parts with 6 materials came back with 6 slots all
    holding the baked material, and a game export needs one - it took assign_material_to_faces and clean_mesh
    removeUnusedSlots by hand. Every slot holds the same material either way, so the render is the same; what goes is
    the faces' old slot indices, which point at materials no longer on the object. The slot count is read back."""
    before = len(obj.material_slots)
    if not obj.material_slots:
        obj.data.materials.append(None if link == "OBJECT" else mat)
    # THE LINK BEFORE THE MATERIAL (spec L12799): a slot linked to OBJECT holds its material on the object, so the
    # write below lands there and the mesh - and every other object using it - keeps what it had.
    if link is not None:
        for slot in obj.material_slots:
            slot.link = link
    for slot in obj.material_slots:
        slot.material = mat
    note = None
    me = obj.data
    if single and len(obj.material_slots) > 1:
        if getattr(me, "users", 1) > 1:
            note = ("the mesh '%s' is used by %d objects, so its %d slots were kept (each holds the baked material): "
                    "removing them would change the other objects too. Give this object its own copy of the mesh first "
                    "for one slot."
                    % (me.name, me.users, len(obj.material_slots)))
        else:
            polys = getattr(me, "polygons", None)
            if polys is not None and len(polys):
                polys.foreach_set("material_index", [0] * len(polys))
            while len(me.materials) > 1:
                me.materials.pop(index=len(me.materials) - 1)
            me.update()
            # an OBJECT-linked slot holds its own material, so the one left is written again
            for slot in obj.material_slots:
                slot.material = mat
    slots = len(obj.material_slots)
    return {"object": obj.name, "slots": slots, "slotsBefore": before,
            "singleSlot": slots == 1, "singleSlotNote": note, "links": [s.link for s in obj.material_slots],
            **({"sharedMeshUsers": getattr(me, "users", 1)} if getattr(me, "users", 1) > 1 else {})}


# --------------------------------------------------------------------------------------------- roblox_pbr_bake
# FOUND ON A GAME: a kit was moved off a palette atlas by a hand-written Cycles library - a
# fresh unwrap and pack, texel density measured, five passes rewired through an Emission shader, JPG saves and a swap to
# one baked material before export. Every step was already a MifBlender op (uv_unwrap, bake_texture, the baked
# material bake_texture_set makes); this is them in one call, with what Roblox's SurfaceAppearance reads: ColorMap
# (sRGB), NormalMap (tangent, OpenGL only: "Roblox only supports OpenGL format - Tangent Space normal maps", the
# SurfaceAppearance page), RoughnessMap, MetalnessMap, and EmissiveMaskContent - a grayscale mask times EmissiveTint.
# The density is texture size x sqrt(UV area / surface area in studs); 1 Blender metre is 1 stud under export_mesh's
# profile roblox (measured in Studio, ops_mesh). A 2048 set over a 285-stud wall gave about 3 texels per stud on the
# game, props 15 to 60: fine features under about 2 texels do not survive.
_RPB_KEYS = ("object", "size", "folder", "pattern", "uvLayer", "unwrap", "angleLimitDeg", "packMargin",
             "samples", "margin", "studsPerUnit", "material", "emissive", "hiddenFaces", "ao")
_RPB_AO_KEYS = ("against", "ground", "distance", "amount")
_RPB_PASSES = (("BASE_COLOR", "BC", "ColorMap"), ("NORMAL", "N", "NormalMap"), ("ROUGHNESS", "R", "RoughnessMap"),
               ("METALLIC", "M", "MetalnessMap"))


def _texel_density(obj, layer, size, studs_per_unit, skip=None):
    """texels per stud over the mesh (size x sqrt(UV area / world area in studs)), and per face: 5th, 50th, 95th
    percentile; faces with no UV area counted. skip: face indices left out (the hidden ones, for the visible block)."""
    import bmesh                                                # noqa: PLC0415
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.transform(obj.matrix_world)
        uvl = bm.loops.layers.uv.get(layer)
        if uvl is None:
            raise MifOpError("the mesh has no UV layer '%s' to measure. NOTHING was baked." % layer)
        uv_tot, area_tot, per, flat = 0.0, 0.0, [], 0
        for f in bm.faces:
            if skip and f.index in skip:
                continue
            a = f.calc_area() * studs_per_unit ** 2
            uv = [l_[uvl].uv for l_ in f.loops]
            ua = 0.0
            for i in range(1, len(uv) - 1):            # a fan of triangles; UV faces are convex enough after an unwrap
                ua += abs((uv[i].x - uv[0].x) * (uv[i + 1].y - uv[0].y) - (uv[i + 1].x - uv[0].x) * (uv[i].y - uv[0].y)) / 2
            uv_tot += ua
            area_tot += a
            if a > 1e-12:
                if ua <= 1e-12:
                    flat += 1
                else:
                    per.append(size * math.sqrt(ua / a))
    finally:
        bm.free()
    if area_tot <= 1e-12:
        raise MifOpError("'%s' has no surface area to bake onto. NOTHING was baked." % obj.name)
    per.sort()

    def pct(q):
        return round(per[min(len(per) - 1, int(q * len(per)))], 3) if per else None
    return {"texelsPerStud": round(size * math.sqrt(uv_tot / area_tot), 3), "perFace": {"p5": pct(0.05), "p50": pct(0.5),
            "p95": pct(0.95)}, "uvAreaUsed": round(uv_tot, 4), "surfaceStuds2": round(area_tot, 3),
            "facesWithNoUvArea": flat, "studsPerUnit": studs_per_unit,
            "smallestFeatureStuds": round(2.0 / (size * math.sqrt(uv_tot / area_tot)), 4) if uv_tot > 0 else None}


# Under two texels an island bakes as a line or a dot: FOUND 2026-11-28, on a joined building piece of 3,804 faces the
# default unwrap made one island per face and spent the 2048 image on margins, so 5 cm window bars baked as solid black
# lines while the reply said success. Above this share of faces on such islands the bake warns.
NARROW_TEXELS = 2.0
NARROW_WARN_SHARE = 0.05


def _uv_island_report(obj, layer, size):
    """Islands of a UV layer (faces joined across an edge whose two UV corners agree on both sides) and the faces whose
    island is narrower than NARROW_TEXELS texels at `size` (the smaller side of its UV box)."""
    import bmesh                                                # noqa: PLC0415
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        uvl = bm.loops.layers.uv.get(layer)
        if uvl is None:
            return None
        bm.faces.ensure_lookup_table()
        parent = list(range(len(bm.faces)))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def corner(f, v):
            for lp in f.loops:
                if lp.vert is v:
                    return lp[uvl].uv
            return None
        for e in bm.edges:
            lf = e.link_faces
            if len(lf) != 2:
                continue
            a, b = lf[0], lf[1]
            if all((corner(a, v) - corner(b, v)).length < 1e-6 for v in e.verts):
                ra, rb = root(a.index), root(b.index)
                if ra != rb:
                    parent[ra] = rb
        boxes = {}
        for f in bm.faces:
            r = root(f.index)
            bx = boxes.setdefault(r, [1e9, 1e9, -1e9, -1e9, []])
            for lp in f.loops:
                u, v = lp[uvl].uv
                bx[0], bx[1], bx[2], bx[3] = min(bx[0], u), min(bx[1], v), max(bx[2], u), max(bx[3], v)
            bx[4].append(f.index)
        nf = len(bm.faces)
    finally:
        bm.free()
    narrow = sorted(i for bx in boxes.values() if min(bx[2] - bx[0], bx[3] - bx[1]) * size < NARROW_TEXELS
                    for i in bx[4])
    share = len(narrow) / nf if nf else 0.0
    out = {"islands": len(boxes), "faces": nf, "islandsPerFace": round(len(boxes) / nf, 4) if nf else None,
           "narrowFaces": len(narrow), "narrowShare": round(share, 4), "narrowTexels": NARROW_TEXELS,
           "narrowFaceIndices": narrow[:200]}
    if share > NARROW_WARN_SHARE:
        out["warning"] = ("%d of %d faces (%.0f%%) sit on islands under %g texels across at %d: they bake as lines or "
                          "dots. Merge islands (a higher angleLimitDeg, or seams of your own with unwrap false) and use "
                          "a smaller packMargin (0.001 fixed a 3,804-island piece at 2048)"
                          % (len(narrow), nf, 100 * share, NARROW_TEXELS, size))
    return out


# FOUND 2026-11-29: seven building pieces baked with one dark hue averaged sRGB 67-95 (linear luminance 0.04-0.08) over
# their used texels; in Studio Play the shaded front read luma 9 on the wall boards and 6 under the deck, too dark and
# flat. Retargeted to linear 0.08-0.22 per material, the same capture read 42-96. Under this mean the bake warns.
ALBEDO_FLOOR = 0.08


def _uv_coverage(obj, layer, size):
    """A size x size boolean mask (row 0 at v = 0, as image pixels run) of the texels some face's UV triangle covers."""
    import numpy as np                                          # noqa: PLC0415
    me = obj.data
    uvl = me.uv_layers.get(layer)
    mask = np.zeros((size, size), dtype=bool)
    if uvl is None:
        return mask
    flat = np.empty(2 * len(uvl.data), dtype=np.float64)
    uvl.data.foreach_get("uv", flat)
    uv = flat.reshape(-1, 2) * size
    for p in me.polygons:
        ls = list(range(p.loop_start, p.loop_start + p.loop_total))
        for k in range(1, len(ls) - 1):
            a, b, c = uv[ls[0]], uv[ls[k]], uv[ls[k + 1]]
            x0, x1 = int(max(0, np.floor(min(a[0], b[0], c[0])))), int(min(size - 1, np.ceil(max(a[0], b[0], c[0]))))
            y0, y1 = int(max(0, np.floor(min(a[1], b[1], c[1])))), int(min(size - 1, np.ceil(max(a[1], b[1], c[1]))))
            if x1 < x0 or y1 < y0:
                continue
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(d) < 1e-12:
                continue
            w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / d
            w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / d
            inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w0 + w1 <= 1 + 1e-9)
            mask[y0:y1 + 1, x0:x1 + 1] |= inside
    return mask


def _albedo_report(path, mask):
    """The colour map over the covered texels: mean linear luminance, p10/p90, mean hue and its spread (degrees, over
    texels with saturation 0.1 or more); a warning under ALBEDO_FLOOR. None when no texel is covered."""
    import numpy as np                                          # noqa: PLC0415
    im = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = im.size
        px = np.empty(w * h * 4, dtype=np.float32)
        im.pixels.foreach_get(px)
    finally:
        bpy.data.images.remove(im)
    px = px.reshape(h, w, 4)[:, :, :3]
    if mask.shape != (h, w) or not mask.any():
        return None
    srgb = px[mask].astype(np.float64)
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    lum = lin @ np.array([0.2126, 0.7152, 0.0722])
    mx, mn = srgb.max(axis=1), srgb.min(axis=1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    r, g, b = srgb[:, 0], srgb[:, 1], srgb[:, 2]
    hue = np.degrees(np.arctan2(np.sqrt(3.0) * (g - b), 2.0 * r - g - b)) % 360.0
    keep = sat >= 0.1
    out = {"texels": int(mask.sum()), "meanLinearLuminance": round(float(lum.mean()), 4),
           "p10": round(float(np.percentile(lum, 10)), 4), "p90": round(float(np.percentile(lum, 90)), 4),
           "meanSrgb": [round(float(x) * 255, 1) for x in srgb.mean(axis=0)], "floor": ALBEDO_FLOOR,
           "huedTexels": int(keep.sum())}
    if keep.any():
        ang = np.radians(hue[keep])
        cs, sn = float(np.cos(ang).mean()), float(np.sin(ang).mean())
        rbar = min(1.0, (cs * cs + sn * sn) ** 0.5)
        out["hueDeg"] = round(float(np.degrees(np.arctan2(sn, cs)) % 360.0), 1)
        out["hueSpreadDeg"] = round(float(np.degrees(np.sqrt(-2.0 * np.log(max(rbar, 1e-12))))), 1)
    if out["meanLinearLuminance"] < ALBEDO_FLOOR:
        out["warning"] = ("the colour map averages linear luminance %.3f over its used texels, under %.2f: it will read "
                          "near black in Roblox (a set at 0.04-0.08 read luma 6-9 in Play, retargeted to 0.08-0.22 it "
                          "read 42-96). Lighten the base colours before baking" % (out["meanLinearLuminance"],
                                                                                    ALBEDO_FLOOR))
    return out


def _rpb_hue_warning(results):
    """Compare the complete set of colour maps. The largest empty gap is outside the shortest hue arc."""
    limit = 5.0
    names, hues = {}, []
    for row in results:
        if row["op"] != "roblox_pbr_bake":
            continue
        result = row.get("result") or {}
        alb = result.get("maps", {}).get("BC", {}).get("albedo") or {}
        if not row["ok"] or "hueDeg" not in alb or alb.get("hueSpreadDeg", math.inf) > limit:
            return None
        names[result["object"]] = None
        hues.append(alb["hueDeg"] % 360)
    if len(names) < 2:
        return None
    hues.sort()
    gap = max(b - a for a, b in zip(hues, hues[1:] + [hues[0] + 360]))
    if round(360 - gap, 1) <= limit:
        return "These Roblox colour maps share one hue within %g degrees: %s" % (limit, ", ".join(names))
    return None


def _emissive_mask(src_path, mask_path, tail):
    """The baked emission (colour x strength) as a grayscale mask (max of R, G, B, scaled to peak 1) and its tint (the
    mean colour where the mask is over half, scaled to peak 1). -> dict, or None when nothing emits."""
    import numpy as np                                          # noqa: PLC0415
    from .ops_common import abs_output_path                     # noqa: PLC0415
    mask_path = abs_output_path(mask_path)
    im = bpy.data.images.load(src_path, check_existing=False)
    try:
        w, h = im.size
        px = np.empty(w * h * 4, dtype=np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape(-1, 4)
        m = px[:, :3].max(axis=1)
        peak = float(m.max()) if m.size else 0.0
        if peak <= 1.0 / 255:
            return None
        lit = m / peak > 0.5
        tint = px[lit, :3].mean(axis=0)
        tint = (tint / max(float(tint.max()), 1e-6)).tolist()
        out = np.empty((m.size, 4), dtype=np.float32)
        out[:, 0] = out[:, 1] = out[:, 2] = m / peak
        out[:, 3] = 1.0
        mk = bpy.data.images.new("MifRbxEmissiveMask", w, h, alpha=False)
        try:
            set_data_colorspace(mk.colorspace_settings)
            mk.pixels.foreach_set(out.ravel())
            mk.filepath_raw = mask_path
            mk.file_format = "JPEG"
            mk.save()
        finally:
            bpy.data.images.remove(mk)
    finally:
        bpy.data.images.remove(im)
    if not os.path.isfile(mask_path):
        raise MifOpError("the emissive mask was not written to %s. %s" % (mask_path, tail))
    return {"file": mask_path, "bytes": os.path.getsize(mask_path), "tint": [round(c, 4) for c in tint],
            "peak": round(peak, 4), "coverage": round(float(lit.mean()), 4)}


# AO IN THE COLOUR MAP (FOUND 2026-11-29): getting baked AO into a Roblox colour map took four steps outside the bake -
# an AO bake per piece with include naming every other piece, a temporary ground plane so a raised floor's underside
# darkens, a multiply at amount 0.6 over 1.2 m, and a re-save from PNG to JPG to keep the upload small. roblox_pbr_bake's
# ao option does all four.
def _rpb_batch_defaults(prepared):
    """Resolve a batch's default AO set on copies so retrying the caller's params keeps its meaning."""
    names = list(dict.fromkeys(p["object"] for name, p, _ in prepared
                               if name == "roblox_pbr_bake" and isinstance(p.get("object"), str)))
    if len(names) < 2:
        return
    for i, (name, p, fn) in enumerate(prepared):
        if name != "roblox_pbr_bake":
            continue
        ao = {} if p.get("ao") is True else p.get("ao")
        if isinstance(ao, dict) and "against" not in ao:
            others = [n for n in names if n != p.get("object")]
            prepared[i] = (name, dict(p, ao=dict(ao, against=others)), fn)


def _rpb_ao_spec(raw, obj, tail):
    """ao: true or {against, ground, distance, amount} -> the resolved plan, checked before anything is written."""
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise MifOpError("ao is true or {against, ground, distance, amount}, got %r. %s" % (raw, tail))
    bad = sorted(set(raw) - set(_RPB_AO_KEYS))
    if bad:
        raise MifOpError("ao takes %s, not %s. %s" % (", ".join(_RPB_AO_KEYS), ", ".join(bad), tail))
    from .ops_material import _COLLISION_PREFIXES                # noqa: PLC0415
    against = raw.get("against", "OTHERS")
    if isinstance(against, str) and against.upper() in ("OTHERS", "SELF"):
        if against.upper() == "SELF":
            occ = []
        else:
            occ = [o for o in bpy.context.view_layer.objects
                   if o is not obj and o.type == "MESH" and not o.hide_render and o.visible_get()
                   and not o.name.upper().startswith(_COLLISION_PREFIXES)]
    elif isinstance(against, (list, tuple)) and all(isinstance(n, str) for n in against):
        occ = []
        for n in dict.fromkeys(against):
            o = bpy.data.objects.get(n)
            if o is None or o.type != "MESH":
                raise MifOpError("ao.against names '%s', which is not a mesh. %s" % (n, tail))
            if o is not obj:
                occ.append(o)
    else:
        raise MifOpError("ao.against is OTHERS (default: every other visible mesh), SELF, or a list of mesh names, "
                         "got %r. %s" % (against, tail))
    ground = raw.get("ground", True)
    if isinstance(ground, bool):
        ground_z = None
    elif isinstance(ground, (int, float)):
        ground_z, ground = float(ground), True
        if not math.isfinite(ground_z):
            raise MifOpError("ao.ground needs a finite height. %s" % tail)
    else:
        raise MifOpError("ao.ground is true (a temporary plane at the lowest point of the object and its occluders), "
                         "false, or a height, got %r. %s" % (ground, tail))
    try:
        dist = finite_float(raw.get("distance", 1.2), "ao.distance")
        amount = finite_float(raw.get("amount", 0.6), "ao.amount")
    except MifOpError as exc:
        raise MifOpError("%s %s" % (exc, tail))
    if not dist > 0:
        raise MifOpError("ao.distance is how far the AO looks for occluders, above 0, got %g. %s" % (dist, tail))
    if not 0.0 <= amount <= 1.0:
        raise MifOpError("ao.amount is 0-1 (0 leaves the colour, 1 multiplies the full AO), got %g. %s"
                         % (amount, tail))
    return {"occluders": occ, "ground": ground, "groundZ": ground_z, "distance": dist, "amount": amount}


def _rpb_ground(objs, z):
    """A temporary plane under objs (4x their XY extent, at z or their lowest world point) -> the object."""
    from mathutils import Vector                                 # noqa: PLC0415
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    x0, x1 = min(q.x for q in pts), max(q.x for q in pts)
    y0, y1 = min(q.y for q in pts), max(q.y for q in pts)
    # 1 mm under the lowest point: a plane coplanar with a resting bottom face can be missed by rays leaving it
    zz = min(q.z for q in pts) - 1e-3 if z is None else z
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, 2.0 * max(x1 - x0, y1 - y0, 1e-3)
    me = bpy.data.meshes.new("MifRbxAOGround")
    me.from_pydata([(cx - half, cy - half, zz), (cx + half, cy - half, zz), (cx + half, cy + half, zz),
                    (cx - half, cy + half, zz)], [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new("MifRbxAOGround", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _rpb_apply_ao(bc_path, ao_path, amount, mask):
    """colour x (1 - amount x (1 - AO)) in linear light, written back over the colour map in its own format. -> the
    AO mask's mean, p10 and the darkening's mean over the covered texels."""
    import numpy as np                                          # noqa: PLC0415
    ims = []
    try:
        from .ops_common import abs_output_path                 # noqa: PLC0415
        bc_path = abs_output_path(bc_path)  # Load and replace the same file, even with a relative path.
        bc = bpy.data.images.load(bc_path, check_existing=False)
        ims.append(bc)
        ao = bpy.data.images.load(ao_path, check_existing=False)
        ims.append(ao)
        w, h = bc.size
        if tuple(ao.size) != (w, h):
            raise MifOpError("the AO map is %sx%s and the colour map %sx%s; NOTHING was multiplied"
                             % (ao.size[0], ao.size[1], w, h))
        cp = np.empty(w * h * 4, dtype=np.float32)
        bc.pixels.foreach_get(cp)
        ap = np.empty(w * h * 4, dtype=np.float32)
        ao.pixels.foreach_get(ap)
        cp, a = cp.reshape(-1, 4), ap.reshape(-1, 4)[:, 0]
        f = 1.0 - amount * (1.0 - np.clip(a, 0.0, 1.0))
        rgb = cp[:, :3].astype(np.float64)
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4) * f[:, None]
        enc = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.maximum(lin, 0.0), 1 / 2.4) - 0.055)
        cp[:, :3] = np.clip(enc, 0.0, 1.0)
        cp[:, 3] = 1.0
        outim = bpy.data.images.new("MifRbxAOColour", w, h, alpha=False)
        ims.append(outim)
        outim.pixels.foreach_set(cp.ravel())
        outim.filepath_raw = bc_path
        outim.file_format = "JPEG" if bc_path.lower().endswith((".jpg", ".jpeg")) else "PNG"
        outim.save()
    finally:
        for im in ims:
            bpy.data.images.remove(im)
    m = mask.ravel() if mask.shape == (h, w) and mask.any() else np.ones(w * h, dtype=bool)
    return {"maskMean": round(float(a[m].mean()), 4), "maskP10": round(float(np.percentile(a[m], 10)), 4),
            "darkenMean": round(float(1.0 - f[m].mean()), 4), "texels": int(m.sum())}


def _rpb_bake_ao(obj, layer, size, samples, margin, plan, bc_path, op_bake_texture):
    """The AO pass of roblox_pbr_bake: bake_texture type AO against the occluders (and the ground), then multiplied
    into bc_path. Every temporary thing - the ground plane, the AO image and file - is removed, on failure too."""
    tmp = tempfile.mkdtemp(prefix="mif_rbx_ao_")
    ground = None
    try:
        if plan["ground"]:
            ground = _rpb_ground([obj] + plan["occluders"], plan["groundZ"])
        inc = [o.name for o in plan["occluders"]] + ([ground.name] if ground is not None else [])
        p = {"object": obj.name, "type": "AO", "width": size, "height": size, "uvLayer": layer, "samples": samples,
             "margin": margin, "filepath": os.path.join(tmp, "ao.png"), "imageName": "MifRbx_%s_AO" % obj.name,
             "aoDistance": plan["distance"]}
        if inc:
            p["include"] = inc
        r = op_bake_texture(p)
        im = bpy.data.images.get(r.get("image") or "")
        if im is not None:
            bpy.data.images.remove(im)
        got = _rpb_apply_ao(bc_path, r["savedTo"], plan["amount"], _uv_coverage(obj, layer, size))
        gz = None
        if ground is not None:
            gz = round(float((ground.matrix_world @ ground.data.vertices[0].co).z), 4)
        return dict(got, against=[o.name for o in plan["occluders"]], ground=gz, distance=plan["distance"],
                    amount=plan["amount"], space="linear: colour x (1 - amount x (1 - AO))")
    finally:
        if ground is not None:
            me = ground.data
            remove_objects([ground])
            if me.users == 0:
                bpy.data.meshes.remove(me)
        shutil.rmtree(tmp, ignore_errors=True)


def op_roblox_pbr_bake(params):
    """Bake a mesh its own Roblox PBR set in one call: a fresh unwrap packed in 0-1, texels per stud measured, then
    color (sRGB), normal (tangent, OpenGL), roughness, metalness and an emissive mask baked from its current
    materials as JPG, and the mesh left with ONE material that reads them.

    params:
      object (str)            the mesh; its current materials (procedural or image) are what is baked
      size (int)              the texture size, a power of two 64-4096 (default 1024; an upload keeps 4096, RB1300)
      folder (str)            where the JPGs go; pattern (str) {object} and {suffix} (default {object}_{suffix}):
                              BC, N, R, M and E (the mask)
      uvLayer (str)           the layer the bake writes and the new material reads (default RobloxPBR); made, or
                              replaced when it exists
      unwrap (bool)           default true: uv_unwrap SMART (angleLimitDeg, default Blender's) packed into 0-1
                              (packMargin, default 0.01); false bakes onto uvLayer as it is
      samples, margin         as bake_texture (default 16 samples, margin 16 px)
      studsPerUnit (float)    default 1 (export_mesh profile roblox: 1 Blender metre = 1 stud)
      material (str)          the new material's name (default {object}_RobloxPBR); refused when it exists
      emissive (bool)         default true: bake EMIT and write the mask when anything emits
      hiddenFaces (dict)      uv_unwrap's hiddenFaces ({visibility, downFacing, occluders, ...}, its shape and
                              refusals): faces nobody sees get a token of the map, and texel.visible measures the
                              faces left (2026-11-29: 1.4-2.3x the visible density on seven building pieces)
      ao (true | dict)        bake ambient occlusion and multiply it into the colour map, in linear light:
                              against OTHERS (every other visible mesh), SELF, or [names]. A batch baking several
                              meshes defaults to the other named bake targets, which must exist at bake time.
                              A single target defaults to OTHERS.
                              ground true (default: a temporary plane 1 mm under the lowest point, removed after), false, or
                              a height; distance (default 1.2) how far the AO looks; amount 0-1 (default 0.6). The map
                              keeps its format (JPG); reply ao: the occluders, the ground, the AO mask's mean and p10
                              and the mean darkening over the used texels. A building set baked piece by piece passes
                              the other pieces as against (they are the occluders, even when hidden from view)
    Reply: texel (texelsPerStud overall, per face p5/p50/p95, smallestFeatureStuds at 2 texels, facesWithNoUvArea),
    islands (count, islandsPerFace, the faces on islands under 2 texels across and their share; above 5% a warning
    naming them, which suggests merged islands and a smaller packMargin),
    maps (file, bytes, Roblox property each; BC's albedo over the UV-covered texels only: mean linear luminance,
    p10/p90, hue and hue spread, and a warning under 0.08). Batch warnings name the pieces if all bakes succeed
    on at least two distinct objects with mean hues within 5 degrees and individual spreads at most 5 degrees.
    Also returns emissive (the mask, tint and peak, or null when nothing emits), material
    (its name and what it reads), previousMaterials (kept in the file, no longer on the mesh), uvLayers, and ao
    when asked (BC's albedo is measured after the AO is multiplied in).
    """
    reject_unknown(params, _RPB_KEYS, "roblox_pbr_bake")
    tail = "NOTHING was baked."
    from .ops_material import op_bake_texture, op_set_material_texture   # noqa: PLC0415
    from .ops_mesh import op_uv_unwrap                                   # noqa: PLC0415
    obj = get_object(take(params, "object", required=True, kind=str), want_mesh=True)
    size = take_int(params, "size", default=1024)
    if size not in (64, 128, 256, 512, 1024, 2048, 4096):
        raise MifOpError("size is a power of two from 64 to 4096 (an upload keeps up to 4096, RB1300), got %s. %s"
                         % (size, tail))
    folder = _folder(params, tail)
    pattern = take(params, "pattern", default="{object}_{suffix}", kind=str)
    layer = take(params, "uvLayer", default="RobloxPBR", kind=str)
    unwrap = take_bool(params, "unwrap", default=True)
    angle = take_float(params, "angleLimitDeg", default=None)
    pack_margin = take_float(params, "packMargin", default=0.01)
    samples = take_int(params, "samples", default=16)
    margin = take_int(params, "margin", default=16)
    spu = take_float(params, "studsPerUnit", default=1.0)
    if not spu > 0:
        raise MifOpError("studsPerUnit must be above 0, got %s. %s" % (spu, tail))
    mat_name = take(params, "material", default="%s_RobloxPBR" % obj.name, kind=str)
    emissive = take_bool(params, "emissive", default=True)
    ao_plan = _rpb_ao_spec(params["ao"], obj, tail) if params.get("ao") not in (None, False) else None
    hidden_raw = params.get("hiddenFaces")
    if not unwrap and (angle is not None or params.get("packMargin") is not None or hidden_raw is not None):
        raise MifOpError("angleLimitDeg, packMargin and hiddenFaces shape the unwrap; with unwrap false there is none. %s"
                         % tail)
    if hidden_raw is not None:
        # uv_unwrap's own shape and refusals, checked before anything is written (FOUND 2026-11-29: seven joined
        # building pieces baked at 11 texels per stud on 2048 with the map spent on faces nobody sees)
        from .ops_mesh import _hidden_faces_spec                         # noqa: PLC0415
        _hidden_faces_spec(hidden_raw, "SMART", None, False)
    if bpy.data.materials.get(mat_name) is not None:
        raise MifOpError("a material named '%s' already exists - pass material with a new name. %s" % (mat_name, tail))
    prev = [s.material.name for s in obj.material_slots if s.material is not None]
    if not prev:
        raise MifOpError("'%s' has no material: there is nothing to bake from. %s" % (obj.name, tail))
    if not unwrap and obj.data.uv_layers.get(layer) is None:
        raise MifOpError("unwrap is false and '%s' has no UV layer '%s' to bake onto. %s" % (obj.name, layer, tail))
    files = {}
    for t, suffix, _prop in _RPB_PASSES + (("EMIT", "E", None),):
        fp = os.path.join(folder, pattern.replace("{object}", obj.name).replace("{suffix}", suffix) + ".jpg")
        check_output_path(fp, fp, "baked")
        files[t] = fp
    _distinct_files(files, pattern, tail)
    t0 = time.time()
    mesh = obj.data
    render_before = next((u.name for u in mesh.uv_layers if u.active_render), None)
    out = {"object": obj.name, "size": size, "uvLayer": layer, "previousMaterials": prev}
    if unwrap:
        uw = {"object": obj.name, "method": "SMART", "uvLayer": layer, "replace": True, "uvPack": True,
              "packMargin": pack_margin}
        if angle is not None:
            uw["angleLimitDeg"] = angle
        if hidden_raw is not None:
            uw["hiddenFaces"] = hidden_raw
        r = op_uv_unwrap(uw)
        out["unwrap"] = {k: r.get(k) for k in ("method", "createdLayer", "packed", "packMargin", "packedBounds", "layout",
                                               "hiddenFaces")}
        # the source materials keep reading the layer they read: images with no UV Map node follow the render-active one
        for u in mesh.uv_layers:
            u.active_render = u.name == (render_before or layer)
    out["texel"] = _texel_density(obj, layer, size, spu)
    if hidden_raw is not None:
        hb = (out.get("unwrap") or {}).get("hiddenFaces") or {}
        if hb.get("faceIndicesTruncated"):
            from .ops_mesh import _hidden_faces_found                    # noqa: PLC0415
            hidden = _hidden_faces_found(obj, mesh, _hidden_faces_spec(hidden_raw, "SMART", None, False))[0]
        else:
            hidden = set(hb.get("faceIndices") or [])
        out["texel"]["visible"] = dict(_texel_density(obj, layer, size, spu, skip=hidden), hiddenFaces=len(hidden))
    out["islands"] = _uv_island_report(obj, layer, size)
    if (out["islands"] or {}).get("warning"):
        out["warnings"] = [out["islands"]["warning"]]
    maps, times = {}, {}
    try:
        for t, suffix, prop in _RPB_PASSES + ((("EMIT", "E", None),) if emissive else ()):
            fp = files[t]
            if t == "EMIT":
                fp = os.path.join(tempfile.mkdtemp(prefix="mif_rbx_emit_"), "emit.png")
            p = {"object": obj.name, "type": t, "width": size, "height": size, "uvLayer": layer, "samples": samples,
                 "margin": margin, "filepath": fp, "imageName": "MifRbx_%s_%s" % (obj.name, suffix)}
            if t == "NORMAL":
                p["greenChannel"] = "OPENGL"
            s0 = time.time()
            r = op_bake_texture(p)
            times[t] = round(time.time() - s0, 2)
            im = bpy.data.images.get(r.get("image") or "")
            if t == "EMIT":
                if im is not None:
                    bpy.data.images.remove(im)
                em = _emissive_mask(fp, files["EMIT"], tail)
                shutil.rmtree(os.path.dirname(fp), ignore_errors=True)
                out["emissive"] = em if em is None else dict(em, property="EmissiveMaskContent",
                                                             note="EmissiveTint is tint; EmissiveStrength sets the glow "
                                                                  "(peak is the baked emission's brightest value)")
                continue
            if t == "BASE_COLOR" and ao_plan is not None:
                out["ao"] = _rpb_bake_ao(obj, layer, size, samples, margin, ao_plan, r["savedTo"],
                                         op_bake_texture)
                # _wire_baked_material reuses the resident image. The multiply replaced its file.
                if im is not None:
                    im.reload()
            maps[suffix] = {"file": r.get("savedTo"), "bytes": os.path.getsize(r["savedTo"]), "property": prop,
                            "colorSpace": "sRGB" if t == "BASE_COLOR" else "Non-Color"}
            if t == "BASE_COLOR":
                alb = _albedo_report(r["savedTo"], _uv_coverage(obj, layer, size))
                maps[suffix]["albedo"] = alb
                if (alb or {}).get("warning"):
                    out.setdefault("warnings", []).append(alb["warning"])
            if im is not None:
                im.name = os.path.basename(files[t])
    except MifOpError as exc:
        raise MifOpError("%s The UV layer '%s' is %s; the materials are unchanged." % (
            exc, layer, "new" if unwrap else "as it was"))
    if not emissive:
        out["emissive"] = None
    # ONE MATERIAL THAT READS THEM: bake_texture_set's baked material, then the emissive mask x tint
    plan = {"name": mat_name, "object": obj.name, "assign": False, "green": "OPENGL", "uvMap": layer}
    made = _wire_baked_material(plan, {t: files[t] for t, _s, _p in _RPB_PASSES})
    mat = bpy.data.materials.get(made["name"])
    if out.get("emissive"):
        op_set_material_texture({"material": mat.name, "file": files["EMIT"], "input": "emissive",
                                 "nodeName": "Baked EMIT mask", "uvMap": layer, "colorspace": "Non-Color"})
        nt = mat.node_tree
        p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        sock = p.inputs.get("Emission Color") or p.inputs.get("Emission")
        if sock is not None and sock.is_linked:
            src = sock.links[0].from_socket
            vm = nt.nodes.new("ShaderNodeVectorMath")
            vm.operation = "MULTIPLY"
            vm.name = vm.label = "EmissiveTint"
            vm.inputs[1].default_value = out["emissive"]["tint"]
            nt.links.new(src, vm.inputs[0])
            nt.links.new(vm.outputs[0], sock)
        if p.inputs.get("Emission Strength") is not None:
            p.inputs["Emission Strength"].default_value = 1.0
        made["wired"]["emissive"] = {"map": "EMIT mask x tint", "file": files["EMIT"]}
    mesh.materials.clear()
    mesh.materials.append(mat)
    for poly in mesh.polygons:
        poly.material_index = 0
    for u in mesh.uv_layers:
        u.active_render = u.name == layer
    mesh.uv_layers.active = mesh.uv_layers[layer]
    out.update(maps=maps, material={"name": mat.name, "reads": made["wired"]}, seconds=round(time.time() - t0, 2),
               passSeconds=times, uvLayers=[u.name for u in mesh.uv_layers],
               note="the mesh now has one material and its render UV layer is %s; the materials it had are kept in the "
                    "file. Roblox takes one UV set: bl_roblox_preflight refuses a mesh with more, so remove the others "
                    "before export if they are no longer needed" % layer)
    if len(mesh.uv_layers) > 1:
        out["otherUvLayers"] = [u.name for u in mesh.uv_layers if u.name != layer]
    return out


# --------------------------------------------------------------------------------------------- bake_modifier_texture
# FOUND 2026-11-18 (a creature build): its scales came from a legacy VORONOI texture on a DISPLACE modifier, and the
# shader's own Voronoi had a different cell field, so colour could not follow the cells; the build lightened the scale
# edges from the baked curvature instead. This samples the modifier's Texture datablock at the coordinates the modifier
# itself uses (MOD_get_texture_coords: LOCAL, GLOBAL, OBJECT, UV as uv * 2 - 1) into a color attribute or a UV image, so
# shading can follow the displaced geometry.
_BMT_KEYS = ("object", "modifier", "target", "name", "channel", "width", "height", "uvLayer", "filepath")


def _bmt_input_coords(obj, mod, tail):
    """The vertex positions as they reach `mod` (the modifiers before it applied, it and the rest switched off), local."""
    import numpy as np                                          # noqa: PLC0415
    mods = list(obj.modifiers)
    k = mods.index(mod)
    was = [(m, m.show_viewport) for m in mods[k:]]
    try:
        for m, _v in was:
            m.show_viewport = False
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        ev = obj.evaluated_get(dg)
        me = ev.to_mesh()
        try:
            n = len(me.vertices)
            if n != len(obj.data.vertices):
                raise MifOpError("the modifiers before '%s' change the vertex count (%d to %d), so its input cannot be "
                                 "written onto this mesh - apply them first (apply_modifier). %s"
                                 % (mod.name, len(obj.data.vertices), n, tail))
            co = np.empty(n * 3, dtype=np.float64)
            me.vertices.foreach_get("co", co)
        finally:
            ev.to_mesh_clear()
    finally:
        for m, v in was:
            m.show_viewport = v
        bpy.context.evaluated_depsgraph_get().update()
    return co.reshape(-1, 3)


def _bmt_texco(obj, mod, local, uv_per_corner):
    """The modifier's texture coordinates for local positions (n, 3), or per corner from the UV layer."""
    import numpy as np                                          # noqa: PLC0415
    from mathutils import Matrix                                # noqa: PLC0415
    kind = mod.texture_coords
    if kind == "UV":
        return uv_per_corner * 2.0 - 1.0 if uv_per_corner.shape[1] == 3 else np.c_[uv_per_corner * 2.0 - 1.0,
                                                                                      np.zeros(len(uv_per_corner))]
    mw = np.array(obj.matrix_world, dtype=np.float64)
    pts = np.c_[local, np.ones(len(local))]
    if kind == "LOCAL":
        return local
    world = pts @ mw.T
    if kind == "GLOBAL":
        return world[:, :3]
    ob = getattr(mod, "texture_coords_object", None)
    inv = np.array(ob.matrix_world.inverted() if ob is not None else Matrix.Identity(4), dtype=np.float64)
    return (world @ inv.T)[:, :3]


def op_bake_modifier_texture(params):
    """Sample a modifier's legacy Texture (Displace, Wave, Warp, the Vertex Weight ones) at the coordinates the modifier
    uses, into a color attribute (target COLOR_ATTRIBUTE, the default) or a UV image (target IMAGE), so a material can
    follow the cells or noise that shaped the geometry.

    object, modifier             the mesh and its modifier with a texture
    channel                      INTENSITY (default: what Displace moves by) or RGB
    name                         the attribute or image to write (default "<modifier>_Tex"); made when missing
    COLOR_ATTRIBUTE              a FLOAT_COLOR attribute, POINT domain (CORNER for UV coordinates), set render-active
    IMAGE                        width, height (default 512), uvLayer (default the active one), filepath to save; each
                                 texel takes the input position its UV triangle interpolates
    The modifier's input is the mesh as it reaches it - the modifiers before it applied - and must keep the base mesh's
    vertex count. The reply's readBack: the value range written, and for Displace on NORMAL the correlation between the
    written intensity and each vertex's displacement along its normal (1.0: the colour follows the geometry)."""
    import numpy as np                                          # noqa: PLC0415
    reject_unknown(params, _BMT_KEYS, "bake_modifier_texture")
    tail = "NOTHING was written."
    obj = get_object(take(params, "object", required=True, kind=str), want_mesh=True)
    mname = take(params, "modifier", required=True, kind=str)
    mod = obj.modifiers.get(mname)
    if mod is None:
        raise MifOpError("'%s' has no modifier named '%s' (it has: %s). %s"
                         % (obj.name, mname, ", ".join(m.name for m in obj.modifiers) or "none", tail))
    if not hasattr(mod, "texture") or not hasattr(mod, "texture_coords"):
        raise MifOpError("modifier '%s' (%s) takes no texture - Displace, Wave, Warp and the Vertex Weight modifiers "
                         "do. %s" % (mod.name, mod.type, tail))
    tex = mod.texture
    if tex is None:
        raise MifOpError("modifier '%s' has no texture to sample. %s" % (mod.name, tail))
    if not hasattr(tex, "evaluate"):
        raise MifOpError("this Blender's Texture has no evaluate(), so the texture cannot be sampled here. %s" % tail)
    target = str(take(params, "target", default="COLOR_ATTRIBUTE", kind=str)).upper()
    if target not in ("COLOR_ATTRIBUTE", "IMAGE"):
        raise MifOpError("target is COLOR_ATTRIBUTE (default) or IMAGE, got %r. %s" % (params.get("target"), tail))
    channel = str(take(params, "channel", default="INTENSITY", kind=str)).upper()
    if channel not in ("INTENSITY", "RGB"):
        raise MifOpError("channel is INTENSITY (default) or RGB, got %r. %s" % (params.get("channel"), tail))
    name = take(params, "name", default="%s_Tex" % mod.name, kind=str)
    me = obj.data
    uv_name = take(params, "uvLayer", default=None, kind=str)
    need_uv = target == "IMAGE" or mod.texture_coords == "UV"
    if need_uv:
        lay = uv_name or (getattr(mod, "uv_layer", "") if mod.texture_coords == "UV" else "") or (
            me.uv_layers.active.name if me.uv_layers.active else None)
        if lay is None or me.uv_layers.get(lay) is None:
            raise MifOpError("'%s' has no UV layer %s - %s needs one. %s"
                             % (obj.name, repr(lay) if lay else "", "an IMAGE target" if target == "IMAGE"
                                else "UV texture coordinates", tail))
    else:
        lay = None
    if target == "IMAGE":
        width, height = take_int(params, "width", default=512), take_int(params, "height", default=512)
        if not (1 <= width <= 4096 and 1 <= height <= 4096):
            raise MifOpError("width and height are 1 to 4096, got %dx%d. %s" % (width, height, tail))
        fp = take(params, "filepath", default=None, kind=str)
        if fp:
            check_output_path(fp, bpy.path.abspath(fp), "baked")
    else:
        clash = [k for k in ("width", "height", "filepath") if params.get(k) is not None]
        if clash:
            raise MifOpError("%s shape an IMAGE target; this is COLOR_ATTRIBUTE. %s" % (clash, tail))
    local = _bmt_input_coords(obj, mod, tail)

    def sample(texco):
        out = np.empty((len(texco), 4), dtype=np.float32)
        ev = tex.evaluate
        for i, c in enumerate(texco):
            out[i] = ev((float(c[0]), float(c[1]), float(c[2])))
        return out

    nl = len(me.loops)
    lv = np.empty(nl, dtype=np.int32)
    me.loops.foreach_get("vertex_index", lv)
    uvc = None
    if lay is not None:
        uvd = np.empty(nl * 2, dtype=np.float64)
        me.uv_layers[lay].data.foreach_get("uv", uvd)
        uvc = uvd.reshape(-1, 2)
    t0 = time.perf_counter()
    if target == "COLOR_ATTRIBUTE":
        corner = mod.texture_coords == "UV"
        vals = sample(_bmt_texco(obj, mod, local, uvc) if corner else _bmt_texco(obj, mod, local, None))
        rgba = vals if channel == "RGB" else np.repeat(vals[:, 3:4], 4, axis=1)
        rgba[:, 3] = 1.0
        ca = me.color_attributes.get(name)
        dom = "CORNER" if corner else "POINT"
        if ca is not None and (ca.domain != dom or ca.data_type != "FLOAT_COLOR"):
            me.color_attributes.remove(ca)
            ca = None
        if ca is None:
            ca = me.color_attributes.new(name, "FLOAT_COLOR", dom)
        ca.data.foreach_set("color", np.ascontiguousarray(rgba, dtype=np.float32).ravel())
        me.color_attributes.active_color = ca
        if hasattr(me.color_attributes, "render_color_index"):
            me.color_attributes.render_color_index = list(me.color_attributes).index(ca)
        me.update()
        written = {"attribute": ca.name, "domain": dom, "count": len(rgba)}
        inten = vals[:, 3]
    else:
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        tl = np.empty(nt * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("loops", tl)
        tl = tl.reshape(-1, 3)
        tri_uv = uvc[tl] * np.array([width, height])
        pos = np.zeros((height, width, 3), dtype=np.float64)
        cov = np.zeros((height, width), dtype=bool)
        corner_pos = local[lv]
        for t in range(nt):
            a, b, c = tri_uv[t]
            x0, x1 = int(max(0, np.floor(min(a[0], b[0], c[0])))), int(min(width - 1, np.ceil(max(a[0], b[0], c[0]))))
            y0, y1 = int(max(0, np.floor(min(a[1], b[1], c[1])))), int(min(height - 1, np.ceil(max(a[1], b[1], c[1]))))
            if x1 < x0 or y1 < y0:
                continue
            den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(den) < 1e-12:
                continue
            xs = np.arange(x0, x1 + 1) + 0.5
            ys = (np.arange(y0, y1 + 1) + 0.5)[:, None]
            l1 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / den
            l2 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / den
            l3 = 1.0 - l1 - l2
            inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
            if not inside.any():
                continue
            p_ = (l1[..., None] * corner_pos[tl[t, 0]] + l2[..., None] * corner_pos[tl[t, 1]]
                  + l3[..., None] * corner_pos[tl[t, 2]])
            sub, sc = pos[y0:y1 + 1, x0:x1 + 1], cov[y0:y1 + 1, x0:x1 + 1]
            sub[inside] = p_[inside]
            sc[inside] = True
        flat = pos[cov]
        if mod.texture_coords == "UV":
            ys_, xs_ = np.nonzero(cov)
            texco = np.c_[(xs_ + 0.5) / width * 2.0 - 1.0, (ys_ + 0.5) / height * 2.0 - 1.0, np.zeros(len(xs_))]
        else:
            texco = _bmt_texco(obj, mod, flat, None)
        vals = sample(texco)
        img = np.zeros((height, width, 4), dtype=np.float32)
        img[..., 3] = 1.0
        img[cov] = vals if channel == "RGB" else np.repeat(vals[:, 3:4], 4, axis=1)
        img[cov, 3] = 1.0
        im = bpy.data.images.get(name)
        if im is None or tuple(im.size) != (width, height):
            im = bpy.data.images.new(name, width, height, float_buffer=True)
        im.colorspace_settings.name = "Non-Color" if channel == "INTENSITY" else im.colorspace_settings.name
        im.pixels.foreach_set(img.ravel())
        im.update()
        saved = None
        if fp:
            from .ops_common import abs_output_path              # noqa: PLC0415
            im.filepath_raw = abs_output_path(fp)
            im.file_format = "OPEN_EXR" if fp.lower().endswith(".exr") else "PNG"
            im.save()
            saved = im.filepath_raw
        written = {"image": im.name, "size": [width, height], "texels": int(cov.sum()), "savedTo": saved,
                   "uvLayer": lay}
        inten = vals[:, 3]
    out = {"object": obj.name, "modifier": mod.name, "modifierType": mod.type, "texture": tex.name,
           "textureType": tex.type, "textureCoords": mod.texture_coords, "channel": channel, "target": target,
           "written": written, "seconds": round(time.perf_counter() - t0, 3),
           "readBack": {"intensityMin": round(float(inten.min()), 6) if len(inten) else None,
                        "intensityMax": round(float(inten.max()), 6) if len(inten) else None,
                        "intensityMean": round(float(inten.mean()), 6) if len(inten) else None}}
    if mod.type == "DISPLACE" and mod.direction == "NORMAL" and target == "COLOR_ATTRIBUTE" and \
            mod.texture_coords != "UV":
        # THE READ-BACK: the displacement the modifier made against the intensity written, per vertex
        dg = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg)
        em = ev.to_mesh()
        try:
            if len(em.vertices) == len(me.vertices):
                after = np.empty(len(em.vertices) * 3)
                em.vertices.foreach_get("co", after)
                nrm = np.empty(len(me.vertices) * 3)
                me.vertices.foreach_get("normal", nrm)
                disp = ((after.reshape(-1, 3) - local) * nrm.reshape(-1, 3)).sum(axis=1)
                if disp.std() > 1e-9 and inten.std() > 1e-9:
                    out["readBack"]["displacementCorrelation"] = round(float(np.corrcoef(disp, inten)[0, 1]), 6)
        finally:
            ev.to_mesh_clear()
    return out


# --------------------------------------------------------------------------------------------- bake_worn_metal

_BWM_KEYS = ("object", "folder", "pattern", "size", "samples", "margin", "uvLayer", "source", "extrusion", "cage",
             "maxRayDistance", "bodyColor", "bodyRoughness", "bodyMetallic", "weathering", "material", "assign",
             "overwrite")
# PAINT CHIPPED OFF STEEL BY DEFAULT (1.5.6, found 2026-12-14 comparing two builds of one worn prop): the default was a
# metallic body with a soft light band on every edge, and a builder that gave its red paint as bodyColor got a red
# METAL, cloudy under its own colour variation, with the same stripe on every edge, then repainted the maps by hand in
# seven calls. Now the body is paint (bodyMetallic 0) and the wear is edgeWear style chips (ops_material._wear_chips):
# bare steel where the paint chipped off the convex edges and corners, a step in the normal at each chip's rim, and
# none in the grooves. set_material_properties' weathering sizes the edge width and the grime distance to the part
# itself (weathering.resolved). bodyMetallic 1 with a grey body is the old bare worn steel.
_BWM_WEAR = {"edgeWear": {"amount": 0.6, "style": "chips", "color": [0.56, 0.55, 0.53, 1.0], "roughness": 0.35,
                          "metallic": 1.0, "bump": 0.35},
             "grime": {"amount": 0.2}, "colorVariation": 0.04, "roughnessVariation": 0.08}
_BWM_BODY = (0.11, 0.14, 0.12)       # an industrial green-grey paint, linear


def _rgb_max(stats):
    """The largest R, G or B value in an image_stats answer (0 when it read none)."""
    rows = [r for c, r in (stats.get("stats") or {}).items() if c in ("R", "G", "B") and isinstance(r, dict)]
    return max([float(r.get("max") or 0.0) for r in rows] or [0.0])


def op_bake_worn_metal(params):
    """A worn-metal material for a metal part in one call: a metal with edge wear baked to base colour, roughness,
    metallic and normal maps, an ORM packed from them, and a new Principled material wired with them.

    WHY (1.5.6, spec L13586; FOUND 2026-12-08): the only typed route found to texture a metal part was
    add_procedural_texture, whose noise at 40 x 40 cells a unit read as speckle on metal, and find_tools("edge wear")
    found nothing else. The wear itself already existed - set_material_properties' weathering, whose edge mask is a
    Bevel node (crisp on an 8-vertex box; Pointiness needs a dense mesh) and which sizes itself to the part - but it is a
    Cycles node graph, and a game engine needs maps. This builds that graph on a scratch material, puts it in every one
    of the part's slots for the bake only, bakes, puts the slots back and removes the scratch material.

    params:
      object, folder [, pattern T_{object}_{suffix}]   a mesh with UVs; T_<object>_BC, _R, _M, _N and _ORM .png
      size (1024, 64-4096), samples (16), margin (8 px), uvLayer
      source [+ extrusion, cage, maxRayDistance]   a high poly for the NORMAL map; without one the normal map is the
                                   part's own surface with the wear's bump in it
      bodyColor [r, g, b] (linear, default 0.11, 0.14, 0.12: a green-grey paint; RGBA is read, alpha dropped and
                                   said in inputNotes), bodyRoughness (0.55), bodyMetallic (0: paint; 1 with a grey body
                                   is bare worn steel)
      weathering (default paint chipped to bare steel - edgeWear style chips, amount 0.6, color 0.56, roughness 0.35,
                                   metallic 1, bump 0.35 - grime 0.2 within 0.05 x the part's size, colorVariation 0.04, roughnessVariation 0.08):
                                   set_material_properties' weathering block as it is, rust and scratches included; an
                                   edgeWear given without a style is chips here (style band is the old stripe)
      material (default M_{object}_WornMetal; {object} is the part's name), assign (false: true makes it the part's
      only material), overwrite (false: refuses a file that exists)
    Bakes on the GPU when this Blender's Cycles preferences enable one, else on the CPU; device says which.
    A black base colour or normal map is REFUSED naming the file, before the material is made. bareShare is the share
    of covered texels where the wear showed: on paint, those whose metallic reads over 0.5; on a metal body, those whose
    base colour reads brighter than the body by more than 0.08 (bareShareFrom says which).
    """
    import numpy as np                                         # noqa: PLC0415
    from .ops_handoff import op_material_from_maps             # noqa: PLC0415
    from .ops_image import op_channel_pack_image, op_image_stats   # noqa: PLC0415
    from .ops_material import op_bake_texture, op_set_material_properties   # noqa: PLC0415
    reject_unknown(params, _BWM_KEYS, "bake_worn_metal")
    tail = "NOTHING was baked."
    obj = get_object(take(params, "object", required=True, kind=str), want_mesh=True)
    if not obj.data.uv_layers:
        raise MifOpError("'%s' has no UV layer to bake onto - unwrap it first (uv_unwrap). %s" % (obj.name, tail))
    require_editable(obj, "bake a worn-metal material for")     # its slots hold the scratch material during the bake
    size = take_int(params, "size", default=1024)
    samples = take_int(params, "samples", default=16)
    margin = take_int(params, "margin", default=8)
    for key, val, lo, hi in (("size", size, 64, 4096), ("samples", samples, 1, 4096), ("margin", margin, 0, 64)):
        if not lo <= val <= hi:
            raise MifOpError("%s runs %d to %d, got %d. %s" % (key, lo, hi, val, tail))
    from .ops_common import rgb3   # noqa: PLC0415
    # RGBA READ, ALPHA DROPPED (found 2026-12-14): a colour read off a material is RGBA, and the refusal lost the call
    body = rgb3(params.get("bodyColor"), "bodyColor", tail, default=_BWM_BODY)
    rough_body = take_float(params, "bodyRoughness", default=0.55)
    if not 0.0 <= rough_body <= 1.0:
        raise MifOpError("bodyRoughness runs 0 to 1, got %g. %s" % (rough_body, tail))
    metal_body = take_float(params, "bodyMetallic", default=0.0)
    if not 0.0 <= metal_body <= 1.0:
        raise MifOpError("bodyMetallic runs 0 (paint) to 1 (bare metal), got %g. %s" % (metal_body, tail))
    wear = params.get("weathering")
    if wear is None:
        # GRIME STAYS IN THE CREASES: weathering's own distance (0.2 x the size) put a dark halo a fifth of the part wide
        # round every latch and hinge, so the default here looks a quarter as far
        near = round(min(max(0.05 * max(obj.dimensions), 0.002), 0.3), 6)
        wear = dict(_BWM_WEAR, grime=dict(_BWM_WEAR["grime"], distance=near))
    if not isinstance(wear, dict) or not wear:
        raise MifOpError("weathering is set_material_properties' weathering block {edgeWear, grime, rust, scratches, "
                         "...}, got %r - leave it out for paint chipped to bare steel. %s" % (wear, tail))
    # AN edgeWear GIVEN WITHOUT A STYLE CHIPS HERE: the builder that found the stripe had passed its own block
    edge_given = wear.get("edgeWear", True)
    if edge_given is True or (isinstance(edge_given, dict) and "style" not in edge_given):
        wear = dict(wear, edgeWear=dict(edge_given if isinstance(edge_given, dict) else {}, style="chips"))
        if edge_given is True:
            wear["edgeWear"].update({k: v for k, v in _BWM_WEAR["edgeWear"].items() if k != "style"})
    mat_name = take(params, "material", default="M_{object}_WornMetal", kind=str).strip().replace("{object}", obj.name)
    if not mat_name or bpy.data.materials.get(mat_name) is not None:
        raise MifOpError("material %r %s - name a new one. %s" % (mat_name, "already exists" if mat_name else "is empty",
                                                                   tail))
    assign = take_bool(params, "assign", default=False)
    overwrite = take_bool(params, "overwrite", default=False)
    folder = _folder(params, tail)
    pattern = take(params, "pattern", default="T_{object}_{suffix}", kind=str)
    files = {t: os.path.join(folder, pattern.replace("{object}", obj.name).replace("{suffix}", suf) + ".png")
             for t, suf in (("BASE_COLOR", "BC"), ("ROUGHNESS", "R"), ("METALLIC", "M"), ("NORMAL", "N"),
                            ("ORM", "ORM"))}
    _distinct_files(files, pattern, tail)
    for f in files.values():
        check_output_path(f, f, "baked")
        if os.path.exists(f) and not overwrite:
            raise MifOpError("%s exists - pass overwrite true, or another folder or pattern. %s" % (f, tail))
    # THE GPU WHERE ONE IS ENABLED (2026-12-14): bake_texture bakes on the CPU unless told, and a 2048 set of this chain took
    # over five minutes there. Only a device the Cycles preference already enables is used, so nothing falls back unsaid.
    from .ops_render import cycles_device_state               # noqa: PLC0415
    dev = cycles_device_state(bpy.context.scene)
    on_gpu = bool(dev["enabledDevices"])
    bake = {"object": obj.name, "width": size, "height": size, "samples": samples, "margin": margin,
            "device": "GPU" if on_gpu else "CPU"}
    if params.get("uvLayer") is not None:
        bake["uvLayer"] = take(params, "uvLayer", kind=str)
    high = {k: params[k] for k in ("source", "extrusion", "cage", "maxRayDistance") if params.get(k) is not None}
    if high and "source" not in high:
        raise MifOpError("%s shape the high-to-low NORMAL bake - pass source too. %s" % (sorted(high), tail))
    # THE SCRATCH MATERIAL: metal, the part's body colour, the wear - checked by set_material_properties before the bake
    src = bpy.data.materials.new("MifWornSrc_%s" % obj.name)
    src.use_nodes = True
    out = {"object": obj.name, "files": files, "maps": {},
           "device": {"bakedOn": bake["device"], "backend": dev["computeDeviceType"] if on_gpu else "CPU",
                      "devices": dev["enabledDevices"]}}
    if not on_gpu:
        out["device"]["note"] = ("no GPU is enabled in this Blender's Cycles preferences: set_render_settings "
                                 "{computeBackend} enables one for the session")
    slots = [(s, s.material) for s in obj.material_slots]
    added_slot = not slots
    try:
        # IN THE SLOTS BEFORE THE WEATHERING IS MADE (found 2026-12-14): weathering sizes itself from the meshes that use
        # the material, and this one had none yet, so every part got the fixed defaults of a 1 m object
        # (weathering.resolved said so) - on a 0.5 m prop the bare metal covered whole faces.
        if added_slot:
            obj.data.materials.append(src)
        for s, _m in slots:
            s.material = src
        made = op_set_material_properties({"material": src.name, "baseColor": body + [1.0], "metallic": metal_body,
                                           "roughness": rough_body, "weathering": wear})
        out["weathering"] = made.get("weathering")
        for t in ("BASE_COLOR", "ROUGHNESS", "METALLIC", "NORMAL"):
            req = dict(bake, type=t, filepath=files[t], imageName="MifWorn_%s" % t)
            if t == "NORMAL":
                req.update(high)
            r = op_bake_texture(req)
            out["maps"][t] = {"file": r.get("savedTo") or files[t], "warnings": r.get("warnings")}
    finally:
        if added_slot:
            obj.data.materials.pop(index=len(obj.data.materials) - 1)
        for s, m in slots:
            s.material = m
        bpy.data.materials.remove(src)
    if not high:
        out["normalNote"] = "no source: the normal map is the part's own surface, with the wear's bump in it"
    for t in ("BASE_COLOR", "NORMAL"):
        if _rgb_max(op_image_stats({"file": files[t]})) <= 1.0 / 255.0:
            raise MifOpError("the %s bake of '%s' came back black (%s) - no material was made. Read it with "
                             "image_stats, and bake it alone with bake_texture to see why. NOTHING was wired."
                             % (t, obj.name, files[t]))
    # THE WEAR THAT SHOWED: texels brighter than the body colour (as an 8-bit sRGB texture stores it)
    img = bpy.data.images.load(files["BASE_COLOR"], check_existing=False)
    try:
        px = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
    finally:
        bpy.data.images.remove(img)
    lum = px.reshape(-1, 4)[:, :3].mean(axis=1)
    covered = lum > 1.0 / 255.0
    if metal_body < 0.5:
        # PAINT: the bare metal is where the METALLIC map reads metal - a light paint's chips are darker than it
        img = bpy.data.images.load(files["METALLIC"], check_existing=False)
        try:
            mp = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32)
            img.pixels.foreach_get(mp)
        finally:
            bpy.data.images.remove(img)
        bare = mp.reshape(-1, 4)[:, 0] > 0.5
        out["bareShareFrom"] = "covered texels whose metallic reads over 0.5 (the paint is 0)"
    else:
        enc = [12.92 * c if c <= 0.0031308 else 1.055 * c ** (1.0 / 2.4) - 0.055 for c in body]
        bare = lum > sum(enc) / 3.0 + 0.08
        out["bareShareFrom"] = "covered texels brighter than the body by over 0.08"
    out["bareShare"] = round(float(bare[covered].mean()) if covered.any() else 0.0, 6)
    if out["bareShare"] == 0.0:
        out["warning"] = ("no bare metal showed - the edge wear did not show; raise weathering.edgeWear amount or "
                          "width")
    # THE ORM: occlusion 1, roughness, metallic - each map loaded under its file's name for the packer
    loaded = []
    try:
        for t in ("ROUGHNESS", "METALLIC"):
            im = bpy.data.images.load(files[t], check_existing=False)
            im.name = os.path.basename(files[t])
            loaded.append(im)
        packed = op_channel_pack_image({"channels": {"R": 1.0, "G": {"image": loaded[0].name, "channel": "R"},
                                                     "B": {"image": loaded[1].name, "channel": "R"}},
                                        "name": "MifWorn_ORM", "filepath": files["ORM"], "fakeUser": False})
    finally:
        for im in loaded:
            bpy.data.images.remove(im)
    out["orm"] = packed.get("file") or files["ORM"]
    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    try:
        wired = op_material_from_maps({"material": mat.name, "folder": folder, "maps": [
            {"file": files["BASE_COLOR"], "role": "baseColor"}, {"file": files["ORM"], "role": "roughness", "channel": "G"},
            {"file": files["ORM"], "role": "metallic", "channel": "B"}, {"file": files["NORMAL"], "role": "normal"}]})
    except MifOpError:
        bpy.data.materials.remove(mat)
        raise
    out["material"] = {"name": mat.name, "wired": wired}
    if assign:
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        out["material"]["assigned"] = True
    now = [s.material.name if s.material else None for s in obj.material_slots]
    want = [mat.name] if assign else [m.name if m else None for _s, m in slots]
    written = {k: os.path.isfile(f) for k, f in files.items()}
    out["readBack"] = {"slots": now, "filesWritten": written, "matches": now == want and all(written.values())}
    out["note"] = ("set_material_properties weathering on a scratch material in the part's slots for the bake, "
                   "bake_texture BASE_COLOR, ROUGHNESS, METALLIC and NORMAL, an ORM (R 1, G roughness, B metallic) and "
                   "material_from_maps; the part's slots are as they were%s" % (" until assign" if assign else ""))
    return out


OPS = {
    "bake_modifier_texture": op_bake_modifier_texture,
    "roblox_pbr_bake": op_roblox_pbr_bake,
    "bake_vertex_animation": op_bake_vertex_animation,
    "bake_pivot_painter": op_bake_pivot_painter,
    "hair_to_cards": op_hair_to_cards,
    "bake_texture_set": op_bake_texture_set,
    "bake_worn_metal": op_bake_worn_metal,
}
