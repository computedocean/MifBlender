"""Two read-only lookups an agent kept writing run_python for (1.5.6, spec L12912).

FOUND 2026-12-05: in one session three measurements went to run_python for want of a typed read - the objects using a
material, the objects whose bounds fall inside a world-space box, and a ray through a camera pixel (that one is
bl_pick_pixel / the camera projection item). These answer the first two. Neither writes anything.

material_users {material, limit?}
    Every object whose material slots hold the material, in any scene or none: the slot indices, each slot's link
    (OBJECT or DATA - an OBJECT link is the object's own, a DATA link is shared by every object on that mesh), and for
    a mesh the faces that use those slots. datablockUsers is Blender's own user count, which also counts a mesh's slot
    and a fake user, so it can be larger than the objects listed; the reply says so when it is.

objects_in_box {min, max, mode?, type?, limit?}
    The objects of the current scene whose world-space bounds are inside (mode inside, the default) or touch (mode
    overlaps) the axis-aligned box min..max. Bounds are the EVALUATED geometry's (modifiers applied), as
    ops_sceneaudit.world_bounds reads them; an object with no geometry (an empty, a light, a camera) is its origin.
    objects_in_box(min, max, mode) is the module-level test, so another op (list_objects' box filter, spec L12828)
    calls it rather than writing a second one.

FAST, THEN EXACT. world_bounds transforms every vertex, which is seconds on a large scene, so each object is first
judged on its evaluated bound_box corners in world space - a box that contains the true bounds. Fully inside that box
means inside; no overlap with it means no overlap. Only an object those corners cannot decide has its vertices read.
"""
import bpy
from mathutils import Vector

from .ops_common import MifOpError, empty_listing, limit_rows, reject_unknown, take
from .ops_sceneaudit import world_bounds

_BOX_MODES = ("inside", "overlaps")


def _vec3(params, key, tail):
    v = params.get(key)
    if (not isinstance(v, (list, tuple)) or len(v) != 3
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) or x != x for x in v)):
        raise MifOpError("%s is a world-space point [x, y, z] in metres, got %r. %s" % (key, v, tail))
    return [float(x) for x in v]


def _corner_bounds(obj, dg):
    """(lo, hi) of the evaluated bound_box's 8 corners in world space - contains the true world bounds."""
    ev = obj.evaluated_get(dg)
    mw = ev.matrix_world
    pts = [mw @ Vector(c) for c in ev.bound_box]
    return [min(p[k] for p in pts) for k in range(3)], [max(p[k] for p in pts) for k in range(3)]


def _inside(lo, hi, bmin, bmax):
    return all(bmin[k] <= lo[k] and hi[k] <= bmax[k] for k in range(3))


def _overlaps(lo, hi, bmin, bmax):
    return all(lo[k] <= bmax[k] and bmin[k] <= hi[k] for k in range(3))


def objects_in_box(objs, bmin, bmax, mode="inside", dg=None):
    """[(obj, lo, hi, source, exact)] for the objects whose world bounds are inside or overlap bmin..bmax.

    source is 'geometry' or 'origin' (world_bounds'); exact is False when the bound_box corners decided it without
    the vertices being read."""
    if mode not in _BOX_MODES:
        raise ValueError(mode)
    test = _inside if mode == "inside" else _overlaps
    dg = dg or bpy.context.evaluated_depsgraph_get()
    out = []
    for obj in objs:
        geometry = obj.type in ("MESH", "CURVE", "SURFACE", "FONT", "META")
        if geometry:
            clo, chi = _corner_bounds(obj, dg)
            if not _overlaps(clo, chi, bmin, bmax):
                continue                                   # the true bounds lie within these: no overlap either
            if mode == "inside" and _inside(clo, chi, bmin, bmax):
                out.append((obj, clo, chi, "geometry", False))
                continue
            if mode == "overlaps" and _inside(clo, chi, bmin, bmax):
                out.append((obj, clo, chi, "geometry", False))
                continue
        lo, hi, src = world_bounds(obj, dg)
        if test(lo, hi, bmin, bmax):
            out.append((obj, lo, hi, src, True))
    return out


def box_names(raw, tail):
    """(names, spec) for a box filter on another op (list_objects' box, spec L12828): the names of the current scene's
    objects selected by bounds (objects_in_box) or by world origin. Returns (None, None) when
    raw is None. Refused, with tail, for a box that is not that shape."""
    if raw is None:
        return None, None
    if not isinstance(raw, dict):
        raise MifOpError("box is {min: [x, y, z], max: [x, y, z], mode: inside|overlaps} in world metres, got %r. %s"
                         % (raw, tail))
    extra = sorted(set(raw) - {"min", "max", "mode", "by"})
    if extra:
        raise MifOpError("box takes min, max and mode or by, not %s. %s" % (", ".join(extra), tail))
    bmin, bmax = _vec3(raw, "min", tail), _vec3(raw, "max", tail)
    bad = [("XYZ"[k], bmin[k], bmax[k]) for k in range(3) if bmin[k] > bmax[k]]
    if bad:
        raise MifOpError("box min is above max on %s - min is the box's low corner, max its high one. %s" % (
            ", ".join("%s (%g > %g)" % b for b in bad), tail))
    if "by" in raw:
        if "mode" in raw:
            raise MifOpError("box takes by or mode, not both. %s" % tail)
        by = str(raw["by"]).upper()
        spec = {"min": bmin, "max": bmax, "by": by}
        if by == "ORIGIN":
            names = set()
            for obj in bpy.context.scene.objects:
                origin = obj.matrix_world.translation
                if _inside(origin, origin, bmin, bmax):
                    names.add(obj.name)
            return names, spec
        if by not in ("BOUNDS", "CONTAINED"):
            raise MifOpError("box by takes ORIGIN, BOUNDS or CONTAINED, got %r. %s" % (raw["by"], tail))
        mode = "overlaps" if by == "BOUNDS" else "inside"
    else:
        mode = str(raw.get("mode") or "inside").lower()
        spec = {"min": bmin, "max": bmax, "mode": mode}
    if mode not in _BOX_MODES:
        raise MifOpError("box mode is inside or overlaps, not %r. %s" % (raw.get("mode"), tail))
    names = {obj.name for obj, _lo, _hi, _src, _exact in objects_in_box(list(bpy.context.scene.objects), bmin, bmax,
                                                                        mode)}
    return names, spec


def op_objects_in_box(params):
    """See the module docstring. Read only."""
    reject_unknown(params, {"min", "max", "mode", "type", "objectType", "limit"}, "objects_in_box")
    tail = "Nothing was read."
    bmin, bmax = _vec3(params, "min", tail), _vec3(params, "max", tail)
    bad = [("XYZ"[k], bmin[k], bmax[k]) for k in range(3) if bmin[k] > bmax[k]]
    if bad:
        raise MifOpError("min is above max on %s - min is the box's low corner, max its high one. %s" % (
            ", ".join("%s (%g > %g)" % b for b in bad), tail))
    mode = str(take(params, "mode", default="inside", kind=str)).lower()
    if mode not in _BOX_MODES:
        raise MifOpError("mode is inside (the whole bounds within the box) or overlaps (any part touching it), not %r. %s"
                         % (params.get("mode"), tail))
    want = take(params, "type", "objectType", default=None, kind=str)
    scene = bpy.context.scene
    objs = list(scene.objects)
    searched = len(objs)
    if want:
        objs = [o for o in objs if o.type == want.upper()]
    rows = []
    for obj, lo, hi, src, exact in objects_in_box(objs, bmin, bmax, mode):
        rows.append({"name": obj.name, "type": obj.type, "boundsMin": [round(v, 6) for v in lo],
                     "boundsMax": [round(v, 6) for v in hi], "bounds": src, "exact": exact})
    rows.sort(key=lambda r: r["name"])
    matched = len(rows)
    rows, extra = limit_rows(rows, params, "objects", excludes=False)
    out = {"scene": scene.name, "min": bmin, "max": bmax, "mode": mode, "objects": rows, "count": matched,
           "boundsNote": ("world-space bounds of the evaluated geometry (modifiers applied); an object with none is its "
                          "origin (bounds 'origin'). exact:false rows were decided by their bound_box corners, which "
                          "contain the true bounds, so their boundsMin/Max are those corners.")}
    out.update(extra)
    out.update(empty_listing("objects", matched, searched,
                             {"min": bmin, "max": bmax, "mode": mode, **({"type": want} if want else {})}))
    return out


def op_material_users(params):
    """See the module docstring. Read only."""
    reject_unknown(params, {"material", "limit"}, "material_users")
    tail = "Nothing was read."
    name = take(params, "material", required=True, kind=str)
    mat = bpy.data.materials.get(name)
    if mat is None:
        names = sorted(m.name for m in bpy.data.materials)
        raise MifOpError("no material named '%s'. This file has: %s%s. %s" % (
            name, ", ".join(names[:25]) or "(none)", " ..." if len(names) > 25 else "", tail))
    in_scene = {o.name for o in bpy.context.scene.objects}
    rows = []
    for obj in bpy.data.objects:
        slots = [(i, sl) for i, sl in enumerate(obj.material_slots) if sl.material == mat]
        if not slots:
            continue
        row = {"name": obj.name, "type": obj.type, "inScene": obj.name in in_scene,
               "slots": [{"index": i, "link": sl.link} for i, sl in slots]}
        if obj.type == "MESH" and obj.data is not None:
            polys = obj.data.polygons
            idx = [0] * len(polys)
            polys.foreach_get("material_index", idx)
            wanted = {i for i, _sl in slots}
            row["faces"] = sum(1 for m in idx if m in wanted)
            row["mesh"] = obj.data.name
        rows.append(row)
    rows.sort(key=lambda r: r["name"])
    matched = len(rows)
    rows, extra = limit_rows(rows, params, "objects", excludes=False)
    out = {"material": mat.name, "objects": rows, "count": matched, "datablockUsers": mat.users,
           "fakeUser": bool(mat.use_fake_user)}
    if mat.users > matched:
        out["usersNote"] = ("datablockUsers (%d) is Blender's own count: it also counts each mesh's slot and a fake user, "
                            "so it can be larger than the objects listed" % mat.users)
    out.update(extra)
    out.update(empty_listing("objects", matched, len(bpy.data.objects), {"material": mat.name}))
    return out


OPS = {
    "material_users": op_material_users,
    "objects_in_box": op_objects_in_box,
}
