"""MifBlender ops: a mesh's data written or carried across - custom normals, data transfer of UVs / colors / normals /
flags / attributes, shape keys onto another topology, generic attributes, hooks and spinning part of a mesh (1.3 gap
audit, 2026-10-19).

THE GAP. set_shading wrote smooth, flat, angle and WEIGHTED normals only, so foliage normals from a hemisphere and
hard-surface normals from a smooth proxy had no route; the Data Transfer modifier, the hand route for UVs and colors onto
a retopology, transfers NOTHING into a layer the target lacks and still answers ok (object.datalayout_transfer must run
first); add_shape_key fromObject needs the same vertex count; nothing wrote a float, int or vector attribute; add_modifier
HOOK never set the inverse matrix, so a hook away from the origin threw the vertices across the scene; and nothing spun
part of an existing mesh.
"""
from __future__ import annotations

import math

import bpy

from .ops_common import (MifOpError, abs_output_path, check_output_path, file_before, finite_floats, finite_int,
                         assign_id_name, get_object, move_modifier_first, reject_unknown,
                         remove_objects, replaced_fields, require_editable, shared_data_note, take, take_bool,
                         take_float, take_int)


def _vec3(params, key, tail, required=False, default=None):
    raw = params.get(key)
    if raw is None:
        if required:
            raise MifOpError("%s is required ([x, y, z]). %s" % (key, tail))
        return default
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise MifOpError("%s is [x, y, z], got %r. %s" % (key, raw, tail))
    return finite_floats(list(raw), key)


def _corner_normals(mesh):
    """One normal per corner (loop), in object space, as Blender shades them now."""
    if "calc_normals_split" in mesh.bl_rna.functions:          # 3.6 - 4.0
        mesh.calc_normals_split()
        return [tuple(lp.normal) for lp in mesh.loops]
    return [tuple(n.vector) for n in mesh.corner_normals]


def _angle_deg(a, b):
    d = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
    return math.degrees(math.acos(d))


def _norm(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / n, v[1] / n, v[2] / n) if n > 1e-12 else None


def _vgroup_weights(obj, name, tail):
    if name is None:
        return None
    vg = obj.vertex_groups.get(name)
    if vg is None:
        raise MifOpError("'%s' has no vertex group '%s'. It has: %s. %s"
                         % (obj.name, name, ", ".join(g.name for g in obj.vertex_groups) or "(none)", tail))
    w = [0.0] * len(obj.data.vertices)
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group == vg.index:
                w[v.index] = g.weight
    return w


# --------------------------------------------------------------------------------------------- set_custom_normals

_CN_KEYS = ("object", "source", "proxy", "center", "direction", "vertexGroup", "mix", "live", "keepProxy",
            "objects", "tolerance")
_CN_BUILD_KEYS = {"smoothIterations", "smoothFactor", "weightGroup", "flattenToward", "name"}


def _cn_build_proxy(obj, spec, tail):
    """A hidden smoothed copy of obj to read normals from: the weightGroup's well (vertices with weight above a quarter)
    pulled up to the plane fitted to its fading ring (weight above 0 up to a quarter), then smoothIterations weighted
    Laplacian passes. Returns (proxy object, reply)."""
    from mathutils import Vector   # noqa: PLC0415
    if not isinstance(spec, dict) or set(spec) - _CN_BUILD_KEYS:
        raise MifOpError("proxy.build is {smoothIterations, smoothFactor, weightGroup, flattenToward, name}, got %r. %s"
                         % (spec, tail))
    iters = spec.get("smoothIterations", 30)
    fac = spec.get("smoothFactor", 0.5)
    flat = str(spec.get("flattenToward") or "NONE").upper()
    if isinstance(iters, bool) or not isinstance(iters, int) or not 0 <= iters <= 500:
        raise MifOpError("proxy.build.smoothIterations is 0-500. %s" % tail)
    if isinstance(fac, bool) or not isinstance(fac, (int, float)) or not 0.0 < fac <= 1.0:
        raise MifOpError("proxy.build.smoothFactor is above 0 up to 1. %s" % tail)
    if flat not in ("NONE", "PLANE_FROM_RING"):
        raise MifOpError("proxy.build.flattenToward is NONE or PLANE_FROM_RING. %s" % tail)
    gname = spec.get("weightGroup")
    w = _vgroup_weights(obj, gname, tail) if gname is not None else None
    if flat != "NONE" and w is None:
        raise MifOpError("flattenToward PLANE_FROM_RING needs weightGroup: its fading ring sets the plane. %s" % tail)
    name = spec.get("name") or obj.name + "_normalsProxy"
    if name in bpy.data.objects:
        raise MifOpError("an object named '%s' exists - pass proxy.build.name. %s" % (name, tail))
    me = obj.data
    co = [v.co.copy() for v in me.vertices]
    reply = {"name": name, "smoothIterations": iters, "smoothFactor": fac, "weightGroup": gname, "flattenToward": flat}
    if flat == "PLANE_FROM_RING":
        ring = [i for i, x in enumerate(w) if 0.0 < x <= 0.25]
        well = [i for i, x in enumerate(w) if x > 0.25]
        if len(ring) < 3 or not well:
            raise MifOpError("weightGroup '%s' has %d vertices in its fading ring (weight above 0 up to 0.25) and %d "
                             "above it - PLANE_FROM_RING needs both (a well weighted 1 fading out). %s"
                             % (gname, len(ring), len(well), tail))
        c = sum((co[i] for i in ring), Vector()) / len(ring)
        nrm = sum((me.vertices[i].normal for i in ring), Vector())
        # the plane's normal: the smallest-spread axis of the ring, turned to the ring's mean normal
        xx = [[sum((co[i] - c)[a] * (co[i] - c)[b] for i in ring) for b in range(3)] for a in range(3)]
        from mathutils import Matrix   # noqa: PLC0415
        m3 = Matrix(xx)
        n = Vector((0.0, 0.0, 1.0)) if nrm.length < 1e-12 else nrm.normalized()
        try:
            inv = m3.inverted()
            v = n.copy()
            for _k in range(30):
                v = (inv @ v)
                if v.length < 1e-15:
                    break
                v.normalize()
            if v.length > 0.5:
                n = v if v.dot(n) >= 0 else -v
        except ValueError:
            pass
        moved = 0
        for i in well:
            d = (co[i] - c).dot(n)
            if d < 0.0:
                co[i] = co[i] - n * (d * w[i])
                moved += 1
        reply["plane"] = {"point": [round(x, 6) for x in c], "normal": [round(x, 6) for x in n]}
        reply["flattenedVertices"] = moved
    nbr = [[] for _ in co]
    for e in me.edges:
        a, b = e.vertices
        nbr[a].append(b)
        nbr[b].append(a)
    for _it in range(iters):
        new = list(co)
        for i, ns in enumerate(nbr):
            if not ns:
                continue
            f = fac * (w[i] if w is not None else 1.0)
            if f <= 0.0:
                continue
            avg = sum((co[j] for j in ns), Vector()) / len(ns)
            new[i] = co[i].lerp(avg, f)
        co = new
    pm = me.copy()
    pm.name = name
    for v, p in zip(pm.vertices, co):
        v.co = p
    pm.update()
    prox = bpy.data.objects.new(name, pm)
    for col in obj.users_collection:
        col.objects.link(prox)
    prox.matrix_world = obj.matrix_world.copy()
    prox.hide_render = True
    prox.hide_set(True)
    return prox, reply


_CN_SOURCES = ("PROXY", "SPHERE", "DIRECTION", "FROM_FACES", "SMOOTH", "CLEAR", "WELDED")
_WELD_TOL = 1e-4


# WELDED (2026-12-11, FOUND 2026-12-06): a body split into hide-group meshes (torso, sleeves, neck) shares its border
# points by position, and each mesh shaded smooth on its own breaks the shading along every join. PROXY from a voxel
# remesh of a joined copy drew a light/dark line along a 28 degree join (the nearest point on the voxel shell flips
# sides at the crease); PROXY from an exact welded copy picked up faces hidden under the other mesh. WELDED reads the
# listed meshes' own faces only: points within tolerance of each other (world space) are one point, its normal the
# corner-angle-weighted mean of every face that meets there, whichever mesh it belongs to - Blender's own smooth
# vertex normal, taken across the join - written to each mesh in its own object space.
def _xf(m, p):
    """World position of object-space p under a 4x4 matrix (Blender's Matrix, or rows of four numbers)."""
    return tuple(m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3] for r in range(3))


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _weld_clusters(points, tol):
    """Cluster ids for world points: two points within tol of each other share one (chained through neighbours).
    Grid cells of size tol and the 27 around each, so the cost stays near linear."""
    parent = list(range(len(points)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cells = {}
    tol2 = tol * tol
    for i, p in enumerate(points):
        key = (int(math.floor(p[0] / tol)), int(math.floor(p[1] / tol)), int(math.floor(p[2] / tol)))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in cells.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        q = points[j]
                        if (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2 <= tol2:
                            a, b = find(i), find(j)
                            if a != b:
                                parent[a] = b
        cells.setdefault(key, []).append(i)
    return [find(i) for i in range(len(points))]


def _welded_targets(objs, tol):
    """Per object, one world-space target normal per corner (None where the point's faces cancel), and the welding
    counts: points shared by two meshes or more, and the vertices that sit on them."""
    points, owner, sums, corner_point = [], [], None, []
    base = []
    for k, ob in enumerate(objs):
        base.append(len(points))
        mw = ob.matrix_world
        for v in ob.data.vertices:
            points.append(_xf(mw, v.co))
            owner.append(k)
    cl = _weld_clusters(points, tol)
    sums = {}
    for k, ob in enumerate(objs):
        me, off = ob.data, base[k]
        loops_v = [lp.vertex_index for lp in me.loops]
        cp = [None] * len(me.loops)
        for poly in me.polygons:
            ids = [loops_v[li] for li in range(poly.loop_start, poly.loop_start + poly.loop_total)]
            pts = [points[off + i] for i in ids]
            n = len(pts)
            nx = ny = nz = 0.0                                  # Newell's normal: right for any n-gon
            for a in range(n):
                p, q = pts[a], pts[(a + 1) % n]
                nx += (p[1] - q[1]) * (p[2] + q[2])
                ny += (p[2] - q[2]) * (p[0] + q[0])
                nz += (p[0] - q[0]) * (p[1] + q[1])
            fn = _norm((nx, ny, nz))
            for a, li in enumerate(range(poly.loop_start, poly.loop_start + poly.loop_total)):
                c = cl[off + ids[a]]
                cp[li] = c
                if fn is None:
                    continue
                e1 = _norm(_sub(pts[(a + 1) % n], pts[a]))
                e2 = _norm(_sub(pts[a - 1], pts[a]))
                ang = 0.0 if e1 is None or e2 is None else math.acos(
                    max(-1.0, min(1.0, e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2])))
                s = sums.setdefault(c, [0.0, 0.0, 0.0])
                s[0] += fn[0] * ang
                s[1] += fn[1] * ang
                s[2] += fn[2] * ang
        corner_point.append(cp)
    meshes_at = {}
    for i, c in enumerate(cl):
        meshes_at.setdefault(c, set()).add(owner[i])
    shared = {c for c, ks in meshes_at.items() if len(ks) > 1}
    per_obj_shared = [0] * len(objs)
    for i, c in enumerate(cl):
        if c in shared:
            per_obj_shared[owner[i]] += 1
    unit = {c: _norm(s) for c, s in sums.items()}
    targets = [[unit.get(c) if c is not None else None for c in cp] for cp in corner_point]
    return targets, len(shared), per_obj_shared


def _cn_welded(obj, params, mix, tail):
    """source WELDED: object and objects, one averaged normal per shared point across all of them. Every check runs
    before the first write."""
    raw = params.get("objects")
    if not isinstance(raw, (list, tuple)) or not raw or not all(isinstance(n, str) for n in raw):
        raise MifOpError("WELDED reads objects: the other meshes' names (a list), whose border points meet "
                         "'%s''s. %s" % (obj.name, tail))
    if params.get("vertexGroup") is not None:
        raise MifOpError("vertexGroup is not read by WELDED - it writes every listed mesh; mix sets how far. %s" % tail)
    tol = take_float(params, "tolerance", default=_WELD_TOL)
    if not 0.0 < tol <= 0.1:
        raise MifOpError("tolerance is above 0 up to 0.1 (metres, world space), got %g. %s" % (tol, tail))
    objs, seen_data = [obj], {obj.data.name: obj.name}
    for name in raw:
        ob = get_object(name, want_mesh=True)
        if ob in objs:
            raise MifOpError("'%s' is listed twice (object is one of the welded meshes too). %s" % (ob.name, tail))
        require_editable(ob, "changed")
        if not ob.data.polygons:
            raise MifOpError("'%s' has no faces - nothing to shade. %s" % (ob.name, tail))
        if ob.data.name in seen_data:
            raise MifOpError("'%s' shares its mesh '%s' with '%s' - one mesh holds one set of normals. %s"
                             % (ob.name, ob.data.name, seen_data[ob.data.name], tail))
        seen_data[ob.data.name] = ob.name
        objs.append(ob)
    targets, shared, per_obj_shared = _welded_targets(objs, tol)
    if shared == 0:
        raise MifOpError("no point of the %d meshes lies within %g m of a point on another of them - nothing is "
                         "welded (raise tolerance, or the meshes do not meet). %s" % (len(objs), tol, tail))
    rows = []
    for k, ob in enumerate(objs):
        me = ob.data
        auto = False
        if "use_auto_smooth" in me.bl_rna.properties and not me.use_auto_smooth:
            me.use_auto_smooth = True
            auto = True
        before = _corner_normals(me)
        m3 = ob.matrix_world
        out_n = []
        for i, cur in enumerate(before):
            t = targets[k][i]
            if t is None:
                out_n.append(cur)
                continue
            # world normal -> object normal is the transpose of the 3x3 (the inverse-transpose's inverse)
            o = _norm(tuple(m3[0][c] * t[0] + m3[1][c] * t[1] + m3[2][c] * t[2] for c in range(3)))
            if o is None:
                out_n.append(cur)
                continue
            out_n.append(_norm(tuple(cur[c] * (1.0 - mix) + o[c] * mix for c in range(3))) or cur)
        me.normals_split_custom_set(out_n)
        me.update()
        after = _corner_normals(me)
        moved = [_angle_deg(a, b) for a, b in zip(before, after)]
        err = [_angle_deg(a, b) for a, b in zip(out_n, after)]
        rows.append({"object": ob.name, "corners": len(after), "sharedVertices": per_obj_shared[k],
                     "cornersChanged": sum(1 for m in moved if m > 0.01),
                     "angleMovedDeg": {"min": round(min(moved), 4), "mean": round(sum(moved) / len(moved), 4),
                                       "max": round(max(moved), 4)},
                     "readBackErrorDeg": round(max(err), 4), "autoSmoothSet": auto})
    out = {"object": obj.name, "source": "WELDED", "mix": mix, "tolerance": tol, "meshes": len(objs),
           "sharedPoints": shared, "objects": rows}
    worst = max(r["readBackErrorDeg"] for r in rows)
    if worst > 1.0:
        out["warning"] = ("the normals read back differ from the ones written by up to %.2f degrees - Blender keeps "
                          "custom normals per smooth fan, so a sharp edge in one mesh still splits its corners" % worst)
    return out


def op_set_custom_normals(params):
    """Write custom split normals by a rule, mixed under an optional vertex-group mask, and read back how far each
    corner's normal moved.

    params:
      object (str)          a mesh in object mode
      source (str)          PROXY (the nearest point of another mesh's smooth surface - a hemisphere over a canopy, a
                            smooth proxy round a hard-surface part) | SPHERE (away from center) | DIRECTION (one vector)
                            | FROM_FACES (each corner its face's normal - flat) | SMOOTH (each corner its vertex's
                            normal, averaged across sharp edges) | CLEAR (remove custom normals) | WELDED (object
                            and objects: points within tolerance of each other across the meshes are one point, its
                            normal the corner-angle-weighted mean of every face of every listed mesh that meets there,
                            written to each mesh - one smooth shade across a body split into separate meshes)
      objects (list)        WELDED: the other meshes, by name
      tolerance (float)     WELDED: world-space distance that makes two points one, metres (default 0.0001)
      proxy (str | dict)    PROXY: the mesh read, or {build: {smoothIterations (30), smoothFactor (0.5), weightGroup,
                            flattenToward NONE | PLANE_FROM_RING, name}} to make one (2026-12-02): a hidden copy of
                            the object, its weightGroup's well (weight above 0.25) pulled up to the plane fitted to the
                            group's fading ring (weight above 0 up to 0.25), then weighted Laplacian passes - the recipe
                            that softened an anime head's recessed eye wells; the group also masks the result. Removed
                            after a bake unless keepProxy; kept with live
      live (bool)           PROXY: add a Data Transfer modifier (custom normals, nearest face interpolated, masked by
                            vertexGroup, mixed by mix) from the proxy instead of baking - it follows later edits
      keepProxy (bool)      keep a built proxy after a bake
      center ([x,y,z])      SPHERE: world-space center (default the object's bounding-box center)
      direction ([x,y,z])   DIRECTION: world-space vector (e.g. [0, 0, 1])
      vertexGroup (str)     only these vertices, by weight (a weight of 0.5 moves half way)
      mix (float)           0-1, default 1: how far toward the rule's normal each corner moves
    3.6 shows custom normals only with Auto Smooth on, so it is turned on there and the reply says so (4.1 and later
    have no such switch). FBX carries custom normals; Unreal's importer reads them with Normal Import Method Import
    Normals.
    Reply: corners, corners changed, the angle moved (min / mean / max degrees); proxyBuilt when one was made.
    WELDED replies sharedPoints (points met by two meshes or more) and one row per mesh: corners, sharedVertices,
    cornersChanged, angleMovedDeg, readBackErrorDeg; a tolerance that welds nothing is refused.
    Normals change shading only: a dent seen at an angle or in silhouette needs geometry (bl_fill_eye_well).
    """
    reject_unknown(params, _CN_KEYS, "set_custom_normals")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", required=True, kind=str), want_mesh=True)
    require_editable(obj, "changed")
    mesh = obj.data
    if not mesh.polygons:
        raise MifOpError("'%s' has no faces - nothing to shade. %s" % (obj.name, tail))
    src = str(take(params, "source", required=True, kind=str)).upper()
    if src not in _CN_SOURCES:
        raise MifOpError("source must be one of %s, got %r. %s" % (", ".join(_CN_SOURCES), params.get("source"), tail))
    for key, owner in (("proxy", "PROXY"), ("center", "SPHERE"), ("direction", "DIRECTION"), ("live", "PROXY"),
                       ("keepProxy", "PROXY"), ("objects", "WELDED"), ("tolerance", "WELDED")):
        if params.get(key) is not None and src != owner:
            raise MifOpError("%s is %s's; this is %s. %s" % (key, owner, src, tail))
    built = None
    raw_proxy = params.get("proxy")
    live = take_bool(params, "live", default=False)
    if isinstance(raw_proxy, dict):
        if set(raw_proxy) != {"build"}:
            raise MifOpError("proxy is a mesh name, or {build: {smoothIterations, smoothFactor, weightGroup, "
                             "flattenToward, name}} to make one. %s" % tail)
    elif live and src == "PROXY" and raw_proxy is None:
        raise MifOpError("live reads normals from a proxy - pass proxy. %s" % tail)
    mix = take_float(params, "mix", default=1.0)
    if not 0.0 <= mix <= 1.0:
        raise MifOpError("mix is 0-1, got %g. %s" % (mix, tail))
    if src == "WELDED":
        return _cn_welded(obj, params, mix, tail)
    weights = _vgroup_weights(obj, take(params, "vertexGroup", default=None, kind=str), tail)
    # every caller value is read and checked here, BEFORE a built proxy exists, so a refusal below cannot leave one
    keep_proxy = take_bool(params, "keepProxy", default=False)
    direction = center = prox = None
    if src == "DIRECTION":
        direction = _vec3(params, "direction", tail, required=True)
    elif src == "SPHERE":
        center = _vec3(params, "center", tail)
    elif src == "PROXY" and not isinstance(raw_proxy, dict):
        prox = get_object(take(params, "proxy", required=True, kind=str), want_mesh=True)
        if prox is obj:
            raise MifOpError("the proxy is the object itself - SMOOTH averages its own normals. %s" % tail)
    if src == "PROXY" and isinstance(raw_proxy, dict):
        prox, built = _cn_build_proxy(obj, raw_proxy["build"], tail)
        params = dict(params, proxy=prox.name)
        if weights is None and built.get("weightGroup"):
            weights = _vgroup_weights(obj, built["weightGroup"], tail)
            params["vertexGroup"] = built["weightGroup"]
    if src == "PROXY" and live:
        return _cn_live(obj, prox, params.get("vertexGroup"), built, mix)
    auto_smooth_set = False
    if "use_auto_smooth" in mesh.bl_rna.properties and src != "CLEAR" and not mesh.use_auto_smooth:
        mesh.use_auto_smooth = True
        auto_smooth_set = True
    before = _corner_normals(mesh)
    if src == "CLEAR":
        had = bool(getattr(mesh, "has_custom_normals", False))
        with bpy.context.temp_override(object=obj, active_object=obj):
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
        after = _corner_normals(mesh)
        moved = [_angle_deg(a, b) for a, b in zip(before, after)]
        return {"object": obj.name, "source": src, "hadCustomNormals": had,
                "hasCustomNormals": bool(getattr(mesh, "has_custom_normals", False)), "corners": len(after),
                "cornersChanged": sum(1 for m in moved if m > 0.01),
                "angleMovedDeg": {"max": round(max(moved), 4), "mean": round(sum(moved) / len(moved), 4)}}
    mw = obj.matrix_world
    nmat = mw.to_3x3().inverted_safe().transposed()            # world normal -> object normal is its inverse
    to_obj = nmat.inverted_safe()
    loops_v = [lp.vertex_index for lp in mesh.loops]
    loop_poly = [0] * len(mesh.loops)
    for p in mesh.polygons:
        for li in range(p.loop_start, p.loop_start + p.loop_total):
            loop_poly[li] = p.index
    target = [None] * len(mesh.loops)
    if src == "FROM_FACES":
        fn = [tuple(p.normal) for p in mesh.polygons]
        target = [fn[loop_poly[i]] for i in range(len(target))]
    elif src == "SMOOTH":
        vn = [tuple(v.normal) for v in mesh.vertices]
        target = [vn[loops_v[i]] for i in range(len(target))]
    elif src in ("SPHERE", "DIRECTION"):
        from mathutils import Vector                           # noqa: PLC0415
        if src == "DIRECTION":
            d = _norm(direction)
            if d is None:
                raise MifOpError("direction has zero length. %s" % tail)
            dn = _norm(tuple(to_obj @ Vector(d)))
            target = [dn] * len(target)
        else:
            c = center
            if c is None:
                corners = [mw @ Vector(b) for b in obj.bound_box]
                c = tuple(sum(p[i] for p in corners) / 8.0 for i in range(3))
            cw = Vector(c)
            vdir = []
            for v in mesh.vertices:
                w = _norm(tuple((mw @ v.co) - cw))
                vdir.append(_norm(tuple(to_obj @ Vector(w))) if w else None)
            target = [vdir[loops_v[i]] for i in range(len(target))]
    elif src == "PROXY":
        from mathutils import Vector                           # noqa: PLC0415
        from mathutils.bvhtree import BVHTree                  # noqa: PLC0415
        if built is not None and not keep_proxy:
            # read below and removed after the bake, unless keepProxy
            params["_dropProxy"] = prox.name
        dg = bpy.context.evaluated_depsgraph_get()
        pe = prox.evaluated_get(dg)
        pm = pe.to_mesh()
        try:
            if not pm.polygons:
                raise MifOpError("proxy '%s' has no faces. %s" % (prox.name, tail))
            pmw = prox.matrix_world
            pn = pmw.to_3x3().inverted_safe().transposed()
            verts = [pmw @ v.co for v in pm.vertices]
            vnorm = [(pn @ v.normal).normalized() for v in pm.vertices]
            pm.calc_loop_triangles()
            tris = [tuple(t.vertices) for t in pm.loop_triangles]
            tree = BVHTree.FromPolygons(verts, tris)
            vdir = []
            for v in mesh.vertices:
                p = mw @ v.co
                hit = tree.find_nearest(p)
                if hit[0] is None:
                    vdir.append(None)
                    continue
                loc, fnorm, ti, _d = hit
                a, b, cc = (verts[k] for k in tris[ti])
                # barycentric weights of the hit point, then the proxy's smooth (vertex) normal there
                v0, v1, v2 = b - a, cc - a, loc - a
                d00, d01, d11 = v0.dot(v0), v0.dot(v1), v1.dot(v1)
                d20, d21 = v2.dot(v0), v2.dot(v1)
                den = d00 * d11 - d01 * d01
                if abs(den) < 1e-18:
                    n = fnorm
                else:
                    wv = (d11 * d20 - d01 * d21) / den
                    ww = (d00 * d21 - d01 * d20) / den
                    wu = 1.0 - wv - ww
                    na, nb, nc = (vnorm[k] for k in tris[ti])
                    n = na * wu + nb * wv + nc * ww
                vdir.append(_norm(tuple(to_obj @ Vector(tuple(n)))))
            target = [vdir[loops_v[i]] for i in range(len(target))]
        finally:
            pe.to_mesh_clear()
    out_n = []
    for i, cur in enumerate(before):
        t = target[i]
        f = mix * (weights[loops_v[i]] if weights is not None else 1.0)
        if t is None or f <= 0.0:
            out_n.append(cur)
            continue
        out_n.append(_norm(tuple(cur[k] * (1.0 - f) + t[k] * f for k in range(3))) or cur)
    mesh.normals_split_custom_set(out_n)
    mesh.update()
    after = _corner_normals(mesh)
    moved = [_angle_deg(a, b) for a, b in zip(before, after)]
    err = [_angle_deg(a, b) for a, b in zip(out_n, after)]
    dropped = params.get("_dropProxy")
    if dropped and dropped in bpy.data.objects:
        pmesh = bpy.data.objects[dropped].data
        remove_objects([bpy.data.objects[dropped]])
        if pmesh.users == 0:
            bpy.data.meshes.remove(pmesh)
    out = {"object": obj.name, "source": src, "mix": mix, "corners": len(after),
           "cornersChanged": sum(1 for m in moved if m > 0.01),
           "angleMovedDeg": {"min": round(min(moved), 4), "mean": round(sum(moved) / len(moved), 4),
                             "max": round(max(moved), 4)},
           "readBackErrorDeg": round(max(err), 4), "hasCustomNormals": bool(getattr(mesh, "has_custom_normals", True)),
           "autoSmoothSet": auto_smooth_set}
    if built is not None:
        built["kept"] = not dropped
        out["proxyBuilt"] = built
    if auto_smooth_set:
        out["note"] = ("Blender %s shows custom normals only with Auto Smooth on, so it was turned on for '%s'"
                       % (bpy.app.version_string, mesh.name))
    if out["readBackErrorDeg"] > 1.0:
        out["warning"] = ("the normals read back differ from the ones written by up to %.2f degrees - Blender keeps "
                          "custom normals per smooth fan, so corners on one fan share one normal"
                          % out["readBackErrorDeg"])
    return out


def _cn_live(obj, prox, vg, built, mix):
    """PROXY live: a Data Transfer modifier (custom normals, nearest face interpolated) from the proxy, masked by
    vertexGroup, mixed by mix - the transfer stays live instead of being baked. Refuses nothing: the caller has
    already checked the proxy (not the object itself) and the vertex group (_vgroup_weights), before any build."""
    mesh = obj.data
    m = obj.modifiers.new(name="MifNormalsTransfer", type="DATA_TRANSFER")
    auto = False
    if "use_auto_smooth" in mesh.bl_rna.properties and not mesh.use_auto_smooth:
        mesh.use_auto_smooth = True
        auto = True
    m.object = prox
    m.use_loop_data = True
    m.data_types_loops = {"CUSTOM_NORMAL"}
    m.loop_mapping = "POLYINTERP_NEAREST"
    m.mix_factor = float(mix)
    if vg is not None:
        m.vertex_group = vg
    out = {"object": obj.name, "source": "PROXY", "live": True, "modifier": m.name, "proxy": prox.name,
           "vertexGroup": vg, "mix": mix, "autoSmoothSet": auto,
           "note": "normals change shading only: a dent seen at an angle or in silhouette needs geometry"}
    if built is not None:
        built["kept"] = True
        out["proxyBuilt"] = built
    return out


# --------------------------------------------------------------------------------------------- transfer_mesh_data

_TM_KEYS = ("source", "targets", "target", "data", "mapping", "vertexGroup", "mix", "attributes")
_TM_DATA = ("UV", "COLOR", "CUSTOM_NORMAL", "SEAM", "SHARP_EDGE", "CREASE", "BEVEL_WEIGHT_EDGE", "SMOOTH",
            "FACE_SETS", "ATTRIBUTE")
_TM_MAPPING = {
    #          loops                  verts                   edges                 polys
    "NEAREST_FACE": ("POLYINTERP_NEAREST", "POLYINTERP_NEAREST", "NEAREST", "NEAREST"),
    "POLYINTERP": ("POLYINTERP_LNORPROJ", "POLYINTERP_VNORPROJ", "EDGEINTERP_VNORPROJ", "POLYINTERP_PNORPROJ"),
    "NEAREST": ("NEAREST_POLY", "NEAREST", "NEAREST", "NEAREST"),
    "TOPOLOGY": ("TOPOLOGY", "TOPOLOGY", "TOPOLOGY", "TOPOLOGY"),
}
_TM_NOTES = {"weights": "vertex weights have their own op, transfer_weights (group choice, a destination mask)",
             "VGROUP_WEIGHTS": "vertex weights have their own op, transfer_weights"}


def _layer_snapshot(mesh):
    import numpy as np                                          # noqa: PLC0415
    snap = {}
    for uv in mesh.uv_layers:
        a = np.empty(len(mesh.loops) * 2, dtype=np.float32)
        uv.data.foreach_get("uv", a)
        snap["UV:" + uv.name] = a
    for at in getattr(mesh, "color_attributes", []):
        a = np.empty(len(at.data) * 4, dtype=np.float32)
        at.data.foreach_get("color", a)
        snap["COLOR:" + at.name] = a
    return snap


def _flag_counts(mesh):
    out = {"SEAM": sum(1 for e in mesh.edges if e.use_seam),
           "SHARP_EDGE": sum(1 for e in mesh.edges if e.use_edge_sharp),
           "SMOOTH": sum(1 for p in mesh.polygons if p.use_smooth)}
    for key, attr in (("CREASE", "crease_edge"), ("BEVEL_WEIGHT_EDGE", "bevel_weight_edge")):
        at = mesh.attributes.get(attr)
        out[key] = sum(1 for d in at.data if d.value > 0) if at is not None else 0
    return out


_DISCRETE_ATTR = ("INT", "BOOLEAN", "INT8", "STRING", "INT32_2D", "INT16_2D")


def element_factors(domain, vweights, mix, mesh):
    """Per target element of `domain`, mix x the vertex group's weight carried to that domain (POINT its vertex, CORNER
    its vertex, EDGE the mean of its two, FACE the mean of its corners' vertices); mix alone with no group."""
    if vweights is None:
        n = {"POINT": len(mesh.vertices), "EDGE": len(mesh.edges), "FACE": len(mesh.polygons)}.get(domain, len(mesh.loops))
        return [mix] * n
    if domain == "POINT":
        return [mix * w for w in vweights]
    if domain == "EDGE":
        return [mix * 0.5 * (vweights[e.vertices[0]] + vweights[e.vertices[1]]) for e in mesh.edges]
    if domain == "FACE":
        return [mix * sum(vweights[i] for i in p.vertices) / max(1, len(p.vertices)) for p in mesh.polygons]
    return [mix * vweights[lp.vertex_index] for lp in mesh.loops]


def mixed_value(old, new, f, discrete):
    """The value an element takes at factor f: a continuous value blends old->new; a discrete one (int, bool, string,
    a face set) cannot blend, so it takes the source's where f is over one half and keeps its own otherwise."""
    if f >= 1.0:
        return new
    if discrete:
        return new if f > 0.5 else old
    if hasattr(new, "__len__") and not isinstance(new, str):
        return tuple(a * (1.0 - f) + b * f for a, b in zip(old, new))
    return old * (1.0 - f) + new * f


def _native_attribute_transfer(src, tgt, name, tail, mix=1.0, vweights=None):
    """Copy one generic attribute by the nearest source element in world space (POINT: vertex, FACE: face center,
    EDGE: edge middle, CORNER: the nearest corner of the nearest face). Returns (created, elements, maxDistance).

    MIX AND THE VERTEX GROUP HOLD HERE TOO (2026-12-11, audit): this path wrote every target element at full strength,
    while the Data Transfer route (UV, color, flags) honoured both and the reply echoed mix. Each element now takes
    element_factors' share: blended for a continuous type, the source's above one half for a discrete one; an element
    at factor 0 is left as it was. elements counts those written."""
    from mathutils.kdtree import KDTree                         # noqa: PLC0415
    sm, tm = src.data, tgt.data
    sa = sm.attributes.get(name)
    if sa is None:
        raise MifOpError("source '%s' has no attribute '%s'. It has: %s. %s"
                         % (src.name, name, ", ".join(a.name for a in sm.attributes if not a.name.startswith("."))
                            or "(none)", tail))
    smw, tmw = src.matrix_world, tgt.matrix_world

    def points(mesh, mw, domain):
        if domain == "POINT":
            return [mw @ v.co for v in mesh.vertices]
        if domain == "EDGE":
            return [mw @ ((mesh.vertices[e.vertices[0]].co + mesh.vertices[e.vertices[1]].co) * 0.5) for e in mesh.edges]
        if domain == "FACE":
            return [mw @ p.center for p in mesh.polygons]
        return [mw @ mesh.vertices[lp.vertex_index].co for lp in mesh.loops]

    sp = points(sm, smw, sa.domain)
    if not sp:
        raise MifOpError("source attribute '%s' has no elements. %s" % (name, tail))
    tree = KDTree(len(sp))
    for i, p in enumerate(sp):
        tree.insert(p, i)
    tree.balance()
    ta = tm.attributes.get(name)
    created = ta is None
    if ta is not None and (ta.domain != sa.domain or ta.data_type != sa.data_type):
        raise MifOpError("target '%s' has '%s' as %s %s and the source as %s %s - convert one with set_mesh_attribute "
                         "first. %s" % (tgt.name, name, ta.domain, ta.data_type, sa.domain, sa.data_type, tail))
    if created:
        ta = _new_named_attribute(tm, name, sa.data_type, sa.domain)
    field = _ATTR_FIELD.get(sa.data_type, "value")
    vals = [getattr(d, field) for d in sa.data]
    tp = points(tm, tmw, sa.domain)
    factors = element_factors(sa.domain, vweights, mix, tm)
    discrete = sa.data_type in _DISCRETE_ATTR
    worst = 0.0
    written = 0
    for i, p in enumerate(tp):
        f = factors[i]
        if f <= 0.0:
            continue
        _co, j, dist = tree.find(p)
        worst = max(worst, dist)
        v = vals[j]
        v = tuple(v) if hasattr(v, "__len__") and not isinstance(v, str) else v
        if f < 1.0:
            o = getattr(ta.data[i], field)
            v = mixed_value(tuple(o) if hasattr(o, "__len__") and not isinstance(o, str) else o, v, f, discrete)
        setattr(ta.data[i], field, v)
        written += 1
    return created, written, worst


_ATTR_FIELD = {"FLOAT": "value", "INT": "value", "BOOLEAN": "value", "INT8": "value", "STRING": "value",
               "FLOAT_VECTOR": "vector", "FLOAT2": "vector", "FLOAT_COLOR": "color", "BYTE_COLOR": "color",
               "QUATERNION": "value", "INT32_2D": "value", "INT16_2D": "value", "FLOAT4X4": "value", "FLOAT4": "value"}


def op_transfer_mesh_data(params):
    """Copy UVs, colors, custom normals, edge and face flags, face sets or any named attribute from a source mesh onto
    one or more targets - the destination layers made FIRST, so nothing transfers into a layer that is not there.

    params:
      source (str)          the mesh read
      targets / target      the mesh(es) written
      data (list)           UV | COLOR | CUSTOM_NORMAL | SEAM | SHARP_EDGE | CREASE | BEVEL_WEIGHT_EDGE | SMOOTH |
                            FACE_SETS | ATTRIBUTE (with attributes [...]); default [UV]
      attributes (list)     ATTRIBUTE: the generic attribute names copied (nearest element in world space)
      mapping (str)         NEAREST_FACE (default: interpolated on the nearest face) | POLYINTERP (projected along the
                            normal) | NEAREST (nearest element, no interpolation) | TOPOLOGY (same topology, by index)
      vertexGroup (str)     a vertex group on each target limiting where data lands
      mix (float)           0-1 (default 1)
    Route: a Data Transfer modifier per target, object.datalayout_transfer to create the layers, applied; FACE_SETS and
    ATTRIBUTE natively by nearest element, with mix and vertexGroup applied per element (a discrete attribute or face
    set takes the source's value where the factor is over one half). Weights have their own op (transfer_weights).
    Reply per target: the layers made, per UV / color layer the corners whose value changed, flag counts before and
    after, and the farthest any target vertex is from the source surface (how far the mapping reached).
    """
    reject_unknown(params, _TM_KEYS, "transfer_mesh_data", notes=_TM_NOTES)
    tail = "NOTHING was changed."
    src = get_object(take(params, "source", required=True, kind=str), want_mesh=True)
    raw = params.get("targets", params.get("target"))
    names = [raw] if isinstance(raw, str) else raw
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise MifOpError("targets is a mesh name or a list of them. %s" % tail)
    tgts = [get_object(n, want_mesh=True) for n in dict.fromkeys(names)]
    if src in tgts:
        raise MifOpError("'%s' is the source and a target. %s" % (src.name, tail))
    for t in tgts:
        require_editable(t, "changed")
    data = params.get("data") or ["UV"]
    data = [data] if isinstance(data, str) else data
    data = [str(d).upper() for d in data]
    bad = [d for d in data if d not in _TM_DATA]
    if bad:
        raise MifOpError("data is a list of %s, got %s. %s" % (", ".join(_TM_DATA), bad, tail))
    attrs = params.get("attributes")
    if attrs is not None and (not isinstance(attrs, list) or not all(isinstance(a, str) for a in attrs)):
        raise MifOpError("attributes is a list of attribute names. %s" % tail)
    if ("ATTRIBUTE" in data) != (attrs is not None and len(attrs) > 0):
        raise MifOpError("ATTRIBUTE in data and attributes [names] go together. %s" % tail)
    mapping = str(take(params, "mapping", default="NEAREST_FACE", kind=str)).upper()
    if mapping not in _TM_MAPPING:
        raise MifOpError("mapping must be one of %s, got %r. %s" % (", ".join(_TM_MAPPING), mapping, tail))
    if mapping == "TOPOLOGY":
        wrong = [t.name for t in tgts if (len(t.data.vertices), len(t.data.polygons))
                 != (len(src.data.vertices), len(src.data.polygons))]
        if wrong:
            raise MifOpError("TOPOLOGY maps by index and %s do not have the source's vertex and face counts. %s"
                             % (", ".join(wrong), tail))
    mix = take_float(params, "mix", default=1.0)
    if not 0.0 <= mix <= 1.0:
        raise MifOpError("mix is 0-1, got %g. %s" % (mix, tail))
    vgroup = take(params, "vertexGroup", default=None, kind=str)
    if vgroup is not None:
        for t in tgts:
            _vgroup_weights(t, vgroup, tail)
    sm = src.data
    if "UV" in data and not sm.uv_layers:
        raise MifOpError("source '%s' has no UV layer to transfer. %s" % (src.name, tail))
    if "COLOR" in data and not len(getattr(sm, "color_attributes", [])):
        raise MifOpError("source '%s' has no color attribute to transfer. %s" % (src.name, tail))
    if "FACE_SETS" in data and sm.attributes.get(".sculpt_face_set") is None:
        raise MifOpError("source '%s' has no face sets. %s" % (src.name, tail))
    color_domains = {a.domain for a in getattr(sm, "color_attributes", [])}
    loops_t = [x for x in (("UV", "UV"), ("COLOR", "COLOR_CORNER"), ("CUSTOM_NORMAL", "CUSTOM_NORMAL"))
               if x[0] in data and (x[0] != "COLOR" or "CORNER" in color_domains)]
    verts_t = ["COLOR_VERTEX"] if "COLOR" in data and "POINT" in color_domains else []
    edges_t = [d for d in ("SEAM", "SHARP_EDGE", "CREASE", "BEVEL_WEIGHT_EDGE") if d in data]
    polys_t = ["SMOOTH"] if "SMOOTH" in data else []
    lm, vm, em, pm = _TM_MAPPING[mapping]
    from mathutils.bvhtree import BVHTree                        # noqa: PLC0415
    sw = src.matrix_world
    stree = BVHTree.FromPolygons([sw @ v.co for v in sm.vertices], [tuple(p.vertices) for p in sm.polygons])
    rows = []
    for t in tgts:
        tmesh = t.data
        row = {"object": t.name}
        if "CUSTOM_NORMAL" in data and "use_auto_smooth" in tmesh.bl_rna.properties and not tmesh.use_auto_smooth:
            tmesh.use_auto_smooth = True
            row["autoSmoothSet"] = True
        layers_before = set(_layer_snapshot(tmesh))
        snap = _layer_snapshot(tmesh)
        flags_before = _flag_counts(tmesh)
        if loops_t or verts_t or edges_t or polys_t:
            mod = t.modifiers.new("MifTransfer", "DATA_TRANSFER")
            try:
                mod.object = src
                mod.use_object_transform = True
                mod.mix_factor = mix
                if vgroup:
                    mod.vertex_group = vgroup
                if loops_t:
                    mod.use_loop_data = True
                    mod.data_types_loops = {x[1] for x in loops_t}
                    mod.loop_mapping = lm
                    mod.layers_uv_select_src = "ALL"
                    mod.layers_uv_select_dst = "NAME"
                    mod.layers_vcol_loop_select_src = "ALL"
                    mod.layers_vcol_loop_select_dst = "NAME"
                if verts_t:
                    mod.use_vert_data = True
                    mod.data_types_verts = set(verts_t)
                    mod.vert_mapping = vm
                    mod.layers_vcol_vert_select_src = "ALL"
                    mod.layers_vcol_vert_select_dst = "NAME"
                if edges_t:
                    mod.use_edge_data = True
                    mod.data_types_edges = set(edges_t)
                    mod.edge_mapping = em
                if polys_t:
                    mod.use_poly_data = True
                    mod.data_types_polys = set(polys_t)
                    mod.poly_mapping = pm
                with bpy.context.temp_override(object=t, active_object=t, selected_objects=[t],
                                               selected_editable_objects=[t]):
                    # THE STEP THE HAND ROUTE MISSES: the modifier writes only into layers that exist on the target
                    bpy.ops.object.datalayout_transfer(modifier=mod.name)
                    move_modifier_first(t, mod, "")   # the except below adds tail
                    bpy.ops.object.modifier_apply(modifier=mod.name)
            except Exception as exc:
                if mod.name in t.modifiers:
                    t.modifiers.remove(mod)
                raise MifOpError("the transfer onto '%s' failed: %s. %s" % (t.name, str(exc).strip(), tail))
        created_attrs = []
        if "FACE_SETS" in data:
            vw = _vgroup_weights(t, vgroup, tail)
            made, n, _w = _native_attribute_transfer(src, t, ".sculpt_face_set", tail, mix, vw)
            row["faceSets"] = {"created": made, "faces": n}
        for a in attrs or []:
            made, n, w = _native_attribute_transfer(src, t, a, tail, mix, _vgroup_weights(t, vgroup, tail))
            created_attrs.append({"attribute": a, "created": made, "elements": n, "maxDistance": round(w, 6)})
        after = _layer_snapshot(tmesh)
        row["layersCreated"] = sorted(set(after) - layers_before)
        changed = {}
        for key, arr in after.items():
            old = snap.get(key)
            width = 2 if key.startswith("UV:") else 4
            if old is None or len(old) != len(arr):
                changed[key] = len(arr) // width
            else:
                import numpy as np                              # noqa: PLC0415
                changed[key] = int(np.any(np.abs(old.reshape(-1, width) - arr.reshape(-1, width)) > 1e-6, axis=1).sum())
        row["changed"] = changed
        if edges_t or polys_t:
            fa = _flag_counts(tmesh)
            row["flags"] = {k: {"before": flags_before[k], "after": fa[k]} for k in edges_t + polys_t}
        if attrs:
            row["attributes"] = created_attrs
        tw = t.matrix_world
        far = 0.0
        for v in tmesh.vertices:
            hit = stree.find_nearest(tw @ v.co)
            if hit[0] is not None:
                far = max(far, hit[3])
        row["maxDistanceToSource"] = round(far, 6)
        rows.append(row)
    idle = [r["object"] for r in rows if not any(r.get("changed", {}).values()) and not r.get("flags")
            and not r.get("attributes") and not r.get("faceSets") and "CUSTOM_NORMAL" not in data]
    out = {"source": src.name, "data": data, "mapping": mapping, "mix": mix, "targets": rows}
    if idle:
        out["warning"] = "nothing changed on %s - the data was already equal, or the mapping reached nothing" % idle
    return out


# --------------------------------------------------------------------------------------------- transfer_shape_keys

_TS_KEYS = ("source", "target", "keys", "falloff", "strength", "replace")


def op_transfer_shape_keys(params):
    """Carry shape keys from a source mesh onto a target of DIFFERENT topology through a Surface Deform binding, one
    key at a time - a facial set or a fitting morph made on a template moved onto a custom head or a garment.

    params:
      source (str)       the mesh whose shape keys are read
      target (str)       the mesh that receives them (it gets a Basis if it has none)
      keys (list)        which keys (default every key but the Basis)
      falloff (float)    Surface Deform's interpolation falloff (default 4; 2-16)
      strength (float)   1 by default
      replace (bool)     replace a target key of the same name (default false: refused)
    Per key: slider range, relative key and the source key's max displacement are carried; the target key's max
    displacement is measured and a key that lands under 1% of the source's is flagged.
    """
    reject_unknown(params, _TS_KEYS, "transfer_shape_keys")
    tail = "NOTHING was changed."
    src = get_object(take(params, "source", required=True, kind=str), want_mesh=True)
    tgt = get_object(take(params, "target", required=True, kind=str), want_mesh=True)
    if src is tgt:
        raise MifOpError("source and target are one object. %s" % tail)
    require_editable(tgt, "changed")
    sk = src.data.shape_keys
    if sk is None or len(sk.key_blocks) < 2:
        raise MifOpError("source '%s' has no shape keys besides its Basis. %s" % (src.name, tail))
    basis = sk.reference_key
    want = params.get("keys")
    blocks = [kb for kb in sk.key_blocks if kb != basis]
    if want is not None:
        if not isinstance(want, list) or not all(isinstance(k, str) for k in want):
            raise MifOpError("keys is a list of shape key names. %s" % tail)
        absent = [k for k in want if sk.key_blocks.get(k) is None or sk.key_blocks.get(k) == basis]
        if absent:
            raise MifOpError("source has no shape key(s) %s (the Basis is not transferred). %s" % (absent, tail))
        blocks = [sk.key_blocks[k] for k in dict.fromkeys(want)]
    replace = take_bool(params, "replace", default=False)
    tk = tgt.data.shape_keys
    if tk is not None and not replace:
        clash = [kb.name for kb in blocks if tk.key_blocks.get(kb.name) is not None]
        if clash:
            raise MifOpError("target already has shape key(s) %s - replace:true overwrites them. %s" % (clash, tail))
    falloff = take_float(params, "falloff", default=4.0)
    strength = take_float(params, "strength", default=1.0)
    if not 2.0 <= falloff <= 16.0:
        raise MifOpError("falloff is 2-16, got %g. %s" % (falloff, tail))
    if tgt.data.shape_keys is None:
        tgt.shape_key_add(name="Basis", from_mix=False)
    # the source shows its Basis while binding: every key value 0, nothing pinned
    saved = [(kb, kb.value, kb.mute) for kb in sk.key_blocks]
    pin = src.show_only_shape_key
    src.show_only_shape_key = False
    for kb in sk.key_blocks:
        kb.value = 0.0
    mod = tgt.modifiers.new("MifShapeTransfer", "SURFACE_DEFORM")
    rows = []
    try:
        mod.target = src
        mod.falloff = falloff
        mod.strength = strength
        with bpy.context.temp_override(object=tgt, active_object=tgt):
            bpy.context.view_layer.update()
            bpy.ops.object.surfacedeform_bind(modifier=mod.name)
            if not mod.is_bound:
                raise MifOpError("Surface Deform could not bind '%s' to '%s' (the source needs faces near every target "
                                 "vertex, and no concave polygons). %s" % (tgt.name, src.name, tail))
            import numpy as np                                  # noqa: PLC0415
            nb = len(src.data.vertices)
            bco = np.empty(nb * 3, dtype=np.float32)
            basis.data.foreach_get("co", bco)
            tb = tgt.data.shape_keys.reference_key
            nt = len(tgt.data.vertices)
            tbco = np.empty(nt * 3, dtype=np.float32)
            tb.data.foreach_get("co", tbco)
            for kb in blocks:
                for other in sk.key_blocks:
                    other.value = 0.0
                kb.value = 1.0
                kco = np.empty(nb * 3, dtype=np.float32)
                kb.data.foreach_get("co", kco)
                rel = kb.relative_key
                rco = bco
                if rel is not None and rel != basis:
                    rco = np.empty(nb * 3, dtype=np.float32)
                    rel.data.foreach_get("co", rco)
                sdisp = float(np.max(np.linalg.norm((kco - rco).reshape(-1, 3), axis=1)))
                bpy.context.view_layer.update()
                old = tgt.data.shape_keys.key_blocks.get(kb.name)
                if old is not None:
                    tgt.shape_key_remove(old)
                bpy.ops.object.modifier_apply_as_shapekey(keep_modifier=True, modifier=mod.name)
                new = tgt.data.shape_keys.key_blocks[-1]
                new.name = kb.name
                new.slider_min, new.slider_max = kb.slider_min, kb.slider_max
                new.value = 0.0
                nco = np.empty(nt * 3, dtype=np.float32)
                new.data.foreach_get("co", nco)
                tdisp = float(np.max(np.linalg.norm((nco - tbco).reshape(-1, 3), axis=1)))
                row = {"key": kb.name, "sourceMaxDisplacement": round(sdisp, 6),
                       "targetMaxDisplacement": round(tdisp, 6),
                       "relativeKey": rel.name if rel is not None else None,
                       "slider": [kb.slider_min, kb.slider_max]}
                if sdisp > 1e-6 and tdisp < 0.01 * sdisp:
                    row["warning"] = "landed near zero on the target - the moved region is far from the target surface"
                rows.append(row)
            # relative keys that were transferred too are re-pointed by name
            for kb in blocks:
                if kb.relative_key is not None and kb.relative_key != basis:
                    tr = tgt.data.shape_keys.key_blocks.get(kb.relative_key.name)
                    if tr is not None:
                        tgt.data.shape_keys.key_blocks[kb.name].relative_key = tr
    finally:
        if mod.name in tgt.modifiers:
            tgt.modifiers.remove(mod)
        for kb, val, mute in saved:
            kb.value, kb.mute = val, mute
        src.show_only_shape_key = pin
    flagged = [r["key"] for r in rows if r.get("warning")]
    out = {"source": src.name, "target": tgt.name, "transferred": len(rows), "keys": rows,
           "sourceVertices": len(src.data.vertices), "targetVertices": len(tgt.data.vertices)}
    if flagged:
        out["warning"] = "%d key(s) landed near zero: %s" % (len(flagged), flagged)
    return out


# --------------------------------------------------------------------------------------------- set_mesh_attribute

_MA_KEYS = ("object", "action", "name", "newName", "domain", "dataType", "value", "values", "indices",
            "fromVertexGroup", "sample", "file")
# UPSERT and REMOVE (found 2026-11-18): WRITE refused a new attribute and CREATE an existing one, so idempotent code was a
# two-try loop, and a re-run had no way to drop what the last run made.
_MA_ACTIONS = ("CREATE", "WRITE", "UPSERT", "REMOVE", "RENAME", "CONVERT", "READ")


def _ma_file(path, n, width, dtype, tail):
    """(values, indices) out of a .npy (the values: n rows, or n x width) or a .npz ('values', optional 'indices') -
    numpy arrays, checked for shape and finiteness. 350k FLOAT_COLOR values as JSON took minutes; a file is read in one
    pass and written with foreach_set."""
    import os                                                 # noqa: PLC0415
    import numpy as np                                        # noqa: PLC0415 - Blender bundles numpy on every build
    if not isinstance(path, str) or not path.strip():
        raise MifOpError("file is a path to a .npy or .npz of values. %s" % tail)
    path = bpy.path.abspath(path)
    ext = os.path.splitext(path)[1].lower()
    # TWO REFUSALS, NOT ONE (2026-12-04, from a user's error report): a .json or .csv of values is the likely mistake,
    # and it was told the same thing as a typo in the path. numpy.save(path, array) writes the .npy this reads.
    if ext not in (".npy", ".npz"):
        raise MifOpError("file %r is a %s; file takes a numpy .npy (numpy.save(path, array): n values, or n rows of "
                         "the type's width) or a .npz with 'values' and optional 'indices'. A JSON list goes in "
                         "values instead. %s" % (path, ext or "file with no extension", tail))
    if not os.path.isfile(path):
        raise MifOpError("file %r does not exist (a relative path is read against the .blend's folder with //, else "
                         "against Blender's working folder - give an absolute path). %s" % (path, tail))
    try:
        if ext == ".npy":
            vals, idx = np.load(path, allow_pickle=False), None
        else:
            with np.load(path, allow_pickle=False) as z:
                if "values" not in z.files:
                    raise MifOpError("file %s has no 'values' array (it has %s). %s" % (path, ", ".join(z.files), tail))
                vals = z["values"]
                idx = z["indices"] if "indices" in z.files else None
    except (OSError, ValueError) as exc:
        raise MifOpError("file %s could not be read: %s. %s" % (path, str(exc)[:160], tail))
    rows = vals.shape[0] if vals.ndim else 0
    if vals.ndim not in (1, 2) or (width == 1 and vals.ndim == 2 and vals.shape[1] != 1) or (
            width > 1 and (vals.ndim != 2 or vals.shape[1] != width)):
        raise MifOpError("file %s holds an array of shape %s; a %s attribute takes %s. %s"
                         % (path, list(vals.shape), dtype, "(n,)" if width == 1 else "(n, %d)" % width, tail))
    if vals.dtype.kind == "f" and not np.isfinite(vals).all():
        raise MifOpError("file %s holds NaN or infinite values. %s" % (path, tail))
    if idx is not None:
        idx = np.asarray(idx).reshape(-1)
        if idx.dtype.kind not in "iu" or len(idx) != rows or (len(idx) and (idx.min() < 0 or idx.max() >= n)):
            raise MifOpError("file %s: indices must be %d whole numbers in 0-%d. %s" % (path, rows, n - 1, tail))
    elif rows != n:
        raise MifOpError("file %s holds %d values and the domain %d elements - give one per element, or an 'indices' "
                         "array in a .npz. %s" % (path, rows, n, tail))
    return vals.reshape(rows, -1), idx
_DOMAINS = ("POINT", "EDGE", "FACE", "CORNER")
_WIDTH = {"FLOAT": 1, "INT": 1, "BOOLEAN": 1, "INT8": 1, "FLOAT_VECTOR": 3, "FLOAT2": 2, "FLOAT_COLOR": 4,
          "BYTE_COLOR": 4, "QUATERNION": 4, "INT32_2D": 2, "INT16_2D": 2}


def _attr_types():
    return [i.identifier for i in bpy.types.Attribute.bl_rna.properties["data_type"].enum_items]


def _is_hair(data):
    kind = getattr(bpy.types, "Curves", None)
    return kind is not None and isinstance(data, kind)


def _hair_shape(data):
    """A Curves datablock's curve count and points per curve, read off it."""
    sizes = [c.points_length for c in data.curves]
    return {"curves": len(sizes), "points": len(data.points),
            "pointsPerCurve": {"min": min(sizes), "max": max(sizes)} if sizes else None}, sizes


def _domain_len(mesh, domain):
    if isinstance(mesh, bpy.types.PointCloud):
        return len(mesh.points)
    if _is_hair(mesh):
        return {"POINT": len(mesh.points), "CURVE": len(mesh.curves)}[domain]
    return {"POINT": len(mesh.vertices), "EDGE": len(mesh.edges), "FACE": len(mesh.polygons),
            "CORNER": len(mesh.loops)}[domain]


def _attr_read(at, sample):
    field = _ATTR_FIELD.get(at.data_type, "value")
    n = len(at.data)
    rows = []
    for i in range(min(n, sample)):
        v = getattr(at.data[i], field)
        rows.append(round(v, 6) if isinstance(v, float) else (list(round(float(x), 6) for x in v)
                                                               if hasattr(v, "__len__") and not isinstance(v, str) else v))
    out = {"name": at.name, "domain": at.domain, "dataType": at.data_type, "elements": n, "sample": rows}
    if at.data_type in ("FLOAT", "INT", "INT8") and n:
        held = [getattr(d, field) for d in at.data]
        out["min"], out["max"] = round(float(min(held)), 6), round(float(max(held)), 6)
    return out


def _coerce(dtype, v, where, tail):
    w = _WIDTH.get(dtype)
    if w is None:
        raise MifOpError("writing %s values is not supported here (STRING, FLOAT4X4). %s" % (dtype, tail))
    if dtype == "BOOLEAN":
        if not isinstance(v, bool):
            raise MifOpError("%s: a BOOLEAN value is true or false, got %r. %s" % (where, v, tail))
        return v
    if w == 1:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise MifOpError("%s: a %s value is a number, got %r. %s" % (where, dtype, v, tail))
        if dtype in ("INT", "INT8"):
            if float(v) != int(v):
                raise MifOpError("%s: %s takes whole numbers, got %r. %s" % (where, dtype, v, tail))
            return int(v)
        return finite_floats([v], where)[0]
    if not isinstance(v, (list, tuple)) or len(v) != w:
        raise MifOpError("%s: a %s value is a list of %d numbers, got %r. %s" % (where, dtype, w, v, tail))
    if dtype.startswith("INT"):
        return tuple(finite_int(x, where) for x in v)
    return tuple(finite_floats(list(v), where))


def _data_update(data):
    """A mesh's update(), or a point cloud's or hair Curves' update_tag() (neither has a mesh's update())."""
    if hasattr(data, "update") and not isinstance(data, bpy.types.PointCloud) and not _is_hair(data):
        data.update()
    else:
        data.update_tag()
        bpy.context.view_layer.update()


# THE KEYS EACH ACTION READS (2026-12-11, found 2026-12-06): READ with file returned ok and wrote nothing, twice, because
# file was CREATE/WRITE input only - a key the action does not read was accepted in silence. Every other key is refused
# by name. WRITE takes domain and dataType only as a check against the attribute it writes (UPSERT's rule).
_MA_BASE = {"object", "action", "name"}
_MA_ACTION_KEYS = {
    "READ": _MA_BASE | {"sample", "indices", "file"},
    "REMOVE": set(_MA_BASE),
    "RENAME": _MA_BASE | {"newName", "sample"},
    "CONVERT": _MA_BASE | {"domain", "dataType", "sample"},
    "CREATE": _MA_BASE | {"domain", "dataType", "value", "values", "indices", "fromVertexGroup", "file", "sample"},
    "WRITE": _MA_BASE | {"domain", "dataType", "value", "values", "indices", "fromVertexGroup", "file", "sample"},
    "UPSERT": _MA_BASE | {"domain", "dataType", "value", "values", "indices", "fromVertexGroup", "file", "sample"},
}
_MA_READ_INLINE = 10000


def _check_hair_sizes(data, raw, tail):
    """A .npz's optional 'pointsPerCurve' against the CURVES object's own: a groom file made for another curve layout is
    refused before a value is written, naming the first curve that differs."""
    import numpy as np                                        # noqa: PLC0415
    path = bpy.path.abspath(raw)
    if not str(path).lower().endswith(".npz"):
        return
    with np.load(path, allow_pickle=False) as z:
        if "pointsPerCurve" not in z.files:
            return
        want = [int(x) for x in np.asarray(z["pointsPerCurve"]).reshape(-1)]
    shape, have = _hair_shape(data)
    if want != have:
        first = next((i for i, (a, b) in enumerate(zip(want, have)) if a != b), min(len(want), len(have)))
        raise MifOpError("the file's pointsPerCurve does not match '%s': %d curves in the file and %d on the object; "
                         "first difference at curve %d (%s in the file, %s on the object). %s"
                         % (data.name, len(want), len(have), first, want[first] if first < len(want) else "none",
                            have[first] if first < len(have) else "none", tail))


def _attr_values_np(at):
    """Every element of an attribute as a numpy array: (n,) for a one-wide type, (n, width) for the rest."""
    import numpy as np                                        # noqa: PLC0415 - Blender bundles numpy on every build
    width = _WIDTH.get(at.data_type)
    if width is None:
        raise MifOpError("reading %s values to a file is not supported here (STRING, FLOAT4X4). NOTHING was written."
                         % at.data_type)
    n = len(at.data)
    kind = bool if at.data_type == "BOOLEAN" else ("int32" if at.data_type.startswith("INT") else "float32")
    flat = np.empty(n * width, dtype=kind)
    at.data.foreach_get(_ATTR_FIELD.get(at.data_type, "value"), flat)
    return flat if width == 1 else flat.reshape(n, width)


def _check_read_indices(at, indices):
    n = len(at.data)
    if not isinstance(indices, list) or not indices:
        raise MifOpError("indices is a non-empty list of element indices. NOTHING was read.")
    bad = [i for i in indices if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < n]
    if bad:
        raise MifOpError("indices %s are not element indices of the %s domain (0-%d). NOTHING was read."
                         % (bad[:10], at.domain, n - 1))


def _attr_read_at(at, indices):
    """The values at the given element indices, read off the attribute, in the order asked."""
    _check_read_indices(at, indices)
    if len(indices) > _MA_READ_INLINE:
        raise MifOpError("%d indices is more than a reply carries (%d); READ with file writes them all to a .npz. "
                         "NOTHING was read." % (len(indices), _MA_READ_INLINE))
    field = _ATTR_FIELD.get(at.data_type, "value")
    rows = []
    for i in indices:
        v = getattr(at.data[i], field)
        rows.append(round(v, 6) if isinstance(v, float) else (list(round(float(x), 6) for x in v)
                                                               if hasattr(v, "__len__") and not isinstance(v, str) else v))
    return rows


def _attr_read_file(at, raw, indices):
    """READ with file: every element to a .npy (WRITE file reads it back unchanged), or with indices a .npz holding
    'values' and 'indices' (WRITE file's other form). The file is read back and its shape reported."""
    import os                                                 # noqa: PLC0415
    import numpy as np                                        # noqa: PLC0415
    if not isinstance(raw, str) or not raw.strip():
        raise MifOpError("file is the path of the .npy (or, with indices, .npz) to write. NOTHING was written.")
    path = abs_output_path(raw)
    ext = os.path.splitext(path)[1].lower()
    want = ".npz" if indices is not None else ".npy"
    if ext != want:
        raise MifOpError("READ writes %s here (%s); got %r. NOTHING was written."
                         % (want, "values and indices, the form WRITE file takes with indices" if indices is not None
                            else "every element, the form WRITE file takes", raw))
    check_output_path(raw, path, "written")
    vals = _attr_values_np(at)
    before = file_before(path)
    if indices is not None:
        _check_read_indices(at, indices)
        idx = np.asarray(indices, dtype="int64")
        np.savez(path, values=vals[idx], indices=idx)
        with np.load(path, allow_pickle=False) as z:
            shape, back = list(z["values"].shape), int(len(z["indices"]))
    else:
        np.save(path, vals)
        back_arr = np.load(path, allow_pickle=False)
        shape, back = list(back_arr.shape), int(back_arr.shape[0])
    out = {"file": path, "shape": shape, "elementsWritten": back, "bytes": os.path.getsize(path)}
    out.update(replaced_fields(before))
    return out


def op_set_mesh_attribute(params):
    """Create, write, rename, convert or read a GENERIC mesh attribute - the named data geometry nodes read (a scatter
    density, a wind mask, a per-piece id) and that FLOAT2 attributes carry as extra UV channels on export.

    params:
      object (str)            a mesh in object mode
      action (str)            CREATE | WRITE | UPSERT (create it, or write it when it exists) | REMOVE | RENAME |
                              CONVERT | READ
      name (str)              the attribute
      domain (str)            POINT | EDGE | FACE | CORNER (CREATE; CONVERT's new domain)
      dataType (str)          FLOAT | INT | BOOLEAN | INT8 | FLOAT_VECTOR | FLOAT2 | FLOAT_COLOR | BYTE_COLOR |
                              QUATERNION (4.2+; refused by name below) | ... the build's list (CREATE; CONVERT's type)
      value                   CREATE / WRITE: one value for every element
      values (list)           CREATE / WRITE: one value per element, or per index with indices
      indices (list)          WRITE: the elements written; READ: the elements read back (values, in that order)
      file (str)              CREATE / WRITE / UPSERT: a .npy of the values (n, or n x width) or a .npz with 'values'
                              and optional 'indices' - for hundreds of thousands of values, read in one pass.
                              READ: writes every element to a .npy (with indices: a .npz of values and indices),
                              the file WRITE reads back unchanged
    CREATE, WRITE, UPSERT and READ return nameClash and a warning when a vertex group shares the attribute name.
    READ returns the stored attribute values even when a node could resolve that name to the group.
    A key the action does not read is refused by name (2026-12-11); WRITE takes domain and dataType only as a check.
      fromVertexGroup (str)   CREATE / WRITE on a FLOAT POINT attribute: the group's weights (0 where unweighted)
      newName (str)           RENAME
      sample (int)            elements read back (default 8)

    POINT CLOUDS (2026-12-02): object may be a POINTCLOUD - CREATE, WRITE, UPSERT, READ, RENAME and REMOVE on its
    POINT domain (the only one it has), with value, values + indices or file. point_cloud_points APPEND carries every
    POINT attribute of a cloud, and no op could write one. CONVERT (Blender's operator is a mesh's) and fromVertexGroup
    (a cloud has no groups) are refused on a cloud, as are domains other than POINT.
    """
    reject_unknown(params, _MA_KEYS, "set_mesh_attribute")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", required=True, kind=str))
    if obj.type not in ("MESH", "POINTCLOUD", "CURVES"):
        raise MifOpError("'%s' is a %s; set_mesh_attribute writes a MESH's, a POINTCLOUD's or a hair CURVES object's "
                         "attributes. %s" % (obj.name, obj.type, tail))
    mesh = obj.data
    cloud = obj.type == "POINTCLOUD"
    hair = obj.type == "CURVES"
    # HAIR CURVES (2026-12-11, found 2026-12-01 by a grooming job): a groom computed point by point - strands that follow a
    # surface and converge on a tip - had no typed way in: this refused a CURVES object, set_point_positions is for
    # lattices and shape keys, and groom_stroke edits by strokes. A CURVES object's POINT attributes (position, radius,
    # any other) and CURVE attributes are written here as a mesh's are; a .npz may carry 'pointsPerCurve', checked
    # against the object's own curves before anything is written.
    if hair:
        if str(params.get("action") or "").upper() == "CONVERT":
            raise MifOpError("CONVERT runs Blender's mesh attribute operator, which a CURVES object does not take - "
                             "READ the values and CREATE them as the new type. %s" % tail)
        if params.get("fromVertexGroup") is not None:
            raise MifOpError("fromVertexGroup reads a mesh's vertex groups; a CURVES object's are not read here. %s"
                             % tail)
        if params.get("domain") is not None and str(params["domain"]).upper() not in ("POINT", "CURVE"):
            raise MifOpError("a CURVES object has two domains, POINT and CURVE; got %r. %s" % (params["domain"], tail))
    if cloud:
        if str(params.get("action") or "").upper() == "CONVERT":
            raise MifOpError("CONVERT runs Blender's mesh attribute operator, which a POINTCLOUD does not take - "
                             "READ the values and CREATE them as the new type. %s" % tail)
        if params.get("fromVertexGroup") is not None:
            raise MifOpError("a POINTCLOUD has no vertex groups for fromVertexGroup. %s" % tail)
        if params.get("domain") is not None and str(params["domain"]).upper() != "POINT":
            raise MifOpError("a POINTCLOUD has one domain, POINT; got %r. %s" % (params["domain"], tail))
    action = str(take(params, "action", required=True, kind=str)).upper()
    if action not in _MA_ACTIONS:
        raise MifOpError("action must be one of %s, got %r. %s" % (", ".join(_MA_ACTIONS), params.get("action"), tail))
    unused = sorted(k for k in params if params[k] is not None and k not in _MA_ACTION_KEYS[action])
    if unused:
        raise MifOpError("%s does not read %s - it takes %s. Refused rather than ignored. %s"
                         % (action, ", ".join(unused), ", ".join(sorted(_MA_ACTION_KEYS[action] - _MA_BASE)) or
                            "only object, action and name", tail))
    name = take(params, "name", required=True, kind=str)
    sample = take_int(params, "sample", default=8)
    at = mesh.attributes.get(name)
    upsert = action == "UPSERT"
    if upsert:
        action = "CREATE" if at is None else "WRITE"
        if at is not None:
            asked = [(k, str(params[k]).upper(), want) for k, want in (("domain", at.domain), ("dataType", at.data_type))
                     if params.get(k) is not None and str(params[k]).upper() != want]
            if asked:
                raise MifOpError("UPSERT found '%s' already there as %s %s, and %s - CONVERT changes an attribute's "
                                 "domain or type. %s" % (name, at.domain, at.data_type, ", ".join(
                                     "%s %s was asked" % (k, v) for k, v, _w in asked), tail))
    if action == "REMOVE":
        if at is None:
            raise MifOpError("'%s' has no attribute '%s' to remove. %s" % (obj.name, name, tail))
        if name == "position" or name.startswith(".") or getattr(at, "is_required", False) or getattr(
                at, "is_internal", False):
            raise MifOpError("'%s' is Blender's own attribute and is not removed. %s" % (name, tail))
        require_editable(obj, "changed")
        was = {"name": at.name, "domain": at.domain, "dataType": at.data_type, "elements": len(at.data)}
        mesh.attributes.remove(at)
        _data_update(mesh)
        if mesh.attributes.get(name) is not None:
            raise MifOpError("Blender kept '%s' after attributes.remove - it is one this build will not drop." % name)
        return {"object": obj.name, "action": "REMOVE", "removed": was}
    if action != "CREATE" and at is None:
        raise MifOpError("'%s' has no attribute '%s'. It has: %s. %s"
                         % (obj.name, name, ", ".join(a.name for a in mesh.attributes if not a.name.startswith("."))
                            or "(none)", tail))
    # UPSERT has already resolved to CREATE or WRITE. READ returns before the write path below.
    def clash(attribute):
        return vertex_group_clash(name, (g.name for g in getattr(obj, "vertex_groups", None) or ()), attribute)
    if action == "READ":
        # indices and file (2026-12-11, found 2026-12-06 on a 247,024-vertex attribute): READ with indices returned the
        # FIRST eight values, and READ with file wrote nothing - both ok, both silent.
        out = {"object": obj.name, "action": action, "attribute": _attr_read(at, sample)}
        out.update(clash(at))
        ind = params.get("indices")
        if params.get("file") is not None:
            out["written"] = _attr_read_file(at, params["file"], ind)
        elif ind is not None:
            out["attribute"]["indices"] = ind
            out["attribute"]["values"] = _attr_read_at(at, ind)
        if hair:
            out["curves"] = _hair_shape(mesh)[0]
        return out
    if action != "READ":
        require_editable(obj, "changed")
    if action == "RENAME":
        new = take(params, "newName", required=True, kind=str)
        if mesh.attributes.get(new) is not None:
            raise MifOpError("'%s' already has an attribute '%s'. %s" % (obj.name, new, tail))
        if name in ("position", ".select_vert") or name.startswith("."):
            raise MifOpError("'%s' is Blender's own attribute and is not renamed. %s" % (name, tail))
        at.name = new
        return {"object": obj.name, "action": action, "attribute": _attr_read(mesh.attributes[new], sample),
                "oldName": name}
    types = _attr_types()
    if action == "CONVERT":
        domain = str(take(params, "domain", default=at.domain, kind=str)).upper()
        dtype = str(take(params, "dataType", default=at.data_type, kind=str)).upper()
        if domain not in _DOMAINS or dtype not in types:
            raise MifOpError("domain is one of %s and dataType one of %s on Blender %s. %s"
                             % (", ".join(_DOMAINS), ", ".join(types), bpy.app.version_string, tail))
        if (domain, dtype) == (at.domain, at.data_type):
            raise MifOpError("'%s' is already %s %s. %s" % (name, domain, dtype, tail))
        was = [at.domain, at.data_type]
        mesh.attributes.active = at
        try:
            with bpy.context.temp_override(object=obj, active_object=obj):
                bpy.ops.geometry.attribute_convert(mode="GENERIC", domain=domain, data_type=dtype)
        except RuntimeError as exc:
            raise MifOpError("Blender refused the conversion: %s. %s" % (str(exc).strip(), tail))
        nat = mesh.attributes.get(name)
        return {"object": obj.name, "action": action, "from": was, "attribute": _attr_read(nat, sample)}
    if action == "CREATE":
        if at is not None:
            raise MifOpError("'%s' already has an attribute '%s' (%s %s) - WRITE writes it. %s"
                             % (obj.name, name, at.domain, at.data_type, tail))
        domain = str(take(params, "domain", default="POINT", kind=str)).upper()
        dtype = str(take(params, "dataType", default="FLOAT", kind=str)).upper()
        if domain not in (("POINT", "CURVE") if hair else _DOMAINS):
            raise MifOpError("domain must be one of %s, got %r. %s"
                             % (", ".join(("POINT", "CURVE") if hair else _DOMAINS), domain, tail))
        if dtype not in types:
            extra = " (QUATERNION arrived in 4.2's list)" if dtype == "QUATERNION" else ""
            raise MifOpError("dataType %r is not one of Blender %s's: %s%s. %s"
                             % (dtype, bpy.app.version_string, ", ".join(types), extra, tail))
        if name.startswith(".") or name == "position":
            raise MifOpError("'%s' is a reserved name. %s" % (name, tail))
    else:
        asked = [(k, str(params[k]).upper(), want) for k, want in (("domain", at.domain), ("dataType", at.data_type))
                 if params.get(k) is not None and str(params[k]).upper() != want]
        if asked:
            raise MifOpError("'%s' is %s %s, and %s - WRITE writes the attribute as it is; CONVERT changes its domain "
                             "or type. %s" % (name, at.domain, at.data_type,
                                              ", ".join("%s %s was asked" % (k, v) for k, v, _w in asked), tail))
        domain, dtype = at.domain, at.data_type
    n = _domain_len(mesh, domain)
    plan = None
    vg = take(params, "fromVertexGroup", default=None, kind=str)
    given = [k for k in ("value", "values", "fromVertexGroup", "file") if params.get(k) is not None]
    if len(given) > 1:
        raise MifOpError("give one of value, values, fromVertexGroup or file. %s" % tail)
    if action == "WRITE" and not given:
        raise MifOpError("WRITE needs value, values, fromVertexGroup or file. %s" % tail)
    from_file = None
    if params.get("file") is not None:
        if params.get("indices") is not None:
            raise MifOpError("indices go inside the .npz with file (an 'indices' array). %s" % tail)
        width = _WIDTH.get(dtype)
        if width is None:
            raise MifOpError("writing %s values is not supported here (STRING, FLOAT4X4). %s" % (dtype, tail))
        from_file = _ma_file(params["file"], n, width, dtype, tail)
        if hair:
            _check_hair_sizes(mesh, params["file"], tail)
    idx = params.get("indices")
    if idx is not None and (params.get("values") is None):
        raise MifOpError("indices go with values (one value per index). %s" % tail)
    if vg is not None:
        if (domain, dtype) != ("POINT", "FLOAT"):
            raise MifOpError("fromVertexGroup writes a FLOAT POINT attribute; this one is %s %s. %s"
                             % (domain, dtype, tail))
        plan = [(i, w) for i, w in enumerate(_vgroup_weights(obj, vg, tail))]
    elif params.get("value") is not None:
        v = _coerce(dtype, params["value"], "value", tail)
        plan = [(i, v) for i in range(n)]
    elif params.get("values") is not None:
        vals = params["values"]
        if not isinstance(vals, list):
            raise MifOpError("values is a list. %s" % tail)
        if idx is None:
            if len(vals) != n:
                raise MifOpError("values has %d entries and the %s domain %d elements - give one per element, or "
                                 "indices. %s" % (len(vals), domain, n, tail))
            idx = list(range(n))
        if not isinstance(idx, list) or len(idx) != len(vals):
            raise MifOpError("indices and values must be lists of one length. %s" % tail)
        bad = [i for i in idx if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < n]
        if bad:
            raise MifOpError("indices %s are outside the %s domain's 0-%d. %s" % (bad[:10], domain, n - 1, tail))
        plan = [(i, _coerce(dtype, v, "values[%d]" % k, tail)) for k, (i, v) in enumerate(zip(idx, vals))]
    if action == "CREATE":
        at = _new_named_attribute(mesh, name, dtype, domain)
    field = _ATTR_FIELD.get(dtype, "value")
    written = len(plan or [])
    if from_file is not None:
        vals, fidx = from_file
        if dtype == "BOOLEAN":
            vals = vals.astype(bool)
        elif dtype.startswith("INT"):
            if vals.dtype.kind == "f" and (vals != vals.round()).any():
                if action == "CREATE":
                    mesh.attributes.remove(at)
                raise MifOpError("file holds fractional values for a %s attribute. %s" % (dtype, tail))
            vals = vals.astype("int64")
        else:
            vals = vals.astype("float64")
        if fidx is None:
            at.data.foreach_set(field, vals.reshape(-1).tolist())
        else:
            for i, row in zip(fidx.tolist(), vals.tolist()):
                setattr(at.data[i], field, row[0] if len(row) == 1 else row)
        written = len(vals)
    for i, v in plan or []:
        setattr(at.data[i], field, v)
    if name == "material_index" and isinstance(mesh, bpy.types.Mesh):
        _resync_material_index(mesh)
    _data_update(mesh)
    at = mesh.attributes[name]
    out = {"object": obj.name, "action": action, "written": written, "attribute": _attr_read(at, sample)}
    out.update(clash(at))
    if hair:
        out["curves"] = _hair_shape(mesh)[0]
    if upsert:
        out.update(action="UPSERT", did="created" if action == "CREATE" else "wrote")
    return out


def _new_named_attribute(mesh, name, dtype, domain):
    """Called only for an absent name. On 5.2.1 new() suffixes a vertex group's name and on 5.0.1 it returns
    None and adds nothing, but RNA rename accepts the name on both."""
    attr = mesh.attributes.new(name, dtype, domain)
    if attr is None:
        attr = mesh.attributes.new("mif_new_attribute", dtype, domain)
        if attr is None:
            raise MifOpError("Blender could not create the attribute '%s' (%s %s)." % (name, domain, dtype))
    if attr.name != name:
        try:
            attr.name = name
            if attr.name != name:
                raise MifOpError("Blender could not create the attribute '%s' under its exact name." % name)
        except (MifOpError, TypeError, ValueError, RuntimeError):
            mesh.attributes.remove(attr)
            raise
    return attr


def vertex_group_clash(name, groups, attribute=None):
    """Keep node lookup evidence specific to the build, sockets and attribute tested in B52M12706."""
    if name not in groups:
        return {}
    app = getattr(bpy, "app", None)
    build = (tuple(getattr(app, "version", ())), getattr(app, "build_hash", None))
    readers = ("A shader Attribute node and a geometry nodes Named Attribute read one of the two by that name, "
               "and which one is not measured on this build")
    if (build == ((5, 2, 1), b"9e2066aef7ef") and attribute is not None
            and (attribute.domain, attribute.data_type) == ("POINT", "FLOAT")):
        readers = "Cycles Attribute (Fac) = vertex group, Geometry Nodes Named Attribute (Float) = vertex group"
    return {"nameClash": {"attribute": name, "vertexGroup": name},
            "warning": ("'%s' is also a vertex group on this object. %s - write the attribute under another name "
                        "(or rename the group) so each is read for certain." % (name, readers))}


def _resync_material_index(mesh):
    """material_index written through mesh.attributes reaches polygons[i].material_index and the evaluated mesh, but
    on 5.0 a render kept drawing every face with its OLD slot: mesh.update() and update_tag(DATA) did not change that,
    and writing the same values back through polygons.foreach_set did (one-quad repro, Workbench MATERIAL, red slot 0
    stayed red after the attribute write and turned green after this). Found splitting an imported model into
    recolourable material regions: the op answered ok with the right min/max and every render showed one colour."""
    vals = [0] * len(mesh.polygons)
    mesh.polygons.foreach_get("material_index", vals)
    mesh.polygons.foreach_set("material_index", vals)


# --------------------------------------------------------------------------------------------- add_hook

_HOOK_KEYS = ("object", "vertices", "vertexGroup", "hookObject", "armature", "bone", "name", "strength", "falloff",
              "falloffRadius", "emptyName", "emptySize")


def _hook_points(obj, idx):
    """World positions of the chosen points, and the HOOK modifier's index list for them."""
    mw = obj.matrix_world
    if obj.type == "MESH":
        n = len(obj.data.vertices)
        return [mw @ obj.data.vertices[i].co for i in idx], list(idx), n
    if obj.type == "LATTICE":
        n = len(obj.data.points)
        return [mw @ obj.data.points[i].co for i in idx], list(idx), n
    # CURVE: Blender counts a Bezier point as three (left handle, point, right handle), a poly / NURBS point as one
    flat, pos, k = [], {}, 0
    for sp in obj.data.splines:
        if sp.type == "BEZIER":
            for bp in sp.bezier_points:
                pos[len(pos)] = ([k, k + 1, k + 2], bp.co)
                k += 3
        else:
            for p in sp.points:
                pos[len(pos)] = ([k], p.co.xyz)
                k += 1
    pts = []
    for i in idx:
        ids, co = pos[i]
        flat += ids
        pts.append(mw @ co)
    return pts, flat, len(pos)


def op_add_hook(params):
    """Hook vertices (or curve / lattice points) to an object or a bone, with the inverse matrix RESET so nothing moves
    when the hook is added - the vertices' world positions before and after are read back and must match.

    params:
      object (str)          a mesh, curve or lattice in object mode
      vertices (list)       point indices (a curve's points counted per spline in order; a Bezier point brings its
                            handles), or
      vertexGroup (str)     a mesh's vertex group (weights over 0)
      hookObject (str)      the object the points follow; default an Empty made at their centroid (emptyName,
                            emptySize)
      armature, bone (str)  or a bone of an armature object
      name (str)            the modifier's name (default Hook-<target>)
      strength (float)      0-1 (default 1); falloff NONE | CURVE | SMOOTH | SPHERE | ROOT | INVERSE_SQUARE | SHARP |
                            LINEAR | CONSTANT with falloffRadius
    The modifier is placed before every non-hook modifier, as Blender's own Hook to Selected Object does.
    """
    reject_unknown(params, _HOOK_KEYS, "add_hook", notes={"inverse": "the inverse matrix is always reset - that is the "
                                                                     "point of this op"})
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", required=True, kind=str))
    if obj.type not in ("MESH", "CURVE", "LATTICE"):
        raise MifOpError("'%s' is a %s; hooks move a MESH's, CURVE's or LATTICE's points. %s" % (obj.name, obj.type, tail))
    if obj.mode != "OBJECT":
        raise MifOpError("'%s' is in %s mode - leave it first. %s" % (obj.name, obj.mode, tail))
    require_editable(obj, "changed")
    raw = params.get("vertices")
    vgname = take(params, "vertexGroup", default=None, kind=str)
    if (raw is None) == (vgname is None):
        raise MifOpError("give vertices (indices) or vertexGroup. %s" % tail)
    if vgname is not None:
        if obj.type != "MESH":
            raise MifOpError("vertexGroup selects a mesh's vertices. %s" % tail)
        w = _vgroup_weights(obj, vgname, tail)
        idx = [i for i, x in enumerate(w) if x > 0]
    else:
        if not isinstance(raw, list) or not raw or any(isinstance(i, bool) or not isinstance(i, int) for i in raw):
            raise MifOpError("vertices is a non-empty list of point indices. %s" % tail)
        idx = list(dict.fromkeys(raw))
    if not idx:
        raise MifOpError("no point selected (the vertex group has no weight above 0). %s" % tail)
    try:
        pts, flat, n = _hook_points(obj, idx)
    except (IndexError, KeyError):
        raise MifOpError("an index in vertices is outside '%s''s points. %s" % (obj.name, tail))
    hook_name = take(params, "hookObject", default=None, kind=str)
    arm_name = take(params, "armature", default=None, kind=str)
    bone = take(params, "bone", default=None, kind=str)
    if hook_name is not None and (arm_name or bone):
        raise MifOpError("hook to hookObject or to armature + bone, not both. %s" % tail)
    if bool(arm_name) != bool(bone):
        raise MifOpError("armature and bone go together. %s" % tail)
    falloff = str(take(params, "falloff", default="NONE", kind=str)).upper()
    fall_items = [i.identifier for i in bpy.types.HookModifier.bl_rna.properties["falloff_type"].enum_items]
    if falloff not in fall_items:
        raise MifOpError("falloff must be one of %s, got %r. %s" % (", ".join(fall_items), falloff, tail))
    strength = take_float(params, "strength", default=1.0)
    if not 0.0 <= strength <= 1.0:
        raise MifOpError("strength is 0-1, got %g. %s" % (strength, tail))
    # EVERY VALUE THAT CAN REFUSE IS READ HERE, before the Empty is made: emptySize, the modifier's name and
    # falloffRadius were read after objects.new, so a malformed one left a stray Empty behind "NOTHING was changed".
    empty_req = take(params, "emptyName", default="Hook_%s" % obj.name, kind=str)
    empty_size = take_float(params, "emptySize", default=0.1)
    mod_name = take(params, "name", default=None, kind=str)
    radius = take_float(params, "falloffRadius") if params.get("falloffRadius") is not None else None
    from mathutils import Vector                                # noqa: PLC0415
    centroid = sum(pts, Vector()) / len(pts)
    made_empty = None
    if arm_name:
        arm = get_object(arm_name)
        if arm.type != "ARMATURE" or arm.pose.bones.get(bone) is None:
            raise MifOpError("'%s' is not an armature with a bone '%s'. %s" % (arm_name, bone, tail))
        hook = arm
        hook_mw = arm.matrix_world @ arm.pose.bones[bone].matrix
    elif hook_name is not None:
        hook = get_object(hook_name)
        if hook is obj:
            raise MifOpError("an object cannot hook to itself. %s" % tail)
        hook_mw = hook.matrix_world
    else:
        made_empty = hook = bpy.data.objects.new(empty_req, None)
        hook.empty_display_size = empty_size
        hook.location = centroid
        for c in obj.users_collection:
            c.objects.link(hook)
        bpy.context.view_layer.update()
        hook_mw = hook.matrix_world
    deps = bpy.context.evaluated_depsgraph_get()

    def eval_points():
        ev = obj.evaluated_get(deps)
        if obj.type == "MESH":
            me = ev.to_mesh()
            try:
                return [ev.matrix_world @ me.vertices[i].co for i in idx]
            finally:
                ev.to_mesh_clear()
        return None

    before = eval_points()
    mod = obj.modifiers.new(mod_name if mod_name is not None else "Hook-%s" % (bone or hook.name), "HOOK")
    mod.object = hook
    if bone:
        mod.subtarget = bone
    mod.strength = strength
    mod.falloff_type = falloff
    if radius is not None:
        mod.falloff_radius = radius
    mod.vertex_indices_set(flat)
    # THE RESET: the hook's transform at bind time, relative to the object, is undone by matrix_inverse (Blender's
    # hook_reset: parentinv = inverse(obmat^-1 * hookmat)); center is the points' centroid in object space (falloff)
    mod.matrix_inverse = (obj.matrix_world.inverted_safe() @ hook_mw).inverted_safe()
    mod.center = obj.matrix_world.inverted_safe() @ centroid
    hooks_first = sum(1 for m in obj.modifiers if m.type == "HOOK" and m != mod)
    # FROM WHERE IT LANDED, NOT FROM THE END (FOUND 2026-11-29, lane blgrow-w4video): 5.2.1's modifiers.new puts a HOOK
    # above an existing Subdivision Surface, so moving index len - 1 moved the SUBDIVISION to the top and left the hook
    # below it - acting on the subdivided mesh instead of the cage. 3.6.23-5.0.1 append it last.
    cur = list(obj.modifiers).index(mod)
    if "move" in obj.modifiers.bl_rna.functions and cur != hooks_first:
        obj.modifiers.move(cur, hooks_first)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    after = eval_points()
    err = None
    if before is not None and after is not None:
        err = max((a - b).length for a, b in zip(before, after))
    out = {"object": obj.name, "modifier": mod.name, "hook": hook.name, "bone": bone, "points": len(idx),
           "indicesWritten": len(flat), "centroid": [round(c, 6) for c in centroid],
           "emptyMade": made_empty.name if made_empty is not None else None,
           # the Empty's name as asked and whether Blender suffixed it (a retry after a timeout makes Hook_X.001)
           "requestedName": empty_req if made_empty is not None else None,
           "nameWasSuffixed": made_empty is not None and made_empty.name != empty_req,
           "stackIndex": list(obj.modifiers).index(mod), "positionsMovedMax": None if err is None else round(err, 7)}
    if err is not None and err > 1e-4:
        out["warning"] = ("the hooked points moved %.6f when the hook was added - a modifier below the hook changes "
                          "them, or the hook target is animated" % err)
    return out


# --------------------------------------------------------------------------------------------- spin_mesh

_SPIN_KEYS = ("object", "vertices", "edges", "faces", "axis", "center", "angle", "steps", "dupli", "mergeSeam",
              "flipNormals", "space", "advance")


def op_spin_mesh(params):
    """Spin chosen edges or faces of an existing mesh about an axis - a lip on a bowl, a flange on a pipe end, a radial
    array of bolt heads (dupli) - without making a new object (build_lathe revolves a profile into one).

    params:
      object (str)        a mesh in object mode
      edges / faces / vertices (list)   the indices spun (one kind)
      axis ([x,y,z])      the spin axis (default [0, 0, 1]); center ([x,y,z]) a point on it (default the origin)
      space (str)         WORLD (default) | LOCAL - the frame axis and center are given in
      angle (float)       degrees (default 360)
      steps (int)         segments (default 12)
      dupli (bool)        copies at each step instead of a swept surface
      mergeSeam (bool)    at 360 degrees, weld the last ring to the first (default true)
      flipNormals (bool)  flip the new faces (default: they are made consistent with the existing ones)
      advance (float)     a screw: how far the spun geometry travels along the axis over the whole angle (space
                          units; default 0, a plain spin). The ends no longer meet, so there is no seam to weld:
                          mergeSeam true with an advance is refused
    Reply: new vertices, edges and faces, and whether the result is closed (no boundary edge among the new faces).
    """
    reject_unknown(params, _SPIN_KEYS, "spin_mesh")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", required=True, kind=str), want_mesh=True)
    require_editable(obj, "changed")
    given = [k for k in ("vertices", "edges", "faces") if params.get(k) is not None]
    if len(given) != 1:
        raise MifOpError("give one of vertices, edges or faces (indices). %s" % tail)
    kind = given[0]
    idx = params[kind]
    if not isinstance(idx, list) or not idx or any(isinstance(i, bool) or not isinstance(i, int) for i in idx):
        raise MifOpError("%s is a non-empty list of indices. %s" % (kind, tail))
    mesh = obj.data
    pool = {"vertices": mesh.vertices, "edges": mesh.edges, "faces": mesh.polygons}[kind]
    bad = [i for i in idx if not 0 <= i < len(pool)]
    if bad:
        raise MifOpError("%s %s are outside 0-%d. %s" % (kind, bad[:10], len(pool) - 1, tail))
    angle = take_float(params, "angle", default=360.0)
    steps = take_int(params, "steps", default=12)
    if not 1 <= steps <= 1024:
        raise MifOpError("steps is 1-1024, got %d. %s" % (steps, tail))
    if angle == 0 or abs(angle) > 360.0 * 16:
        raise MifOpError("angle is a non-zero number of degrees, got %g. %s" % (angle, tail))
    space = str(take(params, "space", default="WORLD", kind=str)).upper()
    if space not in ("WORLD", "LOCAL"):
        raise MifOpError("space is WORLD or LOCAL, got %r. %s" % (space, tail))
    from mathutils import Matrix, Vector                        # noqa: PLC0415
    import bmesh                                                # noqa: PLC0415
    axis = Vector(_vec3(params, "axis", tail, default=[0.0, 0.0, 1.0]))
    center = Vector(_vec3(params, "center", tail, default=[0.0, 0.0, 0.0]))
    if axis.length < 1e-9:
        raise MifOpError("axis has zero length. %s" % tail)
    # READ BEFORE THE SPIN: mergeSeam was read only at 360 degrees, so one malformed value passed at 90
    merge_seam = take_bool(params, "mergeSeam", default=True)
    flip = take_bool(params, "flipNormals", default=False)
    dupli = take_bool(params, "dupli", default=False)
    advance = take_float(params, "advance", default=0.0)
    if advance != 0.0 and params.get("mergeSeam") is True:
        raise MifOpError("mergeSeam welds the last ring to the first, and an advance moves them %g apart along the "
                         "axis - leave mergeSeam out. %s" % (advance, tail))
    # the screw's travel, as a mesh-space vector, before the axis is normalised in mesh space (a world length along a
    # world axis is a different mesh length under a scaled object)
    travel = axis.normalized() * advance
    if space == "WORLD":
        travel = obj.matrix_world.inverted_safe().to_3x3() @ travel
    if space == "WORLD":
        inv = obj.matrix_world.inverted_safe()
        center = inv @ center
        axis = (inv.to_3x3() @ axis)
    axis.normalize()
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        if kind == "faces":
            faces = [bm.faces[i] for i in idx]
            geom = list({v for f in faces for v in f.verts}) + list({e for f in faces for e in f.edges}) + faces
        elif kind == "edges":
            edges = [bm.edges[i] for i in idx]
            geom = list({v for e in edges for v in e.verts}) + edges
        else:
            geom = [bm.verts[i] for i in idx]
        n0 = (len(bm.verts), len(bm.edges), len(bm.faces))
        full = abs(abs(angle) - 360.0) < 1e-6 and advance == 0.0
        res = bmesh.ops.spin(bm, geom=geom, cent=center, axis=axis, dvec=travel / steps,
                             angle=math.radians(angle), space=Matrix.Identity(4), steps=steps,
                             use_merge=full and merge_seam, use_normal_flip=flip, use_duplicate=dupli)
        new_faces = [g for g in res.get("geom_last", []) if isinstance(g, bmesh.types.BMFace)]
        bm.faces.ensure_lookup_table()
        made_faces = list(bm.faces)[n0[2]:]          # bmesh appends what an op makes
        boundary = sum(1 for f in made_faces for e in f.edges if len(e.link_faces) < 2)
        n1 = (len(bm.verts), len(bm.edges), len(bm.faces))
        profile = len({v for g in geom for v in (g.verts if hasattr(g, "verts") else [g])})
        merged = full and merge_seam
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return {"object": obj.name, "spun": kind, "count": len(idx), "angle": angle, "steps": steps,
            "advance": advance, "advanceLocal": [round(t, 6) for t in travel],
            "axisLocal": [round(a, 6) for a in axis], "centerLocal": [round(c, 6) for c in center], "space": space,
            "newVertices": n1[0] - n0[0], "newEdges": n1[1] - n0[1], "newFaces": n1[2] - n0[2],
            "lastRingFaces": len(new_faces), "boundaryEdgesOnNewFaces": boundary,
            # the last ring welded onto the first: one ring fewer of new vertices than steps
            "seamWelded": (merged and not dupli and n1[0] - n0[0] == profile * (steps - 1)) if full else None,
            "vertices": n1[0], "faces": n1[2]}


# --------------------------------------------------------------------------------------------- read_mesh_data
# THE GAP (filed 2026-11-09, built 2026-11-15). No typed call handed a mesh's vertices and faces to an outside script:
# export_mesh writes FBX and export_vertex_positions has no faces and uses Unreal's frame, so with run_python off a build
# parsed binary FBX 7400 for Vertices and PolygonVertexIndex just to stitch to its own mesh. read_mesh_data writes the
# mesh to a file in one documented shape, and create_mesh (file) and set_mesh_vertices (file) read the same shape back.
#
# THE FILE. JSON: {"format": MESH_FILE_FORMAT, "object", "space", "vertexCount", "faceCount", "vertices": [[x, y, z]],
# "faces": [[i, j, k, ...]], optional "edges" (loose edges [[a, b]]), "uvs" {layer: [[[u, v], ...] per face]},
# "materialIndices"}. NPZ (numpy.savez, no pickle): "vertices" float64 (N, 3), "faceSizes" int32 (F,), "faceIndices"
# int32 (sum of faceSizes,), optional "edges" int32 (E, 2), "uv:<layer>" float64 (sum of faceSizes, 2) one per corner in
# face order, "materialIndices" int32 (F,), and "meta" a JSON string holding the JSON form's scalar fields.

MESH_FILE_FORMAT = "mifbridge.mesh/1"
_RM_KEYS = ("object", "file", "space", "evaluated", "shapeKey", "uvs", "materialIndices", "looseEdges", "overwrite",
            "weights")
_RM_SPACES = ("LOCAL", "WORLD")


def _out_path(raw, tail):
    import os
    from .ops_common import abs_output_path, check_output_path
    path = abs_output_path(raw)
    check_output_path(raw, path, "written")
    parent = os.path.dirname(path)
    if parent and not os.path.isdir(parent):
        try:
            os.makedirs(parent, exist_ok=True)
        except OSError as exc:
            raise MifOpError("cannot create the folder %s: %s. %s" % (parent, exc, tail))
    return path


def load_mesh_file(raw, tail):
    """A mesh file read_mesh_data wrote (or any file in its shape), as plain lists: {vertices, faces, edges, uvs,
    materialIndices, space, object, format, path}. Refuses a missing file, an unknown extension and a body that is not
    the shape, by sentence - shared by create_mesh's file and set_mesh_vertices' file."""
    import json
    import os
    path = os.path.abspath(bpy.path.abspath(str(raw)))
    if not os.path.isfile(path):
        raise MifOpError("file '%s' does not exist. %s" % (path, tail))
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        try:
            with open(path, "r", encoding="utf-8") as fh:
                body = json.load(fh)
        except (OSError, ValueError) as exc:
            raise MifOpError("file '%s' is not readable JSON: %s. %s" % (path, str(exc)[:160], tail))
        if not isinstance(body, dict) or not isinstance(body.get("vertices"), list):
            raise MifOpError("file '%s' has no 'vertices' list - it is not the shape read_mesh_data writes (%s). %s"
                             % (path, MESH_FILE_FORMAT, tail))
        out = {"vertices": body["vertices"], "faces": body.get("faces") or [], "edges": body.get("edges") or [],
               "uvs": body.get("uvs") or {}, "materialIndices": body.get("materialIndices"),
               "space": str(body.get("space") or "LOCAL").upper(), "object": body.get("object"),
               "format": body.get("format"),
               # an EMPTY faces list is topology (a wire mesh); a missing one is none given (deep audit blender#18)
               "facesGiven": isinstance(body.get("faces"), list), "edgesGiven": isinstance(body.get("edges"), list)}
    elif ext == ".npz":
        import numpy as np                                   # noqa: PLC0415 - Blender bundles numpy on every build
        try:
            with np.load(path, allow_pickle=False) as z:
                names = set(z.files)
                if "vertices" not in names:
                    raise MifOpError("file '%s' has no 'vertices' array - it is not the shape read_mesh_data writes "
                                     "(%s). %s" % (path, MESH_FILE_FORMAT, tail))
                verts = z["vertices"]
                if verts.ndim != 2 or verts.shape[1] != 3:
                    raise MifOpError("file '%s': 'vertices' is shaped %s, not (N, 3). %s" % (path, verts.shape, tail))
                sizes = z["faceSizes"] if "faceSizes" in names else np.zeros(0, dtype=np.int32)
                flat = z["faceIndices"] if "faceIndices" in names else np.zeros(0, dtype=np.int32)
                if int(sizes.sum()) != len(flat):
                    raise MifOpError("file '%s': faceSizes adds to %d corners and faceIndices has %d. %s"
                                     % (path, int(sizes.sum()), len(flat), tail))
                starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64) if len(sizes) else []
                flat_l = flat.tolist()
                faces = [flat_l[s:s + n] for s, n in zip([int(s) for s in starts], sizes.tolist())]
                uvs = {}
                for nm in sorted(names):
                    if nm.startswith("uv:"):
                        arr = z[nm].tolist()
                        uvs[nm[3:]] = [arr[s:s + n] for s, n in zip([int(s) for s in starts], sizes.tolist())]
                meta = {}
                if "meta" in names:
                    try:
                        meta = json.loads(str(z["meta"]))
                    except ValueError:
                        meta = {}
                out = {"vertices": verts.tolist(), "faces": faces,
                       "edges": z["edges"].tolist() if "edges" in names else [],
                       "uvs": uvs, "materialIndices": z["materialIndices"].tolist() if "materialIndices" in names
                       else None, "space": str(meta.get("space") or "LOCAL").upper(), "object": meta.get("object"),
                       "format": meta.get("format"),
                       "facesGiven": "faceSizes" in names, "edgesGiven": "edges" in names}
        except MifOpError:
            raise
        except Exception as exc:                                    # noqa: BLE001 - a bad archive is a sentence
            raise MifOpError("file '%s' is not a readable .npz: %s: %s. %s"
                             % (path, type(exc).__name__, str(exc)[:160], tail))
    else:
        raise MifOpError("file '%s' must be .json or .npz (the two shapes read_mesh_data writes). %s" % (path, tail))
    out["path"] = path
    if out["space"] not in _RM_SPACES:
        raise MifOpError("file '%s' says space %r; it is LOCAL or WORLD. %s" % (path, out["space"], tail))
    return out


def op_read_mesh_data(params):
    """A mesh's vertices and faces written to a file an outside script reads - and create_mesh / set_mesh_vertices
    read back.

    params:
      object (str, required)   a MESH in object mode
      file (str, required)     a .json or .npz path (the format follows the extension); replaced by default, and said
      space (str)              LOCAL (default: the object's own frame, what create_mesh takes) or WORLD
      evaluated (bool)         default false: the base mesh. true: the mesh after modifiers and shape keys
      shapeKey (str)           that shape key's positions instead of the base mesh's (not with evaluated)
      uvs (bool | [names])     write UV layers, one [u, v] per face corner (true: every layer). Default false
      materialIndices (bool)   write each face's material slot. Default false
      looseEdges (bool)        write the edges no face uses. Default true
      weights (bool | [names]) write vertex-group weights per vertex (2026-12-02): each group as {indices, weights} of the
                               vertices it holds above 0 (true: every group). list_vertex_groups gives only stats, and a
                               capsule fix of a heat-weighted arm was done off positions with no typed weight read
      overwrite (bool)         default true; false refuses an existing file

    The reply's counts are READ BACK OFF THE WRITTEN FILE, not off the mesh: vertexCount, faceCount, cornerCount.
    """
    import json
    import os
    reject_unknown(params, _RM_KEYS, "read_mesh_data")
    tail = "NOTHING was written."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    raw = take(params, "file", "filepath", "path", required=True, kind=str)
    ext = os.path.splitext(str(raw))[1].lower()
    if ext not in (".json", ".npz"):
        raise MifOpError("file must end .json or .npz (the format follows the extension), got %r. %s" % (raw, tail))
    space = str(take(params, "space", default="LOCAL", kind=str)).upper()
    if space not in _RM_SPACES:
        raise MifOpError("space is LOCAL or WORLD, got %r. %s" % (params.get("space"), tail))
    evaluated = take_bool(params, "evaluated", default=False)
    key_name = take(params, "shapeKey", "shape_key", default=None, kind=str)
    if evaluated and key_name is not None:
        raise MifOpError("shapeKey reads one key off the base mesh and evaluated reads the mesh after every key and "
                         "modifier - pass one. %s" % tail)
    want_uvs = params.get("uvs", False)
    if want_uvs is not None and not isinstance(want_uvs, (bool, list)):
        raise MifOpError("uvs is true, false or a list of layer names, got %r. %s" % (want_uvs, tail))
    want_mi = take_bool(params, "materialIndices", default=False)
    want_loose = take_bool(params, "looseEdges", default=True)
    want_w = params.get("weights", False)
    if want_w is not None and not isinstance(want_w, (bool, list)):
        raise MifOpError("weights is true, false or a list of vertex group names, got %r. %s" % (want_w, tail))
    group_names = [g.name for g in obj.vertex_groups]
    if isinstance(want_w, list):
        missing = [n for n in want_w if n not in group_names]
        if missing:
            raise MifOpError("'%s' has no vertex group %s (it has %s). %s"
                             % (obj.name, missing, ", ".join(group_names) or "none", tail))
    if want_w and evaluated:
        raise MifOpError("weights are read off the base mesh's vertex groups; evaluated reads the mesh after modifiers, "
                         "whose vertices may not be the base mesh's. Pass one. %s" % tail)
    overwrite = take_bool(params, "overwrite", default=True)
    key_block = None
    if key_name is not None:
        kb = getattr(getattr(obj.data, "shape_keys", None), "key_blocks", None)
        key_block = kb.get(key_name) if kb is not None else None
        if key_block is None:
            raise MifOpError("'%s' has no shape key %r (it has %s). %s"
                             % (obj.name, key_name, ", ".join(k.name for k in kb) if kb else "none", tail))
    path = _out_path(raw, tail)
    if os.path.exists(path) and not overwrite:
        raise MifOpError("%s already exists and overwrite is false. %s" % (path, tail))

    import numpy as np                                       # noqa: PLC0415 - after every refusal
    eval_obj = None
    if evaluated:
        dg = bpy.context.evaluated_depsgraph_get()
        eval_obj = obj.evaluated_get(dg)
        mesh = eval_obj.to_mesh()
    else:
        mesh = obj.data
    try:
        layer_names = [u.name for u in mesh.uv_layers]
        if want_uvs is True:
            uv_layers = layer_names
        elif isinstance(want_uvs, list):
            missing = [n for n in want_uvs if n not in layer_names]
            if missing:
                raise MifOpError("'%s' has no UV layer %s (it has %s). %s"
                                 % (obj.name, missing, ", ".join(layer_names) or "none", tail))
            uv_layers = list(want_uvs)
        else:
            uv_layers = []
        nv, nf, nl = len(mesh.vertices), len(mesh.polygons), len(mesh.loops)
        co = np.empty(nv * 3, dtype=np.float64)
        if key_block is not None:
            key_block.data.foreach_get("co", co)
        else:
            mesh.vertices.foreach_get("co", co)
        co = co.reshape(nv, 3)
        if space == "WORLD":
            m = np.array(obj.matrix_world, dtype=np.float64)
            co = co @ m[:3, :3].T + m[:3, 3]
        if not np.isfinite(co).all():
            bad = int(np.argwhere(~np.isfinite(co).all(axis=1))[0][0])
            raise MifOpError("vertex %d of '%s' is not a finite position. %s" % (bad, obj.name, tail))
        sizes = np.empty(nf, dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", sizes)
        flat = np.empty(nl, dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", flat)
        # loops are stored face after face in loop_start order, which foreach_get on polygons does not promise to be
        # the polygon order - so the corners are taken face by face through loop_start
        starts = np.empty(nf, dtype=np.int32)
        mesh.polygons.foreach_get("loop_start", starts)
        order = None
        if nf and not (np.all(starts == np.concatenate([[0], np.cumsum(sizes)[:-1]]))):
            order = np.concatenate([np.arange(s, s + n) for s, n in zip(starts, sizes)])
            flat = flat[order]
        loose = []
        if want_loose and len(mesh.edges):
            ev = np.empty(len(mesh.edges) * 2, dtype=np.int32)
            mesh.edges.foreach_get("vertices", ev)
            is_loose = np.empty(len(mesh.edges), dtype=bool)
            mesh.edges.foreach_get("is_loose", is_loose)
            loose = ev.reshape(-1, 2)[is_loose]
        uv_arrays = {}
        for name in uv_layers:
            buf = np.empty(nl * 2, dtype=np.float64)
            mesh.uv_layers[name].data.foreach_get("uv", buf)
            buf = buf.reshape(nl, 2)
            uv_arrays[name] = buf[order] if order is not None else buf
        weights = None
        if want_w:
            names = group_names if want_w is True else list(want_w)
            index_of = {obj.vertex_groups[n].index: n for n in names}
            weights = {n: ([], []) for n in names}
            for v in mesh.vertices:
                for g in v.groups:
                    n = index_of.get(g.group)
                    if n is not None and g.weight > 0.0:
                        weights[n][0].append(v.index)
                        weights[n][1].append(g.weight)
        mi = None
        if want_mi:
            mi = np.empty(nf, dtype=np.int32)
            mesh.polygons.foreach_get("material_index", mi)
    finally:
        if eval_obj is not None:
            eval_obj.to_mesh_clear()

    meta = {"format": MESH_FILE_FORMAT, "object": obj.name, "space": space, "evaluated": evaluated,
            "shapeKey": key_block.name if key_block is not None else None, "units": "meters",
            "vertexCount": nv, "faceCount": nf}
    before = file_before(path)
    if ext == ".json":
        cuts = np.cumsum(sizes)[:-1] if nf else []
        faces = [f.tolist() for f in np.split(flat, cuts)] if nf else []
        body = dict(meta, vertices=np.round(co, 7).tolist(), faces=faces)
        if want_loose:
            body["edges"] = loose.tolist() if len(loose) else []
        if uv_arrays:
            body["uvs"] = {n: [f.tolist() for f in np.split(np.round(a, 7), cuts)] if nf else []
                           for n, a in uv_arrays.items()}
        if mi is not None:
            body["materialIndices"] = mi.tolist()
        if weights is not None:
            body["weights"] = {n: {"indices": ix, "weights": [round(w, 7) for w in ws]} for n, (ix, ws) in weights.items()}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(body, fh, separators=(",", ":"))
    else:
        arrays = {"vertices": co, "faceSizes": sizes, "faceIndices": flat, "meta": np.array(json.dumps(meta))}
        if want_loose:
            arrays["edges"] = np.asarray(loose, dtype=np.int32).reshape(-1, 2)
        for n, a in uv_arrays.items():
            arrays["uv:" + n] = a
        if mi is not None:
            arrays["materialIndices"] = mi
        for n, (ix, ws) in (weights or {}).items():
            arrays["weights:%s:indices" % n] = np.asarray(ix, dtype=np.int32)
            arrays["weights:%s:weights" % n] = np.asarray(ws, dtype=np.float32)
        # np.savez appends .npz to a path without it; the path here always ends .npz, so it writes exactly `path`
        with open(path, "wb") as fh:
            np.savez(fh, **arrays)
    back = load_mesh_file(path, "The file was written but could not be read back.")
    corners = sum(len(f) for f in back["faces"])
    out = {"object": obj.name, "file": path, "format": ext[1:], "fileFormat": MESH_FILE_FORMAT, "space": space,
           "evaluated": evaluated, "shapeKey": meta["shapeKey"], "vertexCount": len(back["vertices"]),
           "faceCount": len(back["faces"]), "cornerCount": corners, "looseEdgeCount": len(back["edges"]),
           "uvLayers": sorted(back["uvs"]), "materialIndices": back["materialIndices"] is not None,
           "bytes": os.path.getsize(path), "countsFrom": "read back off the written file",
           "matchesMesh": len(back["vertices"]) == nv and len(back["faces"]) == nf and corners == nl}
    if weights is not None:
        # READ BACK OFF THE FILE, like every count here
        if ext == ".json":
            with open(path, encoding="utf-8") as fh:
                wb = json.load(fh).get("weights") or {}
            got = {n: len(v.get("indices") or []) for n, v in wb.items()}
        else:
            with np.load(path) as z:
                got = {k[len("weights:"):-len(":indices")]: int(z[k].shape[0]) for k in z.files
                       if k.startswith("weights:") and k.endswith(":indices")}
        out["weightGroups"] = got
        out["weightsMatch"] = got == {n: len(ix) for n, (ix, _ws) in weights.items()}
    if nv:
        out["bounds"] = {"min": [round(float(v), 6) for v in co.min(axis=0)],
                         "max": [round(float(v), 6) for v in co.max(axis=0)]}
    if not evaluated and key_block is None:
        warn = []
        keys = getattr(obj.data, "shape_keys", None)
        if keys is not None and len(keys.key_blocks) > 1:
            warn.append("'%s' has %d shape keys: these are the base mesh's positions - pass shapeKey for one key or "
                        "evaluated for the mesh as it draws." % (obj.name, len(keys.key_blocks)))
        shaping = [m.name for m in obj.modifiers if m.show_viewport]
        if shaping:
            warn.append("modifiers %s are not applied - pass evaluated:true for the mesh after them." % shaping)
        if warn:
            out["warnings"] = warn
    out.update(replaced_fields(before))
    return out


# --------------------------------------------------------------------------------------------- set_mesh_vertices
_SV_KEYS = ("object", "vertices", "file", "space", "shapeKey", "tolerance", "dryRun", "riders")


def riders_parse(params, obj, tail):
    """riders [{object, radius (0.003), offset (0), rule LARGEST | NEAREST}] checked before anything moves:
    [(rider object, radius, offset, rule)]."""
    raw = params.get("riders")
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)) or not raw:
        raise MifOpError("riders is [{object, radius, offset, rule}] - meshes lying on this one that move with it. %s"
                         % tail)
    if params.get("dryRun"):
        raise MifOpError("riders follow a real move - drop dryRun or riders. %s" % tail)
    out = []
    for k, r in enumerate(raw):
        if not isinstance(r, dict) or "object" not in r or set(r) - {"object", "radius", "offset", "rule"}:
            raise MifOpError("riders[%d] is {object, radius, offset, rule}, got %r. %s" % (k, r, tail))
        ro = get_object(r["object"], want_mesh=True)
        if ro.name == obj.name or any(ro is o for o, *_x in out):
            raise MifOpError("riders[%d] '%s' is the moved mesh itself or listed twice. %s" % (k, ro.name, tail))
        require_editable(ro, "changed")
        if ro.data.shape_keys is not None:
            raise MifOpError("rider '%s' has shape keys - its base mesh would not draw the move. %s" % (ro.name, tail))
        rad = r.get("radius", 0.003)
        off = r.get("offset", 0.0)
        rule = str(r.get("rule", "LARGEST")).upper()
        if isinstance(rad, bool) or not isinstance(rad, (int, float)) or not rad > 0 or                 isinstance(off, bool) or not isinstance(off, (int, float)) or off < 0:
            raise MifOpError("riders[%d]: radius above 0 and offset 0 or more (metres). %s" % (k, tail))
        if rule not in ("LARGEST", "NEAREST"):
            raise MifOpError("riders[%d].rule is LARGEST (the biggest move within radius) or NEAREST. %s" % (k, tail))
        out.append((ro, float(rad), float(off), rule))
    return out


def world_positions(obj, key=None):
    """World positions of obj's base vertices, or of shape key `key`'s."""
    mw = obj.matrix_world
    if key is not None and obj.data.shape_keys is not None and key in obj.data.shape_keys.key_blocks:
        return [mw @ p.co for p in obj.data.shape_keys.key_blocks[key].data]
    return [mw @ v.co for v in obj.data.vertices]


def riders_apply(riders, before, after):
    """Move each rider's vertices by the skin's move within its radius (LARGEST or NEAREST), less offset. Reply rows."""
    from mathutils.kdtree import KDTree   # noqa: PLC0415
    moved = [(b, a - b) for b, a in zip(before, after) if (a - b).length > 1e-9]
    rows = []
    if not moved:
        return [{"object": ro.name, "movedVertices": 0, "maxMove": 0.0} for ro, *_x in riders]
    kd = KDTree(len(moved))
    for i, (b, _m) in enumerate(moved):
        kd.insert(b, i)
    kd.balance()
    for ro, rad, off, rule in riders:
        mw = ro.matrix_world
        inv = mw.inverted_safe().to_3x3()
        n, big = 0, 0.0
        for v in ro.data.vertices:
            p = mw @ v.co
            near = kd.find_range(p, rad)
            if not near:
                continue
            if rule == "NEAREST":
                mv = moved[min(near, key=lambda h: h[2])[1]][1]
            else:
                mv = max((moved[h[1]][1] for h in near), key=lambda m: m.length)
            ln = mv.length - off
            if ln <= 0:
                continue
            step = mv * (ln / mv.length)
            v.co = v.co + inv @ step
            n += 1
            big = max(big, ln)
        ro.data.update()
        rows.append({"object": ro.name, "radius": rad, "offset": off, "rule": rule, "movedVertices": n,
                     "maxMove": round(big, 6)})
    return rows


def op_set_mesh_vertices(params):
    """Write every vertex of a mesh by array, in place; riders carry the meshes lying on it along (see below)."""
    reject_unknown(params, _SV_KEYS, "set_mesh_vertices")   # before the riders are read, not only in the core
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    riders = riders_parse(params, obj, "NOTHING was changed.")
    if not riders:
        return _set_mesh_vertices_core(params)
    key = params.get("shapeKey")
    before = world_positions(obj, key)
    out = _set_mesh_vertices_core({k: v for k, v in params.items() if k != "riders"})
    out["riders"] = riders_apply(riders, before, world_positions(obj, key))
    return out


def _set_mesh_vertices_core(params):
    """Write every vertex of a mesh by array, in place - the object, its modifiers, groups, UVs and links kept.

    params:
      object (str, required)   a MESH in object mode
      vertices [[x, y, z]]     one position per vertex, in vertex order; or
      file (str)               a .json / .npz in read_mesh_data's shape (its space and its faces are checked)
      space (str)              LOCAL (default) or WORLD - the frame `vertices` are in; a file says its own
      shapeKey (str)           write that shape key's positions instead of the base mesh's. Required on a mesh with
                               shape keys: under a Basis, base positions change nothing that draws
      tolerance (float)        a vertex counts as moved past this distance (default 1e-6 m)
      dryRun (bool)            measure what would move, write nothing
      riders [{object, radius, offset, rule}]  meshes lying on this one (lashes on eyelid skin) moved with it: each
                               rider vertex moves by the largest (rule LARGEST, default) or the nearest (NEAREST) skin
                               move within radius (default 0.003 m) of it, less offset (default 0); reply riders gives
                               each one's moved-vertex count and largest move (2026-12-02). Refused with dryRun

    A count that is not the mesh's is refused; so is a file whose faces are not the mesh's faces (another topology).
    The reply measures how many vertices moved and by how far, in the object's local units.
    """
    reject_unknown(params, _SV_KEYS, "set_mesh_vertices")
    tail = "NOTHING was changed."
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, "changed")
    mesh = obj.data
    given = [k for k in ("vertices", "file") if params.get(k) is not None]
    if len(given) != 1:
        raise MifOpError("pass vertices (a list) or file (read_mesh_data's .json / .npz), one of them. %s" % tail)
    tol = take_float(params, "tolerance", default=1e-6)
    if tol < 0:
        raise MifOpError("tolerance is a distance, 0 or more. %s" % tail)
    dry = take_bool(params, "dryRun", default=False)
    import numpy as np                                       # noqa: PLC0415
    nv = len(mesh.vertices)
    from_file = None
    if params.get("file") is not None:
        if params.get("space") is not None:
            raise MifOpError("a file says its own space; space goes with vertices. %s" % tail)
        from_file = load_mesh_file(take(params, "file", kind=str), tail)
        rows = from_file["vertices"]
        space = from_file["space"]
    else:
        rows = params.get("vertices")
        space = str(take(params, "space", default="LOCAL", kind=str)).upper()
        if space not in _RM_SPACES:
            raise MifOpError("space is LOCAL or WORLD, got %r. %s" % (params.get("space"), tail))
    if not isinstance(rows, list):
        raise MifOpError("vertices must be a list of [x, y, z]. %s" % tail)
    if len(rows) != nv:
        raise MifOpError("'%s' has %d vertices and %d positions were given - one per vertex, in vertex order "
                         "(read_mesh_data writes them in that order). %s" % (obj.name, nv, len(rows), tail))
    try:
        new = np.array(rows, dtype=np.float64)
    except (TypeError, ValueError):
        raise MifOpError("vertices must be a list of [x, y, z] numbers. %s" % tail)
    if new.shape != (nv, 3):
        raise MifOpError("vertices must be [x, y, z] rows, got an array shaped %s. %s" % (new.shape, tail))
    if not np.isfinite(new).all():
        bad = int(np.argwhere(~np.isfinite(new).all(axis=1))[0][0])
        raise MifOpError("vertices[%d] is not finite: %s. %s" % (bad, rows[bad], tail))
    # A FILE WITH NO FACES IS STILL HELD TO THE MESH (deep audit blender#18, 2026-12-11): the check ran only when the
    # file had faces, so a four-vertex wire mesh's file moved a four-vertex quad's points by index. A file that gives
    # its faces - none included - is compared face for face, and its loose edges when it gives them; a file that gives
    # no topology at all is applied by vertex count alone, and the answer says so.
    topology_checked = None
    if from_file is not None and (from_file["faces"] or from_file.get("facesGiven")):
        sizes = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", sizes)
        same = len(from_file["faces"]) == len(mesh.polygons) and [len(f) for f in from_file["faces"]] == sizes.tolist()
        if same:
            flat = np.empty(len(mesh.loops), dtype=np.int32)
            mesh.loops.foreach_get("vertex_index", flat)
            starts = np.empty(len(mesh.polygons), dtype=np.int32)
            mesh.polygons.foreach_get("loop_start", starts)
            mine = [flat[s:s + n].tolist() for s, n in zip(starts.tolist(), sizes.tolist())]
            same = mine == from_file["faces"]
        if same and from_file.get("edgesGiven"):
            theirs = sorted(tuple(sorted(int(v) for v in e)) for e in from_file["edges"] or [])
            loose = sorted(tuple(sorted(e.vertices)) for e in mesh.edges if e.is_loose)
            same = theirs == loose
        if not same:
            raise MifOpError("file '%s' holds another topology than '%s' (%d faces against %d, or the corners or loose "
                             "edges differ) - its positions would land on the wrong vertices. create_mesh replaceData "
                             "rebuilds the mesh from it instead. %s" % (from_file["path"], obj.name,
                                                                         len(from_file["faces"]), len(mesh.polygons), tail))
        topology_checked = True
    elif from_file is not None:
        topology_checked = False
    if space == "WORLD":
        m = np.array(obj.matrix_world.inverted_safe(), dtype=np.float64)
        new = new @ m[:3, :3].T + m[:3, 3]
    keys = getattr(mesh, "shape_keys", None)
    key_name = take(params, "shapeKey", "shape_key", default=None, kind=str)
    target = mesh.vertices
    if key_name is not None:
        kb = keys.key_blocks.get(key_name) if keys is not None else None
        if kb is None:
            raise MifOpError("'%s' has no shape key %r (it has %s); add_shape_key makes one. %s"
                             % (obj.name, key_name, ", ".join(k.name for k in keys.key_blocks) if keys else "none",
                                tail))
        target = kb.data
    elif keys is not None and len(keys.key_blocks):
        raise MifOpError("'%s' has shape keys (%s): its Basis holds the rest shape, so base positions written under it "
                         "change nothing that draws. Pass shapeKey - '%s' for the rest shape. %s"
                         % (obj.name, ", ".join(k.name for k in keys.key_blocks), keys.key_blocks[0].name, tail))
    old = np.empty(nv * 3, dtype=np.float64)
    target.foreach_get("co", old)
    old = old.reshape(nv, 3)
    dist = np.linalg.norm(new - old, axis=1) if nv else np.zeros(0)
    moved = dist > tol
    out = {"object": obj.name, "vertexCount": nv, "space": space, "shapeKey": key_name,
           "moved": int(moved.sum()), "unmoved": int(nv - moved.sum()), "tolerance": tol,
           "maxDistance": round(float(dist.max()), 7) if nv else 0.0,
           "meanDistanceMoved": round(float(dist[moved].mean()), 7) if moved.any() else 0.0,
           "farthestVertex": int(dist.argmax()) if nv and moved.any() else None,
           "units": "the object's local units (meters at scale 1)", "dryRun": dry}
    if from_file is not None:
        out["file"] = from_file["path"]
        out["topologyChecked"] = topology_checked
        if not topology_checked:
            out["topologyNote"] = ("the file gives no faces or edges, so only its vertex count was held to '%s'; its "
                                   "positions were applied by vertex index." % obj.name)
    if not dry:
        target.foreach_set("co", new.astype(np.float32).ravel())
        mesh.update()
        back = np.empty(nv * 3, dtype=np.float64)
        target.foreach_get("co", back)
        out["readBackMaxError"] = round(float(np.abs(back.reshape(nv, 3) - new).max()), 7) if nv else 0.0
        out["written"] = True
        out.update(shared_data_note(obj))
    else:
        out["written"] = False
    return out


# --------------------------------------------------------------------------------------------- fill_eye_well

_FEW_KEYS = ("head", "eye", "front", "rimScale", "ease", "inner", "ringBand", "plane", "riders", "restAttribute",
             "dryRun", "minFacing")


def _few_eyes(raw, head, lat, tail):
    """[(label, [world points])] - one per eye object, or one object split into its two sides about the head's middle."""
    names = [raw] if isinstance(raw, str) else raw
    if not isinstance(names, (list, tuple)) or not names or not all(isinstance(n, str) for n in names):
        raise MifOpError("eye is a mesh name (both eyes in one object, split by side) or a list of eye meshes. %s" % tail)
    out = []
    for nm in names:
        o = get_object(nm, want_mesh=True)
        if o.name == head.name:
            raise MifOpError("eye '%s' is the head itself. %s" % (nm, tail))
        pts = [o.matrix_world @ v.co for v in o.data.vertices]
        if len(pts) < 3:
            raise MifOpError("eye '%s' has %d vertices - not an outline. %s" % (nm, len(pts), tail))
        out.append((o.name, pts))
    if len(out) == 1:
        from mathutils import Vector   # noqa: PLC0415
        mid = sum((head.matrix_world @ Vector(b) for b in head.bound_box), Vector()) / 8.0
        nm, pts = out[0]
        a = [p for p in pts if (p - mid).dot(lat) < 0]
        b = [p for p in pts if (p - mid).dot(lat) >= 0]
        if len(a) >= 3 and len(b) >= 3:
            out = [(nm + ":-side", a), (nm + ":+side", b)]
    return out


def op_fill_eye_well(params):
    """Pull the ring of recessed skin between an eye and its socket rim forward to the face surface.

    THE GAP (2026-12-02; FOUND on a bought anime head whose eyes sit in recessed wells: the ring of skin between each
    eye disc's edge and the socket rim read as "weird divots" in three-quarter and profile over four review rounds; no
    op chose vertices from another mesh's outline, and normals alone (set_custom_normals) hide shading, not a dent seen
    at an angle). For each eye: its front outline - the eye's vertices seen along `front` (default [0, -1, 0], the
    head facing -Y), their extent across and up - is an ellipse; a head vertex's ellipse radius q is its distance from
    the centre in those radii. The face plane is the median depth along `front` of the front-facing head vertices
    (normal . front above minFacing, default 0.2) with q in ringBand (default [1.35, 1.6]), or plane: a depth (metres
    along front, world); every front-facing vertex from inner (default 1.0 - the disc's own edge, so the skin under the
    eye stays) out to ease[1] (default rimScale, 1.45) that lies behind that plane comes forward to it - fully up to
    ease[0] (default 1.2), easing to nothing at ease[1]. Positions are computed from the rest positions kept in the
    POINT attribute restAttribute (default mif_eyewell_rest, written on the first run), so a re-run with other numbers
    does not compound. riders [{object, radius, offset, rule}] move the lashes and lid lines lying on that skin with it
    (as snap_to_surface's). dryRun writes the would-be weights into a vertex group EyeWell and moves nothing. Reply per
    eye: centre and radii (across, up), planeDepth, ringVertices, movedVertices, maxMove; riders. Refused, nothing
    changed: a head with shape keys, an eye with no ring of head vertices round it, rimScale at or under 1, ease not
    inner <= ease[0] < ease[1].
    """
    from mathutils import Vector   # noqa: PLC0415
    reject_unknown(params, _FEW_KEYS, "fill_eye_well")
    tail = "NOTHING was changed."
    head = get_object(take(params, "head", required=True, kind=str), want_mesh=True)
    require_editable(head, "changed")
    if head.data.shape_keys is not None:
        raise MifOpError("'%s' has shape keys - the base mesh it writes would not draw. %s" % (head.name, tail))
    f = Vector(finite_floats(list(params.get("front", [0.0, -1.0, 0.0])), "front"))
    if len(f) != 3 or f.length < 1e-9:
        raise MifOpError("front is a direction [x, y, z]. %s" % tail)
    f.normalize()
    up = Vector((0.0, 0.0, 1.0))
    up = (up - f * up.dot(f))
    if up.length < 1e-6:
        up = Vector((0.0, 1.0, 0.0)) - f * f.y
    up.normalize()
    lat = f.cross(up).normalized()
    rim = take_float(params, "rimScale", default=1.45)
    ease = params.get("ease", [1.2, rim])
    inner = take_float(params, "inner", default=1.0)
    band = params.get("ringBand", [1.35, 1.6])
    min_face = take_float(params, "minFacing", default=0.2)
    if not rim > 1.0:
        raise MifOpError("rimScale is above 1 (the rim's ellipse over the eye's), got %r. %s" % (rim, tail))
    try:
        e0, e1 = finite_floats(list(ease), "ease")
        b0, b1 = finite_floats(list(band), "ringBand")
    except (TypeError, ValueError, MifOpError):
        raise MifOpError("ease and ringBand are [low, high] ellipse scales. %s" % tail) from None
    if not (0.0 <= inner <= e0 < e1) or not (0 < b0 < b1):
        raise MifOpError("ease is [full, outer] with inner <= full < outer, ringBand [low, high] above 0; got inner %g, "
                         "ease %r, ringBand %r. %s" % (inner, ease, band, tail))
    plane = params.get("plane", "RING_MEDIAN")
    if not (isinstance(plane, str) and plane.upper() == "RING_MEDIAN") and \
            (isinstance(plane, bool) or not isinstance(plane, (int, float)) or not math.isfinite(plane)):
        raise MifOpError("plane is RING_MEDIAN or a depth along front (metres, world). %s" % tail)
    riders = riders_parse(params, head, tail)
    dry = take_bool(params, "dryRun", default=False)
    rest_name = take(params, "restAttribute", default="mif_eyewell_rest", kind=str)
    eyes = _few_eyes(params.get("eye"), head, lat, tail)
    me = head.data
    mw = head.matrix_world
    inv = mw.inverted_safe()
    nmat = mw.to_3x3().inverted_safe().transposed()
    att = me.attributes.get(rest_name)
    if att is not None and (att.domain != "POINT" or att.data_type != "FLOAT_VECTOR"):
        raise MifOpError("'%s' has an attribute %s that is not a POINT vector. %s" % (head.name, rest_name, tail))
    rest_local = [Vector(a.vector) for a in att.data] if att is not None else [v.co.copy() for v in me.vertices]
    rest = [mw @ p for p in rest_local]
    normals = [(nmat @ v.normal).normalized() for v in me.vertices]
    facing = [n.dot(f) > min_face for n in normals]
    weights = {}
    target = {}
    zone = set()
    rows = []
    for label, pts in eyes:
        xs = [p.dot(lat) for p in pts]
        zs = [p.dot(up) for p in pts]
        cx, cz = 0.5 * (min(xs) + max(xs)), 0.5 * (min(zs) + max(zs))
        rx, rz = 0.5 * (max(xs) - min(xs)), 0.5 * (max(zs) - min(zs))
        if rx < 1e-6 or rz < 1e-6:
            raise MifOpError("eye %s is flat seen along front - no outline. %s" % (label, tail))
        q = [math.hypot((p.dot(lat) - cx) / rx, (p.dot(up) - cz) / rz) for p in rest]
        ring = sorted(rest[i].dot(f) for i in range(len(rest)) if facing[i] and b0 <= q[i] <= b1)
        if not ring:
            raise MifOpError("eye %s: no front-facing head vertex lies in the ring %g-%g x its outline - is front right, "
                             "and is the eye over this head? %s" % (label, b0, b1, tail))
        depth = float(plane) if not isinstance(plane, str) else \
            (ring[len(ring) // 2] if len(ring) % 2 else 0.5 * (ring[len(ring) // 2 - 1] + ring[len(ring) // 2]))
        n_moved, big = 0, 0.0
        for i, p in enumerate(rest):
            if not facing[i] or not inner <= q[i] <= e1:
                continue
            zone.add(i)
            d = depth - p.dot(f)
            if d <= 0.0:
                continue
            t = 0.0 if q[i] <= e0 else (q[i] - e0) / (e1 - e0)
            w = 1.0 - t * t * (3.0 - 2.0 * t)
            if w <= 0.0:
                continue
            if w > weights.get(i, 0.0):
                weights[i] = w
                target[i] = p + f * (d * w)
            n_moved += 1
            big = max(big, d * w)
        rows.append({"eye": label, "centre": [round(cx, 6), round(cz, 6)], "radii": [round(rx, 6), round(rz, 6)],
                     "planeDepth": round(depth, 6), "ringVertices": len(ring), "movedVertices": n_moved,
                     "maxMove": round(big, 6)})
    out = {"head": head.name, "front": [round(x, 6) for x in f], "eyes": rows, "restAttribute": rest_name,
           "dryRun": dry}
    if dry:
        g = head.vertex_groups.get("EyeWell") or head.vertex_groups.new(name="EyeWell")
        for i, w in weights.items():
            g.add([i], w, "REPLACE")
        out["vertexGroup"] = g.name
        out["weighted"] = len(weights)
        return out
    if att is None:
        att = _new_named_attribute(me, rest_name, "FLOAT_VECTOR", "POINT")
        for a, p in zip(att.data, rest_local):
            a.vector = p
        out["restWritten"] = True
    before = [mw @ v.co for v in me.vertices]
    for i in zone - set(target):
        me.vertices[i].co = rest_local[i]      # a vertex an earlier run moved that this one does not: back to rest
    for i, p in target.items():
        me.vertices[i].co = inv @ p
    me.update()
    if riders:
        out["riders"] = riders_apply(riders, before, [mw @ v.co for v in me.vertices])
    return out


# --------------------------------------------------------------------------------------------- regions_from_texture
# MATERIAL REGIONS FROM A BAKED COLOUR TEXTURE (2026-12-11, FOUND 2026-12-02): baked colours had to become clean material
# regions, and an outside script did it: label each face by colour distance to cluster centres sampled through its
# UVs, relax the labels on the face graph so a border is cheap along a concave crease and dear across smooth surface,
# and absorb islands under a share of the area. regions_from_texture is that script as an op: it writes material_index
# and answers with each region's area share and islands, and how many faces the cleaning moved off their raw colour.
_RFT_KEYS = ("object", "image", "colors", "clusters", "creaseWeight", "smoothness", "minIslandShare", "materials",
             "iterations")
_RFT_MAX_CLUSTERS = 16


def _rft_face_colors(pix, face_uvs):
    """Per face, the mean RGB of the nearest texels under its UV corners and their centroid (pix is (h, w, ch))."""
    h, w = len(pix), len(pix[0])
    out = []
    for uvs in face_uvs:
        pts = list(uvs) + [(sum(u for u, _v in uvs) / len(uvs), sum(v for _u, v in uvs) / len(uvs))]
        acc = [0.0, 0.0, 0.0]
        for u, v in pts:
            x = min(w - 1, max(0, int((u % 1.0 if u != 1.0 else 1.0) * w)))
            y = min(h - 1, max(0, int((v % 1.0 if v != 1.0 else 1.0) * h)))
            px = pix[y][x]
            for c in range(3):
                acc[c] += float(px[c])
        out.append(tuple(a / len(pts) for a in acc))
    return out


def _rft_d2(a, b):
    return sum((x - y) * (x - y) for x, y in zip(a, b))


def _rft_kmeans(colors, weights, k, iters=30):
    """k colour centres, area-weighted, seeded deterministically: the heaviest face's colour, then each next seed the
    colour farthest from the seeds so far."""
    order = sorted(range(len(colors)), key=lambda i: -weights[i])
    cents = [colors[order[0]]]
    while len(cents) < k:
        far = max(range(len(colors)), key=lambda i: (min(_rft_d2(colors[i], c) for c in cents), weights[i]))
        if min(_rft_d2(colors[far], c) for c in cents) <= 1e-12:
            break
        cents.append(colors[far])
    for _ in range(iters):
        sums = [[0.0, 0.0, 0.0, 0.0] for _c in cents]
        for col, wt in zip(colors, weights):
            j = min(range(len(cents)), key=lambda c: _rft_d2(col, cents[c]))
            for c in range(3):
                sums[j][c] += col[c] * wt
            sums[j][3] += wt
        new = [tuple(s[c] / s[3] for c in range(3)) if s[3] > 0 else cents[j] for j, s in enumerate(sums)]
        if all(_rft_d2(a, b) < 1e-12 for a, b in zip(new, cents)):
            cents = new
            break
        cents = new
    return cents


def _rft_edge_weight(length, n1, n2, c1, c2, crease):
    """What a label border along this edge costs: its length, cut by up to `crease` (0-1) where the edge is a concave
    crease (the faces fold toward each other), fully cut at 60 degrees and more."""
    dot = max(-1.0, min(1.0, sum(a * b for a, b in zip(n1, n2))))
    angle = math.acos(dot)
    concave = sum((b - a) * n for a, b, n in zip(c1, c2, n1)) > 1e-9
    s = min(1.0, angle / (math.pi / 3.0)) if concave else 0.0
    return length * (1.0 - crease * s)


def _rft_relax(raw, cost, edges, smooth, iters):
    """Iterated conditional modes: each face takes the label with the least colour cost plus `smooth` x the weight of
    its borders with neighbours of other labels, until nothing changes or `iters` passes."""
    nbr = [[] for _ in raw]
    for a, b, wt in edges:
        nbr[a].append((b, wt))
        nbr[b].append((a, wt))
    lab = list(raw)
    k = len(cost[0]) if cost else 0
    passes = 0
    for passes in range(1, iters + 1):
        moved = 0
        for f in range(len(lab)):
            best, best_e = lab[f], None
            for j in range(k):
                e = cost[f][j] + smooth * sum(wt for g, wt in nbr[f] if lab[g] != j)
                if best_e is None or e < best_e - 1e-12:
                    best, best_e = j, e
            if best != lab[f]:
                lab[f] = best
                moved += 1
        if not moved:
            break
    return lab, passes


def _rft_components(lab, edges):
    """Connected runs of one label over the face graph: [(label, [faces])]."""
    nbr = [[] for _ in lab]
    for a, b, _w in edges:
        if lab[a] == lab[b]:
            nbr[a].append(b)
            nbr[b].append(a)
    seen, comps = [False] * len(lab), []
    for f in range(len(lab)):
        if seen[f]:
            continue
        stack, part = [f], []
        seen[f] = True
        while stack:
            g = stack.pop()
            part.append(g)
            for h in nbr[g]:
                if not seen[h]:
                    seen[h] = True
                    stack.append(h)
        comps.append((lab[f], part))
    return comps


def _rft_absorb(lab, areas, edges, min_share):
    """Each island under min_share of the whole area takes the label it shares the longest border with, smallest
    first, until none is left. Returns (labels, islands absorbed)."""
    lab = list(lab)
    total = sum(areas) or 1.0
    absorbed = 0
    for _guard in range(len(lab)):
        comps = [(sum(areas[f] for f in part) / total, la, part) for la, part in _rft_components(lab, edges)]
        small = sorted((c for c in comps if c[0] < min_share), key=lambda c: c[0])
        if not small:
            break
        _share, la, part = small[0]
        inside = set(part)
        border = {}
        for a, b, wt in edges:
            if (a in inside) != (b in inside):
                other = lab[b] if a in inside else lab[a]
                border[other] = border.get(other, 0.0) + max(wt, 1e-9)
        if not border:
            break
        to = max(border, key=lambda j: border[j])
        for f in part:
            lab[f] = to
        absorbed += 1
    return lab, absorbed


def _rft_image(obj, ref, tail):
    """The image to read: named, or the one Image Texture image the object's materials use."""
    if ref is not None:
        if not isinstance(ref, str):
            raise MifOpError("image is an image's name or a file path, got %r. %s" % (ref, tail))
        return ref
    found = []
    for slot in obj.material_slots:
        mat = slot.material
        if mat is None or not getattr(mat, "use_nodes", False) or mat.node_tree is None:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None and node.image.name not in found:
                found.append(node.image.name)
    if len(found) != 1:
        raise MifOpError("pass image: '%s' uses %s. %s" % (obj.name, "no Image Texture image" if not found else
                                                           "%d images (%s)" % (len(found), ", ".join(found)), tail))
    return found[0]


def op_regions_from_texture(params):
    """Material regions from a baked colour texture: label each face by the colour under its UVs, clean the labels
    along creases, absorb small islands, and write material_index.

    params:
      object (str, required)   a mesh with a UV layer (the active one is read)
      image (str)              the baked colour image (a name in the file or a path); default the one Image Texture
                               image the object's materials use
      colors ([[r, g, b], ...]) the region colours (0-1, the image's own values) - or clusters (int, 2-16): found by
                               area-weighted k-means. One of the two
      creaseWeight (0-1)       how much cheaper a border is along a concave crease (60 degrees and sharper), default 0.8
      smoothness (float)       a border's cost per metre against the colour distance, default 0.5; 0 keeps the raw labels
      minIslandShare (0-0.5)   islands under this share of the area join their longest-bordering neighbour, default 0.002
      materials ([str])        one material per region, in the colours' order: existing ones are used, missing ones made
                               with the region's colour; default <object>_Region_<n>
      iterations (int)         relaxation passes, default 10, 1-100
    Reply: regions [{index, material, color, faces, areaShare, islands}], relabeled (faces whose label is not the raw
    colour's) and relabeledShare, islandsAbsorbed, passes, slotsAdded.
    """
    tail = "NOTHING was changed."
    reject_unknown(params, _RFT_KEYS, "regions_from_texture")
    obj = get_object(take(params, "object", "name", required=True, kind=str), want_mesh=True)
    require_editable(obj, "changed")
    me = obj.data
    if not me.polygons:
        raise MifOpError("'%s' has no faces. %s" % (obj.name, tail))
    uv = me.uv_layers.active
    if uv is None:
        raise MifOpError("'%s' has no UV layer to read the texture through. %s" % (obj.name, tail))
    colors, clusters = params.get("colors"), params.get("clusters")
    if (colors is None) == (clusters is None):
        raise MifOpError("pass colors ([[r, g, b], ...]) or clusters (a count), one of them. %s" % tail)
    if colors is not None:
        if (not isinstance(colors, (list, tuple)) or not 2 <= len(colors) <= _RFT_MAX_CLUSTERS
                or any(not isinstance(c, (list, tuple)) or len(c) not in (3, 4) for c in colors)):
            raise MifOpError("colors is 2 to %d [r, g, b] (a fourth number, alpha, is dropped), got %r. %s"
                             % (_RFT_MAX_CLUSTERS, colors, tail))
        from .ops_common import rgb3   # noqa: PLC0415
        colors = [tuple(rgb3(c, "colors[%d]" % i, tail, lo=None, hi=None)) for i, c in enumerate(colors)]
        k = len(colors)
    else:
        k = take_int(params, "clusters")
        if not 2 <= k <= _RFT_MAX_CLUSTERS:
            raise MifOpError("clusters is 2 to %d, got %d. %s" % (_RFT_MAX_CLUSTERS, k, tail))
    crease = take_float(params, "creaseWeight", default=0.8)
    smooth = take_float(params, "smoothness", default=0.5)
    min_share = take_float(params, "minIslandShare", default=0.002)
    iters = take_int(params, "iterations", default=10)
    for key, val, lo, hi in (("creaseWeight", crease, 0.0, 1.0), ("smoothness", smooth, 0.0, 100.0),
                             ("minIslandShare", min_share, 0.0, 0.5), ("iterations", iters, 1, 100)):
        if not lo <= val <= hi:
            raise MifOpError("%s is %g to %g, got %g. %s" % (key, lo, hi, val, tail))
    names = params.get("materials")
    if names is not None:
        if not isinstance(names, (list, tuple)) or len(names) != k or not all(isinstance(n, str) and n for n in names):
            raise MifOpError("materials names one material per region: %d names, got %r. %s" % (k, names, tail))
        if len(set(names)) != k:
            raise MifOpError("materials lists a name twice: %s. %s" % (", ".join(names), tail))
    else:
        names = ["%s_Region_%d" % (obj.name, i) for i in range(k)]
    from .ops_image import _read_pixels_of  # noqa: PLC0415 - the image reader lives with the image ops
    pix = _read_pixels_of(_rft_image(obj, params.get("image"), tail), tail)
    # THE MEASUREMENT, in world space so a scaled object's creases and areas are its own
    mw = obj.matrix_world
    nm = mw.to_3x3().inverted_safe().transposed()
    uvd = uv.data
    face_uvs = [[tuple(uvd[li].uv) for li in p.loop_indices] for p in me.polygons]
    areas = [p.area * abs(mw.to_3x3().determinant()) ** (2.0 / 3.0) for p in me.polygons]
    cols = _rft_face_colors(pix, face_uvs)
    cents = colors if colors is not None else _rft_kmeans(cols, areas, k)
    k = len(cents)
    cost = [[_rft_d2(c, ce) for ce in cents] for c in cols]
    raw = [min(range(k), key=lambda j, row=row: row[j]) for row in cost]
    normals = [tuple((nm @ p.normal).normalized()) for p in me.polygons]
    centers = [tuple(mw @ p.center) for p in me.polygons]
    by_edge = {}
    for p in me.polygons:
        for ek in p.edge_keys:
            by_edge.setdefault(ek, []).append(p.index)
    vw = [mw @ v.co for v in me.vertices]
    edges = []
    for (a, b), fs in by_edge.items():
        if len(fs) == 2:
            f1, f2 = fs
            edges.append((f1, f2, _rft_edge_weight((vw[a] - vw[b]).length, normals[f1], normals[f2], centers[f1],
                                                   centers[f2], crease)))
    lab, passes = _rft_relax(raw, cost, edges, smooth, iters) if smooth > 0 else (list(raw), 0)
    lab, absorbed = _rft_absorb(lab, areas, edges, min_share) if min_share > 0 else (lab, 0)
    # COMMIT. Every refusal is above; what follows writes slots, materials and indices.
    mats, made = [], []
    for i, n in enumerate(names):
        mat = bpy.data.materials.get(n)
        if mat is None:
            mat = bpy.data.materials.new(n)
            mat.diffuse_color = (cents[i][0], cents[i][1], cents[i][2], 1.0)
            made.append(n)
        mats.append(mat)
    slot_of, added = {}, 0
    for i, mat in enumerate(mats):
        idx = next((s for s, sl in enumerate(obj.material_slots) if sl.material is mat), None)
        if idx is None:
            me.materials.append(mat)
            idx = len(me.materials) - 1
            added += 1
        slot_of[i] = idx
    for p in me.polygons:
        p.material_index = slot_of[lab[p.index]]
    me.update()
    total = sum(areas) or 1.0
    comps = _rft_components(lab, edges)
    regions = []
    for i in range(k):
        fs = [f for f in range(len(lab)) if lab[f] == i]
        regions.append({"index": slot_of[i], "material": mats[i].name, "color": [round(c, 4) for c in cents[i]],
                        "faces": len(fs), "areaShare": round(sum(areas[f] for f in fs) / total, 4),
                        "islands": sum(1 for la, _p in comps if la == i)})
    changed = sum(1 for a, b in zip(raw, lab) if a != b)
    out = {"object": obj.name, "regions": regions, "relabeled": changed,
           "relabeledShare": round(changed / len(lab), 4), "islandsAbsorbed": absorbed, "passes": passes,
           "slotsAdded": added, "materialsMade": made or None,
           "note": "a face's colour is the mean of the texels under its UV corners and centroid; areas are world m2"}
    # read off the mesh and its slots again, not off the labels the write was made from
    shown = [obj.material_slots[p.material_index].material for p in me.polygons]
    per = [sum(1 for m in shown if m is mat) for mat in mats]
    out["readBack"] = {"facesPerMaterial": {mat.name: n for mat, n in zip(mats, per)},
                       "matches": all(shown[f] is mats[la] for f, la in enumerate(lab))}
    empty = [r["material"] for r in regions if not r["faces"]]
    if empty:
        out["warnings"] = ["no face ended in %s: its colour is not in the texture, or cleaning took it" % ", ".join(empty)]
    return out


# ------------------------------------------------------------------------------------------- loft_strip_on_surface
# A QUAD STRIP LOFTED ALONG A REGION OF A REFERENCE MESH (2026-12-11, FOUND 2026-12-02): each lock of a fur surface was
# built by an outside script - rows are level sets of the geodesic distance from the region's tip, columns spaced by
# arc length across each row, the depth read off the reference, a short tip edge, the side edges stepped down the
# region's cliff, and the smaller of two touching strips tucked under the larger (two strips sharing a border at one
# height swap places frame to frame and read as a torn edge). loft_strip_on_surface is that script as an op.
_LOFT_KEYS = ("reference", "vertexGroup", "faces", "tip", "rowSpacing", "columns", "edgeStep", "offset",
              "tuckUnder", "tuckDepth", "name", "collection")
_LOFT_MAX_ROWS = 400


def _loft_geodesic(nverts, edges, seed):
    """Dijkstra over the region's edges [(a, b, length)] from vertex `seed`: distance per vertex (inf off the graph)."""
    import heapq                                   # noqa: PLC0415
    nbr = [[] for _ in range(nverts)]
    for a, b, ln in edges:
        nbr[a].append((b, ln))
        nbr[b].append((a, ln))
    dist = [math.inf] * nverts
    dist[seed] = 0.0
    heap = [(0.0, seed)]
    while heap:
        d, v = heapq.heappop(heap)
        if d > dist[v]:
            continue
        for w, ln in nbr[v]:
            nd = d + ln
            if nd < dist[w]:
                dist[w] = nd
                heapq.heappush(heap, (nd, w))
    return dist


def _loft_level(co, faces, dist, level):
    """The level set dist == level across the region's faces, as the longest chain of points: each face the level
    crosses gives a segment between the two edges it crosses, joined at shared edges."""
    segs = []
    for f in faces:
        cuts = []
        n = len(f)
        for k in range(n):
            a, b = f[k], f[(k + 1) % n]
            da, db = dist[a], dist[b]
            if not (math.isfinite(da) and math.isfinite(db)) or (da - level) * (db - level) > 0 or da == db:
                continue
            t = (level - da) / (db - da)
            if not 0.0 <= t <= 1.0:
                continue
            key = (min(a, b), max(a, b))
            if any(c[0] == key for c in cuts):
                continue
            cuts.append((key, tuple(co[a][j] + (co[b][j] - co[a][j]) * t for j in range(3))))
        if len(cuts) == 2:
            segs.append(cuts)
    if not segs:
        return []
    by_key = {}
    for i, sg in enumerate(segs):
        for key, _p in sg:
            by_key.setdefault(key, []).append(i)
    used, best = set(), []
    for start in range(len(segs)):
        if start in used:
            continue
        chain = [segs[start][0], segs[start][1]]
        used.add(start)
        for end in (1, 0):                         # grow from the tail, then from the head
            while True:
                key = chain[-1][0] if end else chain[0][0]
                nxt = next((i for i in by_key.get(key, ()) if i not in used), None)
                if nxt is None:
                    break
                used.add(nxt)
                a, b = segs[nxt]
                far = b if a[0] == key else a
                if end:
                    chain.append(far)
                else:
                    chain.insert(0, far)
        if len(chain) > len(best):
            best = chain
    return [p for _k, p in best]


def _loft_resample(pts, n):
    """n points evenly spaced by arc length along a polyline (its ends kept)."""
    if len(pts) < 2:
        return [pts[0]] * n if pts else []
    acc = [0.0]
    for a, b in zip(pts, pts[1:]):
        acc.append(acc[-1] + math.dist(a, b))
    total = acc[-1]
    out, j = [], 0
    for i in range(n):
        s = total * i / float(n - 1)
        while j < len(acc) - 2 and acc[j + 1] < s:
            j += 1
        span = acc[j + 1] - acc[j]
        f = (s - acc[j]) / span if span > 0 else 0.0
        out.append(tuple(pts[j][k] + (pts[j + 1][k] - pts[j][k]) * f for k in range(3)))
    return out


def _loft_rows(co, faces, dist, spacing, columns, tip_share=0.25):
    """The strip's rows: a short tip row at tip_share x spacing, then every spacing up to the region's far end, each
    resampled to `columns` points and turned to run the same way as the row before. [(level, [points])]."""
    far = max(d for d in dist if math.isfinite(d))
    levels = [spacing * tip_share] + [spacing * k for k in range(1, int(far / spacing) + 1)]
    if far - levels[-1] > spacing * 0.25:
        levels.append(far * 0.999)
    rows = []
    for lv in levels[:_LOFT_MAX_ROWS]:
        line = _loft_level(co, faces, dist, lv)
        if len(line) < 2:
            continue
        r = _loft_resample(line, columns)
        if rows and math.dist(r[0], rows[-1][1][0]) + math.dist(r[-1], rows[-1][1][-1]) > \
                math.dist(r[0], rows[-1][1][-1]) + math.dist(r[-1], rows[-1][1][0]):
            r.reverse()
        rows.append((lv, r))
    return rows


def _loft_grid(nrows, ncols):
    """Quads of a rows x columns grid (vertex r * ncols + c), and one UV island: u across, v along."""
    quads = [(r * ncols + c, r * ncols + c + 1, (r + 1) * ncols + c + 1, (r + 1) * ncols + c)
             for r in range(nrows - 1) for c in range(ncols - 1)]
    uvs = [(c / float(ncols - 1), r / float(nrows - 1)) for r in range(nrows) for c in range(ncols)]
    return quads, uvs


def op_loft_strip_on_surface(params):
    """Loft a quad strip along a region of a reference mesh: rows across the region at even geodesic distances from its
    tip, columns evenly spaced across each row, lying on the reference's surface - a fur lock, a feather, a strap.

    params:
      reference (str, required)  the mesh the region is on
      vertexGroup (str) | faces ([int])  the region: a vertex group (faces whose every corner is in it) or face indices
      tip ([x, y, z] | int)  where the strip starts: a world point (the region's nearest vertex) or a vertex index
      rowSpacing (m)         geodesic distance between rows, default 0.01; the first row is a short tip edge at a quarter
      columns (int)          points across each row, 2-64, default 5
      offset (m)             along the surface normal, default 0.001
      edgeStep (m)           the two side columns stepped down by this, into the surface (the region's cliff), default 0
      tuckUnder ([str])      meshes this strip may touch: where the strip is the smaller and comes within tuckDepth x 2
                             of one, its vertices there go tuckDepth under its surface
      tuckDepth (m)          default 0.002
      name (str)             default <reference>_Strip; collection (str)
    Reply: the object, rows, columns, the rows' levels, deviation {max, mean} (m, from the reference's surface less the
    offset), tucked (vertices), uvIslands 1.
    """
    tail = "NOTHING was created."
    reject_unknown(params, _LOFT_KEYS, "loft_strip_on_surface")
    ref = get_object(take(params, "reference", required=True, kind=str), want_mesh=True)
    group, faces_ask = params.get("vertexGroup"), params.get("faces")
    if (group is None) == (faces_ask is None):
        raise MifOpError("pass the region as vertexGroup or faces, one of them. %s" % tail)
    me = ref.data
    if group is not None:
        vg = ref.vertex_groups.get(group) if isinstance(group, str) else None
        if vg is None:
            raise MifOpError("'%s' has no vertex group %r. It has: %s. %s" % (ref.name, group, ", ".join(
                g.name for g in ref.vertex_groups) or "(none)", tail))
        inside = {v.index for v in me.vertices if any(g.group == vg.index and g.weight > 0 for g in v.groups)}
        region = [p.index for p in me.polygons if all(i in inside for i in p.vertices)]
    else:
        if not isinstance(faces_ask, (list, tuple)) or any(isinstance(i, bool) or not isinstance(i, int)
                                                           or not 0 <= i < len(me.polygons) for i in faces_ask):
            raise MifOpError("faces is a list of face indices under %d. %s" % (len(me.polygons), tail))
        region = sorted(set(faces_ask))
    if len(region) < 2:
        raise MifOpError("the region has %d face(s); a strip needs at least 2. %s" % (len(region), tail))
    spacing = take_float(params, "rowSpacing", default=0.01)
    columns = take_int(params, "columns", default=5)
    offset = take_float(params, "offset", default=0.001)
    step = take_float(params, "edgeStep", default=0.0)
    tuck_d = take_float(params, "tuckDepth", default=0.002)
    for key, val, lo, hi in (("rowSpacing", spacing, 1e-5, 10.0), ("columns", columns, 2, 64),
                             ("offset", offset, -1.0, 1.0), ("edgeStep", step, 0.0, 1.0), ("tuckDepth", tuck_d, 0.0, 0.1)):
        if not lo <= val <= hi:
            raise MifOpError("%s is %g to %g, got %g. %s" % (key, lo, hi, val, tail))
    tucks = []
    for n in params.get("tuckUnder") or []:
        if not isinstance(n, str):
            raise MifOpError("tuckUnder is a list of mesh names, got %r. %s" % (n, tail))
        tucks.append(get_object(n, want_mesh=True))
    name = take(params, "name", default="%s_Strip" % ref.name, kind=str)
    from mathutils import Vector                                  # noqa: PLC0415
    from .ops_create import _created, _link_new, _resolve_collection     # noqa: PLC0415
    coll = _resolve_collection(params)
    mw = ref.matrix_world
    nm = mw.to_3x3().inverted_safe().transposed()
    used = sorted({i for f in region for i in me.polygons[f].vertices})
    local = {v: k for k, v in enumerate(used)}
    co = [tuple(mw @ me.vertices[v].co) for v in used]
    vnorm = [tuple((nm @ me.vertices[v].normal).normalized()) for v in used]
    rfaces = [[local[i] for i in me.polygons[f].vertices] for f in region]
    edges = {}
    for f in rfaces:
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            edges[(min(a, b), max(a, b))] = math.dist(co[a], co[b])
    tip = params.get("tip")
    if tip is None:
        raise MifOpError("tip is required: a world point [x, y, z] or a vertex index of the region. %s" % tail)
    if isinstance(tip, int) and not isinstance(tip, bool):
        if tip not in local:
            raise MifOpError("tip vertex %d is not in the region. %s" % (tip, tail))
        seed = local[tip]
    else:
        if not isinstance(tip, (list, tuple)) or len(tip) != 3:
            raise MifOpError("tip is [x, y, z] or a vertex index, got %r. %s" % (tip, tail))
        tp = finite_floats(list(tip), "tip")
        seed = min(range(len(co)), key=lambda k: math.dist(co[k], tp))
    dist = _loft_geodesic(len(co), [(a, b, ln) for (a, b), ln in edges.items()], seed)
    rows = _loft_rows(co, rfaces, dist, spacing, columns)
    if len(rows) < 2:
        raise MifOpError("the region gives %d row(s) at rowSpacing %g m from the tip; pass a smaller rowSpacing. %s"
                         % (len(rows), spacing, tail))
    # THE SURFACE NORMAL under each point, from the reference (a BVH in world space), for the offset, step and tuck
    from mathutils.bvhtree import BVHTree           # noqa: PLC0415
    me.calc_loop_triangles()
    tree = BVHTree.FromPolygons([mw @ v.co for v in me.vertices], [tuple(t.vertices) for t in me.loop_triangles],
                                all_triangles=True)
    verts, depth_n = [], []
    for _lv, r in rows:
        for c, p in enumerate(r):
            hit, n, _i, _d = tree.find_nearest(Vector(p))
            n = n.normalized() if n is not None else Vector(vnorm[0])
            base = hit if hit is not None else Vector(p)
            down = step if c in (0, columns - 1) else 0.0
            verts.append(base + n * (offset - down))
            depth_n.append(n)
    tucked = 0
    for other in tucks:
        oth_area = sum(p.area for p in other.data.polygons)
        mine = sum(math.dist(rows[k][1][c], rows[k + 1][1][c]) * math.dist(rows[k][1][c], rows[k][1][c + 1])
                   for k in range(len(rows) - 1) for c in range(columns - 1))
        if mine > oth_area * max(1e-9, max(other.matrix_world.to_scale()) ** 2):
            continue
        other.data.calc_loop_triangles()
        ow = other.matrix_world
        otree = BVHTree.FromPolygons([ow @ v.co for v in other.data.vertices],
                                     [tuple(t.vertices) for t in other.data.loop_triangles], all_triangles=True)
        for k, v in enumerate(verts):
            hit = otree.find_nearest(v)
            if hit[0] is not None and hit[3] <= 2.0 * tuck_d:
                verts[k] = v - depth_n[k] * tuck_d
                tucked += 1
    quads, uvs = _loft_grid(len(rows), columns)
    # COMMIT. Every refusal is above.
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in verts], [], quads)
    uvl = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            uvl.data[li].uv = uvs[mesh.loops[li].vertex_index]
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    _link_new(obj, coll)
    made = _created(obj, coll, "MESH", "loft_strip_on_surface", name)
    devs = []
    for v in verts:
        hit = tree.find_nearest(v)
        if hit[0] is not None:
            devs.append(abs(hit[3] - abs(offset)))
    back = bpy.data.objects[obj.name].data
    return {**made, "object": obj.name, "rows": len(rows), "columns": columns,
            "readBack": {"vertices": len(back.vertices), "faces": len(back.polygons),
                         "matches": len(back.vertices) == len(verts) and len(back.polygons) == len(quads)},
            "levelsM": [round(lv, 6) for lv, _r in rows], "faces": len(quads), "uvIslands": 1,
            "deviation": {"maxM": round(max(devs), 6) if devs else None,
                          "meanM": round(sum(devs) / len(devs), 6) if devs else None},
            "tucked": tucked, "edgeStepM": step, "offsetM": offset, "regionFaces": len(region),
            "note": "deviation: each vertex's distance from the reference's surface, less the offset; the side columns "
                    "count their edgeStep in it"}


# ---------------------------------------------------------------------------------------------------- retopo_regions
# ONE QUAD RETOPO WHOSE MATERIAL BORDERS LAND ON THE SOURCE'S (2026-12-11, FOUND 2026-12-02): retopologising each
# colour region on its own left dense, jagged borders that did not meet. What worked: the whole mesh once (decimate,
# quads, a SIMPLE subdivision, wrapped onto the source with no relax), each low face labelled from the source, the low
# border vertices snapped onto the source's border curves (kept apart), a band two rings either side relaxed, doublets
# dissolved - then split by material, the parts sharing their border positions, so no cracks. retopo_regions is that.
_RETOPO_KEYS = ("object", "targetFaces", "minSeparation", "bandRings", "relaxIterations", "split", "name",
                "collection")


def _rt_border_segments(co, faces, labels):
    """The source's material borders: each edge between two faces of different labels, as (p, q, {label a, label b})."""
    owners = {}
    for fi, f in enumerate(faces):
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            owners.setdefault((min(a, b), max(a, b)), []).append(fi)
    out = []
    for (a, b), fs in owners.items():
        if len(fs) == 2 and labels[fs[0]] != labels[fs[1]]:
            out.append((co[a], co[b], frozenset((labels[fs[0]], labels[fs[1]]))))
    return out


def _rt_border_verts(nverts, faces, labels):
    """{vertex: the set of labels of the faces round it} for the vertices where two or more labels meet."""
    around = [set() for _ in range(nverts)]
    for fi, f in enumerate(faces):
        for v in f:
            around[v].add(labels[fi])
    return {v: frozenset(s) for v, s in enumerate(around) if len(s) > 1}


def _rt_nearest_on_segment(p, a, b):
    ab = [b[k] - a[k] for k in range(3)]
    den = sum(x * x for x in ab)
    t = 0.0 if den <= 0.0 else max(0.0, min(1.0, sum((p[k] - a[k]) * ab[k] for k in range(3)) / den))
    return tuple(a[k] + ab[k] * t for k in range(3))


def _rt_snap(points, segments, min_sep):
    """Snap each low border vertex {v: (point, labels)} onto the nearest source border segment between the same two
    labels (any border when its own pair has none), nearest first; a snap closer than min_sep to one already taken is
    left where it was. Returns ({v: new point}, [distance moved], [v left unsnapped])."""
    cands = []
    for v, (p, labs) in points.items():
        pool = [s for s in segments if s[2] == labs] or segments
        if not pool:
            continue
        q = min((_rt_nearest_on_segment(p, a, b) for a, b, _l in pool), key=lambda x: math.dist(x, p))
        cands.append((math.dist(p, q), v, q))
    cands.sort()
    taken, moved, dists, left = [], {}, [], []
    for d, v, q in cands:
        if any(math.dist(q, t) < min_sep for t in taken):
            left.append(v)
            continue
        taken.append(q)
        moved[v] = q
        dists.append(d)
    return moved, dists, left


def _rt_rings(nverts, edges, seeds, k):
    """The vertices within k edge rings of the seeds (the seeds included)."""
    nbr = [[] for _ in range(nverts)]
    for a, b in edges:
        nbr[a].append(b)
        nbr[b].append(a)
    got, front = set(seeds), set(seeds)
    for _ in range(k):
        front = {w for v in front for w in nbr[v]} - got
        got |= front
    return got


def _rt_relax(co, edges, movable, iters, project=None):
    """Laplacian smoothing of the movable vertices only (each to its neighbours' mean, then `project`ed back onto the
    surface when given), the rest held. Returns the new positions."""
    nbr = [[] for _ in co]
    for a, b in edges:
        nbr[a].append(b)
        nbr[b].append(a)
    pos = [tuple(p) for p in co]
    for _ in range(iters):
        nxt = list(pos)
        for v in movable:
            if not nbr[v]:
                continue
            m = tuple(sum(pos[w][k] for w in nbr[v]) / len(nbr[v]) for k in range(3))
            nxt[v] = project(m) if project else m
        pos = nxt
    return pos


def _rt_doublets(nverts, faces, boundary=frozenset()):
    """Interior vertices used by exactly two faces (a doublet: two quads folded over one vertex)."""
    count = [0] * nverts
    for f in faces:
        for v in f:
            count[v] += 1
    return [v for v in range(nverts) if count[v] == 2 and v not in boundary]


def _rt_label_mesh(mesh, materials, labels):
    # new_from_object normally inherits the slots. Both split copies inherit this same list.
    for index, material in enumerate(materials):
        if index >= len(mesh.materials):
            mesh.materials.append(material)
    for face, label in zip(mesh.polygons, labels):
        face.material_index = label


def op_retopo_regions(params):
    """One quad retopology of a closed mesh whose material borders land on the source's borders, optionally split into
    one object per material that share their border positions.

    params:
      object (str, required)   the source: a closed mesh with material regions (material_index)
      targetFaces (int)        about this many quads, default 2000, 50-200000
      minSeparation (m)        snapped border vertices kept at least this far apart, default 0.003
      bandRings (int)          vertices within this many rings of a border are relaxed, default 2, 0-10
      relaxIterations (int)    default 10, 0-200
      split (bool)             also one object per material, default false
      name (str)               default <object>_Retopo; collection (str)
    The pipeline: a copy decimated to a quarter of targetFaces' triangles' worth, its triangles joined into quads, a
    SIMPLE subdivision, wrapped onto the source (nearest surface point, no relax); each low face takes the material of
    the source face nearest its centre; the low border vertices snap onto the source's border edges between the same
    two materials (nearest first, minSeparation apart); the band round the borders relaxes and is put back on the source;
    doublets are dissolved. Reply: faces, quadShare, deviation {maxM, meanM} (low vertices to the source surface), the
    border snap {vertices, snapped, left, maxM, meanM}, doublets dissolved, faces per material, the split objects.
    """
    tail = "NOTHING was created."
    reject_unknown(params, _RETOPO_KEYS, "retopo_regions")
    # Preserve the old name-only source spelling. With object given, name places the output.
    source_key = "name" if params.get("object") is None and params.get("name") is not None else "object"
    src = get_object(take(params, source_key, required=True, kind=str), want_mesh=True)
    me = src.data
    if len(me.polygons) < 8:
        raise MifOpError("'%s' has %d faces; there is nothing to retopologise. %s" % (src.name, len(me.polygons), tail))
    if len({p.material_index for p in me.polygons}) < 2:
        raise MifOpError("'%s' has one material region; retopo_regions keeps borders between regions - use a remesh "
                         "for a single region. %s" % (src.name, tail))
    target = take_int(params, "targetFaces", default=2000)
    min_sep = take_float(params, "minSeparation", default=0.003)
    rings = take_int(params, "bandRings", default=2)
    iters = take_int(params, "relaxIterations", default=10)
    for key, val, lo, hi in (("targetFaces", target, 50, 200000), ("minSeparation", min_sep, 0.0, 1.0),
                             ("bandRings", rings, 0, 10), ("relaxIterations", iters, 0, 200)):
        if not lo <= val <= hi:
            raise MifOpError("%s is %g to %g, got %g. %s" % (key, lo, hi, val, tail))
    split = take_bool(params, "split", default=False)
    name = take(params, "name", default="%s_Retopo" % src.name, kind=str)
    import bmesh                                                       # noqa: PLC0415
    from mathutils import Vector                                       # noqa: PLC0415
    from mathutils.bvhtree import BVHTree                              # noqa: PLC0415
    from .ops_create import _created, _link_new, _resolve_collection   # noqa: PLC0415
    coll = _resolve_collection(params)
    # THE SOURCE, in its own space: the new object takes its matrix, so every distance below is scaled by it
    scale = max(abs(s) for s in src.matrix_world.to_scale()) or 1.0
    sep_local = min_sep / scale
    s_co = [tuple(v.co) for v in me.vertices]
    s_faces = [list(p.vertices) for p in me.polygons]
    s_lab = [p.material_index for p in me.polygons]
    tree = BVHTree.FromPolygons([v.co.copy() for v in me.vertices], [tuple(f) for f in s_faces])
    segments = _rt_border_segments(s_co, s_faces, s_lab)
    # COMMIT from here: scratch objects for the modifier stack, removed before the reply
    scratch = []
    try:
        tris = sum(len(f) - 2 for f in s_faces)
        work = bpy.data.objects.new("_mif_retopo_work", me.copy())
        scratch.append(work)
        bpy.context.scene.collection.objects.link(work)
        work.matrix_world = src.matrix_world
        dec = work.modifiers.new("dec", "DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = max(1e-4, min(1.0, (target / 2.0) / max(1, tris)))
        dg = bpy.context.evaluated_depsgraph_get()
        low = bpy.data.meshes.new_from_object(work.evaluated_get(dg))
        bm = bmesh.new()
        bm.from_mesh(low)
        bmesh.ops.join_triangles(bm, faces=bm.faces[:], angle_face_threshold=math.radians(40),
                                 angle_shape_threshold=math.radians(40))
        bm.to_mesh(low)
        bm.free()
        work2 = bpy.data.objects.new("_mif_retopo_wrap", low)
        scratch.append(work2)
        bpy.context.scene.collection.objects.link(work2)
        work2.matrix_world = src.matrix_world
        sub = work2.modifiers.new("sub", "SUBSURF")
        sub.subdivision_type = "SIMPLE"
        sub.levels = sub.render_levels = 1
        wrap = work2.modifiers.new("wrap", "SHRINKWRAP")
        wrap.wrap_method = "NEAREST_SURFACEPOINT"
        wrap.target = src
        dg = bpy.context.evaluated_depsgraph_get()
        out_me = bpy.data.meshes.new_from_object(work2.evaluated_get(dg))
        assign_id_name(out_me, name, bpy.data.meshes)      # a taken name never renames its holder
    finally:
        meshes = [ob.data for ob in scratch]
        remove_objects(scratch)
        for data in meshes:
            if data is not None and data.users == 0:
                bpy.data.meshes.remove(data)
    # LABEL each low face from the source face nearest its centre
    l_co = [tuple(v.co) for v in out_me.vertices]
    l_faces = [list(p.vertices) for p in out_me.polygons]
    labels = []
    for p in out_me.polygons:
        hit = tree.find_nearest(p.center)
        labels.append(s_lab[hit[2]] if hit[2] is not None else 0)
    edges = sorted({(min(a, b), max(a, b)) for f in l_faces for a, b in zip(f, f[1:] + f[:1])})
    border = _rt_border_verts(len(l_co), l_faces, labels)
    moved, dists, left = _rt_snap({v: (l_co[v], labs) for v, labs in border.items()}, segments, sep_local)
    for v, q in moved.items():
        l_co[v] = q
    band = _rt_rings(len(l_co), edges, list(border), rings) - set(border)

    def project(p):
        hit = tree.find_nearest(Vector(p))
        return tuple(hit[0]) if hit[0] is not None else p
    l_co = _rt_relax(l_co, edges, sorted(band), iters, project)
    for v, p in enumerate(l_co):
        out_me.vertices[v].co = p
    _rt_label_mesh(out_me, me.materials, labels)
    bm = bmesh.new()
    bm.from_mesh(out_me)
    bm.verts.ensure_lookup_table()
    dbl = [bm.verts[v] for v in _rt_doublets(len(l_co), l_faces, frozenset(border))]
    if dbl:
        bmesh.ops.dissolve_verts(bm, verts=dbl)
    bm.to_mesh(out_me)
    bm.free()
    out_me.update()
    obj = bpy.data.objects.new(name, out_me)
    obj.matrix_world = src.matrix_world
    _link_new(obj, coll)
    made = _created(obj, coll, "MESH", "retopo_regions", name)
    devs = [tree.find_nearest(v.co)[3] * scale for v in out_me.vertices]
    quads = sum(1 for p in out_me.polygons if len(p.vertices) == 4)
    per = {}
    for p in out_me.polygons:
        key = out_me.materials[p.material_index].name if p.material_index < len(out_me.materials) and \
            out_me.materials[p.material_index] else str(p.material_index)
        per[key] = per.get(key, 0) + 1
    parts = []
    if split:
        for idx in sorted({p.material_index for p in out_me.polygons}):
            part_me = out_me.copy()
            bmp = bmesh.new()
            bmp.from_mesh(part_me)
            bmesh.ops.delete(bmp, geom=[f for f in bmp.faces if f.material_index != idx], context="FACES")
            bmp.to_mesh(part_me)
            bmp.free()
            label = out_me.materials[idx].name if idx < len(out_me.materials) and out_me.materials[idx] else str(idx)
            part = bpy.data.objects.new("%s_%s" % (name, label), part_me)
            part.matrix_world = src.matrix_world
            _link_new(part, coll)
            parts.append({"object": part.name, "material": label, "faces": len(part_me.polygons)})
    back = bpy.data.objects[obj.name].data
    part_faces = sum(len(bpy.data.objects[p["object"]].data.polygons) for p in parts)
    return {**made, "object": obj.name, "faces": len(out_me.polygons),
            "readBack": {"vertices": len(back.vertices), "faces": len(back.polygons), "splitFaces": part_faces if split else None,
                         "matches": len(back.polygons) == sum(per.values()) and (not split or part_faces == len(back.polygons))},
            "quadShare": round(quads / max(1, len(out_me.polygons)), 4),
            "deviation": {"maxM": round(max(devs), 6) if devs else None,
                          "meanM": round(sum(devs) / len(devs), 6) if devs else None},
            "borderSnap": {"vertices": len(border), "snapped": len(moved), "left": len(left),
                           "maxM": round(max(dists) * scale, 6) if dists else None,
                           "meanM": round(sum(dists) / len(dists) * scale, 6) if dists else None},
            "bandRelaxed": len(band), "doubletsDissolved": len(dbl), "facesPerMaterial": per,
            "split": parts or None, "sourceBorderEdges": len(segments)}


op_set_mesh_vertices.__doc__ = _set_mesh_vertices_core.__doc__   # describe_op reads the op's own docstring

OPS = {
    "fill_eye_well": op_fill_eye_well,
    "read_mesh_data": op_read_mesh_data,
    "set_mesh_vertices": op_set_mesh_vertices,
    "set_custom_normals": op_set_custom_normals,
    "regions_from_texture": op_regions_from_texture,
    "loft_strip_on_surface": op_loft_strip_on_surface,
    "retopo_regions": op_retopo_regions,
    "transfer_mesh_data": op_transfer_mesh_data,
    "transfer_shape_keys": op_transfer_shape_keys,
    "set_mesh_attribute": op_set_mesh_attribute,
    "add_hook": op_add_hook,
    "spin_mesh": op_spin_mesh,
}
