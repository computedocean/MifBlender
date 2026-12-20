# Copyright 2026 Mifsopo. All Rights Reserved.
"""Parts judged together: which pass through each other, and which nothing holds up.

WHY (filed from use, 2026-12-15). An aircraft's wings ran straight through the middle of its engines and every part
passed game_ready, because each mesh was judged alone. Nothing pointed at objects_overlap, and audit_placement compared
boxes only.

WHAT TELLS A FAULT FROM A JOINT. Most parts of a built thing are meant to sink into each other a little: a leg into a
seat, a handle's two ends into a door. So crossing is not the fault; COMING OUT AGAIN is. A's surface is cut where it
crosses B. A piece of A inside B that has gone in through one side of B and out through another (the surfaces of B at
the two cuts face different ways) runs through it. A piece with one way in only sinks in. Asked both ways round, since a
wide wing with an engine through it has one hole and no second end: there it is the engine that comes out twice.

HOW. Each loose part (shell) of one object against each of the other's, so overlapping shells inside one object confuse
nothing. Triangles that cross are split until they are small beside the part they enter; the pieces between the cuts are
joined along their shared edges; ray parity says which are inside. An open shell has no inside, so it is reported as a
crossing of an open surface and never as "through".
"""
from __future__ import annotations

import re
import time

import bpy
import mathutils

from .ops_common import MifOpError

MAX_PAIRS = 400             # object pairs with meeting boxes tested in one call; the rest are named
MAX_SECONDS = 20.0
_MAX_TRIS = 40000           # per shell, after splitting
_OPPOSED = 0.35             # two cuts whose faces of B agree less than this (cosine) are different sides of B
_SAMPLES = 400
_HULL = re.compile(r"^(UCX|UBX|USP|UCP)_", re.I)
_LOD = re.compile(r"_LOD0*[1-9]\d*$", re.I)


def _tree(*a, **k):
    from mathutils.bvhtree import BVHTree   # noqa: PLC0415 - deferred, as ops_mesh (stub mathutils offline)
    return BVHTree.FromPolygons(*a, **k)


class _Shell:
    __slots__ = ("verts", "tris", "closed", "lo", "hi", "tree")

    def __init__(self, verts, tris):
        used = {}
        self.tris = [tuple(used.setdefault(i, len(used)) for i in t) for t in tris]
        self.verts = [verts[i] for i in used]
        self.lo = [min(v[i] for v in self.verts) for i in range(3)]
        self.hi = [max(v[i] for v in self.verts) for i in range(3)]
        count = {}
        for a, b, c in self.tris:
            for e in ((a, b), (b, c), (c, a)):
                k = e if e[0] < e[1] else (e[1], e[0])
                count[k] = count.get(k, 0) + 1
        self.closed = all(n % 2 == 0 for n in count.values())
        self.tree = _tree(self.verts, self.tris, all_triangles=True)


def _shells(geo):
    """The object's loose parts, joined by shared vertices."""
    parent = list(range(len(geo["verts"])))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b, c in geo["tris"]:
        ra = root(a)
        for o in (root(b), root(c)):
            if o != ra:
                parent[o] = ra
    groups = {}
    for t in geo["tris"]:
        groups.setdefault(root(t[0]), []).append(t)
    return [_Shell(geo["verts"], tris) for tris in groups.values()]


def _meet(a, b, tol):
    return all(a.lo[i] <= b.hi[i] + tol and b.lo[i] <= a.hi[i] + tol for i in range(3))


def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _cut(placed, a, b, h):
    """Shell a's triangles, its corners at `placed`, with those that cross b split down to edges of about h. Returns (verts, tris, hits) - hits maps
    a triangle that still crosses to the triangles of b it crosses - and the split edges, {edge: midpoint}."""
    verts, mids = list(placed), {}

    def mid(i, j):
        k = (i, j) if i < j else (j, i)
        if k not in mids:
            mids[k] = len(verts)
            verts.append((verts[i] + verts[j]) * 0.5)
        return mids[k]
    done, hits, live = [], {}, list(a.tris)
    while live:
        found = {}
        for i, j in _tree(verts, live, all_triangles=True).overlap(b.tree):
            found.setdefault(i, []).append(j)
        nxt = []
        for i, t in enumerate(live):
            if i not in found:
                done.append(t)
                continue
            x, y, z = (verts[k] for k in t)
            if max((x - y).length, (y - z).length, (z - x).length) <= h or len(done) + len(nxt) > _MAX_TRIS:
                hits[len(done)] = found[i]
                done.append(t)
                continue
            p, q, r = mid(t[0], t[1]), mid(t[1], t[2]), mid(t[2], t[0])
            nxt += [(t[0], p, r), (p, t[1], q), (r, q, t[2]), (p, q, r)]
        live = nxt
    return verts, done, hits, mids


def _pieces(tris, hits, mids):
    """Connected groups of the triangles that do not cross, and of those that do: (group of each triangle, the pairs of a
    plain group and a crossing group that touch)."""
    parent = list(range(len(tris)))
    owner = {}

    def edges(i, j):
        """The finest pieces of edge ij: a split triangle beside an unsplit one shares only parts of its edge."""
        k = (i, j) if i < j else (j, i)
        m = mids.get(k)
        if m is None:
            return [k]
        return edges(i, m) + edges(m, j)
    joins = []
    for n, t in enumerate(tris):
        for i, j in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            for e in edges(i, j):
                for o in owner.get(e, ()):
                    if (o in hits) == (n in hits):
                        ra, rb = _find(parent, o), _find(parent, n)
                        if ra != rb:
                            parent[rb] = ra
                    else:
                        joins.append((o, n))
                owner.setdefault(e, []).append(n)
    group = [_find(parent, i) for i in range(len(tris))]
    touch = set()
    for o, n in joins:
        plain, cut = (n, o) if o in hits else (o, n)
        touch.add((group[plain], group[cut]))
    return group, touch


def _runs_through(a, b, inside, tol, nudge):
    """`_through` with a moved by a hair first. Parts are often built exactly flush, and triangles in one plane neither cross
    nor miss: the answer is then rounding error. Moved one way, and back the other when that found no way through (a
    plank flush with the foot of the wall it runs through is clear of it only when moved up)."""
    best = None
    for sign in (1.0, -1.0):
        by = mathutils.Vector((0.53, 0.37, 0.76)) * (nudge * sign)
        got = _through([v + by for v in a.verts], a, b, inside, tol)
        if got is not None and (best is None or (got["through"], got["depth"]) > (best["through"], best["depth"])):
            best = got
        if got is None or got["through"] or got["depth"] <= 2.0 * nudge:
            break
    return best


def _through(placed, a, b, inside, tol):
    """What shell a does to shell b, which is closed: None when no piece of a is found inside b, else {depth, through,
    length, comesOutBy, at}."""
    size = [min(a.hi[i], b.hi[i]) - max(a.lo[i], b.lo[i]) for i in range(3)]
    span = max(max(size), 1e-9)
    h = max(min(size) / 4.0, span / 64.0)
    for _try in range(4):
        verts, tris, hits, mids = _cut(placed, a, b, h)
        if not hits:
            return None
        group, touch = _pieces(tris, hits, mids)
        members = {}
        for i, g in enumerate(group):
            members.setdefault(g, []).append(i)
        within = {}
        for g in {p for p, _c in touch}:
            rows = members[g]
            # asked where the group lies furthest from b: a face flush with b's answers by rounding error
            mids_of = [sum((verts[k] for k in tris[i]), mathutils.Vector()) / 3.0
                       for i in rows[::max(1, len(rows) // _SAMPLES)]]
            mids_of.sort(key=lambda p: -(b.tree.find_nearest(p)[3] or 0.0))
            votes = [inside(b.tree, p, 0.0, (b.lo, b.hi)) for p in mids_of[:5]]
            within[g] = sum(votes) * 2 > len(votes)
        if any(within.values()) or h <= span / 512.0:
            break
        h *= 0.4                                        # b is thinner than the pieces: look closer
    if not any(within.values()):
        return None

    def far(rows):
        """The furthest a triangle's corner in rows lies from b, and that corner."""
        ids = list({k for i in rows for k in tris[i]})
        best, at = 0.0, None
        for k in ids[::max(1, len(ids) // _SAMPLES)]:
            d = b.tree.find_nearest(verts[k])[3]
            if d is not None and d > best:
                best, at = d, verts[k]
        return best, at
    cuts = {}
    for g in {c for _p, c in touch}:
        rows = members[g]
        n, at = mathutils.Vector(), mathutils.Vector()
        # each face of b once: a face cut by many small triangles must not outvote the others
        for j in {j for i in rows for j in hits[i]}:
            p, q, r = (b.verts[k] for k in b.tris[j])
            m = (q - p).cross(r - p)
            if m.length > 0.0:
                n += m.normalized()
        for i in rows:
            at += sum((verts[k] for k in tris[i]), mathutils.Vector()) / 3.0
        out = [p for p, c in touch if c == g and not within[p]]
        faces = len({j for i in rows for j in hits[i]}) or 1
        cuts[g] = {"normal": n / faces, "at": at / len(rows), "out": out}
    best = {"depth": 0.0, "through": False, "length": None, "comesOutBy": None, "at": None}
    reach = {}
    for g, yes in within.items():
        if not yes:
            continue
        d, at = far(members[g])
        if d > best["depth"]:
            best["depth"] = d
            best["at"] = best["at"] or at
        rings = [cuts[c] for p, c in touch if p == g]
        for i, x in enumerate(rings):
            for y in rings[i + 1:]:
                if x["normal"].length < 0.2 or y["normal"].length < 0.2:
                    continue                                # a cut right round b faces no way at all
                if x["normal"].normalized().dot(y["normal"].normalized()) > _OPPOSED:
                    continue
                for c in (x, y):
                    for p in c["out"]:
                        if p not in reach:
                            reach[p] = far(members[p])[0]
                out = min(max([reach[p] for p in c["out"]] or [0.0]) for c in (x, y))
                if out > tol and (best["comesOutBy"] or 0.0) < out:
                    best.update(through=True, comesOutBy=out, length=(x["at"] - y["at"]).length,
                                at=(x["at"] + y["at"]) * 0.5)
    return best


def _gap(a, b, limit):
    """The smallest distance found between two shells, from each one's corners and triangle centres."""
    best = limit
    for x, y in ((a, b), (b, a)):
        pts = x.verts + [sum((x.verts[k] for k in t), mathutils.Vector()) / 3.0 for t in x.tris[:4000]]
        for p in pts[::max(1, len(pts) // 2000)]:
            d = y.tree.find_nearest(p, best)[3]
            if d is not None and d < best:
                best = d
    return best


def _same(a, b, near):
    """Two copies of one thing in one place: every corner of each lies on the other."""
    for mine, other in ((a, b), (b, a)):
        for x in mine:
            for p in x.verts[::max(1, len(x.verts) // 200)]:
                if min(y.tree.find_nearest(p)[3] for y in other) > near:
                    return False
    return True


def check_pairs(raw, names, tail="NOTHING was measured."):
    """allowPairs: [[a, b], ...] of object names -> a set of frozensets."""
    if raw is None:
        return set()
    if not isinstance(raw, list) or not all(isinstance(p, (list, tuple)) and len(p) == 2
                                            and all(isinstance(n, str) for n in p) and p[0] != p[1] for p in raw):
        raise MifOpError("allowPairs is a list of two-name pairs, [[\"Axle\", \"Wheel\"]], of objects meant to pass through "
                         "each other; got %r. %s" % (raw, tail))
    unknown = sorted({n for p in raw for n in p} - set(names))
    if unknown:
        raise MifOpError("allowPairs names %s, which %s not among the objects judged. %s"
                         % (", ".join(unknown), "is" if len(unknown) == 1 else "are", tail))
    return {frozenset(p) for p in raw}


def report(objs, allow=(), floor=None, use_eval=True, cap=40):
    """Judge `objs` as one assembly: passThrough, sinksIn, inside, touchesNothing (groups that stand on nothing), notTested.

    Two parts touch when their surfaces cross or come within `touchWithin` (0.2 % of the whole, at most 2 mm). The ground is
    `floor`, or the lowest point of the assembly; a group of touching parts that does not reach it hangs in the air."""
    from .ops_query import _inside_parity, world_tris              # noqa: PLC0415 - ops_query imports this module
    began = time.time()
    dg = bpy.context.evaluated_depsgraph_get()
    parts, empty, unread = {}, [], []
    for o in objs:
        if time.time() - began > MAX_SECONDS:
            unread.append(o.name)
            continue
        geo = world_tris(o, dg, use_eval, use_eval)
        if geo["tris"]:
            parts[o.name] = _shells(geo)
        else:
            empty.append(o.name)
    names = list(parts)
    box = {n: ([min(s.lo[i] for s in parts[n]) for i in range(3)], [max(s.hi[i] for s in parts[n]) for i in range(3)])
           for n in names}
    out = {"objects": len(names), "pairsTested": 0}
    if not names:
        return dict(out, passThrough=[], sinksIn=[], inside=[], touchesNothing=[], notTested=[], noFaces=empty + unread)
    whole = max(max(b[1][i] for b in box.values()) - min(b[0][i] for b in box.values()) for i in range(3))
    near = min(0.002 * whole, 0.002)
    ground = min(b[0][2] for b in box.values()) if floor is None else floor
    through, sinks, inside, skipped = [], [], [], []
    parent = {n: n for n in names}
    for i, an in enumerate(names):
        for bn in names[i + 1:]:
            if not all(box[an][0][k] <= box[bn][1][k] + near and box[bn][0][k] <= box[an][1][k] + near for k in range(3)):
                continue
            if out["pairsTested"] >= MAX_PAIRS or time.time() - began > MAX_SECONDS:
                skipped.append([an, bn])
                parent[_root(parent, an)] = _root(parent, bn)           # unknown: not accused of hanging in the air
                continue
            out["pairsTested"] += 1
            touching, worst, open_cross = False, None, False
            small = min(max(box[n][1][k] - box[n][0][k] for k in range(3)) for n in (an, bn))
            held = 0
            for a in parts[an]:
                for b in parts[bn]:
                    if not _meet(a, b, near):
                        continue
                    if not a.tree.overlap(b.tree):
                        hid = next(((x, y) for x, y, n in ((a, b, an), (b, a, bn)) if y.closed
                                    and _inside_parity(y.tree, x.verts[0], 0.0, (y.lo, y.hi))), None)
                        if hid is not None:
                            touching = True
                            held += 1
                            worst = worst or {"who": an if hid[0] is a else bn, "hidden": True}
                        elif not touching and _gap(a, b, near * 1.0001) <= near:
                            touching = True
                        continue
                    touching = True
                    for x, y, n in ((a, b, an), (b, a, bn)):
                        if not y.closed:
                            open_cross = True
                            continue
                        got = _runs_through(x, y, _inside_parity, max(0.005 * small, 1e-5), 0.01 * near)
                        if got is None:
                            continue
                        rank = (got["through"], got["comesOutBy"] or got["depth"])
                        if worst is None or worst.get("hidden") or rank > worst["rank"]:
                            worst = dict(got, who=n, rank=rank)
            if touching:
                parent[_root(parent, an)] = _root(parent, bn)
            if worst is None or worst.get("depth", 1.0) <= 0.1 * near:
                if touching and _same(parts[an], parts[bn], near):
                    inside.append({"object": bn, "inside": an, "samePlace": True})
                elif open_cross:
                    sinks.append({"a": an, "b": bn, "openSurface": True, "depth": None})
                continue
            other = bn if worst["who"] == an else an
            if worst.get("hidden"):
                inside.append({"object": worst["who"], "inside": other})
                continue
            row = {"a": worst["who"], "b": other, "depth": round(worst["depth"], 5)}
            if worst["at"] is not None:
                row["at"] = [round(c, 4) for c in worst["at"]]
            if worst["through"]:
                row.update(lengthInside=round(worst["length"], 5), comesOutBy=round(worst["comesOutBy"], 5))
                if frozenset((an, bn)) in allow:
                    row["allowed"] = True
                through.append(row)
            else:
                sinks.append(row)
    groups = {}
    for n in names:
        groups.setdefault(_root(parent, n), []).append(n)
    loose = []
    for g in groups.values():
        low = min(box[n][0][2] for n in g)
        if unread or low <= ground + near or len(groups) == 1:           # what was not read may be what holds it up
            continue
        rest = [n for n in names if n not in g]
        best, who = None, None
        for n in g:
            for m in rest:
                d = sum(max(0.0, box[m][0][k] - box[n][1][k], box[n][0][k] - box[m][1][k]) ** 2 for k in range(3)) ** 0.5
                if best is None or d < best:
                    best, who = d, (n, m)
        gap = min((_gap(a, b, best + whole) for a in parts[who[0]] for b in parts[who[1]]), default=best)
        loose.append({"objects": sorted(g)[:cap], "nearest": who[1], "gap": round(gap, 5),
                      "aboveGround": round(low - ground, 5)})
    through.sort(key=lambda r: -r["comesOutBy"])
    sinks.sort(key=lambda r: -(r["depth"] or 0.0))
    out.update(passThrough=through[:cap], sinksIn=sinks[:cap], inside=inside[:cap], touchesNothing=loose[:cap],
               notTested=skipped[:cap], ground=round(ground, 5), touchWithin=round(near, 6),
               seconds=round(time.time() - began, 3))
    for key, rows in (("passThrough", through), ("sinksIn", sinks), ("inside", inside), ("touchesNothing", loose),
                      ("notTested", skipped)):
        if len(rows) > cap:
            out[key + "Total"] = len(rows)
    if empty:
        out["noFaces"] = empty
    if unread:
        out["notRead"] = unread
    if skipped or unread:
        out["notTestedNote"] = ("stopped at %d pairs or %d seconds; judge the parts named here in a smaller list%s"
                                % (MAX_PAIRS, MAX_SECONDS, " (touchesNothing was not judged)" if unread else ""))
    return out


def judge(objs, allow=(), allow_floating=False):
    """`report` with a verdict for a game-ready set: pass, reasons, and leftOut (collision hulls and lower LODs, which lie
    inside their own piece by design). pass is None when something could not be tested."""
    left = [o.name for o in objs if _HULL.match(o.name) or _LOD.search(o.name)]
    out = report([o for o in objs if o.name not in left], allow)
    reasons = []
    bad = [r for r in out["passThrough"] if not r.get("allowed")]
    if bad:
        reasons.append({"check": "passThrough", "measured": len(bad), "limit": 0,
                        "why": "%s goes into %s and comes out %.4g further on" % (bad[0]["a"], bad[0]["b"],
                                                                                bad[0]["comesOutBy"]),
                        "choices": ["move or cut the part so it stops inside the other",
                                    "it is meant: name the pair in allowPairs",
                                    "these are separate assets that share a place: assembly false"]})
    loose = out["touchesNothing"]
    if loose and not allow_floating:
        reasons.append({"check": "touchesNothing", "measured": len(loose), "limit": 0,
                        "why": "%s hangs %.4g from %s, the nearest part, and nothing holds it up"
                               % (", ".join(loose[0]["objects"][:3]), loose[0]["gap"], loose[0]["nearest"]),
                        "choices": ["move it until it touches", "it is meant to stand apart: gameReady allowFloating true",
                                    "these are separate assets: assembly false"]})
    untested = len(out["notTested"]) + len(out.get("notRead", ()))
    out["pass"] = False if reasons else None if untested else True
    out["reasons"] = reasons
    if left:
        out["leftOut"] = left
    out["note"] = NOTE
    return out


def _root(parent, n):
    while parent[n] != n:
        n = parent[n]
    return n


NOTE = ("passThrough: object a goes into b on one side and comes out on another (lengthInside, comesOutBy), which a joint "
        "never does; name the crossings that are meant in allowPairs. sinksIn: a goes into b and stops there (depth), as a "
        "glued or set-in part does. touchesNothing: parts that neither touch another part nor stand on the ground. Distances "
        "are world units.")
